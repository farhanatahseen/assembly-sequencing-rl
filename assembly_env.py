"""
assembly_env.py
===============
Precedence-constrained robotic assembly sequencing as a Gymnasium environment.

Problem
-------
N blocks, each with a pick pose p_i and a target pose g_i, plus a precedence DAG
(block i can only be placed after every block j with pred[i, j] == True).
The agent chooses the NEXT block to place. Low-level motion is abstracted away
by a cost model (time to move between poses), mirroring the IK-based high-level
formulation of Trovinger et al. (ISARC 2025).

Total assembly time of a sequence pi:
    T(pi) = sum_t [ move(g_prev, p_i) + move(p_i, g_i) + t_grasp + t_release ]
where g_prev is the previous target pose (the home pose for the first block).

Cost models ("environments" for the experiments)
------------------------------------------------
    "euclid"  : Env A - Euclidean distance / speed + fixed start-stop overhead
    "kinematic": Env B - cylindrical-arm joint-space time (base, radius, height
                 move simultaneously, so time = max over axes). Replace with
                 Panda-Gym timings later if time allows.
    noise_sigma > 0 or p_fail > 0 : Env C - stochastic move times / grasp retries
                 (applied on top of either model).

Structure types: "tower", "wall", "pyramid", "random_dag" (one site) and
"multi" (2-4 structures at different sites: ordering matters most here).
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass

import numpy as np
import gymnasium as gym
from gymnasium import spaces

# --------------------------------------------------------------------------- #
# Geometry constants (metres). Block size roughly matches a wooden block.
# --------------------------------------------------------------------------- #
BLOCK_L, BLOCK_H = 0.10, 0.03
HOME = np.array([0.30, 0.00, 0.30])
PICK_X, PICK_Y = (0.15, 0.70), (-0.55, 0.55)  # pick region on the table
SITE_X, SITE_Y = (0.35, 0.65), (-0.30, 0.30)  # where multi-site structures are centred
BUILD_CENTRE = np.array([0.45, 0.00])  # single-structure build site (x, y)

KINDS = ("tower", "wall", "pyramid", "random_dag", "multi")


# --------------------------------------------------------------------------- #
# Instances
# --------------------------------------------------------------------------- #
@dataclass
class Instance:
    pick: np.ndarray  # (N, 3) pick positions
    goal: np.ndarray  # (N, 3) target positions
    pred: np.ndarray  # (N, N) bool; pred[i, j] -> j must be placed before i
    kind: str = "custom"
    home: np.ndarray = None

    def __post_init__(self):
        if self.home is None:
            self.home = HOME.copy()

    @property
    def n(self) -> int:
        return len(self.pick)


def _layered(layer_offsets, centre):
    """Build goals + precedence from per-layer x-offsets (block length along x).
    A block depends on every block in the layer below it that it overlaps."""
    goals, layer_of, xs = [], [], []
    for l, offs in enumerate(layer_offsets):
        for o in offs:
            goals.append([centre[0] + o, centre[1], BLOCK_H * (l + 0.5)])
            layer_of.append(l)
            xs.append(o)
    n = len(goals)
    pred = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(n):
            if layer_of[j] == layer_of[i] - 1 and abs(xs[i] - xs[j]) < BLOCK_L - 1e-9:
                pred[i, j] = True
    return np.array(goals), pred


def _fill_layers(n, width):
    """Layer sizes of `width` blocks, last layer partial."""
    sizes = [width] * (n // width)
    if n % width:
        sizes.append(n % width)
    return sizes


def _grid(count, shift=0.0, gap=1.0):
    return (np.arange(count) - (count - 1) / 2) * BLOCK_L * gap + shift


def _single_structure(kind, n, rng, centre, max_width=6, max_preds=2):
    """One structure of n blocks centred at `centre`. Returns (goals, pred)."""
    if kind == "tower":
        m = int(rng.integers(1, min(3, max_width) + 1))
        full = _grid(m, gap=1.1)
        return _layered([full[:s] for s in _fill_layers(n, m)], centre)
    if kind == "wall":
        m = int(rng.integers(min(3, max_width), max_width + 1))
        layers = [_grid(m, shift=(l % 2) * BLOCK_L / 2)[:s] for l, s in enumerate(_fill_layers(n, m))]
        return _layered(layers, centre)
    if kind == "pyramid":
        k0 = 1
        while k0 * (k0 + 1) // 2 < n:
            k0 += 1
        layers, left = [], n
        for l in range(k0):
            c = k0 - l
            take = min(c, left)
            layers.append(_grid(c)[:take])
            left -= take
            if left == 0:
                break
        return _layered(layers, centre)
    if kind == "random_dag":
        order = rng.permutation(n)
        pred = np.zeros((n, n), dtype=bool)
        for pos in range(1, n):
            k = min(pos, int(rng.integers(0, max_preds + 1)))
            if k:
                pred[order[pos], rng.choice(order[:pos], size=k, replace=False)] = True
        depth = np.zeros(n, dtype=int)
        for i in order:  # topological order
            if pred[i].any():
                depth[i] = depth[pred[i]].max() + 1
        xy = centre + rng.uniform(-0.2, 0.2, size=(n, 2))
        return np.column_stack([xy, BLOCK_H * (depth + 0.5)]), pred
    raise ValueError(f"unknown kind {kind!r}")


def _sample_sites(k, rng, min_sep=0.38):
    pts, fails = [], 0
    while len(pts) < k:
        p = np.array([rng.uniform(*SITE_X), rng.uniform(*SITE_Y)])
        if all(np.linalg.norm(p - q) >= min_sep for q in pts):
            pts.append(p)
            fails = 0
        else:
            fails += 1
            if fails > 200:
                min_sep *= 0.9
                fails = 0
    return pts


def _make_goals(kind, n, rng):
    if kind in ("tower", "wall", "pyramid", "random_dag"):
        return _single_structure(kind, n, rng, BUILD_CENTRE)
    if kind == "multi":  # several structures at different sites (the interesting case)
        k = int(rng.integers(2, min(4, max(2, n // 2)) + 1))
        cuts = np.sort(rng.choice(np.arange(1, n), size=k - 1, replace=False)) if k > 1 else []
        sizes = np.diff(np.concatenate([[0], cuts, [n]])).astype(int)
        goals, preds = [], []
        for size, centre in zip(sizes, _sample_sites(k, rng)):
            sub = rng.choice(["tower", "wall", "pyramid"])
            g, p = _single_structure(str(sub), int(size), rng, centre, max_width=3)
            goals.append(g)
            preds.append(p)
        total = sum(len(g) for g in goals)
        pred = np.zeros((total, total), dtype=bool)
        o = 0
        for p in preds:
            pred[o:o + len(p), o:o + len(p)] = p
            o += len(p)
        return np.vstack(goals), pred
    raise ValueError(f"unknown kind {kind!r}; choose from {KINDS}")


def _sample_picks(goals, rng, min_dist=0.07, keep_clear=0.13):
    """Pick points anywhere on the table, but not on top of a build footprint."""
    n, pts, fails = len(goals), [], 0
    while len(pts) < n:
        p = np.array([rng.uniform(*PICK_X), rng.uniform(*PICK_Y)])
        if np.linalg.norm(goals[:, :2] - p, axis=1).min() < keep_clear:
            continue
        if all(np.linalg.norm(p - q) >= min_dist for q in pts):
            pts.append(p)
            fails = 0
        else:
            fails += 1
            if fails > 200:
                min_dist *= 0.9
                fails = 0
    return np.column_stack([np.array(pts), np.full(n, BLOCK_H / 2)])


def make_instance(kind: str, n: int, rng: np.random.Generator) -> Instance:
    goal, pred = _make_goals(kind, n, rng)
    n = len(goal)
    pick = _sample_picks(goal, rng)
    # Shuffle block indices so the index order never leaks the build order.
    perm = rng.permutation(n)
    goal, pick = goal[perm], pick[perm]
    pred = pred[np.ix_(perm, perm)]
    return Instance(pick=pick, goal=goal, pred=pred, kind=kind)


def make_test_set(kind, n, count, seed):
    """Frozen, reproducible test set. Generate once, save, reuse for all methods."""
    rng = np.random.default_rng(seed)
    return [make_instance(kind, n, rng) for _ in range(count)]


def save_instances(instances, path):
    with open(path, "wb") as f:
        pickle.dump(instances, f)


def load_instances(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# --------------------------------------------------------------------------- #
# Cost models
# --------------------------------------------------------------------------- #
@dataclass
class CostModel:
    name: str = "euclid"  # "euclid" | "kinematic"
    noise_sigma: float = 0.0  # lognormal sigma on each move time (Env C)
    p_fail: float = 0.0  # probability a grasp fails and must be repeated (Env C)
    v_max: float = 0.5  # m/s (euclid)
    overhead: float = 0.1  # s, start/stop cost per move
    omega: float = 1.5  # rad/s base joint (kinematic)
    v_r: float = 0.4  # m/s radial axis (kinematic)
    v_z: float = 0.3  # m/s vertical axis (kinematic)
    t_grasp: float = 0.5
    t_release: float = 0.4

    def move(self, a, b) -> float:
        """Deterministic (expected) move time between two 3-D poses."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        if self.name == "euclid":
            return float(np.linalg.norm(b - a) / self.v_max + self.overhead)
        if self.name == "kinematic":
            tha, thb = np.arctan2(a[1], a[0]), np.arctan2(b[1], b[0])
            dth = abs((thb - tha + np.pi) % (2 * np.pi) - np.pi)
            dr = abs(np.hypot(*b[:2]) - np.hypot(*a[:2]))
            dz = abs(b[2] - a[2])
            return float(max(dth / self.omega, dr / self.v_r, dz / self.v_z) + self.overhead)
        raise ValueError(f"unknown cost model {self.name!r}")

    def step_cost(self, prev, pick, goal, rng=None) -> float:
        """Cost of: go to pick, grasp, carry to goal, release. Stochastic if configured."""
        t1, t2 = self.move(prev, pick), self.move(pick, goal)
        t_g = self.t_grasp
        if rng is not None:
            if self.noise_sigma > 0:
                t1 *= rng.lognormal(0.0, self.noise_sigma)
                t2 *= rng.lognormal(0.0, self.noise_sigma)
            if self.p_fail > 0 and rng.random() < self.p_fail:
                t_g += self.t_grasp  # one retry
        return t1 + t_g + t2 + self.t_release


def transition_matrix(inst: Instance, cost: CostModel) -> np.ndarray:
    """Expected cost matrix C of shape (N+1, N): C[j, i] = cost of placing block i
    right after block j; row N is the home pose. T(pi) = sum_t C[prev, cur].
    Use this for ILP / DP / OR-Tools / greedy baselines (an ATSP with precedence)."""
    n = inst.n
    C = np.zeros((n + 1, n))
    for i in range(n):
        carry = cost.move(inst.pick[i], inst.goal[i]) + cost.t_grasp + cost.t_release
        for j in range(n):
            C[j, i] = cost.move(inst.goal[j], inst.pick[i]) + carry
        C[n, i] = cost.move(inst.home, inst.pick[i]) + carry
    return C


def is_feasible(inst: Instance, seq) -> bool:
    placed = np.zeros(inst.n, dtype=bool)
    if sorted(seq) != list(range(inst.n)):
        return False
    for i in seq:
        if (inst.pred[i] & ~placed).any():
            return False
        placed[i] = True
    return True


def sequence_time(inst: Instance, seq, cost: CostModel, C: np.ndarray | None = None) -> float:
    """Expected (noise-free) total assembly time T(pi). Pass C to avoid recomputing."""
    C = transition_matrix(inst, cost) if C is None else C
    prev, total = inst.n, 0.0
    for i in seq:
        total += C[prev, i]
        prev = i
    return float(total)


# --------------------------------------------------------------------------- #
# Gymnasium environment
# --------------------------------------------------------------------------- #
class AssemblySequencingEnv(gym.Env):
    """Pick the next block to place. Observation is padded to `n_max` blocks.

    obs["blocks"]     (n_max, 9): pick xyz, goal xyz, placed, unplaced_preds/4, valid
    obs["robot"]      (3,)      : current end-effector position
    obs["mask"]       (n_max,)  : 1 = legal action (precedence satisfied, not placed)
    obs["precedence"] (n_max, n_max): pred matrix (static per episode)
    action: Discrete(n_max). Illegal actions (precedence violated / already placed):
        illegal="raise"   -> ValueError (default; use the mask!)
        illegal="penalty" -> episode ends with reward -illegal_penalty (for the
                             "masking vs. penalty" ablation and unmasked baselines)
    reward: -(step time) * reward_scale, so return = -T(pi) * reward_scale
    """

    metadata = {"render_modes": []}
    F = 9

    def __init__(self, kinds=KINDS, n_range=(6, 20), n_max=50, cost: CostModel | None = None,
                 reward_scale=0.1, illegal="raise", illegal_penalty=10.0):
        super().__init__()
        assert illegal in ("raise", "penalty")
        self.illegal, self.illegal_penalty = illegal, illegal_penalty
        self.kinds, self.n_range, self.n_max = tuple(kinds), n_range, n_max
        self.cost = cost or CostModel()
        self.reward_scale = reward_scale
        self.observation_space = spaces.Dict({
            "blocks": spaces.Box(-10.0, 10.0, (n_max, self.F), np.float32),
            "robot": spaces.Box(-10.0, 10.0, (3,), np.float32),
            "mask": spaces.MultiBinary(n_max),
            "precedence": spaces.MultiBinary((n_max, n_max)),
        })
        self.action_space = spaces.Discrete(n_max)
        self.inst = None

    # -- helpers ----------------------------------------------------------- #
    def action_masks(self) -> np.ndarray:  # for sb3-contrib MaskablePPO
        m = np.zeros(self.n_max, dtype=bool)
        if self.inst is not None:
            n = self.inst.n
            m[:n] = ~self.placed & ~(self.inst.pred & ~self.placed[None, :]).any(axis=1)
        return m

    def _obs(self):
        n, N = self.inst.n, self.n_max
        blocks = np.zeros((N, self.F), np.float32)
        blocks[:n, 0:3], blocks[:n, 3:6] = self.inst.pick, self.inst.goal
        blocks[:n, 6] = self.placed
        blocks[:n, 7] = (self.inst.pred & ~self.placed[None, :]).sum(1) / 4.0
        blocks[:n, 8] = 1.0
        prec = np.zeros((N, N), np.int8)
        prec[:n, :n] = self.inst.pred
        return {"blocks": blocks, "robot": self.pos.astype(np.float32),
                "mask": self.action_masks().astype(np.int8), "precedence": prec}

    # -- gym API ----------------------------------------------------------- #
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if "instance" in options:  # fixed instance, e.g. from a frozen test set
            self.inst = options["instance"]
        else:
            kind = options.get("kind") or self.kinds[self.np_random.integers(len(self.kinds))]
            n = options.get("n") or int(self.np_random.integers(self.n_range[0], self.n_range[1] + 1))
            self.inst = make_instance(kind, n, self.np_random)
        if self.inst.n > self.n_max:
            raise ValueError(f"instance has {self.inst.n} blocks > n_max={self.n_max}")
        self.placed = np.zeros(self.inst.n, dtype=bool)
        self.pos = self.inst.home.copy()
        self.seq, self.total_time = [], 0.0
        return self._obs(), {"kind": self.inst.kind, "n": self.inst.n}

    def step(self, action):
        action = int(action)
        if not (0 <= action < self.inst.n) or not self.action_masks()[action]:
            if self.illegal == "raise":
                raise ValueError(f"illegal action {action}; legal = {np.flatnonzero(self.action_masks())}")
            return self._obs(), -self.illegal_penalty, True, False, {"illegal": True, "total_time": self.total_time}
        cost = self.cost.step_cost(self.pos, self.inst.pick[action], self.inst.goal[action], self.np_random)
        self.placed[action] = True
        self.pos = self.inst.goal[action].copy()
        self.seq.append(action)
        self.total_time += cost
        done = bool(self.placed.all())
        info = {"step_cost": cost, "total_time": self.total_time}
        if done:
            info["sequence"] = list(self.seq)
        return self._obs(), -cost * self.reward_scale, done, False, info
