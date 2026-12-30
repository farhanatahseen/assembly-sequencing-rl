"""
attention_policy.py  -  attention-based RL for precedence-constrained assembly sequencing.

Model
  Encoder : transformer over blocks. Input features per block = pick pose, goal pose,
            #predecessors, #successors. Self-attention gets a learned per-head bias that
            depends on the precedence relation (none / "j must come before i" / "j after i").
  Decoder : pointer attention. Query = [mean block embedding, current robot pose];
            keys = block embeddings + per-step dynamic features (move cost, remaining preds).
            Infeasible blocks are masked, so every output sequence is feasible.
Training
  REINFORCE with a shared baseline: for each instance we sample K sequences and use the
  mean cost of those K as the baseline (POMO-style); advantages are standardised per instance.

Commands
  python attention_policy.py selftest
  python attention_policy.py train --cost euclid --iters 3000 --tag attn
  python attention_policy.py train --cost euclid --iters 3000 --tag mlp --encoder mlp        # ablation
  python attention_policy.py train --cost euclid --iters 3000 --tag nobias --no-prec-bias    # ablation
  python attention_policy.py eval  --ckpt ckpt_attn.pt --cost euclid
"""
import argparse
import csv
import math
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from assembly_env import (CostModel, KINDS, HOME, make_instance, load_instances,
                          transition_matrix, is_feasible, sequence_time)

CENTRE = torch.tensor([0.45, 0.0, 0.0])
SCALE = torch.tensor([2.0, 2.0, 3.0])


# --------------------------------------------------------------------------- #
# Batched cost model (torch version of assembly_env.CostModel)
# --------------------------------------------------------------------------- #
def torch_move(a, b, cm):
    if cm.name == "euclid":
        return (b - a).norm(dim=-1) / cm.v_max + cm.overhead
    th_a, th_b = torch.atan2(a[..., 1], a[..., 0]), torch.atan2(b[..., 1], b[..., 0])
    dth = ((th_b - th_a + math.pi) % (2 * math.pi) - math.pi).abs()
    dr = (torch.hypot(b[..., 0], b[..., 1]) - torch.hypot(a[..., 0], a[..., 1])).abs()
    dz = (b[..., 2] - a[..., 2]).abs()
    return torch.maximum(torch.maximum(dth / cm.omega, dr / cm.v_r), dz / cm.v_z) + cm.overhead


class Batch:
    """B instances with the same number of blocks n."""

    def __init__(self, instances, cm, device):
        pick = torch.tensor(np.stack([i.pick for i in instances]), dtype=torch.float64)
        goal = torch.tensor(np.stack([i.goal for i in instances]), dtype=torch.float64)
        home = torch.tensor(instances[0].home, dtype=torch.float64)
        B, n, _ = pick.shape
        carry = torch_move(pick, goal, cm) + cm.t_grasp + cm.t_release  # (B, n)
        to_pick = torch_move(goal[:, :, None, :], pick[:, None, :, :], cm)  # (B, j, i)
        from_home = torch_move(home[None, None, :], pick, cm)  # (B, n)
        C = torch.cat([to_pick, from_home[:, None, :]], 1) + carry[:, None, :]  # (B, n+1, n)
        self.B, self.n = B, n
        self.insts = instances
        self.pick, self.goal = pick.float().to(device), goal.float().to(device)
        self.home = home.float().to(device)
        self.pred = torch.tensor(np.stack([i.pred for i in instances])).to(device)  # (B, n, n) bool
        self.C = C.float().to(device)

    def features(self):
        ctr, sc = CENTRE.to(self.pick.device), SCALE.to(self.pick.device)
        p = self.pred.float()
        npred, nsucc = p.sum(-1, keepdim=True) / 4, p.sum(1).unsqueeze(-1) / 4
        return torch.cat([(self.pick - ctr) * sc, (self.goal - ctr) * sc, npred, nsucc], -1)

    def relations(self):  # 0 none, 1 "j must precede i", 2 "j must follow i"
        return self.pred.long() + 2 * self.pred.transpose(1, 2).long()


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class RelMHA(nn.Module):
    def __init__(self, d, h, prec_bias):
        super().__init__()
        self.h, self.dk, self.prec_bias = h, d // h, prec_bias
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.rel = nn.Embedding(3, h)

    def forward(self, x, rel):
        B, n, d = x.shape
        q, k, v = self.qkv(x).view(B, n, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        att = q @ k.transpose(-1, -2) / math.sqrt(self.dk)
        if self.prec_bias:
            att = att + self.rel(rel).permute(0, 3, 1, 2)
        return self.out((att.softmax(-1) @ v).transpose(1, 2).reshape(B, n, d))


class EncLayer(nn.Module):
    def __init__(self, d, h, encoder, prec_bias):
        super().__init__()
        self.mha = RelMHA(d, h, prec_bias) if encoder == "attention" else None
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))

    def forward(self, x, rel):
        if self.mha is not None:
            x = self.n1(x + self.mha(x, rel))
        return self.n2(x + self.ff(x))


class Policy(nn.Module):
    def __init__(self, d=128, heads=8, layers=3, encoder="attention", prec_bias=True, clip=10.0):
        super().__init__()
        self.d, self.clip = d, clip
        self.embed = nn.Linear(8, d)
        self.layers = nn.ModuleList([EncLayer(d, heads, encoder, prec_bias) for _ in range(layers)])
        self.robot = nn.Linear(3, d)
        self.ctx = nn.Linear(2 * d, d)
        self.wq, self.wk = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.dynk = nn.Linear(2, d)

    def encode(self, feats, rel):
        x = self.embed(feats)
        for layer in self.layers:
            x = layer(x, rel)
        return x

    def logits(self, Hk, mean_h, robot_pos, dyn, mask):
        ctx = self.ctx(torch.cat([mean_h, self.robot((robot_pos - CENTRE.to(robot_pos.device))
                                                      * SCALE.to(robot_pos.device))], -1))
        q = self.wq(ctx)[:, None, :]
        k = Hk + self.dynk(dyn)
        lg = self.clip * torch.tanh((q * k).sum(-1) / math.sqrt(self.d))
        return lg.masked_fill(~mask, -1e9)


# --------------------------------------------------------------------------- #
# Rollouts
# --------------------------------------------------------------------------- #
def rollout(model, batch, K=1, mode="sample"):
    """Returns costs (B*K,), summed log-probs (B*K,), sequences (B*K, n).
    mode: 'sample' | 'greedy' (argmax of policy) | 'nearest' (heuristic, model unused)."""
    B, n, dev = batch.B, batch.n, batch.pick.device
    BK = B * K
    ar = torch.arange(BK, device=dev)
    pred = batch.pred.repeat_interleave(K, 0)
    C = batch.C.repeat_interleave(K, 0)
    goal = batch.goal.repeat_interleave(K, 0)
    cscale = C.mean((1, 2))
    if mode != "nearest":
        H = model.encode(batch.features(), batch.relations()).repeat_interleave(K, 0)
        mean_h, Hk = H.mean(1), model.wk(H)
    placed = torch.zeros(BK, n, dtype=torch.bool, device=dev)
    prev = torch.full((BK,), n, dtype=torch.long, device=dev)  # index n = home pose
    pos = batch.home[None, :].expand(BK, 3)
    costs = torch.zeros(BK, device=dev)
    logps = torch.zeros(BK, device=dev)
    seq = []
    for _ in range(n):
        remaining = (pred & ~placed[:, None, :]).sum(-1)  # unplaced predecessors per block
        mask = ~placed & (remaining == 0)
        step_c = C[ar, prev]  # (BK, n)
        if mode == "nearest":
            a = step_c.masked_fill(~mask, float("inf")).argmin(-1)
        else:
            dyn = torch.stack([step_c / cscale[:, None], remaining.float() / 4], -1)
            lg = model.logits(Hk, mean_h, pos, dyn, mask)
            lp = F.log_softmax(lg, -1)
            a = torch.multinomial(lp.exp(), 1).squeeze(1) if mode == "sample" else lg.argmax(-1)
            logps = logps + lp.gather(1, a[:, None]).squeeze(1)
        costs = costs + step_c.gather(1, a[:, None]).squeeze(1)
        placed = placed.clone()
        placed[ar, a] = True
        prev, pos = a, goal[ar, a]
        seq.append(a)
    return costs, logps, torch.stack(seq, 1)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def sample_batch(rng, n, B, kinds):
    return [make_instance(kinds[int(rng.integers(len(kinds)))], n, rng) for _ in range(B)]


def build_model(a):
    return Policy(a.d, a.heads, a.layers, a.encoder, not a.no_prec_bias)


@torch.no_grad()
def validate(model, val_batches):
    model.eval()
    ratios = []
    for b in val_batches:
        c_pol, _, _ = rollout(model, b, 1, "greedy")
        c_nn, _, _ = rollout(model, b, 1, "nearest")
        ratios.append((c_pol / c_nn).mean().item())
    model.train()
    # mean over the validation sizes (< 1 means better than nearest-next heuristic) and the per-size values
    return float(np.mean(ratios)), [float(r) for r in ratios]


def train(a):
    dev = torch.device("cuda" if torch.cuda.is_available() and a.device == "auto" else
                       ("cpu" if a.device == "auto" else a.device))
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    cm = CostModel(a.cost)
    kinds = KINDS if a.kinds == "all" else a.kinds.split(",")
    model = build_model(a).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters, eta_min=a.lr * 0.1)
    vrng = np.random.default_rng(999)  # validation set: fixed, never equal to the frozen test sets
    val = [Batch(sample_batch(vrng, n, 24, kinds), cm, dev) for n in (10, 20, 30)]
    ckpt = a.out or f"ckpt_{a.tag}.pt"
    best, t0 = float("inf"), time.time()
    log_c, log_r = [], []
    n_params = sum(p.numel() for p in model.parameters())
    os.makedirs("results", exist_ok=True)
    log_path = f"results/train_log_{a.tag}.csv"
    with open(log_path, "w", newline="") as lf:
        csv.writer(lf).writerow(["iter", "elapsed_s", "train_cost", "train_ratio", "val_n10", "val_n20", "val_n30",
                                 "val_mean", "lr", "params"])
    print(f"device={dev}  params={sum(p.numel() for p in model.parameters()):,}  kinds={kinds}")
    for it in range(1, a.iters + 1):
        n = int(rng.integers(a.nmin, a.nmax + 1))
        batch = Batch(sample_batch(rng, n, a.batch, kinds), cm, dev)
        costs, logps, _ = rollout(model, batch, a.samples, "sample")
        c = costs.view(a.batch, a.samples)
        adv = (c - c.mean(1, keepdim=True)) / (c.std(1, keepdim=True) + 1e-6)
        loss = (adv.detach() * logps.view(a.batch, a.samples)).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            nn_cost, _, _ = rollout(model, batch, 1, "nearest")
        log_c.append(c.mean().item())
        log_r.append((c.mean(1) / nn_cost).mean().item())
        if it % a.log_every == 0 or it == a.iters:
            v, v_sizes = validate(model, val)
            with open(log_path, "a", newline="") as lf:
                csv.writer(lf).writerow([it, f"{time.time() - t0:.1f}", f"{np.mean(log_c[-a.log_every:]):.4f}",
                                         f"{np.mean(log_r[-a.log_every:]):.5f}", *[f"{x:.5f}" for x in v_sizes],
                                         f"{v:.5f}", f"{sched.get_last_lr()[0]:.6g}", n_params])
            tag = ""
            if v < best:
                best = v
                torch.save({"model": model.state_dict(), "args": vars(a), "iter": it, "val": v}, ckpt)
                tag = "  <- saved"
            print(f"it {it:5d}  sample/nearest={np.mean(log_r[-a.log_every:]):.4f}  "
                  f"val greedy-decode/nearest={v:.4f}{tag}  ({time.time() - t0:.0f}s)", flush=True)
    torch.save({"model": model.state_dict(), "args": vars(a), "iter": a.iters, "val": v},
               ckpt.replace(".pt", "_last.pt"))
    print(f"done. best checkpoint: {ckpt}  (best val ratio {best:.4f}; below 1.0 beats nearest-next)")


# --------------------------------------------------------------------------- #
# Evaluation on the frozen test sets
# --------------------------------------------------------------------------- #
def load_ref(path):
    ref = defaultdict(dict)
    if os.path.exists(path):
        for r in csv.DictReader(open(path)):
            ref[(r["kind"], int(r["n"]))].setdefault(r["method"], {})[int(r["idx"])] = float(r["time"])
    return ref


@torch.no_grad()
def evaluate(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location=dev)
    targs = argparse.Namespace(**ck["args"])
    model = build_model(targs).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    tag, cm = targs.tag, CostModel(a.cost)
    ref = load_ref(f"results/baselines_{a.cost}.csv")
    os.makedirs("results", exist_ok=True)
    out = f"results/attention_{tag}_{a.cost}.csv"
    sizes = [int(s) for s in a.sizes.split(",")]
    kinds = list(KINDS) if a.kinds == "all" else a.kinds.split(",")
    mg, mb = f"{tag}_greedy", f"{tag}_best{a.samples}"
    rows, table = [], []
    for kind in kinds:
        for n in sizes:
            path = f"test_sets/{kind}_n{n}.pkl"
            if not os.path.exists(path):
                continue
            insts = load_instances(path)[: a.limit]
            t_g = t_s = 0.0
            res_g, res_b = [], []
            for s in range(0, len(insts), a.chunk):
                b = Batch(insts[s:s + a.chunk], cm, dev)
                t0 = time.time()
                cg, _, seq_g = rollout(model, b, 1, "greedy")
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t1 = time.time()
                cs, _, seq_s = rollout(model, b, a.samples, "sample")
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t_g += t1 - t0
                t_s += time.time() - t1
                cs = cs.view(b.B, a.samples)
                best_idx = cs.argmin(1)
                seq_s = seq_s.view(b.B, a.samples, n)[torch.arange(b.B), best_idx]
                for j in range(b.B):  # safety: verify feasibility and cost with numpy code
                    for sq, c in ((seq_g[j], cg[j]), (seq_s[j], cs[j, best_idx[j]])):
                        sq = sq.tolist()
                        assert is_feasible(b.insts[j], sq), "infeasible sequence!"
                        assert abs(sequence_time(b.insts[j], sq, cm) - c.item()) < 1e-2
                res_g += cg.tolist()
                res_b += cs.min(1).values.tolist()
            dt_g, dt_s = t_g / len(insts), t_s / len(insts)  # seconds per instance (batched)
            for idx, (g, bst) in enumerate(zip(res_g, res_b)):
                rows.append([a.cost, kind, n, idx, mg, f"{g:.4f}", f"{dt_g:.5f}"])
                rows.append([a.cost, kind, n, idx, mb, f"{bst:.4f}", f"{dt_s:.5f}"])
            r = ref.get((kind, n), {})
            sa = np.array([r["sa"][i] for i in range(len(insts))]) if "sa" in r else None
            gr = np.array([r["greedy"][i] for i in range(len(insts))]) if "greedy" in r else None

            def gap(x):
                return f"{100 * np.mean(np.array(x) / sa - 1):5.1f}%" if sa is not None else "  n/a"
            table.append((kind, n, gap(gr) if gr is not None else "  n/a", gap(res_g), gap(res_b)))
            print(f"{kind:10s} n={n:<3d} greedy-heuristic gap {table[-1][2]} | {mg} gap {table[-1][3]} | "
                  f"{mb} gap {table[-1][4]}", flush=True)
    if not rows:
        print("\nERROR: no test sets were evaluated. Check that the folder test_sets/ exists here "
              "(run make_test_sets.py) and that you run this from the assembly_rl folder.")
        return
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cost", "kind", "n", "idx", "method", "time", "runtime_s"])
        w.writerows(rows)
    print(f"\nsaved {out}\n\nGap vs SA (best known), mean over test instances. Lower is better; 0% = matches SA.")
    print(f"{'kind':11s}{'n':>4s}{'greedy-heur':>13s}{mg:>16s}{mb:>16s}")
    for kind, n, g0, g1, g2 in table:
        print(f"{kind:11s}{n:4d}{g0:>13s}{g1:>16s}{g2:>16s}")


# --------------------------------------------------------------------------- #
# Self-test
# --------------------------------------------------------------------------- #
def selftest():
    rng = np.random.default_rng(0)
    for cname in ("euclid", "kinematic"):
        cm = CostModel(cname)
        insts = [make_instance(KINDS[i % len(KINDS)], 8, rng) for i in range(10)]
        b = Batch(insts, cm, torch.device("cpu"))
        for j, inst in enumerate(insts):  # torch cost matrix == numpy cost matrix
            assert np.allclose(b.C[j].numpy(), transition_matrix(inst, cm), atol=1e-3), "cost mismatch"
        model = Policy(64, 4, 2)
        for mode in ("sample", "greedy", "nearest"):
            costs, _, seq = rollout(model, b, 3 if mode == "sample" else 1, mode)
            seq = seq.view(b.B, -1, 8)
            costs = costs.view(b.B, -1)
            for j in range(b.B):
                for k in range(seq.shape[1]):
                    assert is_feasible(insts[j], seq[j, k].tolist())
                    assert abs(sequence_time(insts[j], seq[j, k].tolist(), cm) - costs[j, k].item()) < 1e-2
        print(f"selftest {cname}: cost matrix, feasibility and cost accounting OK")
    print("selftest passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "eval", "selftest"])
    ap.add_argument("--cost", default="euclid", choices=["euclid", "kinematic"])
    ap.add_argument("--tag", default="attn")
    ap.add_argument("--encoder", default="attention", choices=["attention", "mlp"])
    ap.add_argument("--no-prec-bias", action="store_true")
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--samples", type=int, default=8, help="K samples per instance (train) / best-of-K (eval)")
    ap.add_argument("--nmin", type=int, default=6)
    ap.add_argument("--nmax", type=int, default=20)
    ap.add_argument("--kinds", default="all")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--sizes", default="10,20,30,50")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--chunk", type=int, default=20)
    args = ap.parse_args()
    {"train": train, "eval": evaluate}.get(args.mode, lambda a: selftest())(args)
