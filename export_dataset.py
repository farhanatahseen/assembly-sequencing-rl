"""
export_dataset.py  -  export the frozen test sets to plain CSV files for the GitHub repository.

    python export_dataset.py

Creates dataset/blocks.csv and dataset/precedence.csv
  blocks.csv      : structure, n, instance, block, pick_x, pick_y, pick_z, goal_x, goal_y, goal_z
  precedence.csv  : structure, n, instance, block, must_follow     (block can only be placed after 'must_follow')
Positions are in metres. Robot home pose (all instances): (0.30, 0.00, 0.30).
"""
import csv
import os

from assembly_env import KINDS, load_instances

SIZES = [10, 20, 30, 50]
os.makedirs("dataset", exist_ok=True)
nb = ne = 0
with open("dataset/blocks.csv", "w", newline="") as fb, open("dataset/precedence.csv", "w", newline="") as fp:
    wb, wp = csv.writer(fb), csv.writer(fp)
    wb.writerow(["structure", "n", "instance", "block", "pick_x", "pick_y", "pick_z", "goal_x", "goal_y", "goal_z"])
    wp.writerow(["structure", "n", "instance", "block", "must_follow"])
    for k in KINDS:
        for n in SIZES:
            for idx, inst in enumerate(load_instances(f"test_sets/{k}_n{n}.pkl")):
                for b in range(inst.n):
                    wb.writerow([k, n, idx, b, *[f"{v:.5f}" for v in inst.pick[b]], *[f"{v:.5f}" for v in inst.goal[b]]])
                    nb += 1
                    for j in inst.pred[b].nonzero()[0]:
                        wp.writerow([k, n, idx, b, int(j)])
                        ne += 1
print(f"saved dataset/blocks.csv ({nb} rows) and dataset/precedence.csv ({ne} rows)")
