"""Store, for every style, the correction that keeps the sponge pressed steadily on the face being wiped.
Demos press in bursts; a face only counts after 0.5 s of unbroken contact. The arm acts like a spring, so commanding
the hand at least this far past where it rests gives a steady force. add_press.py <weights.pt> [walls m] [floor m]"""
import sys
import numpy as np
import torch
from hold import hold_cost
from train import anchors, press

HX, HY, FLOOR, TOP = .344, .347, .183, .117            # cavity around the old part's resting place
OUT = np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1.]])
GRID = 0.05                                            # clock seconds per table row


def table(d, marks, wall, floor):
    p = d["spos"] - d["old"][25]
    gap = np.c_[p[:, 0] + HX, HX - p[:, 0], p[:, 1] + HY, HY - p[:, 1], p[:, 2] + FLOOR]
    near, m = gap.argmin(1), gap.min(1)
    on = (m > -.01) & (m < .068) & (p[:, 2] < TOP)
    n, holder = len(p), np.linalg.norm(d["eef"] - d["spos"][:, None], axis=2).argmin(1); r = np.arange(n)
    cmd = press(d, d["pos"].copy())[r, holder]                                             # what the network was trained to command
    past = np.einsum("ij,ij->i", cmd - d["eef"][r, holder], OUT[near])                     # how hard it already presses
    push = OUT[near] * (np.maximum(np.array([wall, wall, wall, wall, floor])[near] - past, 0) * on)[:, None]
    box = np.ones(9) / 9
    push = np.stack([np.convolve(push[:, k], box, mode="same") for k in range(3)], 1).clip(-.035, .035)
    hand = np.zeros((n, 2, 3)); hand[r, holder] = push
    prog = np.interp(np.arange(len(p)), anchors(d), marks); g = np.arange(0, marks[-1] + GRID, GRID)
    return np.stack([np.interp(g, prog, hand.reshape(-1, 6)[:, k]) for k in range(6)], 1).astype(np.float32)


if __name__ == "__main__":
    path = sys.argv[1]; wall, floor = (float(x) for x in (sys.argv[2:4] or (.025, .03)))
    c = torch.load(path, map_location="cpu", weights_only=False)
    c["press"] = np.stack([table(dict(np.load(f)), c["marks"], wall, floor) for f in c["files"]])
    c["hold"] = np.array([hold_cost(dict(np.load(f))) for f in c["files"]]); torch.save(c, path)
    print("push table", c["press"].shape, "max", np.abs(c["press"]).max())
