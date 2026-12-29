"""Store, for every style, a small push of the sponge hand into whichever chamber face it is wiping.
add_press.py <weights.pt> [walls m] [floor m]   (the back wall already has 2.5 cm trained in)"""
import sys
import numpy as np
import torch
from hold import hold_cost
from train import anchors

HX, HY, FLOOR, TOP = .344, .347, .183, .117            # cavity around the old part's resting place
OUT = np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1.]])
GRID = 0.05                                            # clock seconds per table row


def table(d, marks, wall, floor):
    p = d["spos"] - d["old"][25]
    gap = np.c_[p[:, 0] + HX, HX - p[:, 0], p[:, 1] + HY, HY - p[:, 1], p[:, 2] + FLOOR]
    near, m = gap.argmin(1), gap.min(1)
    on = (m > -.01) & (m < .06) & (p[:, 2] < TOP)
    push = OUT[near] * np.array([wall, wall, wall, 0, floor])[near][:, None] * on[:, None]
    box = np.ones(21) / 21
    push = np.stack([np.convolve(push[:, k], box, mode="same") for k in range(3)], 1)
    holder = np.linalg.norm(d["eef"] - d["spos"][:, None], axis=2).argmin(1)
    hand = np.zeros((len(p), 2, 3)); hand[np.arange(len(p)), holder] = push
    prog = np.interp(np.arange(len(p)), anchors(d), marks); g = np.arange(0, marks[-1] + GRID, GRID)
    return np.stack([np.interp(g, prog, hand.reshape(-1, 6)[:, k]) for k in range(6)], 1).astype(np.float32)


if __name__ == "__main__":
    path = sys.argv[1]; wall, floor = (float(x) for x in (sys.argv[2:4] or (.02, .015)))
    c = torch.load(path, map_location="cpu", weights_only=False)
    c["press"] = np.stack([table(dict(np.load(f)), c["marks"], wall, floor) for f in c["files"]])
    c["hold"] = np.array([hold_cost(dict(np.load(f))) for f in c["files"]]); torch.save(c, path)
    print("push table", c["press"].shape, "max", np.abs(c["press"]).max())
