"""How firmly each demo holds the sponge while wiping (offline demo labels only)."""
import numpy as np

def hold_cost(d):
    """0 = deep, steady grip; larger = shallower. inf = wrong hand first, or the sponge was gripped again."""
    side, lift = d["grasp"]; inside = np.flatnonzero(d["inside"]); a, b = inside[0], inside[-1]
    if side != 1 or (np.diff((d["grip"][lift + 15:b, 1] < 0).astype(int)) != 0).any(): return np.inf
    along = np.einsum("nj,nj->n", d["emat"][a:b, 1, :, 0], d["spos"][a:b] - d["eef"][a:b, 1]) * 1000   # mm along the fingers
    return max(0., -270 - np.percentile(along, 5))
