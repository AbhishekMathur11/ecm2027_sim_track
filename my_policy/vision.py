"""Find the sponge from RGB cameras and joint angles only."""
import numpy as np
from scipy import ndimage
from scipy.optimize import minimize
from scipy.spatial import ConvexHull, QhullError
from kinematics import DEFAULT, INDEX, _LEG, _joint, fk, quat_to_mat, transform

SPONGE = np.array([0.10, 0.05, 0.022])  # long, short, coloured thickness (m); the underside is black
TABLE_Z = 0.75
AREA = (0.37, -0.50, 0.13)              # where the sponge can start: centre x, y, half-width
MAX_FIT = 0.12
_HEAD = transform((0.082781626, -0.053015078, 0.031427263), quat_to_mat((-0.094725615, 0.702703943, 0.094480690, 0.698790116)))
_MOUNT = transform((-0.10926, 0, 0), np.diag([-1.0, 1.0, -1.0]))
_WRIST = {"left": (-0.5921350168801781, 0.5860286987303605, -0.38397145780165504, 0.3981361647004496),
          "right": (0.5921350168801781, -0.5860286987303605, 0.38397145780165504, -0.3981361647004496)}
# The renderer ignores the configured principal-point offset; the image centre fits the data.
K_HEAD = (198.96716907989332, 198.96716907989332, 320.0, 240.0)
K_WRIST = (113.12, 113.12, 112.0, 112.0)
IMAGE = {"head": "first_person_camera_rgb", "left": "left_hand_camera_rgb", "right": "right_hand_camera_rgb"}


def camera_pose(joint_pos_rel, cam):
    """Camera optical frame in base_link."""
    if cam != "head":
        return fk(joint_pos_rel, cam) @ _MOUNT @ transform((0.07089459385344977, 0.011084636915734618, 0.0475356786953811), quat_to_mat(_WRIST[cam]))
    q, t = DEFAULT + joint_pos_rel, np.eye(4)
    for name, p, r in _LEG:
        t = t @ _joint(p, r, q[INDEX[name]])
    t = t @ _joint((0, 0.37711, 0), (-.5, -.5, -.5, .5), q[INDEX["head_joint1"]])
    t = t @ _joint((0, 0, 0), (-.70710678, 0, 0, .70710678), q[INDEX["head_joint2"]])
    return t @ _HEAD


def turquoise(image):
    """All turquoise blobs as boolean masks, largest first."""
    r, g, b = np.moveaxis(image.astype(float), -1, 0)
    sat = (g - r) / np.maximum(g, 1)
    m = (sat > 0.06) & (g >= b - 1) & (g > 90)            # table: no tint; floor: blue dominates
    lab, n = ndimage.label(m)
    size = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    return [lab == 1 + i for i in np.argsort(-size)[:8] if size[i] >= 12]


def _project(points, cam_world, k):
    p = (points - cam_world[:3, 3]) @ cam_world[:3, :3]
    if (p[:, 2] < 0.03).any():
        return None
    return np.c_[p[:, 0] / p[:, 2] * k[0] + k[2], p[:, 1] / p[:, 2] * k[1] + k[3]]


def _corners(x, y, th):
    c, s = np.cos(th), np.sin(th)
    u = np.array([[i, j, h] for i in (-.5, .5) for j in (-.5, .5) for h in (0, 1)]) * SPONGE
    return np.c_[x + c*u[:, 0] - s*u[:, 1], y + s*u[:, 0] + c*u[:, 1], TABLE_Z + 0.03 - SPONGE[2] + u[:, 2]]


def find_sponge(obs, base_world, cam="head"):
    """(x, y, long-axis angle mod pi, fit error 0..1) in the room frame, or None."""
    k, cw = K_HEAD if cam == "head" else K_WRIST, base_world @ camera_pose(obs["joint_pos"], cam)
    fits = [_fit(m, k, cw) for m in turquoise(obs[IMAGE[cam]])]
    return min((f for f in fits if f is not None), key=lambda f: f[3], default=None)


def _in_area(x, y):
    return abs(x - AREA[0]) < AREA[2] and abs(y - AREA[1]) < AREA[2]


def _fit(mask, k, cw):
    v, u = np.nonzero(mask)
    h, w = mask.shape
    if u.min() == 0 or v.min() == 0 or u.max() == w-1 or v.max() == h-1:
        return None                                       # cut off by the image edge
    ray = cw[:3, :3] @ np.array([(u.mean() - k[2]) / k[0], (v.mean() - k[3]) / k[1], 1])
    if ray[2] > -0.05:
        return None
    start = cw[:3, 3] + ray * (TABLE_Z + 0.02 - cw[2, 3]) / ray[2]
    if not _in_area(*start[:2]):
        return None
    pad = 6
    u0, u1, v0, v1 = max(u.min()-pad, 0), min(u.max()+pad, w-1), max(v.min()-pad, 0), min(v.max()+pad, h-1)
    # Sub-pixel grid so that small blobs still give a smooth objective.
    gu, gv = np.meshgrid(np.linspace(u0, u1, 60), np.linspace(v0, v1, 60))
    target = ndimage.map_coordinates(ndimage.gaussian_filter(mask.astype(float), 0.5), [gv, gu], order=1)
    scale = max((u1-u0) / 60, (v1-v0) / 60, 0.25)

    def cost(q):
        px = _project(_corners(*q), cw, k)
        if px is None:
            return 2.0
        try:
            eq = ConvexHull(px).equations
        except QhullError:
            return 2.0
        d = (eq[:, 0, None, None]*gu + eq[:, 1, None, None]*gv + eq[:, 2, None, None]).max(0)
        soft = 1 / (1 + np.exp(np.clip(d / scale, -30, 30)))
        return 1 - 2*(soft*target).sum() / ((soft**2).sum() + (target**2).sum())

    seeds = sorted(((cost((start[0], start[1], th)), th) for th in np.arange(0, np.pi, np.pi/12)))[:3]
    best = min((minimize(cost, (start[0], start[1], th), method="Nelder-Mead",
                         options=dict(initial_simplex=[(start[0], start[1], th), (start[0]+.01, start[1], th),
                                                       (start[0], start[1]+.01, th), (start[0], start[1], th+.2)],
                                      xatol=2e-4, fatol=1e-5, maxiter=150)) for _, th in seeds), key=lambda r: r.fun)
    if best.fun > MAX_FIT or not _in_area(*best.x[:2]):
        return None
    return best.x[0], best.x[1], best.x[2] % np.pi, float(best.fun)
