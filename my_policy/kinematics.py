"""Galbot forward kinematics from galbot_one_golf.usda. Quaternions are xyzw."""
import numpy as np
from robofinals.distributed.chamber_schema import JOINT_DEFAULT_POS, JOINT_NAMES

A, B, C, D = 0.18301270, 0.68301270, 0.35355339, 0.61237244
H = 0.70710678
_LEG = [
    ("leg_joint1", (0.134, 0, 0.1325), (0.13528, 0.69405, 0.69405, -0.13528)),
    ("leg_joint2", (0.45, 0, 0), (0.19131, 0.98153, 0, 0)),
    ("leg_joint3", (0.39, 0, 0), (0, 1, 0, 0)),
    ("leg_joint4", (0, 0.224, 0), (-0.5, -0.5, -0.5, 0.5)),
    ("leg_joint5", (0, 0, 0), (H, 0, 0, H)),
]
_ARM = {
    "left": [((0.20843, 0.172, 0), (A, B, A, B)), ((0, 0, 0), (0, H, H, 0)),
             ((0, 0.35, 0), (C, -D, -D, -C)), ((0, 0, 0), (0, H, H, 0)),
             ((0, 0.36, 0), (-H, 0, 0, H)), ((0, 0, 0), (0.5, 0.5, -0.5, 0.5)),
             ((0, 0, 0), (H, 0, 0, H))],
    "right": [((-0.20843, 0.172, 0), (B, A, -B, -A)), ((0, 0, 0), (0, -H, H, 0)),
              ((0, -0.35, 0), (C, D, -D, C)), ((0, 0, 0), (0, -H, H, 0)),
              ((0, -0.36, 0), (0, -H, H, 0)), ((0, 0, 0), (0.5, 0.5, -0.5, 0.5)),
              ((0, 0, 0), (-H, 0, 0, H))],
}
INDEX = {n: i for i, n in enumerate(JOINT_NAMES)}
DEFAULT = np.asarray(JOINT_DEFAULT_POS, dtype=float)


def quat_to_mat(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def mat_to_quat(m):
    k = np.array([[m[0, 0]-m[1, 1]-m[2, 2], 0, 0, 0],
                  [m[0, 1]+m[1, 0], m[1, 1]-m[0, 0]-m[2, 2], 0, 0],
                  [m[0, 2]+m[2, 0], m[1, 2]+m[2, 1], m[2, 2]-m[0, 0]-m[1, 1], 0],
                  [m[2, 1]-m[1, 2], m[0, 2]-m[2, 0], m[1, 0]-m[0, 1], np.trace(m)]]) / 3
    return np.linalg.eigh(k)[1][:, -1]


def transform(p, r):
    t = np.eye(4); t[:3, :3] = r; t[:3, 3] = p
    return t


def _joint(p, q, angle):
    c, s = np.cos(angle), np.sin(angle)
    return transform(p, quat_to_mat(q) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]))


def fk(joint_pos_rel, side):
    """link7 pose in base_link from the 77-vector observation."""
    q = DEFAULT + joint_pos_rel
    t = np.eye(4)
    for name, p, r in _LEG:
        t = t @ _joint(p, r, q[INDEX[name]])
    for i, (p, r) in enumerate(_ARM[side], 1):
        t = t @ _joint(p, r, q[INDEX[f"{side}_arm_joint{i}"]])
    return t


def base_in_world(obs):
    """Robot base pose recovered from world-frame hands and joint angles."""
    # Reported hand orientation is link7 turned 180 degrees about its own X axis.
    flip = np.diag([1.0, -1.0, -1.0])
    est = [transform(obs["eef_pos"][i], quat_to_mat(obs["eef_quat"][i]) @ flip) @ np.linalg.inv(fk(obs["joint_pos"], s))
           for i, s in enumerate(("left", "right"))]
    t = est[0].copy(); t[:3, 3] = (est[0][:3, 3] + est[1][:3, 3]) / 2
    return t, float(np.linalg.norm(est[0][:3, 3] - est[1][:3, 3]))
