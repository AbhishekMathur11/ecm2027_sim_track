"""Turn an official demo into a room-frame reference: base path, hand targets, grippers."""
import sys
import h5py
import numpy as np
from kinematics import fk, mat_to_quat, quat_to_mat, transform


PRESS, RAMP = 0.025, 15          # metres past the demo's hand path; steps to ease in and out
BACK_WALL_Y = 0.09               # inner face of the wall furthest from the robot


def side_holding(s, b, jp):
    """Which hand is nearest the sponge at each step (demos may pass it between hands)."""
    d = np.zeros((len(s), 2))
    for k in range(len(s)):
        world = transform(b[k, :3], quat_to_mat(b[k, 3:]))
        d[k] = [np.linalg.norm((world @ fk(jp[k], x))[:3, 3] - s[k, :3]) for x in ("left", "right")]
    return d.argmin(1)


def press_back_wall(pos, s, holder):
    """The demo only grazes the back wall; push the holding hand further in while it is there."""
    inside = (s[:, 2] > 0.80) & (s[:, 2] < 1.13) & (s[:, 0] > -0.80) & (s[:, 0] < -0.24)
    there = inside & (BACK_WALL_Y - s[:, 1] < 0.075)
    if not there.any():
        raise SystemExit("no back-wall wipe found in this demo")
    w = np.convolve(there.astype(float), np.ones(RAMP) / RAMP, mode="same")
    for i in (0, 1):
        pos[holder == i, i, 1] += PRESS * w[holder == i]
    k = np.where(there)[0]
    print(f"back wall pressed over {len(k)*0.02:.1f}s between {k[0]*0.02:.1f}s and {k[-1]*0.02:.1f}s, hand {np.bincount(holder[k]).argmax()}")


def main(src, dst):
    h = h5py.File(src)["data/demo_0"]
    a = h["actions"][:].astype(float)
    b = h["states/articulation/robot/root_pose"][:].astype(float)
    n = len(a)
    pos, quat = np.zeros((n, 2, 3)), np.zeros((n, 2, 4))
    for k in range(n):
        world = transform(b[k, :3], quat_to_mat(b[k, 3:]))
        for i in range(2):
            t = world @ transform(a[k, 7*i:7*i+3], quat_to_mat(a[k, 7*i+3:7*i+7]))
            pos[k, i], quat[k, i] = t[:3, 3], mat_to_quat(t[:3, :3])
            if k and quat[k, i] @ quat[k-1, i] < 0:
                quat[k, i] *= -1
    yaw = np.unwrap(2 * np.arctan2(b[:, 5], b[:, 6]))
    # Where this demo's sponge lay and when it was grasped (offline labels from the demo file).
    s = h["states/rigid_object/spongebody/root_pose"][:]
    jp = h["obs/joint_pos"][:]
    lift = 60 + int(np.argmax(s[60:, 2] > s[60, 2] + 0.02))
    world = transform(b[lift, :3], quat_to_mat(b[lift, 3:]))
    side = int(np.argmin([np.linalg.norm((world @ fk(jp[lift], x))[:3, 3] - s[lift, :3]) for x in ("left", "right")]))
    close = lift
    while close and a[close, 14 + side] < 0:
        close -= 1
    press_back_wall(pos, s, side_holding(s, b, jp))
    r = quat_to_mat(s[60, 3:])
    np.savez_compressed(dst, base=np.c_[b[:, :2], yaw], pos=pos, quat=quat, grip=a[:, 14:16],
                        sponge=[s[60, 0], s[60, 1], np.arctan2(r[1, 0], r[0, 0]) % np.pi],
                        grasp=[side, close, lift])

if __name__ == "__main__":
    main(*sys.argv[1:3])
