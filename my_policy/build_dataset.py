"""Demos -> compact room-frame training episodes, with offline stage labels.
Usage: build_dataset.py <folder of demos> <out folder>"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import h5py
import numpy as np
from scipy.spatial.transform import Rotation as R

INNER = np.array([[-0.80, -0.24], [-0.60, 0.09], [0.80, 1.13]])   # chamber cavity, room frame


def convert(job):
    src, dst = job
    try:
        h = h5py.File(src)["data/demo_0"]
        a = h["actions"][:].astype(float); b = h["states/articulation/robot/root_pose"][:].astype(float)
        n = len(a); rb = R.from_quat(b[:, 3:])
        pos, rot = np.zeros((n, 2, 3)), np.zeros((n, 2, 3, 3))
        for i in range(2):
            pos[:, i] = rb.apply(a[:, 7*i:7*i+3]) + b[:, :3]
            rot[:, i] = (rb * R.from_quat(a[:, 7*i+3:7*i+7])).as_matrix()
        yaw = np.unwrap(rb.as_euler("xyz")[:, 2])
        s = h["states/rigid_object/spongebody/root_pose"][:].astype(float)
        lid = h["states/articulation/Chamber001_01/joint_position"][:]
        old = h["states/rigid_object/Chamber002/root_pose"][:, :3]
        new = h["states/rigid_object/Chamber002_01/root_pose"][:, :3]
        eef, eq = h["obs/eef_pos"][:], h["obs/eef_quat"][:]
        emat = np.stack([R.from_quat(eq[:, i]).as_matrix() for i in range(2)], 1) * np.array([1., -1., -1.])
        lift = 60 + int(np.argmax(s[60:, 2] > s[60, 2] + 0.02))
        side = int(np.linalg.norm(eef[lift] - s[lift, :3], axis=1).argmin())
        m = R.from_quat(s[60, 3:]).as_matrix()
        inside = ((s[:, :3] > INNER[:, 0]) & (s[:, :3] < INNER[:, 1])).all(1)
        np.savez(dst, base=np.c_[b[:, :2], yaw], pos=pos, rot=rot, grip=a[:, 14:16],
                 eef=eef, emat=emat, gpos=h["obs/gripper_pos"][:], sponge=[s[60, 0], s[60, 1], np.arctan2(m[1, 0], m[0, 0]) % np.pi],
                 grasp=[side, lift], spos=s[:, :3], lid=lid, old=old, new=new, inside=inside)
        return None
    except Exception as e:
        return f"{src}: {e!r}"


if __name__ == "__main__":
    src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    jobs = [(p, out / (p.parent.name.split("_")[-1] + ".npz")) for p in sorted(src.glob("*/galbot_success.hdf5")) if (p.parent / "done").exists()]
    with ProcessPoolExecutor(6) as ex:
        bad = [r for r in ex.map(convert, jobs) if r]
    print(len(jobs) - len(bad), "converted;", len(bad), "failed", *bad, sep="\n")
