"""Follow a room-frame demo path using only cameras and the robot's own state."""
import numpy as np
from kinematics import base_in_world, mat_to_quat, quat_to_mat, transform
from vision import find_sponge

DT = 0.02
BODY = [0, 5] + list(range(46, 64))      # torso, head and arm joints
RIGHT = 1


def wrap(a, period=2*np.pi):
    return (a + period/2) % period - period/2


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class Tracker:
    KP, KP_YAW = 3.0, 3.0
    VMAX, WMAX = 1.0, 1.5
    SLOW_AT, STOP_AT = 0.05, 0.25        # metres of base error at which the clock slows / stops
    SETTLE, GIVE_UP = 35, 150            # steps: sponge has landed / stop waiting to see it
    RAMP_IN, HOLD_IN, RAMP_OUT = 110, 50, 60   # steps around the grasp over which the correction acts

    def __init__(self, references):
        self.refs = {p: dict(np.load(p)) for p in references}
        self.reset()

    def reset(self):
        self.phase, self.steps, self.name, self.ref = 0.0, 0, None, None
        self.seen, self.last, self.shift, self.info = [], None, np.zeros(3), {}

    # -- seeing the sponge ------------------------------------------------
    def _look(self, obs, base, yaw):
        """Use a frame only when the camera is still: moving images lag the joint readings."""
        now = np.r_[obs["joint_pos"][BODY], base[:2, 3], yaw]
        still = self.last is not None and np.abs(now - self.last).max() < 0.02
        self.last = now
        if still and self.steps >= self.SETTLE:
            hit = find_sponge(obs, base)
            if hit:
                self.seen = (self.seen + [hit])[-9:]

    def _sponge(self):
        a = np.array(self.seen)
        th = a[-1, 2] + np.median(wrap(a[:, 2] - a[-1, 2], np.pi))
        return np.r_[np.median(a[:, :2], axis=0), th]

    def _choose(self):
        def cost(ref):
            d = self._sponge() - ref["sponge"]
            # Hand-to-hand passes (left-hand pickups) are more fragile, so they must match better.
            return abs(np.degrees(wrap(d[2], np.pi))) + 200*np.hypot(*d[:2]) + 15*(ref["grasp"][0] != RIGHT)
        self.name = min(self.refs, key=lambda p: cost(self.refs[p])) if self.seen else next(iter(self.refs))
        self.ref = self.refs[self.name]
        self.vel = np.gradient(self.ref["base"], DT, axis=0)
        self.n = len(self.ref["base"])

    # -- acting -----------------------------------------------------------
    def _hand(self, k, i):
        pos, r = self.ref["pos"][k, i], quat_to_mat(self.ref["quat"][k, i])
        side, close, lift = self.ref["grasp"]
        w = np.interp(k, [close - self.RAMP_IN, close - self.HOLD_IN, lift + 10, lift + 10 + self.RAMP_OUT], [0, 1, 1, 0])
        if i == side and w > 0:
            w = w*w*(3 - 2*w)
            turn, c = rot_z(self.shift[2]*w), np.r_[self.ref["sponge"][:2], 0]
            pos = turn @ (pos - c) + c + np.r_[self.shift[:2]*w, 0]
            r = turn @ r
        return transform(pos, r)

    def act(self, obs):
        base, spread = base_in_world(obs)
        yaw = np.arctan2(base[1, 0], base[0, 0])
        if self.steps % 5 == 0 and (self.ref is None or self.phase < self.ref["grasp"][1] - self.RAMP_IN):
            self._look(obs, base, yaw)
        self.steps += 1
        if self.ref is None:
            if len(self.seen) >= 3 or self.steps > self.GIVE_UP:
                self._choose()
            else:
                return self._wait(obs, base)
        k = min(int(self.phase), self.n - 1)
        if self.seen and k < self.ref["grasp"][1] - self.RAMP_IN:
            self.shift = self._sponge() - self.ref["sponge"]
            self.shift[2] = wrap(self.shift[2], np.pi)
        err = self.ref["base"][k] - [base[0, 3], base[1, 3], yaw]
        err[2] = wrap(err[2])
        off = np.hypot(*err[:2]) + 0.3 * abs(err[2])
        rate = float(np.clip((self.STOP_AT - off) / (self.STOP_AT - self.SLOW_AT), 0, 1))
        v = self.vel[k] * rate
        lin = v[:2] + self.KP * err[:2]
        lin *= min(1, self.VMAX / (np.linalg.norm(lin) + 1e-9))
        c, s = np.cos(yaw), np.sin(yaw)
        action, inv = np.zeros(19, np.float32), np.linalg.inv(base)
        for i in range(2):
            t = inv @ self._hand(k, i)
            action[7*i:7*i+3], action[7*i+3:7*i+7] = t[:3, 3], mat_to_quat(t[:3, :3])
        action[14:16] = self.ref["grip"][k]
        action[16:19] = c*lin[0] + s*lin[1], -s*lin[0] + c*lin[1], np.clip(v[2] + self.KP_YAW*err[2], -self.WMAX, self.WMAX)
        self.phase = min(self.phase + rate, self.n - 1)
        self.info = dict(k=k, ref=str(self.name)[-10:-4], off=round(float(off), 4), seen=len(self.seen),
                         sponge=[round(float(x), 3) for x in self._sponge()] if self.seen else None,
                         shift=[round(float(x), 3) for x in self.shift])
        return action

    def _wait(self, obs, base):
        """Hold the current hand poses (reported orientation is flipped about X)."""
        action, inv = np.zeros(19, np.float32), np.linalg.inv(base)
        if self.steps == 1:
            self.hold = [inv @ transform(obs["eef_pos"][i], quat_to_mat(obs["eef_quat"][i]) @ np.diag([1., -1., -1.])) for i in range(2)]
        for i, t in enumerate(self.hold):
            action[7*i:7*i+3], action[7*i+3:7*i+7] = t[:3, 3], mat_to_quat(t[:3, :3])
        action[14:16] = 1
        self.info = dict(k=-1, seen=len(self.seen))
        return action
