"""Drive the robot with the trained chunking policy. Same interface as tracker.Tracker."""
import json
import os
import numpy as np
import torch
from kinematics import base_in_world, mat_to_quat, quat_to_mat, transform
from model import HIST, HORIZON, STRIDE, ChunkPolicy, sponge_features
from tracker import DT, Tracker, wrap

FLIP = np.diag([1., -1., -1.])


def six_to_mat(v):
    a = v[:3] / np.linalg.norm(v[:3]); b = v[3:] - a * (a @ v[3:]); b /= np.linalg.norm(b)
    return np.stack([a, b, np.cross(a, b)], 1)


class Learned(Tracker):
    REPLAN, KEEP = 5, 5              # control steps between plans; how many recent plans are blended
    # Tuned by trial and error in the simulator (rl_tune.py): deeper grip (m), scale on the wall and floor push, wiping speed.
    KNOBS = dict(deep=0.0, wall=1.0, floor=1.0, wipe=1.0)
    LOOK_UNTIL = 3.0                 # stop updating the sponge pose this long (s) before the pickup

    def __init__(self, weights, style=None):
        torch.set_num_threads(1)
        c = torch.load(weights, map_location="cpu", weights_only=False)
        self.net = ChunkPolicy(len(c["files"])).eval(); self.net.load_state_dict(c["net"])
        self.ck, self.forced = c, style
        self.knobs = {**self.KNOBS, **c.get("knobs", {}), **json.loads(os.environ.get("KNOBS", "{}"))}
        self.reset()

    def reset(self):
        self.steps, self.seen, self.last, self.info = 0, [], None, {}
        self.ref = self.name = None                       # set once the sponge has been seen
        self.past, self.plans, self.progress = [], [], 0.0

    def _choose(self):
        """Style of a quick demo whose sponge lay most like this one."""
        s = self._sponge() if self.seen else np.array([0.37, -0.50, 1.5])
        d = self.ck["sponge"] - s
        cost = np.abs(np.degrees(wrap(d[:, 2], np.pi))) + 200 * np.hypot(d[:, 0], d[:, 1]) + 1000 * (self.ck["side"] != 1) + 1.0 * (self.ck["secs"] - 80)
        if "hold" in self.ck: cost = cost + 2 * np.minimum(self.ck["hold"], 1e4)                  # prefer a firm grip
        for i, extra in self.knobs.get("styles", {}).items(): cost[int(i)] += extra       # learned trust in each style
        self.name = int(cost.argmin()) if self.forced is None else self.forced
        self.ref = True

    @torch.no_grad()
    def _plan(self, state):
        self.past = (self.past + [state])[-(HIST[-1] + 1):]
        if (self.steps - self.t0) % self.REPLAN:
            return
        h = np.stack([self.past[max(len(self.past) - 1 - b, 0)] for b in HIST])
        T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)[None]
        s = self._sponge() if self.seen else np.array([0.37, -0.50, 1.5])
        y = self.net(T(h), sponge_features(T(s)), T(self.progress), self.net.codes.weight[self.name][None])[0].numpy()
        y[:, 23] += self.progress
        self.plans = (self.plans + [(self.steps, y)])[-self.KEEP:]

    def _target(self, ahead=0):
        """Blend what the recent plans say about this moment, newest strongest."""
        out, tot = 0, 0
        for j, (t, y) in enumerate(self.plans):
            q = (self.steps + 1 + ahead - t) / STRIDE - 1
            if q > HORIZON - 1: continue
            q = max(q, 0); i = min(int(q), HORIZON - 2); f = q - i; w = 0.7 ** (len(self.plans) - 1 - j)
            out, tot = out + w * ((1 - f) * y[i] + f * y[i + 1]), tot + w
        return out / tot

    def drive(self, state, look=None):
        """State in the training layout -> blended target row (24)."""
        self._plan(state)
        rate = np.mean([(y[14, 23] - y[0, 23]) / (14 * STRIDE) for _, y in self.plans])     # clock seconds per control step
        y = self._target()
        off = np.hypot(*(y[:2] - state[:2])) + 0.3 * abs(wrap(y[2] - state[2]))
        wait = np.clip((self.STOP_AT - off) / (self.STOP_AT - self.SLOW_AT), 0, 1)              # let a lagging base catch up
        m = self.ck["marks"]; slow = self.knobs["wipe"] if m[4] < self.progress < m[5] else 1.0
        self.progress += float(np.clip(rate, 0, 0.1) * wait * slow)
        return y

    def act(self, obs):
        base, _ = base_in_world(obs); yaw = np.arctan2(base[1, 0], base[0, 0])
        if self.steps % 5 == 0 and self.progress < self.ck["marks"][3] - self.LOOK_UNTIL:
            self._look(obs, base, yaw)
        self.steps += 1
        if self.ref is None:
            if len(self.seen) < 3 and self.steps <= self.GIVE_UP: return self._wait(obs, base)
            self._choose(); self.t0 = self.steps
        em = [quat_to_mat(obs["eef_quat"][i]) @ FLIP for i in (0, 1)]
        state = np.r_[base[:2, 3], yaw, obs["eef_pos"].ravel(), *[m[:, :2].T.ravel() for m in em], obs["gripper_pos"]]
        y = self.drive(state)
        if "press" in self.ck:                            # lean into the face being wiped
            t = self.ck["press"][self.name]; k = self.knobs
            y[3:9] += t[min(int(self.progress / 0.05), len(t) - 1)] * np.array([k["wall"], k["wall"], k["floor"]] * 2)
        lift = self.ck["marks"][3]                        # reach further along the fingers while closing on the sponge
        y[6:9] -= six_to_mat(y[15:21])[:, 0] * self.knobs["deep"] * np.interp(self.progress, [lift - 2, lift - 1.2, lift, lift + .8], [0, 1, 1, 0])
        ahead = self._target(4)
        vel = (ahead[:3] - y[:3]) / (4 * DT); err = y[:3] - state[:3]; err[2] = wrap(err[2])
        lin = vel[:2] + self.KP * err[:2]; lin *= min(1, self.VMAX / (np.linalg.norm(lin) + 1e-9))
        c, s = np.cos(yaw), np.sin(yaw); action, inv = np.zeros(19, np.float32), np.linalg.inv(base)
        for i in (0, 1):
            t = inv @ transform(y[3 + 3*i:6 + 3*i], six_to_mat(y[9 + 6*i:15 + 6*i]))
            action[7*i:7*i+3], action[7*i+3:7*i+7] = t[:3, 3], mat_to_quat(t[:3, :3])
        action[14:16] = np.where(y[21:23] > 0, -1, 1)
        action[16:19] = c*lin[0] + s*lin[1], -s*lin[0] + c*lin[1], np.clip(vel[2] + self.KP_YAW*err[2], -self.WMAX, self.WMAX)
        self.info = dict(style=self.name, progress=round(self.progress, 2), off=round(float(np.hypot(*err[:2])), 4), seen=len(self.seen),
                         hand=[round(float(x), 4) for x in state[6:9]], lag=[round(float(x), 4) for x in y[6:9] - state[6:9]],
                         sponge=[round(float(x), 3) for x in self._sponge()] if self.seen else None)
        return action
