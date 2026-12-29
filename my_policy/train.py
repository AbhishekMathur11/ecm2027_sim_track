"""Train the chunking policy. train.py <data folder> <out.pt> [--minutes 30]"""
import argparse, copy, glob, time
import numpy as np
import torch
from hold import hold_cost
from model import HIST, HORIZON, STRIDE, ChunkPolicy, sponge_features

first = lambda c: int(np.argmax(c)) if c.any() else -1
last = lambda c: len(c) - 1 - int(np.argmax(c[::-1])) if c.any() else -1
speed = lambda p: np.linalg.norm(np.gradient(p, axis=0), axis=1)


def anchors(d):
    lid, n = d["lid"][:, 0], len(d["base"])
    moved = np.linalg.norm(d["new"] - d["new"][60], axis=1)
    return np.array([0, first(lid < -1), first(np.linalg.norm(d["old"] - d["old"][60], axis=1) > .03), int(d["grasp"][1]),
                     first(d["inside"]), last(d["inside"]), first(moved > .03), last(speed(d["new"]) > .002), last(lid < -1), n - 1])


def press(d, pos):
    """Same back-wall push as build_reference.py: demos only graze that wall."""
    s = d["spos"]; there = d["inside"] & (0.09 - s[:, 1] < 0.075)
    holder = np.linalg.norm(d["eef"] - s[:, None], axis=2).argmin(1)
    w = np.convolve(there.astype(float), np.ones(15) / 15, mode="same")
    pos[np.arange(len(s)), holder, 1] += 0.025 * w
    return pos


class Data:
    def __init__(self, files, dev, marks=None):
        ds, an = [], []
        for f in files:
            d = dict(np.load(f)); a = anchors(d)
            if (np.diff(a) <= 0).any(): print("skipped (stages out of order)", f); continue
            d["file"] = f; d["hold"] = hold_cost(d); ds.append(d); an.append(a)
        self.hold = np.array([d['hold'] for d in ds]); self.files = [d["file"] for d in ds]; self.secs = np.array([len(d["base"]) * .02 for d in ds])
        # A shared clock: every demo hits the same stage at the same reading.
        quick = np.array(an)[self.secs < 100]
        self.marks = marks if marks is not None else np.r_[0, np.cumsum(np.median(np.diff(quick, axis=1), 0))] * .02
        cat = {k: [] for k in "tgt eef emat gpos prog w side".split()}; self.start, self.n = [], []; at = 0; sp = []; rate = []
        for d, a in zip(ds, an):
            n = len(d["base"]); k = np.arange(n); side, lift = d["grasp"]; close = lift
            while close and d["grip"][close, side] < 0: close -= 1
            w = np.interp(k, [close - 110, close - 50, lift + 10, lift + 70], [0, 1, 1, 0]); w = w * w * (3 - 2 * w)
            pos = press(d, d["pos"].copy())
            rot6 = lambda m: m[..., :, :2].swapaxes(-1, -2).reshape(n, 2, 6)
            cat["tgt"].append(np.concatenate([d["base"], pos.reshape(n, 6), rot6(d["rot"]).reshape(n, 12), (d["grip"] < 0)], 1))
            cat["eef"].append(d["eef"].reshape(n, 6)); cat["emat"].append(rot6(d["emat"]).reshape(n, 12)); cat["gpos"].append(d["gpos"])
            cat["prog"].append(np.interp(k, a, self.marks)); cat["w"].append(w); cat["side"].append(np.full(n, side))
            self.start.append(at); self.n.append(n); at += n; sp.append(d["sponge"])
        T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)
        for k, v in cat.items(): setattr(self, k, T(np.concatenate(v)))
        self.side = self.side.long(); self.sponge = T(sp)
        self.start, self.n = (torch.as_tensor(x, device=dev) for x in (self.start, self.n)); self.dev = dev

    def state(self, j):
        return torch.cat([self.tgt[j][..., :3], self.eef[j], self.emat[j], self.gpos[j]], -1)

    def batch(self, demo, t, noise=True):
        s, n = self.start[demo], self.n[demo]
        now = s + t
        # Robots run early or late: the state may come from another moment, the target never does.
        late = (torch.randn(len(t), device=self.dev) * 20 * (torch.rand(len(t), device=self.dev) < .7)).long() if noise else torch.zeros_like(t)
        h = torch.stack([s + torch.minimum((t + late - b).clamp(min=0), n - 1) for b in HIST], 1)
        f = s[:, None] + torch.minimum(t[:, None] + STRIDE * torch.arange(1, HORIZON + 1, device=self.dev), n[:, None] - 1)
        x, y, sp, B = self.state(h), self.tgt[f].clone(), self.sponge[demo].clone(), len(demo)
        prog = self.prog[now]; dp = self.prog[f] - prog[:, None]
        if noise:
            # Move the sponge, and the pickup with it, to places nobody demonstrated.
            d = (torch.rand(B, 3, device=self.dev) * 2 - 1) * torch.tensor([.05, .05, .85], device=self.dev)
            d *= (torch.rand(B, 1, device=self.dev) < .7); side = self.side[now]
            x, y = self.shift(x, self.w[h], d, sp, side), self.shift(y, self.w[f], d, sp, side)
            sp = sp + d
            # Pretend the robot has drifted; the targets stay put, so it learns to come back.
            k = torch.rand(B, 1, 1, device=self.dev) ** 2 * 5
            e = torch.randn(B, 1, 23, device=self.dev) * torch.tensor([.012, .012, .008] + [.008] * 6 + [.012] * 12 + [.003] * 2, device=self.dev)
            x = x + k * (e + .15 * torch.randn_like(x) * e.abs())
            sp = sp + torch.randn_like(sp) * torch.tensor([.005, .005, .035], device=self.dev)
        return x, sponge_features(sp), prog, y, dp

    def shift(self, x, w, d, sp, side):
        x = x.clone(); B = len(x); r = torch.arange(B, device=self.dev)
        a = d[:, 2:] * w; c, s = a.cos(), a.sin()
        def turn(v): return torch.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1], v[..., 2]], -1)
        o = torch.cat([sp[:, :2], torch.zeros(B, 1, device=self.dev)], 1)[:, None]
        mv = torch.cat([d[:, None, :2] * w[..., None], torch.zeros_like(w)[..., None]], -1)
        for i in (0, 1):
            m = (side == i)[:, None, None]
            p = slice(3 + 3 * i, 6 + 3 * i); x[..., p] = torch.where(m, turn(x[..., p] - o) + o + mv, x[..., p])
            for q in (9 + 6 * i, 12 + 6 * i): x[..., q:q + 3] = torch.where(m, turn(x[..., q:q + 3]), x[..., q:q + 3])
        return x


def loss_fn(o, y, dp):
    pos = (o[..., :9] - y[..., :9]).abs(); pos = pos * torch.tensor([10, 10, 5] + [10] * 6, device=o.device)
    return pos.mean() + 2 * (o[..., 9:21] - y[..., 9:21]).abs().mean() + .1 * torch.nn.functional.binary_cross_entropy_with_logits(o[..., 21:23], y[..., 21:23]) + .3 * (o[..., 23] - dp).abs().mean()


def errors(o, y):
    e = (o[..., 3:9] - y[..., 3:9]).unflatten(-1, (2, 3)).norm(dim=-1) * 1000
    b = (o[..., :2] - y[..., :2]).norm(dim=-1) * 1000
    g = ((o[..., 21:23] > 0) == (y[..., 21:23] > .5)).float().mean() * 100
    return f"hand mm median {e.median():.1f} p95 {e.flatten()[::7].quantile(.95):.1f} | base mm {b.median():.1f} | gripper {g:.2f}%"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("out"); ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--hold", type=int, default=12, help="hold back every Nth demo"); ap.add_argument("--batch", type=int, default=1024); args = ap.parse_args()
    torch.manual_seed(0); torch.set_float32_matmul_precision("high"); dev = "cuda"
    files = sorted(glob.glob(args.data + "/*.npz")); held = files[::args.hold]
    D = Data([f for f in files if f not in held], dev); V = Data(held, dev, D.marks)
    net = ChunkPolicy(len(D.files)).to(dev); net.mean.copy_(D.state(torch.arange(0, len(D.prog), 7, device=dev)).mean(0)); net.std.copy_(D.state(torch.arange(0, len(D.prog), 7, device=dev)).std(0).clamp(min=.02))
    ema = copy.deepcopy(net).requires_grad_(False)
    p = torch.as_tensor(np.exp(-(D.secs - 88).clip(0) / 12 - np.minimum(D.hold, 1e3) / 12) + .01, dtype=torch.float32, device=dev)   # quick demos with a firm grip count most
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4, fused=True); t0 = time.time(); step = 0; budget = args.minutes * 60; say = 0
    def sample(X, B, p): d = torch.multinomial(p, B, replacement=True); return d, (torch.rand(B, device=dev) * X.n[d]).long()
    while (el := time.time() - t0) < budget:
        lr = 1e-3 * min(1, step / 1000) * (.5 + .5 * np.cos(np.pi * el / budget)) + 1e-6
        for g in opt.param_groups: g["lr"] = lr
        d, t = sample(D, args.batch, p); x, s, pr, y, dp = D.batch(d, t)
        with torch.autocast("cuda", torch.bfloat16): o = net(x, s, pr, net.codes(d))
        l = loss_fn(o, y, dp); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); step += 1
        with torch.no_grad():
            k = min(.999, step / (step + 100))
            for a, b in zip(ema.parameters(), net.parameters()): a.lerp_(b, 1 - k)
        if el > say or step == 1:
            say = el + budget / 12
            with torch.no_grad():
                d, t = sample(D, 4096, p); x, s, pr, y, dp = D.batch(d, t, False); o = ema(x, s, pr, ema.codes(d))
            print(f"{el/60:5.1f} min step {step} loss {l:.4f} seen demos: {errors(o, y)}", flush=True)
    torch.save(dict(net=ema.state_dict(), files=D.files, secs=D.secs, sponge=D.sponge.cpu().numpy(), side=D.side[D.start].cpu().numpy(), marks=D.marks, held=V.files), args.out)
    # Held-back demos: fit only a style on alternate 2 s blocks, then score the other blocks.
    code = torch.nn.Parameter(ema.codes.weight.mean(0).repeat(len(V.files), 1)); o2 = torch.optim.Adam([code], .02); one = torch.ones(len(V.files), device=dev)
    def blocks(B, odd):
        d, t = sample(V, 4 * B, one); keep = ((t // 100) % 2 == odd).nonzero()[:B, 0]; return d[keep], t[keep]
    for _ in range(600):
        d, t = blocks(512, 0); x, s, pr, y, dp = V.batch(d, t, False); l = loss_fn(ema(x, s, pr, code[d]), y, dp); o2.zero_grad(); l.backward(); o2.step()
    with torch.no_grad(): d, t = blocks(4096, 1); x, s, pr, y, dp = V.batch(d, t, False); print("held-back demos:", errors(ema(x, s, pr, code[d]), y))
    print("peak GPU GB", round(torch.cuda.max_memory_allocated() / 1e9, 2), "steps", step)
