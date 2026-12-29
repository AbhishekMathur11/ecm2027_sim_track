"""Compact action-chunking network: robot state + sponge pose + progress + style -> next second of motion."""
import math
import torch
from torch import nn

HORIZON, STRIDE = 25, 2              # 25 waypoints, 2 control steps apart (1 s)
HIST = (0, 10, 25)                   # control steps back that the model sees
STATE, OUT, CODE = 23, 24, 64        # base 3 + hands 18 + grippers 2 ; the same + progress


class Residual(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.f = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x):
        return x + self.f(x)


class ChunkPolicy(nn.Module):
    def __init__(self, demos, d=1024, layers=5):
        super().__init__()
        self.register_buffer("freq", 2 * math.pi / torch.logspace(math.log10(0.8), math.log10(240), 40))
        self.codes = nn.Embedding(demos, CODE); nn.init.normal_(self.codes.weight, std=0.3)   # one style per demo
        self.inp = nn.Linear(len(HIST) * STATE + 4 + 80 + CODE, d)
        self.body = nn.Sequential(*[Residual(d) for _ in range(layers)])
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, HORIZON * OUT))
        self.register_buffer("mean", torch.zeros(STATE)); self.register_buffer("std", torch.ones(STATE))

    def forward(self, state, sponge, progress, code):
        """state B,3,23; sponge B,4; progress B (s); code B,64. Physical units out; progress as an increment."""
        w = progress[:, None] * self.freq
        x = torch.cat([((state - self.mean) / self.std).flatten(1), sponge, w.sin(), w.cos(), code], 1)
        y = self.head(self.body(self.inp(x))).float().view(-1, HORIZON, OUT)
        return torch.cat([y[..., :21] * self.std[:21] + self.mean[:21], y[..., 21:]], -1)


def sponge_features(s):
    """x, y, angle (mod pi) -> centred, scaled, continuous."""
    return torch.stack([(s[..., 0] - 0.37) * 20, (s[..., 1] + 0.50) * 20, torch.cos(2 * s[..., 2]), torch.sin(2 * s[..., 2])], -1)
