import math
import torch
import torch.nn as nn
import numpy as np

RES = 64
LATENT_CH = 4
LATENT_HW = 8


# ---------- helpers ----------

def to_tensor(batch_u8):
    """(N,H,W,3) uint8 -> (N,3,H,W) float in [-1, 1]"""
    return torch.from_numpy(batch_u8).permute(0, 3, 1, 2).float() / 127.5 - 1


def to_uint8(imgs):
    """(N,3,H,W) in [-1, 1] -> (N,H,W,3) uint8"""
    x = ((imgs.clamp(-1, 1) + 1) * 127.5).round().byte()
    return x.permute(0, 2, 3, 1).contiguous().numpy()


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def _gn(ch, groups=8):
    """GroupNorm with a group count that always divides ch."""
    return nn.GroupNorm(math.gcd(groups, ch), ch)


def _channels(n_down, ch):
    """[3, ch, 2ch, 4ch, ...] with growth capped at 4*ch."""
    chs = [3]
    c = ch
    for _ in range(n_down):
        chs.append(c)
        c = min(c * 2, ch * 4)
    return chs


# ---------- models ----------

class AutoEncoder(nn.Module):
    """64x64x3 -> (latent_ch, latent_hw, latent_hw) spatial latent -> 64x64x3."""

    def __init__(self, latent_ch=LATENT_CH, latent_hw=LATENT_HW, ch=32):
        super().__init__()
        if RES % latent_hw != 0:
            raise ValueError(f"latent spatial size ({latent_hw}) must divide {RES}")
        n_down = int(round(math.log2(RES / latent_hw)))
        if 2 ** n_down * latent_hw != RES:
            raise ValueError(f"latent spatial size ({latent_hw}) must be {RES} / 2^k")

        self.latent_shape = (latent_ch, latent_hw, latent_hw)
        chs = _channels(n_down, ch)

        enc = []
        for i in range(n_down):
            enc += [nn.Conv2d(chs[i], chs[i + 1], 4, 2, 1), nn.SiLU()]
        enc += [nn.Conv2d(chs[-1], latent_ch, 1)]
        self.enc = nn.Sequential(*enc)

        dec = [nn.Conv2d(latent_ch, chs[-1], 1), nn.SiLU()]
        for i in range(n_down - 1, -1, -1):
            dec += [nn.ConvTranspose2d(chs[i + 1], chs[i], 4, 2, 1)]
            dec += [nn.SiLU() if i > 0 else nn.Tanh()]
        self.dec = nn.Sequential(*dec)

    def encode(self, x):
        return self.enc(x)

    def decode(self, z):
        return self.dec(z)


class ResBlock(nn.Module):
    """Pre-norm residual block for the conv denoiser."""

    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(
            _gn(ch), nn.SiLU(), nn.Conv2d(ch, ch, 3, 1, 1),
            _gn(ch), nn.SiLU(), nn.Conv2d(ch, ch, 3, 1, 1),
        )

    def forward(self, x):
        return x + self.net(x)


class Denoiser(nn.Module):
    """Convnet denoiser on a spatial latent. Predicts clean from noisy."""

    def __init__(self, latent_ch=LATENT_CH, width=128, depth=4):
        super().__init__()
        self.latent_ch = latent_ch
        self.inp = nn.Conv2d(latent_ch, width, 3, 1, 1)
        self.blocks = nn.Sequential(*[ResBlock(width) for _ in range(depth)])
        self.out = nn.Sequential(
            _gn(width), nn.SiLU(), nn.Conv2d(width, latent_ch, 3, 1, 1),
        )

    def forward(self, x):
        return self.out(self.blocks(self.inp(x)))


# ---------- sampling ----------

def slerp_vp(a, b, t):
    """Variance-preserving blend between two standard-normal tensors, t in [0, 1]."""
    th = t * math.pi / 2
    return math.cos(th) * a + math.sin(th) * b


@torch.no_grad()
def sample(denoiser, init, levels, stoch=0.0, stoch_noises=None, callback=None):
    """
    levels: descending noise levels, e.g. [1.0, 0.9, 0.7, 0.4, 0.1, 0.0].
    Step i takes x at level levels[i] and moves it to levels[i+1].
    The final step returns the clean estimate.
    callback(i, x0) is called after every step, with x0 in normalized latent space.
    """
    x = init
    x0 = None
    for i, s in enumerate(levels):
        x0 = denoiser(x)
        if callback:
            callback(i, x0)
        if i == len(levels) - 1:
            break
        s_next = levels[i + 1]
        eps = (x - math.sqrt(1 - s) * x0) / max(math.sqrt(s), 1e-4)
        fresh = stoch_noises[i] if stoch_noises is not None else torch.randn_like(x)
        eps = math.sqrt(1 - stoch) * eps + math.sqrt(stoch) * fresh
        x = math.sqrt(1 - s_next) * x0 + math.sqrt(s_next) * eps
    return x0


@torch.no_grad()
def render_path(den, ae, scale, n_points, seg_frames, levels, stoch=0.0, seed=0):
    """
    Loops through n_points random latents. Segment i blends from point i to point i+1
    over seg_frames frames (variance-preserving blend). The last segment returns to point 0.
    Returns uint8 (n_points * seg_frames, 64, 64, 3).
    """
    g = torch.Generator().manual_seed(seed)
    shape = (n_points,) + ae.latent_shape
    pts = torch.randn(*shape, generator=g)
    ts = torch.linspace(0, 1, seg_frames + 1)[1:]
    init = []
    for i in range(n_points):
        a, b = pts[i], pts[(i + 1) % n_points]
        for t in ts:
            th = float(t) * math.pi / 2
            init.append(math.cos(th) * a + math.sin(th) * b)
    init = torch.stack(init)
    stoch_noises = [torch.randn(init.size(0), *ae.latent_shape, generator=g)
                    for _ in range(len(levels) - 1)]
    z0 = sample(den, init, levels, stoch=stoch, stoch_noises=stoch_noises)
    out = []
    for c in range(0, z0.size(0), 64):
        out.append(to_uint8(ae.decode(z0[c:c + 64] * scale)))
    return np.concatenate(out)