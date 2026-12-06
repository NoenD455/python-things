import math
import torch
import torch.nn as nn
import numpy as np

LATENT = 128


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


# ---------- models ----------

class AutoEncoder(nn.Module):
    """64x64x3 -> 128-d latent -> 64x64x3. ch sets the base channel count."""

    def __init__(self, latent_dim=LATENT, ch=32):
        super().__init__()
        c1, c2, c3 = ch, ch * 2, ch * 4
        self.c3 = c3
        self.enc_conv = nn.Sequential(
            nn.Conv2d(3, c1, 4, 2, 1), nn.SiLU(),    # 32x32
            nn.Conv2d(c1, c2, 4, 2, 1), nn.SiLU(),   # 16x16
            nn.Conv2d(c2, c3, 4, 2, 1), nn.SiLU(),   # 8x8
            nn.Conv2d(c3, c3, 4, 2, 1), nn.SiLU(),   # 4x4
            nn.Flatten(),                            # c3*16
            nn.Linear(c3 * 16, latent_dim),
        )
        self.dec_fc = nn.Linear(latent_dim, c3 * 16)
        self.dec_conv = nn.Sequential(
            nn.SiLU(),
            nn.ConvTranspose2d(c3, c3, 4, 2, 1), nn.SiLU(),  # 8x8
            nn.ConvTranspose2d(c3, c2, 4, 2, 1), nn.SiLU(),  # 16x16
            nn.ConvTranspose2d(c2, c1, 4, 2, 1), nn.SiLU(),  # 32x32
            nn.ConvTranspose2d(c1, 3, 4, 2, 1), nn.Tanh(),   # 64x64
        )

    def encode(self, x):
        return self.enc_conv(x)

    def decode(self, z):
        h = self.dec_fc(z).view(-1, self.c3, 4, 4)
        return self.dec_conv(h)


class Denoiser(nn.Module):
    """Predicts the clean latent from a noisy latent. No time input."""

    def __init__(self, latent_dim=LATENT, width=512, depth=4):
        super().__init__()
        layers = [nn.Linear(latent_dim, width), nn.SiLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.SiLU()]
        layers.append(nn.Linear(width, latent_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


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
        # Noise implied by the current input and the clean estimate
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
    pts = torch.randn(n_points, LATENT, generator=g)
    ts = torch.linspace(0, 1, seg_frames + 1)[1:]          # ends exactly on the target
    init = []
    for i in range(n_points):
        a, b = pts[i], pts[(i + 1) % n_points]
        for t in ts:
            th = float(t) * math.pi / 2
            init.append(math.cos(th) * a + math.sin(th) * b)
    init = torch.stack(init)                                 # (N*K, 128)
    stoch_noises = [torch.randn(init.size(0), LATENT, generator=g)
                    for _ in range(len(levels) - 1)]
    z0 = sample(den, init, levels, stoch=stoch, stoch_noises=stoch_noises)
    out = []
    for c in range(0, z0.size(0), 64):                       # decode in chunks to save RAM
        out.append(to_uint8(ae.decode(z0[c:c + 64] * scale)))
    return np.concatenate(out)
