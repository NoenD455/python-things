"""Haar Flow: coarse-to-fine flow matching in an orthonormal Haar pyramid. MSE only, no adversary.
Augmentation conditioning enters through an EDM-style embedding that feeds the FiLM (AdaGN) layers."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from augment import AUG_DIM, clean_cond

BASE = 8  # side length of the coarsest image


def haar_fwd(x):
    """(B,C,H,W) -> low-pass (B,C,H/2,W/2) and details (B,3C,H/2,W/2). Orthonormal, lossless."""
    a, b = x[:, :, 0::2, 0::2], x[:, :, 0::2, 1::2]
    c, d = x[:, :, 1::2, 0::2], x[:, :, 1::2, 1::2]
    ll = (a + b + c + d) / 2
    det = torch.cat([(a - b + c - d) / 2, (a + b - c - d) / 2, (a - b - c + d) / 2], dim=1)
    return ll, det


def haar_inv(ll, det):
    C = ll.shape[1]
    lh, hl, hh = det[:, :C], det[:, C:2 * C], det[:, 2 * C:]
    out = ll.new_empty(ll.shape[0], C, 2 * ll.shape[2], 2 * ll.shape[3])
    out[:, :, 0::2, 0::2] = (ll + lh + hl + hh) / 2
    out[:, :, 0::2, 1::2] = (ll - lh + hl - hh) / 2
    out[:, :, 1::2, 0::2] = (ll + lh - hl - hh) / 2
    out[:, :, 1::2, 1::2] = (ll - lh - hl + hh) / 2
    return out


def gt_stages(x, n):
    """Teacher-forcing (cond, target) pairs for stages 0..n. Stage 0 is the base image with no condition."""
    lls, dets = [x], []
    for _ in range(n):
        ll, det = haar_fwd(lls[-1])
        lls.append(ll)
        dets.append(det)
    lls.reverse()
    dets.reverse()  # dets[s-1] is the detail at size BASE*2**(s-1)
    return [(None, lls[0])] + [(lls[s - 1], dets[s - 1]) for s in range(1, n + 1)]


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=1)


class ResBlock(nn.Module):
    def __init__(self, w, emb, dil):
        super().__init__()
        self.n1 = nn.GroupNorm(8, w)
        self.c1 = nn.Conv2d(w, w, 3, padding=dil, dilation=dil)
        self.n2 = nn.GroupNorm(8, w)
        self.c2 = nn.Conv2d(w, w, 3, padding=1)
        self.film = nn.Linear(emb, 2 * w)
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        scale, shift = self.film(e)[:, :, None, None].chunk(2, dim=1)
        h = self.n2(h) * (1 + scale) + shift
        return x + self.c2(F.silu(h))


class HaarFlow(nn.Module):
    def __init__(self, size=64, channels=3, width=128, blocks=6, emb=128):
        super().__init__()
        assert size % BASE == 0 and math.log2(size // BASE).is_integer(), "size must be 8*2^k"
        self.size, self.C, self.E = size, channels, emb
        self.n = int(math.log2(size // BASE))  # number of detail stages
        self.t_mlp = nn.Sequential(nn.Linear(emb, 4 * emb), nn.SiLU(), nn.Linear(4 * emb, emb))
        self.stage_emb = nn.Embedding(self.n + 1, emb)
        # EDM-style augmentation embedding; zero-init output so it starts with no effect
        self.aug_mlp = nn.Sequential(nn.Linear(AUG_DIM, emb), nn.SiLU(), nn.Linear(emb, emb))
        nn.init.zeros_(self.aug_mlp[2].weight)
        nn.init.zeros_(self.aug_mlp[2].bias)
        self.inp, self.out = nn.ModuleList(), nn.ModuleList()
        for s in range(self.n + 1):
            oc = self.out_ch(s)
            ic = oc + (channels if s > 0 else 0)  # noisy target + condition
            self.inp.append(nn.Conv2d(ic, width, 3, padding=1))
            head = nn.Conv2d(width, oc, 3, padding=1)
            nn.init.zeros_(head.weight)  # start by predicting zero velocity
            nn.init.zeros_(head.bias)
            self.out.append(head)
            self.register_buffer(f"scale{s}", torch.ones(oc, 1, 1))  # per-channel target std
        dils = (1, 2, 4)
        self.blocks = nn.ModuleList([ResBlock(width, emb, dils[i % 3]) for i in range(blocks)])
        self.norm = nn.GroupNorm(8, width)

    def out_ch(self, s):
        return self.C if s == 0 else 3 * self.C

    def stage_size(self, s):
        return BASE * 2 ** max(s - 1, 0)

    def scale(self, s):
        return getattr(self, f"scale{s}")

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, xt, cond, t, s, aug):
        e = (self.t_mlp(timestep_embedding(t * 1000, self.E))
             + self.stage_emb.weight[s]
             + self.aug_mlp(aug))
        h = xt if cond is None else torch.cat([xt, cond], dim=1)
        h = self.inp[s](h)
        for blk in self.blocks:
            h = blk(h, e)
        return self.out[s](F.silu(self.norm(h)))


@torch.no_grad()
def sample(model, n, steps=16, temp=1.0, callback=None, stop=None, guidance=1.0):
    """Coarse-to-fine Euler integration. Samples use identity augmentation conditioning.
    guidance=1.0 is plain sampling; other values extrapolate from the unconditioned (null) prediction."""
    model.eval()
    dev = next(model.parameters()).device
    clean = clean_cond(n, dev)
    null = torch.zeros(n, AUG_DIM, device=dev)
    X = None
    for s in range(model.n + 1):
        h = model.stage_size(s)
        x = torch.randn(n, model.out_ch(s), h, h, device=dev) * temp
        cond = None if s == 0 else X
        dt = 1.0 / steps
        for k in range(steps):
            if stop is not None and stop.is_set():
                return None
            t = torch.full((n,), k * dt, device=dev)
            v = model(x, cond, t, s, clean)
            if guidance != 1.0:
                vu = model(x, cond, t, s, null)
                v = vu + guidance * (v - vu)
            x = x + dt * v
            if callback is not None:
                est = x * model.scale(s)
                prev = est if s == 0 else haar_inv(X, est)
                if prev.shape[-1] != model.size:
                    prev = F.interpolate(prev, size=model.size, mode="nearest")
                callback(prev, f"stage {s}/{model.n}  step {k + 1}/{steps}")
        D = x * model.scale(s)
        X = D if s == 0 else haar_inv(X, D)
    return X