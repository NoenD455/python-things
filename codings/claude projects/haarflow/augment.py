"""EDM-style augmentation pipeline. Each augmentation has a parameter that can be passed to the model as a condition."""
import math

import torch
import torch.nn.functional as F

# Conditioning vector layout: [flip, zoom, rot, gain_r, gain_g, gain_b, off_r, off_g, off_b, present_flag]
# For grayscale, only the first gain and first offset slots are used; the rest stay zero.
AUG_DIM = 10


def clean_cond(n, device):
    """Inference-time condition: identity augmentation, conditioning present."""
    c = torch.zeros(n, AUG_DIM, device=device)
    c[:, -1] = 1.0
    return c


def augment(x, cfg):
    """x: (B,C,H,W) in [-1,1]. Returns augmented images and a (B, AUG_DIM) condition tensor.
    Parameters are normalized so that identity (no augmentation) is exactly 0."""
    B, C = x.shape[0], x.shape[1]
    dev = x.device

    def gate(p):
        return (torch.rand(B, device=dev) < p).float()

    def uni(*shape):
        return torch.rand(B, *shape, device=dev) * 2 - 1

    flip = gate(cfg.aug_flip_p)
    zoom_u = uni() * gate(cfg.aug_zoom_p)
    rot_u = uni() * gate(cfg.aug_rot_p)
    col_u = uni(2 * C) * gate(cfg.aug_color_p)[:, None]  # C gains then C offsets

    # horizontal flip
    x = torch.where(flip[:, None, None, None] > 0, x.flip(-1), x)

    # zoom and rotation as one affine warp
    z = 1 + zoom_u * cfg.aug_zoom_max
    a = rot_u * math.radians(cfg.aug_rot_max_deg)
    cos, sin = torch.cos(a) / z, torch.sin(a) / z
    zeros = torch.zeros_like(cos)
    row0 = torch.stack([cos, -sin, zeros], 1)
    row1 = torch.stack([sin, cos, zeros], 1)
    theta = torch.stack([row0, row1], 1)  # (B, 2, 3)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    # per-channel color gain and offset, sized to the actual channel count
    gain = 1 + col_u[:, :C] * cfg.aug_color_max
    off = col_u[:, C:] * cfg.aug_color_max
    x = (x * gain[:, :, None, None] + off[:, :, None, None]).clamp(-1, 1)

    # condition vector: a slot is filled only if its checkbox is on
    slots = torch.zeros(B, 9, device=dev)
    if cfg.cond_flip:
        slots[:, 0] = flip
    if cfg.cond_zoom:
        slots[:, 1] = zoom_u
    if cfg.cond_rot:
        slots[:, 2] = rot_u
    if cfg.cond_color:
        # RGB uses 3 gain + 3 offset slots; grayscale fills only the first gain and first offset
        slots[:, 3:3 + C] = col_u[:, :C]
        slots[:, 6:6 + C] = col_u[:, C:]

    # classifier-free guidance dropout: drop the whole condition, keep the flag at 0
    flag = torch.ones(B, 1, device=dev)
    if cfg.cfg_drop > 0:
        keep = (torch.rand(B, device=dev) >= cfg.cfg_drop).float()[:, None]
        slots = slots * keep
        flag = keep

    return x, torch.cat([slots, flag], dim=1)