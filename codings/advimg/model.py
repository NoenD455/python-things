import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# --- Helpers ---
def to_tensor(batch_u8):
    return torch.from_numpy(batch_u8).permute(0, 3, 1, 2).float() / 127.5 - 1.0

def to_uint8(imgs):
    x = ((imgs.clamp(-1, 1) + 1) * 127.5).round().byte()
    x = x.permute(0, 2, 3, 1).contiguous().numpy()
    if x.shape[-1] == 1:
        x = np.repeat(x, 3, axis=-1)
    return x

def n_params(m):
    return sum(p.numel() for p in m.parameters())

def get_coordconv_grid(batch_size, height, width, device):
    x = torch.linspace(-1, 1, width, device=device)
    y = torch.linspace(-1, 1, height, device=device)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    xx = xx.unsqueeze(0).repeat(batch_size, 1, 1, 1)
    yy = yy.unsqueeze(0).repeat(batch_size, 1, 1, 1)
    return torch.cat([xx, yy], dim=1)

# --- Building Blocks ---
class adaGN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gn = nn.GroupNorm(8, channels, affine=False)
    def forward(self, x, scale, shift):
        return self.gn(x) * (1 + scale) + shift

class ResBlock(nn.Module):
    def __init__(self, channels, use_adagn=False):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.use_adagn = use_adagn
        if use_adagn:
            self.norm1 = adaGN(channels)
            self.norm2 = adaGN(channels)
        else:
            self.norm1 = nn.GroupNorm(8, channels)
            self.norm2 = nn.GroupNorm(8, channels)
    def forward(self, x, adagn_params=None):
        h = self.conv1(x)
        if self.use_adagn and adagn_params is not None:
            s1, sh1 = adagn_params[0], adagn_params[1]
            h = F.silu(self.norm1(h, s1, sh1))
        else:
            h = F.silu(self.norm1(h))
        h = self.conv2(h)
        if self.use_adagn and adagn_params is not None:
            s2, sh2 = adagn_params[2], adagn_params[3]
            h = self.norm2(h, s2, sh2)
        else:
            h = self.norm2(h)
        return F.silu(x + h)

class SelfAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        self.scale = channels ** -0.5
    def forward(self, x):
        b, c, h, w = x.shape
        h_ = self.norm(x)
        qkv = self.qkv(h_).reshape(b, 3, c, h * w)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        q = q.permute(0, 2, 1)
        k = k.permute(0, 2, 1)
        v = v.permute(0, 2, 1)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).permute(0, 2, 1).reshape(b, c, h, w)
        return x + self.proj(out)

class TimeEmbedding(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(1, channels), nn.SiLU(),
            nn.Linear(channels, channels)
        )
    def forward(self, t):
        t = t.unsqueeze(1).float()
        return self.mlp(t).unsqueeze(-1).unsqueeze(-1)

# --- Main Model ---
class SmallUNet(nn.Module):
    def __init__(self, img_channels, base_channels, use_coordconv, embed_timesteps,
                 num_classes=1, use_aug_cond=False, use_bottleneck_attn=False):
        super().__init__()
        self.use_coordconv = use_coordconv
        self.embed_timesteps = embed_timesteps
        self.num_classes = num_classes
        self.use_adagn = num_classes > 1
        self.use_aug_cond = use_aug_cond
        self.use_bottleneck_attn = use_bottleneck_attn

        in_ch = img_channels + (2 if use_coordconv else 0)
        c1 = base_channels
        c2 = base_channels * 2

        self.init_conv = nn.Conv2d(in_ch, c1, 3, padding=1)
        self.enc1_res1 = ResBlock(c1, self.use_adagn)
        self.enc1_res2 = ResBlock(c1, self.use_adagn)
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.bneck_res1 = ResBlock(c2, self.use_adagn)
        self.bneck_res2 = ResBlock(c2, self.use_adagn)
        if use_bottleneck_attn:
            self.bneck_attn = SelfAttention(c2)
        self.up2 = nn.ConvTranspose2d(c2, c1, 4, stride=2, padding=1)
        self.dec1_res1 = ResBlock(c1 * 2, self.use_adagn)
        self.dec1_res2 = ResBlock(c1 * 2, self.use_adagn)
        self.final_proj = nn.Conv2d(c1 * 2, c1, 1)
        self.final_conv = nn.Conv2d(c1, img_channels, 3, padding=1)

        if embed_timesteps:
            self.time_emb = TimeEmbedding(c1)

        if self.use_adagn:
            self.resblock_channels = [c1, c1, c2, c2, c1 * 2, c1 * 2]
            self.class_emb = nn.Embedding(num_classes + 1, c1)
            total_params = sum(4 * ch for ch in self.resblock_channels)
            self.class_mlp = nn.Sequential(
                nn.Linear(c1, c1 * 4),
                nn.SiLU(),
                nn.Linear(c1 * 4, total_params)
            )

        if use_aug_cond:
            self.aug_mlp = nn.Sequential(
                nn.Linear(7, c1),
                nn.SiLU(),
                nn.Linear(c1, c1)
            )

    def forward(self, x, t=None, class_idx=None, aug=None):
        if self.use_coordconv:
            b, c, h, w = x.shape
            grid = get_coordconv_grid(b, h, w, x.device)
            x = torch.cat([x, grid], dim=1)
        h = self.init_conv(x)
        if self.embed_timesteps and t is not None:
            h = h + self.time_emb(t)
        if self.use_aug_cond and aug is not None:
            aug_emb = self.aug_mlp(aug).unsqueeze(-1).unsqueeze(-1)
            h = h + aug_emb

        adagn_params_list = None
        if self.use_adagn:
            if class_idx is None:
                class_idx = torch.zeros(x.size(0), device=x.device, dtype=torch.long)
            class_emb = self.class_emb(class_idx)
            adagn_flat = self.class_mlp(class_emb)
            adagn_params_list = []
            offset = 0
            for ch in self.resblock_channels:
                block_params = adagn_flat[:, offset:offset + 4 * ch]
                block_params = block_params.view(-1, 4, ch)
                params = (
                    block_params[:, 0, :].unsqueeze(-1).unsqueeze(-1),
                    block_params[:, 1, :].unsqueeze(-1).unsqueeze(-1),
                    block_params[:, 2, :].unsqueeze(-1).unsqueeze(-1),
                    block_params[:, 3, :].unsqueeze(-1).unsqueeze(-1)
                )
                adagn_params_list.append(params)
                offset += 4 * ch

        skip1 = self.enc1_res1(h, adagn_params_list[0] if adagn_params_list else None)
        skip1 = self.enc1_res2(skip1, adagn_params_list[1] if adagn_params_list else None)
        h = self.down1(skip1)
        h = self.bneck_res1(h, adagn_params_list[2] if adagn_params_list else None)
        h = self.bneck_res2(h, adagn_params_list[3] if adagn_params_list else None)
        if self.use_bottleneck_attn:
            h = self.bneck_attn(h)
        h = self.up2(h)
        if h.shape[2:] != skip1.shape[2:]:
            h = F.interpolate(h, size=skip1.shape[2:], mode='nearest')
        h = torch.cat([h, skip1], dim=1)
        h = self.dec1_res1(h, adagn_params_list[4] if adagn_params_list else None)
        h = self.dec1_res2(h, adagn_params_list[5] if adagn_params_list else None)
        h = self.final_proj(h)
        return self.final_conv(h)

# --- Batch Augmentation ---
class BatchAugmenter:
    def __init__(self, cfg):
        self.cfg = cfg

    def __call__(self, x):
        B, C, H, W = x.shape
        aug = torch.zeros(B, 7, device=x.device)

        # Determine which augmentations are enabled
        enabled_augs = []
        if self.cfg.get('zoom_prob', 0) > 0: enabled_augs.append('zoom')
        if self.cfg.get('rot_prob', 0) > 0: enabled_augs.append('rot')
        if self.cfg.get('offset_prob', 0) > 0: enabled_augs.append('offset')
        if self.cfg.get('color_prob', 0) > 0 and C == 3: enabled_augs.append('color')
        if self.cfg.get('hflip_prob', 0) > 0: enabled_augs.append('hflip')
        if self.cfg.get('vflip_prob', 0) > 0: enabled_augs.append('vflip')

        if not enabled_augs:
            return x, aug

        # Use shared mask for stacking
        max_prob = max(self.cfg.get(f'{aug_name}_prob', 0) for aug_name in enabled_augs)
        shared_mask = torch.rand(B, device=x.device) < max_prob

        if 'zoom' in enabled_augs:
            # Zoom IN: scale < 1.0
            zoom = 1.0 - torch.rand(B, device=x.device) * self.cfg.get('zoom_max', 0.2)
            zoom = torch.where(shared_mask, zoom, torch.ones_like(zoom))
            aug[:, 0] = zoom - 1.0
            for i in range(B):
                if shared_mask[i] and zoom[i] < 1.0:
                    theta = torch.tensor([[zoom[i], 0, 0], [0, zoom[i], 0]], device=x.device, dtype=torch.float32).unsqueeze(0)
                    grid = F.affine_grid(theta, x[i:i+1].size(), align_corners=False)
                    x[i:i+1] = F.grid_sample(x[i:i+1], grid, mode='bilinear', padding_mode='zeros', align_corners=False)

        if 'rot' in enabled_augs:
            max_rot = self.cfg.get('rot_max', 15.0)
            rot = (torch.rand(B, device=x.device) * 2 - 1) * max_rot
            rot = torch.where(shared_mask, rot, torch.zeros_like(rot))
            aug[:, 1] = rot / 180.0
            for i in range(B):
                if shared_mask[i] and abs(rot[i]) > 0.1:
                    angle = rot[i].item() * math.pi / 180
                    cos_a, sin_a = math.cos(angle), math.sin(angle)
                    theta = torch.tensor([[cos_a, -sin_a, 0], [sin_a, cos_a, 0]], device=x.device, dtype=torch.float32).unsqueeze(0)
                    grid = F.affine_grid(theta, x[i:i+1].size(), align_corners=False)
                    x[i:i+1] = F.grid_sample(x[i:i+1], grid, mode='bilinear', padding_mode='zeros', align_corners=False)

        if 'offset' in enabled_augs:
            max_off = self.cfg.get('offset_max', 0.2)
            off_x = (torch.rand(B, device=x.device) * 2 - 1) * max_off
            off_y = (torch.rand(B, device=x.device) * 2 - 1) * max_off
            off_x = torch.where(shared_mask, off_x, torch.zeros_like(off_x))
            off_y = torch.where(shared_mask, off_y, torch.zeros_like(off_y))
            aug[:, 2] = off_x
            aug[:, 3] = off_y
            for i in range(B):
                if shared_mask[i] and (abs(off_x[i]) > 0.01 or abs(off_y[i]) > 0.01):
                    if self.cfg.get('offset_wrap', False):
                        shift_x = int(off_x[i].item() * W)
                        shift_y = int(off_y[i].item() * H)
                        x[i] = torch.roll(x[i], shifts=(shift_y, shift_x), dims=(1, 2))
                    else:
                        theta = torch.tensor([[1, 0, off_x[i]], [0, 1, off_y[i]]], device=x.device, dtype=torch.float32).unsqueeze(0)
                        grid = F.affine_grid(theta, x[i:i+1].size(), align_corners=False)
                        x[i:i+1] = F.grid_sample(x[i:i+1], grid, mode='bilinear', padding_mode='zeros', align_corners=False)

        if 'color' in enabled_augs:
            max_color = self.cfg.get('color_max', 0.3)
            color = (torch.rand(B, device=x.device) * 2 - 1) * max_color
            color = torch.where(shared_mask, color, torch.zeros_like(color))
            aug[:, 4] = color
            for i in range(B):
                if shared_mask[i] and abs(color[i]) > 0.01:
                    x[i] = x[i] + color[i]

        if 'hflip' in enabled_augs:
            aug[:, 5] = shared_mask.float()
            for i in range(B):
                if shared_mask[i]: x[i] = torch.flip(x[i], dims=[2])

        if 'vflip' in enabled_augs:
            aug[:, 6] = shared_mask.float()
            for i in range(B):
                if shared_mask[i]: x[i] = torch.flip(x[i], dims=[1])

        return x, aug

# --- Solvers ---
@torch.no_grad()
def solve_ode(model, x1, steps, solver="Euler", stoch=0.0, callback=None,
              class_idx=None, cfg_scale=1.0, uncond_class_idx=None, aug=None):
    use_none = class_idx is not None and (class_idx == 0).all()
    use_cfg = cfg_scale > 1.0 and uncond_class_idx is not None and model.num_classes > 1 and not use_none
    dt = -1.0 / steps
    t = 1.0
    x = x1

    for i in range(steps):
        t_tensor = torch.full((x.size(0),), t, device=x.device)

        if use_cfg:
            v_cond = model(x, t_tensor, class_idx=class_idx, aug=aug)
            uncond_idx = torch.full((x.size(0),), uncond_class_idx, device=x.device, dtype=torch.long)
            v_uncond = model(x, t_tensor, class_idx=uncond_idx, aug=aug)
            v = v_uncond + cfg_scale * (v_cond - v_uncond)
        else:
            v = model(x, t_tensor, class_idx=class_idx, aug=aug)

        if solver == "Euler":
            x = x + v * dt
        elif solver == "Heun":
            # Heun's method (improved Euler / trapezoidal rule)
            x_pred = x + v * dt
            t_next = torch.full((x.size(0),), t + dt, device=x.device)
            if use_cfg:
                v_cond_next = model(x_pred, t_next, class_idx=class_idx, aug=aug)
                v_uncond_next = model(x_pred, t_next, class_idx=uncond_idx, aug=aug)
                v_next = v_uncond_next + cfg_scale * (v_cond_next - v_uncond_next)
            else:
                v_next = model(x_pred, t_next, class_idx=class_idx, aug=aug)
            x = x + (dt / 2) * (v + v_next)
        elif solver == "Midpoint":
            x_mid = x + v * (dt / 2)
            t_mid = torch.full((x.size(0),), t + dt / 2, device=x.device)
            if use_cfg:
                v_cond_mid = model(x_mid, t_mid, class_idx=class_idx, aug=aug)
                v_uncond_mid = model(x_mid, t_mid, class_idx=uncond_idx, aug=aug)
                v2 = v_uncond_mid + cfg_scale * (v_cond_mid - v_uncond_mid)
            else:
                v2 = model(x_mid, t_mid, class_idx=class_idx, aug=aug)
            x = x + v2 * dt
        elif solver == "RK4":
            k1 = v
            t_mid = torch.full((x.size(0),), t + dt / 2, device=x.device)
            x2 = x + k1 * (dt / 2)
            if use_cfg:
                v_cond2 = model(x2, t_mid, class_idx=class_idx, aug=aug)
                v_uncond2 = model(x2, t_mid, class_idx=uncond_idx, aug=aug)
                k2 = v_uncond2 + cfg_scale * (v_cond2 - v_uncond2)
            else:
                k2 = model(x2, t_mid, class_idx=class_idx, aug=aug)
            x3 = x + k2 * (dt / 2)
            if use_cfg:
                v_cond3 = model(x3, t_mid, class_idx=class_idx, aug=aug)
                v_uncond3 = model(x3, t_mid, class_idx=uncond_idx, aug=aug)
                k3 = v_uncond3 + cfg_scale * (v_cond3 - v_uncond3)
            else:
                k3 = model(x3, t_mid, class_idx=class_idx, aug=aug)
            t_next = torch.full((x.size(0),), t + dt, device=x.device)
            x4 = x + k3 * dt
            if use_cfg:
                v_cond4 = model(x4, t_next, class_idx=class_idx, aug=aug)
                v_uncond4 = model(x4, t_next, class_idx=uncond_idx, aug=aug)
                k4 = v_uncond4 + cfg_scale * (v_cond4 - v_uncond4)
            else:
                k4 = model(x4, t_next, class_idx=class_idx, aug=aug)
            x = x + (dt / 6) * (k1 + 2*k2 + 2*k3 + k4)

        if stoch > 0.0 and i < steps - 1:
            noise = torch.randn_like(x)
            x = x + stoch * math.sqrt(abs(dt)) * noise

        t += dt
        if callback:
            callback(i, x.clamp(-1, 1))

    return x.clamp(-1, 1)