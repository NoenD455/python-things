import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# --- Helpers ---
def to_tensor_video(batch_u8):
    x = torch.from_numpy(batch_u8).permute(0, 1, 4, 2, 3).float() / 127.5 - 1.0
    B, F, C, H, W = x.shape
    return x.reshape(B, C * F, H, W)

def n_params(m):
    return sum(p.numel() for p in m.parameters())

# --- Building Blocks ---
class adaGN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gn = nn.GroupNorm(min(8, channels), channels, affine=False)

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
            self.norm1 = nn.GroupNorm(min(8, channels), channels)
            self.norm2 = nn.GroupNorm(min(8, channels), channels)

    def forward(self, x, adagn_params=None):
        h = self.conv1(x)
        if self.use_adagn and adagn_params is not None:
            h = F.silu(self.norm1(h, adagn_params[0], adagn_params[1]))
        else:
            h = F.silu(self.norm1(h))
        h = self.conv2(h)
        if self.use_adagn and adagn_params is not None:
            h = self.norm2(h, adagn_params[2], adagn_params[3])
        else:
            h = self.norm2(h)
        return F.silu(x + h)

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
    def __init__(self, channels_per_frame, frames, base_channels, use_coordconv, embed_timesteps,
                 num_classes=1, use_aug_cond=False, mode="fixed"):
        super().__init__()
        self.channels_per_frame = channels_per_frame
        self.frames = frames
        self.mode = mode
        self.use_coordconv = use_coordconv
        self.embed_timesteps = embed_timesteps
        self.num_classes = num_classes
        self.use_aug_cond = use_aug_cond
        self.use_adagn = num_classes > 1 or mode == "autoregressive"

        in_ch = channels_per_frame * frames + (2 if use_coordconv else 0)
        c1 = base_channels
        c2 = base_channels * 2

        self.init_conv = nn.Conv2d(in_ch, c1, 3, padding=1)
        self.enc1_res1 = ResBlock(c1, self.use_adagn)
        self.enc1_res2 = ResBlock(c1, self.use_adagn)
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.bneck_res1 = ResBlock(c2, self.use_adagn)
        self.bneck_res2 = ResBlock(c2, self.use_adagn)
        self.up2 = nn.ConvTranspose2d(c2, c1, 4, stride=2, padding=1)
        self.dec1_res1 = ResBlock(c1 * 2, self.use_adagn)
        self.dec1_res2 = ResBlock(c1 * 2, self.use_adagn)
        self.final_proj = nn.Conv2d(c1 * 2, c1, 1)

        out_ch = channels_per_frame if mode == "autoregressive" else channels_per_frame * frames
        self.final_conv = nn.Conv2d(c1, out_ch, 3, padding=1)

        if embed_timesteps:
            self.time_emb = TimeEmbedding(c1)

        self.resblock_channels = [c1, c1, c2, c2, c1 * 2, c1 * 2]
        total_params = sum(4 * ch for ch in self.resblock_channels)

        if self.use_adagn:
            if mode == "autoregressive":
                self.class_emb = nn.Embedding(num_classes + 1, c1)
                self.class_mlp = nn.Sequential(
                    nn.Linear(c1, c1 * 4), nn.SiLU(), nn.Linear(c1 * 4, total_params)
                )
                self.sigma_mlp = nn.Sequential(
                    nn.Linear(frames, c1), nn.SiLU(), nn.Linear(c1, total_params)
                )
            else:
                self.class_emb = nn.Embedding(num_classes + 1, c1)
                self.class_mlp = nn.Sequential(
                    nn.Linear(c1, c1 * 4), nn.SiLU(), nn.Linear(c1 * 4, total_params)
                )

        if use_aug_cond:
            self.aug_mlp = nn.Sequential(
                nn.Linear(7, c1), nn.SiLU(), nn.Linear(c1, c1)
            )

    def forward(self, x, t=None, sigma=None, class_idx=None, aug=None):
        if self.use_coordconv:
            b, c, h, w = x.shape
            x_grid = torch.linspace(-1, 1, w, device=x.device)
            y_grid = torch.linspace(-1, 1, h, device=x.device)
            yy, xx = torch.meshgrid(y_grid, x_grid, indexing='ij')
            xx = xx.unsqueeze(0).repeat(b, 1, 1, 1)
            yy = yy.unsqueeze(0).repeat(b, 1, 1, 1)
            grid = torch.cat([xx, yy], dim=1)
            x = torch.cat([x, grid], dim=1)

        h = self.init_conv(x)

        if self.embed_timesteps and t is not None:
            h = h + self.time_emb(t)

        if self.use_aug_cond and aug is not None:
            aug_emb = self.aug_mlp(aug).unsqueeze(-1).unsqueeze(-1)
            h = h + aug_emb

        adagn_params_list = None
        if self.use_adagn:
            if self.mode == "autoregressive":
                if class_idx is None:
                    class_idx = torch.zeros(x.size(0), device=x.device, dtype=torch.long)
                if sigma is None:
                    sigma = torch.zeros(x.size(0), self.frames, device=x.device)
                class_emb = self.class_emb(class_idx)
                class_params = self.class_mlp(class_emb)
                sigma_params = self.sigma_mlp(sigma)
                adagn_flat = class_params + sigma_params
            else:
                if class_idx is None:
                    class_idx = torch.zeros(x.size(0), device=x.device, dtype=torch.long)
                class_emb = self.class_emb(class_idx)
                adagn_flat = self.class_mlp(class_emb)

            adagn_params_list = []
            offset = 0
            for ch in self.resblock_channels:
                block_params = adagn_flat[:, offset:offset + 4 * ch].view(-1, 4, ch)
                params = tuple(block_params[:, i, :].unsqueeze(-1).unsqueeze(-1) for i in range(4))
                adagn_params_list.append(params)
                offset += 4 * ch

        skip1 = self.enc1_res1(h, adagn_params_list[0] if adagn_params_list else None)
        skip1 = self.enc1_res2(skip1, adagn_params_list[1] if adagn_params_list else None)
        h = self.down1(skip1)
        h = self.bneck_res1(h, adagn_params_list[2] if adagn_params_list else None)
        h = self.bneck_res2(h, adagn_params_list[3] if adagn_params_list else None)
        h = self.up2(h)
        if h.shape[2:] != skip1.shape[2:]:
            h = F.interpolate(h, size=skip1.shape[2:], mode='nearest')
        h = torch.cat([h, skip1], dim=1)
        h = self.dec1_res1(h, adagn_params_list[4] if adagn_params_list else None)
        h = self.dec1_res2(h, adagn_params_list[5] if adagn_params_list else None)
        h = self.final_proj(h)
        return self.final_conv(h)

# --- Solvers ---
@torch.no_grad()
def solve_ode_fixed(model, x1, steps, solver="Euler", stoch=0.0, callback=None,
                    class_idx=None, cfg_scale=1.0, uncond_class_idx=None, aug=None):
    use_cfg = cfg_scale > 1.0 and uncond_class_idx is not None and model.num_classes > 1
    dt = -1.0 / steps

    def get_v(x, t):
        t_tensor = torch.full((x.size(0),), t, device=x.device)
        if use_cfg:
            v_cond = model(x, t_tensor, class_idx=class_idx, aug=aug)
            uncond_idx = torch.full((x.size(0),), uncond_class_idx, device=x.device, dtype=torch.long)
            v_uncond = model(x, t_tensor, class_idx=uncond_idx, aug=aug)
            return v_uncond + cfg_scale * (v_cond - v_uncond)
        else:
            return model(x, t_tensor, class_idx=class_idx, aug=aug)

    t = 1.0
    x = x1

    if solver == "Euler":
        for i in range(steps):
            v = get_v(x, t)
            x = x + v * dt
            if stoch > 0.0 and i < steps - 1:
                x = x + stoch * math.sqrt(abs(dt)) * torch.randn_like(x)
            t += dt
            if callback:
                callback(i, x.clamp(-1, 1))
    elif solver == "Midpoint":
        for i in range(steps):
            v1 = get_v(x, t)
            x_mid = x + 0.5 * dt * v1
            v2 = get_v(x_mid, t + 0.5 * dt)
            x = x + dt * v2
            if stoch > 0.0 and i < steps - 1:
                x = x + stoch * math.sqrt(abs(dt)) * torch.randn_like(x)
            t += dt
            if callback:
                callback(i, x.clamp(-1, 1))
    elif solver == "Heun":
        for i in range(steps):
            v1 = get_v(x, t)
            x_pred = x + dt * v1
            v2 = get_v(x_pred, t + dt)
            x = x + 0.5 * dt * (v1 + v2)
            if stoch > 0.0 and i < steps - 1:
                x = x + stoch * math.sqrt(abs(dt)) * torch.randn_like(x)
            t += dt
            if callback:
                callback(i, x.clamp(-1, 1))
    elif solver == "RK4":
        for i in range(steps):
            k1 = get_v(x, t)
            k2 = get_v(x + 0.5 * dt * k1, t + 0.5 * dt)
            k3 = get_v(x + 0.5 * dt * k2, t + 0.5 * dt)
            k4 = get_v(x + dt * k3, t + dt)
            x = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            if stoch > 0.0 and i < steps - 1:
                x = x + stoch * math.sqrt(abs(dt)) * torch.randn_like(x)
            t += dt
            if callback:
                callback(i, x.clamp(-1, 1))
    else:
        raise ValueError(f"Unknown solver: {solver}")

    return x.clamp(-1, 1)


@torch.no_grad()
def solve_ode_ar(model, frames_to_gen, context_frames, steps, H, W, channels_per_frame,
                 solver="Euler", stoch=0.0, df_inf_sigma=0.0, callback=None,
                 class_idx=None, cfg_scale=1.0, uncond_class_idx=None, aug=None, device='cpu'):
    B = 1
    buffer = torch.zeros(B, frames_to_gen, channels_per_frame, H, W, device=device)
    use_cfg = cfg_scale > 1.0 and uncond_class_idx is not None and model.num_classes > 1

    for k in range(frames_to_gen):
        # Build context (fixed during inner ODE solve)
        ctx_start = max(0, k - context_frames)
        ctx_len = k - ctx_start
        if ctx_len > 0:
            x_ctx = buffer[:, ctx_start:k].reshape(B, -1, H, W)
        else:
            x_ctx = torch.zeros(B, 0, H, W, device=device)
        if ctx_len < context_frames:
            pad = torch.zeros(B, (context_frames - ctx_len) * channels_per_frame, H, W, device=device)
            x_ctx = torch.cat([pad, x_ctx], dim=1)
        if df_inf_sigma > 0.0:
            noise_ctx = torch.randn_like(x_ctx)
            x_ctx_noisy = x_ctx + df_inf_sigma * noise_ctx
        else:
            x_ctx_noisy = x_ctx
        sigma_ctx = torch.full((B, context_frames), df_inf_sigma, device=device)

        def get_v(x_t, t):
            x_in = torch.cat([x_ctx_noisy, x_t], dim=1)
            sigma = torch.cat([sigma_ctx, torch.full((B, 1), t, device=device)], dim=1)
            t_tensor_1d = torch.full((B,), t, device=device)
            if use_cfg:
                v_cond = model(x_in, t_tensor_1d, sigma=sigma, class_idx=class_idx, aug=aug)
                uncond_idx_tensor = torch.full((B,), uncond_class_idx, device=device, dtype=torch.long)
                v_uncond = model(x_in, t_tensor_1d, sigma=sigma, class_idx=uncond_idx_tensor, aug=aug)
                return v_uncond + cfg_scale * (v_cond - v_uncond)
            else:
                return model(x_in, t_tensor_1d, sigma=sigma, class_idx=class_idx, aug=aug)

        dt = -1.0 / steps
        t = 1.0
        x_t = torch.randn(B, channels_per_frame, H, W, device=device)

        if solver == "Euler":
            for i in range(steps):
                v = get_v(x_t, t)
                x_t = x_t + v * dt
                if stoch > 0.0 and i < steps - 1:
                    x_t = x_t + stoch * math.sqrt(abs(dt)) * torch.randn_like(x_t)
                t += dt
        elif solver == "Midpoint":
            for i in range(steps):
                v1 = get_v(x_t, t)
                x_mid = x_t + 0.5 * dt * v1
                v2 = get_v(x_mid, t + 0.5 * dt)
                x_t = x_t + dt * v2
                if stoch > 0.0 and i < steps - 1:
                    x_t = x_t + stoch * math.sqrt(abs(dt)) * torch.randn_like(x_t)
                t += dt
        elif solver == "Heun":
            for i in range(steps):
                v1 = get_v(x_t, t)
                x_pred = x_t + dt * v1
                v2 = get_v(x_pred, t + dt)
                x_t = x_t + 0.5 * dt * (v1 + v2)
                if stoch > 0.0 and i < steps - 1:
                    x_t = x_t + stoch * math.sqrt(abs(dt)) * torch.randn_like(x_t)
                t += dt
        elif solver == "RK4":
            for i in range(steps):
                k1 = get_v(x_t, t)
                k2 = get_v(x_t + 0.5 * dt * k1, t + 0.5 * dt)
                k3 = get_v(x_t + 0.5 * dt * k2, t + 0.5 * dt)
                k4 = get_v(x_t + dt * k3, t + dt)
                x_t = x_t + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
                if stoch > 0.0 and i < steps - 1:
                    x_t = x_t + stoch * math.sqrt(abs(dt)) * torch.randn_like(x_t)
                t += dt
        else:
            raise ValueError(f"Unknown solver: {solver}")

        buffer[:, k] = x_t.clamp(-1, 1)
        if callback:
            callback(k, buffer.clone())

    return buffer.clamp(-1, 1)