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
        self.gn = nn.GroupNorm(min(8, channels), channels, affine=False)

    def forward(self, x, scale, shift):
        return self.gn(x) * (1 + scale) + shift

class ResBlock(nn.Module):
    def __init__(self, channels, in_channels=None, use_adagn=False, padding_mode='zeros'):
        super().__init__()
        in_ch = in_channels if in_channels is not None else channels
        self.conv1 = nn.Conv2d(in_ch, channels, 3, padding=1, padding_mode=padding_mode)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, padding_mode=padding_mode)
        self.use_adagn = use_adagn
        groups = min(8, channels)
        if use_adagn:
            self.norm1 = adaGN(channels)
            self.norm2 = adaGN(channels)
        else:
            self.norm1 = nn.GroupNorm(groups, channels)
            self.norm2 = nn.GroupNorm(groups, channels)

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
            
        if x.shape[1] != h.shape[1]:
            return h
        return F.silu(x + h)

class SelfAttention(nn.Module):
    def __init__(self, channels, num_heads=4):
        super().__init__()
        num_heads = max(1, num_heads)
        while channels % num_heads != 0 and num_heads > 1:
            num_heads -= 1
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        groups = min(8, channels)
        self.norm = nn.GroupNorm(groups, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        self.scale = self.head_dim ** -0.5

    def forward(self, x):
        b, c, h, w = x.shape
        h_ = self.norm(x)
        qkv = self.qkv(h_).reshape(b, 3, self.num_heads, self.head_dim, h * w)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        q = q.permute(0, 1, 3, 2)
        k = k.permute(0, 1, 3, 2)
        v = v.permute(0, 1, 3, 2)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).permute(0, 1, 3, 2).reshape(b, c, h, w)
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
    def __init__(self, channels_per_frame, frames, channels_list, coordconv_per_layer,
                 attn_per_layer, heads_per_layer, embed_timesteps,
                 num_classes=1, use_aug_cond=False, mode="fixed",
                 pad_per_layer=None, up_method='transpose', ar_frames_per_step=1):
        super().__init__()
        self.channels_per_frame = channels_per_frame
        self.frames = frames
        self.mode = mode
        self.embed_timesteps = embed_timesteps
        self.num_classes = num_classes
        self.use_aug_cond = use_aug_cond
        self.use_adagn = num_classes > 1 or mode == "autoregressive"
        self.up_method = up_method
        self.ar_frames_per_step = ar_frames_per_step
        self.channels_list = list(channels_list)
        self.coordconv_per_layer = list(coordconv_per_layer)
        self.attn_per_layer = list(attn_per_layer)
        self.heads_per_layer = list(heads_per_layer)
        n_layers = len(channels_list)
        self.pad_per_layer = pad_per_layer if pad_per_layer else ['zeros'] * n_layers

        # Initial conv
        in_ch = channels_per_frame * frames + (2 if coordconv_per_layer[0] else 0)
        self.init_conv = nn.Conv2d(in_ch, channels_list[0], 3, padding=1, padding_mode=self.pad_per_layer[0])

        # Encoder
        self.enc_resblocks = nn.ModuleList()
        self.enc_attns = nn.ModuleList()
        self.down_convs = nn.ModuleList()
        for i in range(n_layers):
            first_in = channels_list[i] + (2 if coordconv_per_layer[i] and i > 0 else 0)
            pad_mode_i = self.pad_per_layer[i]
            self.enc_resblocks.append(ResBlock(channels_list[i], in_channels=first_in, use_adagn=self.use_adagn, padding_mode=pad_mode_i))
            self.enc_resblocks.append(ResBlock(channels_list[i], use_adagn=self.use_adagn, padding_mode=pad_mode_i))
            if attn_per_layer[i]:
                self.enc_attns.append(SelfAttention(channels_list[i], heads_per_layer[i]))
            else:
                self.enc_attns.append(None)
            if i < n_layers - 1:
                self.down_convs.append(nn.Conv2d(channels_list[i], channels_list[i+1], 3, stride=2, padding=1, padding_mode=pad_mode_i))

        # Bottleneck
        self.bneck_res1 = ResBlock(channels_list[-1], use_adagn=self.use_adagn, padding_mode=self.pad_per_layer[-1])
        self.bneck_res2 = ResBlock(channels_list[-1], use_adagn=self.use_adagn, padding_mode=self.pad_per_layer[-1])

        # Decoder
        self.up_convs = nn.ModuleList()
        self.dec_resblocks = nn.ModuleList()
        self.dec_attns = nn.ModuleList()
        for idx, i in enumerate(range(n_layers - 1, 0, -1)):
            in_ch_up = channels_list[i] if idx == 0 else channels_list[i] * 2
            pad_mode_up = self.pad_per_layer[i-1]
            if up_method == 'bilinear':
                self.up_convs.append(nn.Sequential(
                    nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                    nn.Conv2d(in_ch_up, channels_list[i-1], 3, padding=1, padding_mode=pad_mode_up)
                ))
            else:
                self.up_convs.append(nn.ConvTranspose2d(in_ch_up, channels_list[i-1], 4, stride=2, padding=1, padding_mode='zeros'))
            self.dec_resblocks.append(ResBlock(channels_list[i-1] * 2, use_adagn=self.use_adagn, padding_mode=pad_mode_up))
            self.dec_resblocks.append(ResBlock(channels_list[i-1] * 2, use_adagn=self.use_adagn, padding_mode=pad_mode_up))
            if attn_per_layer[i-1]:
                self.dec_attns.append(SelfAttention(channels_list[i-1] * 2, heads_per_layer[i-1]))
            else:
                self.dec_attns.append(None)

        self.final_proj = nn.Conv2d(channels_list[0] * 2, channels_list[0], 1, padding_mode=self.pad_per_layer[0])
        
        # Output channels depend on mode
        if mode == "autoregressive":
            out_ch = channels_per_frame * ar_frames_per_step
        else:
            out_ch = channels_per_frame * frames
        self.final_conv = nn.Conv2d(channels_list[0], out_ch, 3, padding=1, padding_mode=self.pad_per_layer[0])

        if embed_timesteps:
            self.time_emb = TimeEmbedding(channels_list[0])

        if self.use_adagn:
            self.resblock_channels = []
            for i in range(n_layers):
                self.resblock_channels.extend([channels_list[i], channels_list[i]])
            self.resblock_channels.extend([channels_list[-1], channels_list[-1]])
            for i in range(n_layers - 1, 0, -1):
                self.resblock_channels.extend([channels_list[i-1] * 2, channels_list[i-1] * 2])
            
            total_params = sum(4 * ch for ch in self.resblock_channels)
            if mode == "autoregressive":
                self.class_emb = nn.Embedding(num_classes + 1, channels_list[0])
                self.class_mlp = nn.Sequential(
                    nn.Linear(channels_list[0], channels_list[0] * 4), nn.SiLU(),
                    nn.Linear(channels_list[0] * 4, total_params)
                )
                self.sigma_mlp = nn.Sequential(
                    nn.Linear(frames, channels_list[0]), nn.SiLU(),
                    nn.Linear(channels_list[0], total_params)
                )
            else:
                self.class_emb = nn.Embedding(num_classes + 1, channels_list[0])
                self.class_mlp = nn.Sequential(
                    nn.Linear(channels_list[0], channels_list[0] * 4), nn.SiLU(),
                    nn.Linear(channels_list[0] * 4, total_params)
                )

        if use_aug_cond:
            self.aug_mlp = nn.Sequential(
                nn.Linear(7, channels_list[0]), nn.SiLU(),
                nn.Linear(channels_list[0], channels_list[0])
            )

    def forward(self, x, t=None, sigma=None, class_idx=None, aug=None):
        b, c, h, w = x.shape
        n_layers = len(self.channels_list)

        if self.coordconv_per_layer[0]:
            grid = get_coordconv_grid(b, h, w, x.device)
            x_in = torch.cat([x, grid], dim=1)
        else:
            x_in = x
            
        h_feat = self.init_conv(x_in)

        if self.embed_timesteps and t is not None:
            h_feat = h_feat + self.time_emb(t)

        if self.use_aug_cond and aug is not None:
            aug_emb = self.aug_mlp(aug).unsqueeze(-1).unsqueeze(-1)
            h_feat = h_feat + aug_emb

        adagn_params_list = None
        if self.use_adagn:
            adagn_flat = None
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

            if adagn_flat is not None:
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

        skips = []
        adagn_idx = 0
        cur_h, cur_w = h, w
        for i in range(n_layers):
            if i > 0 and self.coordconv_per_layer[i]:
                grid = get_coordconv_grid(b, cur_h, cur_w, h_feat.device)
                h_feat = torch.cat([h_feat, grid], dim=1)
            
            h_feat = self.enc_resblocks[i*2](h_feat, adagn_params_list[adagn_idx] if adagn_params_list else None)
            adagn_idx += 1
            h_feat = self.enc_resblocks[i*2+1](h_feat, adagn_params_list[adagn_idx] if adagn_params_list else None)
            adagn_idx += 1
            
            if self.enc_attns[i] is not None:
                h_feat = self.enc_attns[i](h_feat)
                
            if i < n_layers - 1:
                skips.append(h_feat)
                h_feat = self.down_convs[i](h_feat)
                cur_h, cur_w = cur_h // 2, cur_w // 2

        h_feat = self.bneck_res1(h_feat, adagn_params_list[adagn_idx] if adagn_params_list else None)
        adagn_idx += 1
        h_feat = self.bneck_res2(h_feat, adagn_params_list[adagn_idx] if adagn_params_list else None)
        adagn_idx += 1

        for i in range(n_layers - 1):
            h_feat = self.up_convs[i](h_feat)
            skip = skips[-(i+1)]
            if h_feat.shape[2:] != skip.shape[2:]:
                h_feat = F.interpolate(h_feat, size=skip.shape[2:], mode='nearest')
            h_feat = torch.cat([h_feat, skip], dim=1)
            
            h_feat = self.dec_resblocks[i*2](h_feat, adagn_params_list[adagn_idx] if adagn_params_list else None)
            adagn_idx += 1
            h_feat = self.dec_resblocks[i*2+1](h_feat, adagn_params_list[adagn_idx] if adagn_params_list else None)
            adagn_idx += 1
            
            if self.dec_attns[i] is not None:
                h_feat = self.dec_attns[i](h_feat)

        h_feat = self.final_proj(h_feat)
        return self.final_conv(h_feat)

# --- Batch Augmentation ---
class BatchAugmenter:
    def __init__(self, cfg):
        self.cfg = cfg

    def _apply_affine(self, x, theta, pad_mode):
        B, C, H, W = x.shape
        P = max(H, W)
        if pad_mode == 'zeros':
            x_pad = F.pad(x, (P, P, P, P), mode='constant', value=0)
        else:
            x_pad = F.pad(x, (P, P, P, P), mode=pad_mode)
        H_pad, W_pad = H + 2*P, W + 2*P
        grid = F.affine_grid(theta, (B, C, H_pad, W_pad), align_corners=False)
        x_trans = F.grid_sample(x_pad, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
        return x_trans[:, :, P:P+H, P:P+W]

    def __call__(self, x):
        B, C, H, W = x.shape
        aug = torch.zeros(B, 7, device=x.device)
        enabled_augs = []
        if self.cfg.get('zoom_prob', 0) > 0: enabled_augs.append('zoom')
        if self.cfg.get('rot_prob', 0) > 0: enabled_augs.append('rot')
        if self.cfg.get('offset_prob', 0) > 0: enabled_augs.append('offset')
        if self.cfg.get('color_prob', 0) > 0 and C == 3: enabled_augs.append('color')
        if self.cfg.get('hflip_prob', 0) > 0: enabled_augs.append('hflip')
        if self.cfg.get('vflip_prob', 0) > 0: enabled_augs.append('vflip')
        
        if not enabled_augs:
            return x, aug

        zoom_pad = self.cfg.get('zoom_pad', 'zeros')
        rot_pad = self.cfg.get('rot_pad', 'zeros')
        offset_pad = self.cfg.get('offset_pad', 'zeros')
        max_prob = max(self.cfg.get(f'{aug_name}_prob', 0) for aug_name in enabled_augs)
        shared_mask = torch.rand(B, device=x.device) < max_prob

        if 'zoom' in enabled_augs:
            zoom = 1.0 - torch.rand(B, device=x.device) * self.cfg.get('zoom_max', 0.2)
            zoom = torch.where(shared_mask, zoom, torch.ones_like(zoom))
            aug[:, 0] = zoom - 1.0
            for i in range(B):
                if shared_mask[i] and zoom[i] < 1.0:
                    theta = torch.tensor([[zoom[i], 0, 0], [0, zoom[i], 0]], device=x.device, dtype=torch.float32).unsqueeze(0)
                    x[i:i+1] = self._apply_affine(x[i:i+1], theta, zoom_pad)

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
                    x[i:i+1] = self._apply_affine(x[i:i+1], theta, rot_pad)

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
                    if self.cfg.get('offset_wrap', False) and offset_pad == 'circular':
                        shift_x = int(off_x[i].item() * W)
                        shift_y = int(off_y[i].item() * H)
                        x[i] = torch.roll(x[i], shifts=(shift_y, shift_x), dims=(1, 2))
                    else:
                        theta = torch.tensor([[1, 0, off_x[i]], [0, 1, off_y[i]]], device=x.device, dtype=torch.float32).unsqueeze(0)
                        x[i:i+1] = self._apply_affine(x[i:i+1], theta, offset_pad)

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

    return x.clamp(-1, 1)

@torch.no_grad()
def solve_ode_ar(model, frames_to_gen, context_frames, ar_frames_per_step, steps, H, W, channels_per_frame,
                 solver="Euler", stoch=0.0, df_inf_sigma=0.0, callback=None,
                 class_idx=None, cfg_scale=1.0, uncond_class_idx=None, aug=None, device='cpu'):
    B = 1
    buffer = torch.zeros(B, frames_to_gen, channels_per_frame, H, W, device=device)
    use_cfg = cfg_scale > 1.0 and uncond_class_idx is not None and model.num_classes > 1
    k = 0

    while k < frames_to_gen:
        remaining = frames_to_gen - k
        current_ar_frames = min(ar_frames_per_step, remaining)

        ctx_start = max(0, k - context_frames)
        ctx_len = k - ctx_start
        if ctx_len > 0:
            x_ctx = buffer[:, ctx_start:k].reshape(B, -1, H, W)
        else:
            x_ctx = torch.zeros(B, 0, H, W, device=device)

        total_ctx_needed = context_frames
        if ctx_len < total_ctx_needed:
            pad = torch.zeros(B, (total_ctx_needed - ctx_len) * channels_per_frame, H, W, device=device)
            x_ctx = torch.cat([pad, x_ctx], dim=1)

        if df_inf_sigma > 0.0:
            noise_ctx = torch.randn_like(x_ctx)
            x_ctx_noisy = x_ctx + df_inf_sigma * noise_ctx
        else:
            x_ctx_noisy = x_ctx

        sigma_ctx = torch.full((B, total_ctx_needed), df_inf_sigma, device=device)

        x_t_actual = torch.randn(B, current_ar_frames * channels_per_frame, H, W, device=device)
        if current_ar_frames < ar_frames_per_step:
            pad_frames = ar_frames_per_step - current_ar_frames
            x_t_pad = torch.randn(B, pad_frames * channels_per_frame, H, W, device=device)
            x_t_full = torch.cat([x_t_actual, x_t_pad], dim=1)
        else:
            x_t_full = x_t_actual

        def get_v(x_t_in, t):
            x_in = torch.cat([x_ctx_noisy, x_t_in], dim=1)
            sigma_target = torch.full((B, ar_frames_per_step), t, device=device)
            sigma = torch.cat([sigma_ctx, sigma_target], dim=1)

            if sigma.shape[1] < model.frames:
                pad_sigma = torch.zeros(B, model.frames - sigma.shape[1], device=device)
                sigma = torch.cat([sigma, pad_sigma], dim=1)
            elif sigma.shape[1] > model.frames:
                sigma = sigma[:, :model.frames]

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

        if solver == "Euler":
            for i in range(steps):
                v = get_v(x_t_full, t)
                x_t_full = x_t_full + v * dt
                if stoch > 0.0 and i < steps - 1:
                    x_t_full = x_t_full + stoch * math.sqrt(abs(dt)) * torch.randn_like(x_t_full)
                t += dt
        elif solver == "Midpoint":
            for i in range(steps):
                v1 = get_v(x_t_full, t)
                x_mid = x_t_full + 0.5 * dt * v1
                v2 = get_v(x_mid, t + 0.5 * dt)
                x_t_full = x_t_full + dt * v2
                if stoch > 0.0 and i < steps - 1:
                    x_t_full = x_t_full + stoch * math.sqrt(abs(dt)) * torch.randn_like(x_t_full)
                t += dt
        elif solver == "Heun":
            for i in range(steps):
                v1 = get_v(x_t_full, t)
                x_pred = x_t_full + dt * v1
                v2 = get_v(x_pred, t + dt)
                x_t_full = x_t_full + 0.5 * dt * (v1 + v2)
                if stoch > 0.0 and i < steps - 1:
                    x_t_full = x_t_full + stoch * math.sqrt(abs(dt)) * torch.randn_like(x_t_full)
                t += dt
        elif solver == "RK4":
            for i in range(steps):
                k1 = get_v(x_t_full, t)
                k2 = get_v(x_t_full + 0.5 * dt * k1, t + 0.5 * dt)
                k3 = get_v(x_t_full + 0.5 * dt * k2, t + 0.5 * dt)
                k4 = get_v(x_t_full + dt * k3, t + dt)
                x_t_full = x_t_full + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
                if stoch > 0.0 and i < steps - 1:
                    x_t_full = x_t_full + stoch * math.sqrt(abs(dt)) * torch.randn_like(x_t_full)
                t += dt

        x_t_final = x_t_full[:, :current_ar_frames * channels_per_frame]
        x_t_frames = x_t_final.view(B, current_ar_frames, channels_per_frame, H, W)
        for j in range(current_ar_frames):
            buffer[:, k + j] = x_t_frames[:, j].clamp(-1, 1)

        k += current_ar_frames
        if callback:
            callback(k - 1, buffer.clone())

    return buffer.clamp(-1, 1)