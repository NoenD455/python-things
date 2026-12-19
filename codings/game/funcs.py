import os
import re
import csv as _csv
import json
import math
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

# ---------- Console logging ----------
def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

# ---------- Utilities ----------
def ensure_rgb(img):
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    elif img.shape[-1] == 4:
        img = img[..., :3]
    if img.dtype != np.uint8:
        if img.max() <= 1.0:
            img = (img * 255).clip(0, 255).astype(np.uint8)
        else:
            img = img.clip(0, 255).astype(np.uint8)
    return img

def to_vae_size(img, size):
    img = ensure_rgb(img)
    h, w = img.shape[:2]
    if h == size and w == size:
        return img
    resample = Image.LANCZOS if h > size else Image.BILINEAR
    return np.array(Image.fromarray(img).resize((size, size), resample))

def make_coord_grid(B, H, W, device):
    y = torch.linspace(-1, 1, H, device=device)
    x = torch.linspace(-1, 1, W, device=device)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    return torch.stack([xx, yy], dim=0).unsqueeze(0).expand(B, -1, -1, -1)

def parse_keys(keys_raw):
    if isinstance(keys_raw, (list, tuple)):
        out = set()
        for k in keys_raw:
            s = str(k).strip().strip("'\"")
            if s: out.add(s)
        return out
    if isinstance(keys_raw, str):
        s = keys_raw.strip().strip("[]")
        out = set()
        for p in re.split(r'[|,;]+|\s+', s):
            p = p.strip().strip("'\"")
            if p: out.add(p)
        return out
    return set()

def parse_mouse(value, dy_value=None, has_dy=False):
    if has_dy:
        try: return float(value or 0), float(dy_value or 0)
        except (TypeError, ValueError): return 0.0, 0.0
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        try: return float(value[0]), float(value[1])
        except (TypeError, ValueError): return 0.0, 0.0
    if isinstance(value, str):
        parts = [p for p in re.split(r'[|,;]+|\s+', value.strip()) if p]
        if len(parts) >= 2:
            try: return float(parts[0]), float(parts[1])
            except ValueError: return 0.0, 0.0
        if len(parts) == 1:
            try: return float(parts[0]), 0.0
            except ValueError: return 0.0, 0.0
        return 0.0, 0.0
    try: return float(value or 0), 0.0
    except (TypeError, ValueError): return 0.0, 0.0

KEY_CHOICES = (
    [""] + list("abcdefghijklmnopqrstuvwxyz") + list("0123456789") +
    ['Up', 'Down', 'Left', 'Right', 'space', 'Return', 'Tab', 'Escape',
     'Shift_L', 'Shift_R', 'Control_L', 'Control_R', 'Alt_L', 'Alt_R',
     'comma', 'period', 'slash', 'semicolon', 'apostrophe',
     'bracketleft', 'bracketright', 'minus', 'equal', 'backslash', 'grave',
     'F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8', 'F9', 'F10', 'F11', 'F12']
)

# ---------- Flow Matching Helpers ----------
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    def forward(self, t):
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t.unsqueeze(-1) * emb.unsqueeze(0)
        return torch.cat([emb.sin(), emb.cos()], dim=-1)

class ResConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(min(8, in_channels), in_channels), nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(min(8, out_channels), out_channels), nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
        )
        self.skip = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
    def forward(self, x):
        return self.skip(x) + self.net(x)

# ---------- Spatial VAE ----------
class SpatialVAE(nn.Module):
    def __init__(self, in_channels=3, base_channels=32, latent_channels=4,
                 latent_size=8, img_size=64, use_coordconv=False):
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.latent_channels = latent_channels
        self.latent_size = latent_size
        self.img_size = img_size
        self.use_coordconv = use_coordconv

        assert img_size % latent_size == 0
        self.down_factor = img_size // latent_size
        self.num_down = int(math.log2(self.down_factor))

        enc_in = in_channels + (2 if use_coordconv else 0)
        enc_layers = [nn.Conv2d(enc_in, base_channels, 3, padding=1), nn.SiLU()]
        ch = base_channels
        for i in range(self.num_down):
            next_ch = min(base_channels * (2 ** (i + 1)), 256)
            enc_layers.extend([nn.Conv2d(ch, next_ch, 3, stride=2, padding=1), nn.SiLU()])
            ch = next_ch
        enc_layers.append(nn.Conv2d(ch, latent_channels, 1))
        self.encoder = nn.Sequential(*enc_layers)

        dec_layers = [nn.Conv2d(latent_channels, ch, 1), nn.SiLU()]
        for i in range(self.num_down - 1, -1, -1):
            next_ch = min(base_channels * (2 ** i), 256) if i > 0 else base_channels
            dec_layers.extend([nn.ConvTranspose2d(ch, next_ch, 4, stride=2, padding=1), nn.SiLU()])
            ch = next_ch
        dec_layers.extend([nn.Conv2d(ch, in_channels, 3, padding=1), nn.Sigmoid()])
        self.decoder = nn.Sequential(*dec_layers)

    def encode(self, x):
        if self.use_coordconv:
            B, _, H, W = x.shape
            x = torch.cat([x, make_coord_grid(B, H, W, x.device)], dim=1)
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z

    def get_config(self):
        return {k: getattr(self, k) for k in
                ['in_channels', 'base_channels', 'latent_channels',
                 'latent_size', 'img_size', 'use_coordconv']}

# ---------- World Model ----------
class ResConvFlowModel(nn.Module):
    def __init__(self, latent_channels, latent_size, action_dim, num_context=4,
                 hidden_channels=64, num_blocks=6, cfg_dropout=0.1, use_coordconv=False):
        super().__init__()
        self.latent_channels = latent_channels
        self.latent_size = latent_size
        self.action_dim = action_dim
        self.num_context = num_context
        self.hidden_channels = hidden_channels
        self.cfg_dropout = cfg_dropout
        self.use_coordconv = use_coordconv

        coord_ch = 2 if use_coordconv else 0
        input_channels = latent_channels * num_context + latent_channels + action_dim + coord_ch
        self.time_embed = nn.Sequential(
            SinusoidalPosEmb(32), nn.Linear(32, hidden_channels), nn.SiLU(),
            nn.Linear(hidden_channels, hidden_channels))
        self.input_proj = nn.Conv2d(input_channels, hidden_channels, 1)
        self.blocks = nn.ModuleList([ResConvBlock(hidden_channels, hidden_channels)
                                     for _ in range(num_blocks)])
        self.output_proj = nn.Sequential(
            nn.GroupNorm(min(8, hidden_channels), hidden_channels), nn.SiLU(),
            nn.Conv2d(hidden_channels, latent_channels, 1))

    def forward(self, z_noisy, t, z_context, action, force_uncond=False, context_noise_level=0.0):
        B, _, H, W = z_noisy.shape
        if context_noise_level > 0.0:
            z_context = z_context + context_noise_level * torch.randn_like(z_context)
        z_context_flat = z_context.reshape(B, -1, H, W)
        if self.training and not force_uncond:
            mask = torch.rand(B, device=z_noisy.device) < self.cfg_dropout
            action = action.clone()
            action[mask] = 0.0
        if force_uncond:
            action = torch.zeros_like(action)
        x = torch.cat([z_context_flat, z_noisy,
                       action.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)], dim=1)
        if self.use_coordconv:
            x = torch.cat([x, make_coord_grid(B, H, W, x.device)], dim=1)
        t_emb = self.time_embed(t).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)
        h = self.input_proj(x) + t_emb
        for block in self.blocks:
            h = block(h)
        return self.output_proj(h)

    def get_config(self):
        return {k: getattr(self, k) for k in
                ['latent_channels', 'latent_size', 'action_dim', 'num_context',
                 'hidden_channels', 'cfg_dropout', 'use_coordconv']}

# ---------- Loaded Game ----------
class LoadedGame:
    def __init__(self, source_path, meta_path, source_type, img_size,
                 img_key=None, mdx_key=None, mdy_key=None, keys_key=None,
                 start_frame=0, end_frame=None, stride=1):
        self.source_path = source_path
        self.meta_path = meta_path
        self.source_type = source_type
        self.name = os.path.basename(source_path)
        self.img_size = img_size

        self.img_key = img_key
        self.mdx_key = mdx_key
        self.mdy_key = mdy_key
        self.keys_key = keys_key

        self.start_frame = int(start_frame)
        self.end_frame = None if end_frame is None else int(end_frame)
        self.stride = max(1, int(stride))

        self.fps = 30.0
        self.total_raw_frames = 0
        self.resized_frames = []
        self.raw_actions = []
        self.button_names = []
        self.has_mouse = False

        self._frames_data = []
        self._actions_data = []
        self.current_idx = 0

        self._load_raw()
        self._rebuild()

    @property
    def frames_data(self): return self._frames_data
    @property
    def actions_data(self): return self._actions_data
    @property
    def action_dim(self): return (2 if self.has_mouse else 0) + len(self.button_names)
    @property
    def end_frame_effective(self):
        return self.total_raw_frames if self.end_frame is None else min(self.end_frame, self.total_raw_frames)

    def _load_raw(self):
        if self.source_type == 'video':
            try:
                import cv2
            except ImportError:
                raise RuntimeError("OpenCV not installed. pip install opencv-python")
            cap = cv2.VideoCapture(self.source_path)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open video: {self.source_path}")
            self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            if self.fps <= 0: self.fps = 30.0
            while True:
                ok, bgr = cap.read()
                if not ok: break
                self.total_raw_frames += 1
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                interp = cv2.INTER_AREA if h > self.img_size else cv2.INTER_LINEAR
                self.resized_frames.append(cv2.resize(rgb, (self.img_size, self.img_size), interpolation=interp))
            cap.release()
            if self.total_raw_frames == 0:
                raise RuntimeError("Video contained no readable frames.")
            log(f"[{self.name}] video: {self.total_raw_frames} frames @ {self.fps:.1f} fps")

            n = self.total_raw_frames
            self.raw_actions = [{'mouse': (0.0, 0.0), 'keys': set()} for _ in range(n)]
            rows = []
            with open(self.meta_path, newline='', encoding='utf-8') as f:
                reader = _csv.DictReader(f)
                if 'timestamp' not in (reader.fieldnames or []):
                    raise RuntimeError("CSV missing 'timestamp' column.")
                for row in reader:
                    try:
                        ts = float(row['timestamp'])
                    except (KeyError, ValueError, TypeError):
                        continue
                    rows.append((ts, parse_keys(row.get('buttonspressed', ''))))
            all_names = set()
            for _, names in rows: all_names |= names
            self.button_names = sorted(all_names)
            for ts, names in rows:
                if not names: continue
                fi = int(round(ts * self.fps))
                if 0 <= fi < n:
                    self.raw_actions[fi]['keys'] |= names
            log(f"[{self.name}] csv: {len(rows)} events, buttons={self.button_names}")

        else:  # folder_json or folder_csv
            folder = self.source_path
            exts = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}
            img_map = {f: os.path.join(folder, f) for f in os.listdir(folder)
                       if os.path.splitext(f)[1].lower() in exts}
            log(f"[{self.name}] folder: {len(img_map)} images found, reading metadata...")

            entries = []
            if self.source_type == 'folder_json':
                with open(self.meta_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                for item in data:
                    dx, dy = parse_mouse(item.get(self.mdx_key, 0),
                                         item.get(self.mdy_key, 0) if self.mdy_key else None,
                                         bool(self.mdy_key))
                    entries.append((item.get(self.img_key), dx, dy,
                                    parse_keys(item.get(self.keys_key, []))))
            else:
                with open(self.meta_path, 'r', encoding='utf-8') as f:
                    reader = _csv.DictReader(f)
                    log(f"[{self.name}] csv columns: {reader.fieldnames}")
                    for row in reader:
                        dx, dy = parse_mouse(row.get(self.mdx_key, 0),
                                             row.get(self.mdy_key, 0) if self.mdy_key else None,
                                             bool(self.mdy_key))
                        entries.append((row.get(self.img_key), dx, dy,
                                        parse_keys(row.get(self.keys_key, ''))))

            all_keys = set()
            matched = 0
            for img_name, dx, dy, keys in entries:
                if dx != 0 or dy != 0: self.has_mouse = True
                all_keys |= keys
                path = img_map.get(img_name)
                if not path: continue
                try:
                    img = np.array(Image.open(path).convert('RGB'))
                    h, w = img.shape[:2]
                    resample = Image.LANCZOS if h > self.img_size else Image.BILINEAR
                    self.resized_frames.append(np.array(Image.fromarray(img).resize((self.img_size, self.img_size), resample)))
                    self.raw_actions.append({'mouse': (dx, dy), 'keys': keys})
                    matched += 1
                except Exception as e:
                    log(f"[{self.name}] WARN: failed to load {img_name}: {e}")
            self.total_raw_frames = len(self.resized_frames)
            self.button_names = sorted(all_keys)
            if matched == 0:
                raise RuntimeError(f"No images matched metadata (check the '{self.img_key}' column/key).")
            log(f"[{self.name}] matched {matched}/{len(entries)} entries | mouse={self.has_mouse} | buttons={self.button_names}")

    def _rebuild(self):
        n = self.total_raw_frames
        if n == 0:
            self._frames_data = []
            self._actions_data = []
            return
        start = max(0, min(int(self.start_frame), n - 1))
        end = max(start + 1, min(self.end_frame_effective, n))
        stride = max(1, int(self.stride))
        action_dim = (2 if self.has_mouse else 0) + len(self.button_names)

        self._frames_data = []
        self._actions_data = []
        for i in range(start, end, stride):
            combined_keys = set()
            total_mdx = total_mdy = 0.0
            for j in range(i, min(i + stride, end)):
                act = self.raw_actions[j]
                combined_keys |= act['keys']
                total_mdx += act['mouse'][0]
                total_mdy += act['mouse'][1]
            action = np.zeros(action_dim, dtype=np.float32)
            offset = 0
            if self.has_mouse:
                action[0], action[1] = total_mdx, total_mdy
                offset = 2
            for k, name in enumerate(self.button_names):
                if name in combined_keys:
                    action[offset + k] = 1.0
            self._frames_data.append(self.resized_frames[i])
            self._actions_data.append(action)
        self.current_idx = min(self.current_idx, max(0, len(self._frames_data) - 1))
        log(f"[{self.name}] range {start}–{end} stride {stride} → {len(self._frames_data)} frames (action_dim={action_dim})")

    def set_range(self, start_frame, end_frame, stride):
        self.start_frame = max(0, int(start_frame))
        self.end_frame = None if end_frame is None else int(end_frame)
        self.stride = max(1, int(stride))
        self._rebuild()

    def reset(self):
        self.current_idx = 0
        return self.render()

    def render(self):
        if not self._frames_data:
            return np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        return self._frames_data[self.current_idx]

    def status_text(self):
        if not self._frames_data: return "(no frames)"
        idx, n = self.current_idx, len(self._frames_data)
        off = 2 if self.has_mouse else 0
        pressed = [self.button_names[i] for i, v in enumerate(self._actions_data[idx][off:]) if v > 0.5]
        pstr = "|".join(pressed) if pressed else "-"
        mstr = ""
        if self.has_mouse:
            mstr = f"  mouse=({self._actions_data[idx][0]:.0f},{self._actions_data[idx][1]:.0f})"
        return f"Frame {idx}/{n - 1}   [{pstr}]{mstr}"

# ---------- Flow Dataset ----------
class FlowDataset(torch.utils.data.Dataset):
    def __init__(self, latents, actions, num_context=4, segment_starts=None):
        self.latents = latents
        self.actions = actions
        self.num_context = num_context
        if segment_starts is None: segment_starts = [0]
        if 0 not in segment_starts: segment_starts = [0] + list(segment_starts)
        self.valid_indices = []
        boundaries = list(segment_starts) + [len(latents)]
        for i in range(len(boundaries) - 1):
            for idx in range(boundaries[i] + num_context, boundaries[i + 1]):
                self.valid_indices.append(idx)

    def __len__(self): return len(self.valid_indices)

    def __getitem__(self, i):
        idx = self.valid_indices[i]
        return (self.latents[idx - self.num_context:idx],
                self.actions[idx - 1], self.latents[idx])

# ---------- ODE Solvers ----------
def _model_vel(model, z, t_tensor, z_context, action, cfg_scale, device, context_noise):
    if cfg_scale > 1.0:
        v_cond = model(z, t_tensor, z_context, action, force_uncond=False, context_noise_level=context_noise)
        v_uncond = model(z, t_tensor, z_context, action, force_uncond=True, context_noise_level=context_noise)
        return v_uncond + cfg_scale * (v_cond - v_uncond)
    return model(z, t_tensor, z_context, action, force_uncond=False, context_noise_level=context_noise)

def euler_solver(model, z_init, z_context, action, num_steps, cfg_scale, device, context_noise=0.0):
    z = z_init.clone()
    dt = 1.0 / num_steps
    for i in range(num_steps):
        t = torch.full((z.shape[0],), 1.0 - i * dt, device=device)
        z = z - _model_vel(model, z, t, z_context, action, cfg_scale, device, context_noise) * dt
    return z

def heun_solver(model, z_init, z_context, action, num_steps, cfg_scale, device, context_noise=0.0):
    z = z_init.clone()
    dt = 1.0 / num_steps
    for i in range(num_steps):
        t = 1.0 - i * dt
        t1 = torch.full((z.shape[0],), t, device=device)
        v1 = _model_vel(model, z, t1, z_context, action, cfg_scale, device, context_noise)
        z_pred = z - v1 * dt
        t2 = torch.full((z.shape[0],), t - dt, device=device)
        v2 = _model_vel(model, z_pred, t2, z_context, action, cfg_scale, device, context_noise)
        z = z - 0.5 * (v1 + v2) * dt
    return z

def midpoint_solver(model, z_init, z_context, action, num_steps, cfg_scale, device, context_noise=0.0):
    z = z_init.clone()
    dt = 1.0 / num_steps
    for i in range(num_steps):
        t = 1.0 - i * dt
        t1 = torch.full((z.shape[0],), t, device=device)
        v1 = _model_vel(model, z, t1, z_context, action, cfg_scale, device, context_noise)
        z_mid = z - 0.5 * v1 * dt
        t2 = torch.full((z.shape[0],), t - 0.5 * dt, device=device)
        v2 = _model_vel(model, z_mid, t2, z_context, action, cfg_scale, device, context_noise)
        z = z - v2 * dt
    return z
