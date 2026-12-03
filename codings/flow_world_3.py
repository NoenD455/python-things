import os
import csv as _csv
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageTk
import threading
import queue
import random
import math

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import onnx
    import onnxruntime as ort
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False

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
    """Create normalized coordinate grid [-1, 1] as (B, 2, H, W)."""
    y = torch.linspace(-1, 1, H, device=device)
    x = torch.linspace(-1, 1, W, device=device)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    grid = torch.stack([xx, yy], dim=0).unsqueeze(0).expand(B, -1, -1, -1)
    return grid

KEY_CHOICES = (
    [""] +
    list("abcdefghijklmnopqrstuvwxyz") +
    list("0123456789") +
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
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t.unsqueeze(-1) * emb.unsqueeze(0)
        emb = torch.cat([emb.sin(), emb.cos()], dim=-1)
        return emb

class ResConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(min(8, in_channels), in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(min(8, out_channels), out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
        )
        self.skip = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
    
    def forward(self, x):
        return self.skip(x) + self.net(x)

# ---------- Spatial VAE ----------
class SpatialVAE(nn.Module):
    def __init__(self, in_channels=3, base_channels=32, 
                 latent_channels=4, latent_size=8, img_size=64,
                 use_coordconv=False):
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.latent_channels = latent_channels
        self.latent_size = latent_size
        self.img_size = img_size
        self.use_coordconv = use_coordconv
        
        assert img_size % latent_size == 0, f"img_size {img_size} must be divisible by latent_size {latent_size}"
        self.down_factor = img_size // latent_size
        self.num_down = int(math.log2(self.down_factor))
        assert 2 ** self.num_down == self.down_factor, "down_factor must be power of 2"
        
        enc_in = in_channels + (2 if use_coordconv else 0)
        enc_layers = [nn.Conv2d(enc_in, base_channels, 3, padding=1), nn.SiLU()]
        ch = base_channels
        for i in range(self.num_down):
            next_ch = min(base_channels * (2 ** (i + 1)), 256)
            enc_layers.extend([
                nn.Conv2d(ch, next_ch, 3, stride=2, padding=1),
                nn.SiLU(),
            ])
            ch = next_ch
        enc_layers.append(nn.Conv2d(ch, latent_channels, 1))
        self.encoder = nn.Sequential(*enc_layers)
        
        dec_layers = [nn.Conv2d(latent_channels, ch, 1), nn.SiLU()]
        for i in range(self.num_down - 1, -1, -1):
            next_ch = min(base_channels * (2 ** i), 256) if i > 0 else base_channels
            dec_layers.extend([
                nn.ConvTranspose2d(ch, next_ch, 4, stride=2, padding=1),
                nn.SiLU(),
            ])
            ch = next_ch
        dec_layers.append(nn.Conv2d(ch, in_channels, 3, padding=1))
        dec_layers.append(nn.Sigmoid())
        self.decoder = nn.Sequential(*dec_layers)
    
    def encode(self, x):
        if self.use_coordconv:
            B, _, H, W = x.shape
            coords = make_coord_grid(B, H, W, x.device)
            x = torch.cat([x, coords], dim=1)
        return self.encoder(x)
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z
    
    def get_config(self):
        return {
            'in_channels': self.in_channels,
            'base_channels': self.base_channels,
            'latent_channels': self.latent_channels,
            'latent_size': self.latent_size,
            'img_size': self.img_size,
            'use_coordconv': self.use_coordconv,
        }

# ---------- ONNX Wrappers ----------
class ONNXVAEWrapper:
    """Wraps an ONNX VAE model for inference."""
    def __init__(self, encode_path, decode_path, config, device):
        self.config = config
        self.device = device
        self.latent_channels = config['latent_channels']
        self.latent_size = config['latent_size']
        self.img_size = config['img_size']
        self.use_coordconv = config.get('use_coordconv', False)
        
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if device.type == 'cuda' else ['CPUExecutionProvider']
        self.encode_session = ort.InferenceSession(encode_path, providers=providers)
        self.decode_session = ort.InferenceSession(decode_path, providers=providers)
        
        self.encode_input_name = self.encode_session.get_inputs()[0].name
        self.decode_input_name = self.decode_session.get_inputs()[0].name
    
    def encode(self, x):
        x_np = x.detach().cpu().numpy()
        result = self.encode_session.run(None, {self.encode_input_name: x_np})
        return torch.from_numpy(result[0]).to(self.device)
    
    def decode(self, z):
        z_np = z.detach().cpu().numpy()
        result = self.decode_session.run(None, {self.decode_input_name: z_np})
        return torch.from_numpy(result[0]).to(self.device)
    
    def eval(self):
        pass
    
    def to(self, device):
        self.device = device
        return self

class ONNXWMWrapper:
    """Wraps an ONNX WM model for inference."""
    def __init__(self, onnx_path, config, device):
        self.config = config
        self.device = device
        self.latent_channels = config['latent_channels']
        self.latent_size = config['latent_size']
        self.action_dim = config['action_dim']
        self.num_context = config['num_context']
        self.use_coordconv = config.get('use_coordconv', False)
        
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if device.type == 'cuda' else ['CPUExecutionProvider']
        self.session = ort.InferenceSession(onnx_path, providers=providers)
        
        self.input_names = [inp.name for inp in self.session.get_inputs()]
    
    def forward(self, z_noisy, t, z_context, action, force_uncond=False, context_noise_level=0.0):
        if force_uncond:
            action = torch.zeros_like(action)
        
        if context_noise_level > 0.0:
            z_context = z_context + context_noise_level * torch.randn_like(z_context)
        
        B = z_noisy.shape[0]
        H, W = z_noisy.shape[2], z_noisy.shape[3]
        z_context_flat = z_context.reshape(B, -1, H, W)
        
        action_spatial = action.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)
        x = torch.cat([z_context_flat, z_noisy, action_spatial], dim=1)
        
        if self.use_coordconv:
            coords = make_coord_grid(B, H, W, x.device)
            x = torch.cat([x, coords], dim=1)
        
        x_np = x.detach().cpu().numpy()
        t_np = t.detach().cpu().numpy()
        
        feed = {self.input_names[0]: x_np, self.input_names[1]: t_np}
        result = self.session.run(None, feed)
        return torch.from_numpy(result[0]).to(self.device)
    
    def eval(self):
        pass
    
    def to(self, device):
        self.device = device
        return self
    
    @property
    def blocks(self):
        return []

# ---------- Residual Isotropic ConvNet World Model ----------
class ResConvFlowModel(nn.Module):
    def __init__(self, latent_channels, latent_size, action_dim, 
                 num_context=4, hidden_channels=64, num_blocks=6, cfg_dropout=0.1,
                 use_coordconv=False):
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
            SinusoidalPosEmb(32),
            nn.Linear(32, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, hidden_channels),
        )
        
        self.input_proj = nn.Conv2d(input_channels, hidden_channels, 1)
        
        self.blocks = nn.ModuleList([
            ResConvBlock(hidden_channels, hidden_channels)
            for _ in range(num_blocks)
        ])
        
        self.output_proj = nn.Sequential(
            nn.GroupNorm(min(8, hidden_channels), hidden_channels),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, latent_channels, 1),
        )
    
    def forward(self, z_noisy, t, z_context, action, force_uncond=False, context_noise_level=0.0):
        B = z_noisy.shape[0]
        H, W = z_noisy.shape[2], z_noisy.shape[3]
        
        if context_noise_level > 0.0:
            z_context = z_context + context_noise_level * torch.randn_like(z_context)
        
        z_context_flat = z_context.reshape(B, -1, H, W)
        
        if self.training and not force_uncond:
            mask = torch.rand(B, device=z_noisy.device) < self.cfg_dropout
            action = action.clone()
            action[mask] = 0.0
        
        if force_uncond:
            action = torch.zeros_like(action)
        
        action_spatial = action.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)
        
        x = torch.cat([z_context_flat, z_noisy, action_spatial], dim=1)
        
        if self.use_coordconv:
            coords = make_coord_grid(B, H, W, x.device)
            x = torch.cat([x, coords], dim=1)
        
        t_emb = self.time_embed(t).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)
        
        h = self.input_proj(x) + t_emb
        
        for block in self.blocks:
            h = block(h)
        
        v = self.output_proj(h)
        
        return v
    
    def get_config(self):
        return {
            'latent_channels': self.latent_channels,
            'latent_size': self.latent_size,
            'action_dim': self.action_dim,
            'num_context': self.num_context,
            'hidden_channels': self.hidden_channels,
            'cfg_dropout': self.cfg_dropout,
            'use_coordconv': self.use_coordconv,
        }

# ---------- Loaded Video ----------
class LoadedVideo:
    def __init__(self, video_path, csv_path, img_size=64):
        self.video_path = video_path
        self.csv_path = csv_path
        self.img_size = img_size
        self.name = os.path.basename(video_path)
        self.fps = 30.0
        self.total_raw_frames_count = 0
        self.resized_frames = []
        self.raw_per_frame_buttons = []
        self.button_names = []
        self.start_frame = 0
        self.end_frame = None
        self.stride = 1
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
    def action_dim(self): return len(self.button_names)
    @property
    def total_raw_frames(self): return self.total_raw_frames_count
    @property
    def end_frame_effective(self):
        if self.end_frame is None:
            return self.total_raw_frames_count
        return min(self.end_frame, self.total_raw_frames_count)

    def _load_raw(self):
        self.total_raw_frames_count = 0
        self.resized_frames = []
        
        if cv2 is not None:
            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open video: {self.video_path}")
            self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            if self.fps <= 0:
                self.fps = 30.0
            
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                self.total_raw_frames_count += 1
                
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                if h == self.img_size and w == self.img_size:
                    self.resized_frames.append(rgb)
                else:
                    interp = cv2.INTER_AREA if h > self.img_size else cv2.INTER_LINEAR
                    self.resized_frames.append(
                        cv2.resize(rgb, (self.img_size, self.img_size), interpolation=interp))
            cap.release()
            
        if self.total_raw_frames_count == 0:
            try:
                pil = Image.open(self.video_path)
                while True:
                    rgb = np.array(pil.convert('RGB'))
                    self.total_raw_frames_count += 1
                    h, w = rgb.shape[:2]
                    if h == self.img_size and w == self.img_size:
                        self.resized_frames.append(rgb)
                    else:
                        resample = Image.LANCZOS if h > self.img_size else Image.BILINEAR
                        self.resized_frames.append(
                            np.array(Image.fromarray(rgb).resize((self.img_size, self.img_size), resample)))
                    pil.seek(pil.tell() + 1)
            except EOFError:
                pass
            except Exception:
                pass
                
        if self.total_raw_frames_count == 0:
            raise RuntimeError("Video contained no readable frames.")
            
        rows = []
        with open(self.csv_path, newline='', encoding='utf-8') as f:
            reader = _csv.DictReader(f)
            fields = reader.fieldnames or []
            if 'timestamp' not in fields:
                raise RuntimeError("CSV missing 'timestamp' column.")
            for row in reader:
                try:
                    ts = float(row['timestamp'])
                except (KeyError, ValueError, TypeError):
                    continue
                names_str = (row.get('buttonspressed') or '').strip()
                names = set()
                if names_str:
                    for n in names_str.split('|'):
                        n = n.strip()
                        if n:
                            names.add(n)
                rows.append((ts, names))
                
        all_names = set()
        for _, names in rows:
            all_names |= names
        self.button_names = sorted(all_names)
        
        n = self.total_raw_frames_count
        self.raw_per_frame_buttons = [set() for _ in range(n)]
        for ts, names in rows:
            if not names:
                continue
            fi = int(round(ts * self.fps))
            if 0 <= fi < n:
                self.raw_per_frame_buttons[fi] |= names

    def _rebuild(self):
        n = self.total_raw_frames_count
        if n == 0:
            self._frames_data = []
            self._actions_data = []
            return
        start = max(0, min(int(self.start_frame), n - 1))
        end = max(start + 1, min(self.end_frame_effective, n))
        stride = max(1, int(self.stride))
        self._frames_data = []
        self._actions_data = []
        for i in range(start, end, stride):
            combined = set()
            for j in range(i, min(i + stride, end)):
                combined |= self.raw_per_frame_buttons[j]
            action = np.zeros(self.action_dim, dtype=np.float32)
            for k, name in enumerate(self.button_names):
                if name in combined:
                    action[k] = 1.0
            self._frames_data.append(self.resized_frames[i])
            self._actions_data.append(action)
        self.current_idx = min(self.current_idx, max(0, len(self._frames_data) - 1))

    def set_range(self, start_frame, end_frame, stride):
        self.start_frame = max(0, int(start_frame))
        self.end_frame = None if end_frame is None else int(end_frame)
        self.stride = max(1, int(stride))
        self._rebuild()

    def reset(self):
        self.current_idx = 0
        return self.render()

    def step(self, action):
        if self._frames_data:
            self.current_idx = min(self.current_idx + 1, len(self._frames_data) - 1)
        return self.render(), 0.0

    def render(self):
        if not self._frames_data:
            return np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        return self._frames_data[self.current_idx]

    def zero_action(self):
        return np.zeros(max(1, self.action_dim), dtype=np.float32)

    def status_text(self):
        if not self._frames_data:
            return "(no frames)"
        idx = self.current_idx
        n = len(self._frames_data)
        t = (self.start_frame + idx * self.stride) / self.fps if self.fps > 0 else 0.0
        pressed = [self.button_names[i] for i, v in enumerate(self._actions_data[idx]) if v > 0.5]
        pstr = "|".join(pressed) if pressed else "-"
        return f"Frame {idx}/{n - 1}   t={t:.2f}s   [{pstr}]"

# ---------- Edit Video Dialog ----------
class EditVideoDialog(tk.Toplevel):
    def __init__(self, parent, video, on_save):
        super().__init__(parent)
        self.title(f"Edit Video — {video.name}")
        self.video = video
        self.on_save = on_save
        self.transient(parent)
        self.grab_set()
        self.resizable(False, False)

        n = video.total_raw_frames
        f = ttk.Frame(self, padding=12)
        f.pack(fill=tk.BOTH, expand=True)
        ttk.Label(f, text=f"Video: {video.name}",
                  font=("", 10, "bold")).grid(row=0, column=0, columnspan=2, sticky=tk.W)
        ttk.Label(f, text=f"Raw frames: {n}   fps: {video.fps:.2f}",
                  foreground="gray").grid(row=1, column=0, columnspan=2,
                                          sticky=tk.W, pady=(0, 10))
        ttk.Label(f, text="Start frame:").grid(row=2, column=0, sticky=tk.W, pady=3)
        self.start_var = tk.IntVar(value=int(video.start_frame))
        ttk.Spinbox(f, from_=0, to=max(0, n - 1), increment=1, width=12,
                    textvariable=self.start_var).grid(row=2, column=1, sticky=tk.W)
        ttk.Label(f, text="End frame (exclusive):").grid(row=3, column=0, sticky=tk.W, pady=3)
        self.end_var = tk.StringVar(value="" if video.end_frame is None else str(video.end_frame))
        ttk.Entry(f, textvariable=self.end_var, width=14).grid(row=3, column=1, sticky=tk.W)
        ttk.Label(f, text="(blank = last frame)", foreground="gray"
                  ).grid(row=3, column=2, sticky=tk.W, padx=6)
        ttk.Label(f, text="Frame stride:").grid(row=4, column=0, sticky=tk.W, pady=3)
        self.stride_var = tk.IntVar(value=int(video.stride))
        ttk.Spinbox(f, from_=1, to=100, increment=1, width=12,
                    textvariable=self.stride_var).grid(row=4, column=1, sticky=tk.W)
        ttk.Label(f, text="(higher = fewer frames, model predicts further ahead)",
                  foreground="gray").grid(row=4, column=2, sticky=tk.W, padx=6)
        ttk.Label(f, text="Buttons:").grid(row=5, column=0, sticky=tk.NW, pady=(10, 3))
        btn_txt = ", ".join(video.button_names) if video.button_names else "(none)"
        ttk.Label(f, text=btn_txt, wraplength=340, justify=tk.LEFT,
                  foreground="gray").grid(row=5, column=1, columnspan=2, sticky=tk.W)
        self.info_var = tk.StringVar()
        ttk.Label(f, textvariable=self.info_var, foreground="#0055aa"
                  ).grid(row=6, column=0, columnspan=3, sticky=tk.W, pady=(10, 0))
        self._update_info()

        for v in (self.start_var, self.stride_var):
            v.trace_add('write', lambda *_: self._update_info())
        self.end_var.trace_add('write', lambda *_: self._update_info())

        btns = ttk.Frame(f)
        btns.grid(row=7, column=0, columnspan=3, pady=(12, 0), sticky=tk.E)
        ttk.Button(btns, text="Cancel", command=self.destroy).pack(side=tk.RIGHT, padx=4)
        ttk.Button(btns, text="Apply", command=self.apply).pack(side=tk.RIGHT, padx=4)

    def _update_info(self):
        n = self.video.total_raw_frames
        try:
            start = int(self.start_var.get())
        except (tk.TclError, ValueError):
            start = 0
        try:
            stride = int(self.stride_var.get())
        except (tk.TclError, ValueError):
            stride = 1
        stride = max(1, stride)
        end_str = self.end_var.get().strip()
        try:
            end = int(end_str) if end_str else n
        except ValueError:
            end = n
        start = max(0, min(start, max(0, n - 1)))
        end = max(start + 1, min(end, n))
        count = max(0, (end - start + stride - 1) // stride)
        self.info_var.set(f"→ {count} processed frames")

    def apply(self):
        try:
            start = int(self.start_var.get())
        except (tk.TclError, ValueError):
            start = 0
        end_str = self.end_var.get().strip()
        if end_str:
            try:
                end = int(end_str)
            except ValueError:
                messagebox.showerror("Invalid end frame",
                                     "End frame must be a number or blank.", parent=self)
                return
        else:
            end = None
        try:
            stride = int(self.stride_var.get())
        except (tk.TclError, ValueError):
            stride = 1
        try:
            self.video.set_range(start, end, stride)
        except Exception as e:
            messagebox.showerror("Error", str(e), parent=self)
            return
        self.on_save()
        self.destroy()

# ---------- Flow Dataset ----------
class FlowDataset(torch.utils.data.Dataset):
    def __init__(self, latents, actions, num_context=4, segment_starts=None):
        self.latents = latents
        self.actions = actions
        self.num_context = num_context
        
        if segment_starts is None:
            segment_starts = [0]
        if 0 not in segment_starts:
            segment_starts = [0] + list(segment_starts)
        
        self.valid_indices = []
        boundaries = list(segment_starts) + [len(latents)]
        
        for i in range(len(boundaries) - 1):
            start = boundaries[i]
            end = boundaries[i + 1]
            for idx in range(start + num_context, end):
                self.valid_indices.append(idx)
    
    def __len__(self):
        return len(self.valid_indices)
    
    def __getitem__(self, i):
        idx = self.valid_indices[i]
        context_start = idx - self.num_context
        z_context = self.latents[context_start:idx]
        action = self.actions[idx - 1]
        z_target = self.latents[idx]
        return z_context, action, z_target

# ---------- ODE Solvers ----------
def euler_solver(model, z_init, z_context, action, num_steps, cfg_scale, device, context_noise=0.0):
    z = z_init.clone()
    dt = 1.0 / num_steps
    
    for i in range(num_steps):
        t = 1.0 - i * dt
        t_tensor = torch.full((z.shape[0],), t, device=device)
        
        if cfg_scale > 1.0:
            v_cond = model(z, t_tensor, z_context, action, force_uncond=False, context_noise_level=context_noise)
            v_uncond = model(z, t_tensor, z_context, action, force_uncond=True, context_noise_level=context_noise)
            v = v_uncond + cfg_scale * (v_cond - v_uncond)
        else:
            v = model(z, t_tensor, z_context, action, force_uncond=False, context_noise_level=context_noise)
        
        z = z - v * dt
    
    return z

def heun_solver(model, z_init, z_context, action, num_steps, cfg_scale, device, context_noise=0.0):
    z = z_init.clone()
    dt = 1.0 / num_steps
    
    for i in range(num_steps):
        t = 1.0 - i * dt
        t_tensor = torch.full((z.shape[0],), t, device=device)
        
        if cfg_scale > 1.0:
            v1_cond = model(z, t_tensor, z_context, action, force_uncond=False, context_noise_level=context_noise)
            v1_uncond = model(z, t_tensor, z_context, action, force_uncond=True, context_noise_level=context_noise)
            v1 = v1_uncond + cfg_scale * (v1_cond - v1_uncond)
        else:
            v1 = model(z, t_tensor, z_context, action, force_uncond=False, context_noise_level=context_noise)
        
        z_pred = z - v1 * dt
        
        t_next = t - dt
        t_next_tensor = torch.full((z.shape[0],), t_next, device=device)
        
        if cfg_scale > 1.0:
            v2_cond = model(z_pred, t_next_tensor, z_context, action, force_uncond=False, context_noise_level=context_noise)
            v2_uncond = model(z_pred, t_next_tensor, z_context, action, force_uncond=True, context_noise_level=context_noise)
            v2 = v2_uncond + cfg_scale * (v2_cond - v2_uncond)
        else:
            v2 = model(z_pred, t_next_tensor, z_context, action, force_uncond=False, context_noise_level=context_noise)
        
        z = z - 0.5 * (v1 + v2) * dt
    
    return z

def midpoint_solver(model, z_init, z_context, action, num_steps, cfg_scale, device, context_noise=0.0):
    z = z_init.clone()
    dt = 1.0 / num_steps
    
    for i in range(num_steps):
        t = 1.0 - i * dt
        t_tensor = torch.full((z.shape[0],), t, device=device)
        
        if cfg_scale > 1.0:
            v1_cond = model(z, t_tensor, z_context, action, force_uncond=False, context_noise_level=context_noise)
            v1_uncond = model(z, t_tensor, z_context, action, force_uncond=True, context_noise_level=context_noise)
            v1 = v1_uncond + cfg_scale * (v1_cond - v1_uncond)
        else:
            v1 = model(z, t_tensor, z_context, action, force_uncond=False, context_noise_level=context_noise)
        
        z_mid = z - 0.5 * v1 * dt
        t_mid = t - 0.5 * dt
        t_mid_tensor = torch.full((z.shape[0],), t_mid, device=device)
        
        if cfg_scale > 1.0:
            v2_cond = model(z_mid, t_mid_tensor, z_context, action, force_uncond=False, context_noise_level=context_noise)
            v2_uncond = model(z_mid, t_mid_tensor, z_context, action, force_uncond=True, context_noise_level=context_noise)
            v2 = v2_uncond + cfg_scale * (v2_cond - v2_uncond)
        else:
            v2 = model(z_mid, t_mid_tensor, z_context, action, force_uncond=False, context_noise_level=context_noise)
        
        z = z - v2 * dt
    
    return z

# ---------- App ----------
class App:
    def __init__(self, root):
        self.root = root
        root.title("Dream — Spatial VAE + Diffusion Forcing World Model")
        root.geometry("1250x1000")
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.img_size = 64
        self.videos = []
        self.current_video_idx = -1
        self.game = None
        self.button_to_key = {}
        self.keys = {}
        self.vae = None
        self.wm = None
        self.z_context_buffer = None
        self.inference_running = False
        self.advance_one_frame = False
        self._playback_running = False
        self.vae_stop_event = None
        self.wm_stop_event = None
        self.vae_queue = None
        self.wm_queue = None
        self.record_photo = None
        self.inference_photo = None
        self.vae_photo = None
        self.wm_photo = None

        self.setup_ui()
        root.bind('<KeyPress>', self.on_key_press)
        root.bind('<KeyRelease>', self.on_key_release)
        self._render_record_view()
        self._update_dataset_info()

    # ========== UI ==========
    def setup_ui(self):
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill=tk.BOTH, expand=True)
        for name, builder in [("Dataset", self.setup_dataset_tab),
                              ("Train VAE", self.setup_vae_tab),
                              ("Train World Model", self.setup_wm_tab),
                              ("Settings", self.setup_settings_tab),
                              ("Inference", self.setup_inference_tab)]:
            tab = ttk.Frame(notebook)
            notebook.add(tab, text=name)
            builder(tab)

    # ---- Dataset tab ----
    def setup_dataset_tab(self, parent):
        frame = ttk.Frame(parent); frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.record_canvas = tk.Canvas(frame, width=512, height=512, bg='black')
        self.record_canvas.pack(side=tk.LEFT, padx=10)
        self.record_canvas.bind('<Button-1>', lambda e: self.record_canvas.focus_set())

        panel = ttk.Frame(frame); panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10)
        ttk.Label(panel, text="Loaded Videos",
                  font=("", 10, "bold")).pack(anchor=tk.W)

        tree_frame = ttk.Frame(panel); tree_frame.pack(fill=tk.BOTH, expand=True, pady=(4, 6))
        cols = ("name", "range", "stride", "frames", "buttons")
        heads = (("name", "Name", 180),
                 ("range", "Range", 160),
                 ("stride", "Stride", 55),
                 ("frames", "Frames", 60),
                 ("buttons", "Buttons", 200))
        self.video_tree = ttk.Treeview(tree_frame, columns=cols, show="headings",
                                       height=12, selectmode="browse")
        for c, t, w in heads:
            self.video_tree.heading(c, text=t)
            self.video_tree.column(c, width=w, anchor="w" if c in ("name", "range", "buttons") else "center",
                                   stretch=False)
        vs = ttk.Scrollbar(tree_frame, orient="vertical", command=self.video_tree.yview)
        self.video_tree.configure(yscrollcommand=vs.set)
        self.video_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vs.pack(side=tk.RIGHT, fill=tk.Y)

        self.video_tree.bind("<<TreeviewSelect>>", self._on_video_tree_select)
        self.video_tree.bind("<Double-1>", lambda e: self.edit_selected_video())

        row = ttk.Frame(panel); row.pack(fill=tk.X, pady=2)
        ttk.Button(row, text="Add Video + CSV…",
                   command=self.add_video).pack(side=tk.LEFT)
        ttk.Button(row, text="Edit Selected",
                   command=self.edit_selected_video).pack(side=tk.LEFT, padx=6)
        ttk.Button(row, text="Remove Selected",
                   command=self.remove_selected_video).pack(side=tk.LEFT)
        ttk.Button(row, text="Clear All",
                   command=self.clear_all_videos).pack(side=tk.LEFT, padx=6)

        ttk.Separator(panel, orient='horizontal').pack(fill=tk.X, pady=8)

        playback = ttk.LabelFrame(panel, text="Playback")
        playback.pack(fill=tk.X, pady=4)
        row = ttk.Frame(playback); row.pack(fill=tk.X, padx=6, pady=4)
        ttk.Button(row, text="Play / Pause",
                   command=self.toggle_playback).pack(side=tk.LEFT)
        ttk.Button(row, text="Reset to Start",
                   command=self.reset_playback).pack(side=tk.LEFT, padx=6)
        self.playback_status = ttk.Label(playback, text="(no video)", foreground="#333",
                                         wraplength=460, justify=tk.LEFT)
        self.playback_status.pack(anchor=tk.W, padx=6, pady=(0, 4))

        ttk.Separator(panel, orient='horizontal').pack(fill=tk.X, pady=8)

        dataset_frame = ttk.LabelFrame(panel, text="Training Dataset (all videos concatenated)")
        dataset_frame.pack(fill=tk.X)
        self.dataset_info = ttk.Label(dataset_frame, text="(no videos loaded)",
                                      wraplength=460, justify=tk.LEFT)
        self.dataset_info.pack(anchor=tk.W, padx=6, pady=6)

    # ---- VAE tab ----
    def setup_vae_tab(self, parent):
        frame = ttk.Frame(parent); frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.vae_canvas = tk.Canvas(frame, width=512, height=256, bg='black')
        self.vae_canvas.pack(pady=10)
        self.vae_progress = ttk.Progressbar(frame, orient=tk.HORIZONTAL, length=400,
                                            mode='determinate')
        self.vae_progress.pack(pady=5)
        self.vae_status = ttk.Label(frame, text="Not initialized")
        self.vae_status.pack(pady=5)
        self.vae_config_label = ttk.Label(frame, text="", foreground="gray")
        self.vae_config_label.pack(pady=2)

        btns = ttk.Frame(frame); btns.pack(pady=5)
        ttk.Button(btns, text="Initialize Weights", command=self.init_vae).pack(side=tk.LEFT, padx=3)
        ttk.Button(btns, text="Start Training", command=self.start_vae_training).pack(side=tk.LEFT, padx=3)
        ttk.Button(btns, text="Stop Training", command=self.stop_vae_training).pack(side=tk.LEFT, padx=3)

        btns2 = ttk.Frame(frame); btns2.pack(pady=2)
        ttk.Button(btns2, text="Save VAE (.pt)", command=self.save_vae).pack(side=tk.LEFT, padx=3)
        ttk.Button(btns2, text="Load VAE (.pt)", command=self.load_vae).pack(side=tk.LEFT, padx=3)
        
        btns3 = ttk.Frame(frame); btns3.pack(pady=2)
        ttk.Button(btns3, text="Export VAE (ONNX)", command=self.export_vae_onnx).pack(side=tk.LEFT, padx=3)
        ttk.Button(btns3, text="Import VAE (ONNX)", command=self.import_vae_onnx).pack(side=tk.LEFT, padx=3)

    # ---- WM tab ----
    def setup_wm_tab(self, parent):
        frame = ttk.Frame(parent); frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.wm_canvas = tk.Canvas(frame, width=512, height=256, bg='black')
        self.wm_canvas.pack(pady=10)
        self.wm_progress = ttk.Progressbar(frame, orient=tk.HORIZONTAL, length=400,
                                           mode='determinate')
        self.wm_progress.pack(pady=5)
        self.wm_status = ttk.Label(frame, text="Not initialized")
        self.wm_status.pack(pady=5)
        self.wm_config_label = ttk.Label(frame, text="", foreground="gray")
        self.wm_config_label.pack(pady=2)

        btns = ttk.Frame(frame); btns.pack(pady=5)
        ttk.Button(btns, text="Initialize Weights", command=self.init_wm).pack(side=tk.LEFT, padx=3)
        ttk.Button(btns, text="Start Training", command=self.start_wm_training).pack(side=tk.LEFT, padx=3)
        ttk.Button(btns, text="Stop Training", command=self.stop_wm_training).pack(side=tk.LEFT, padx=3)

        btns2 = ttk.Frame(frame); btns2.pack(pady=2)
        ttk.Button(btns2, text="Save WM (.pt)", command=self.save_wm).pack(side=tk.LEFT, padx=3)
        ttk.Button(btns2, text="Load WM (.pt)", command=self.load_wm).pack(side=tk.LEFT, padx=3)
        
        btns3 = ttk.Frame(frame); btns3.pack(pady=2)
        ttk.Button(btns3, text="Export WM (ONNX)", command=self.export_wm_onnx).pack(side=tk.LEFT, padx=3)
        ttk.Button(btns3, text="Import WM (ONNX)", command=self.import_wm_onnx).pack(side=tk.LEFT, padx=3)

    # ---- Settings tab ----
    def setup_settings_tab(self, parent):
        frame = ttk.Frame(parent); frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        vae_frame = ttk.LabelFrame(frame, text="Spatial VAE Settings"); vae_frame.pack(fill=tk.X, pady=5)
        ttk.Label(vae_frame, text="Image size:").grid(row=0, column=0, sticky=tk.W, padx=5, pady=2)
        self.img_size_var = tk.IntVar(value=self.img_size)
        ttk.Combobox(vae_frame, textvariable=self.img_size_var,
                     values=[32, 64, 128],
                     state='readonly').grid(row=0, column=1, padx=5, pady=2)
        ttk.Label(vae_frame, text="(reload videos after changing)",
                  foreground="gray").grid(row=0, column=2, sticky=tk.W, padx=5)

        ttk.Label(vae_frame, text="Base channels:").grid(row=1, column=0, sticky=tk.W, padx=5, pady=2)
        self.vae_base_var = tk.IntVar(value=32)
        ttk.Combobox(vae_frame, textvariable=self.vae_base_var, values=[16, 32, 64, 128]).grid(row=1, column=1, padx=5, pady=2)

        ttk.Label(vae_frame, text="Latent channels:").grid(row=2, column=0, sticky=tk.W, padx=5, pady=2)
        self.vae_latent_ch_var = tk.IntVar(value=4)
        ttk.Combobox(vae_frame, textvariable=self.vae_latent_ch_var, values=[1, 2, 4, 8, 16]).grid(row=2, column=1, padx=5, pady=2)

        ttk.Label(vae_frame, text="Latent size:").grid(row=3, column=0, sticky=tk.W, padx=5, pady=2)
        self.vae_latent_size_var = tk.IntVar(value=8)
        ttk.Combobox(vae_frame, textvariable=self.vae_latent_size_var, values=[2, 4, 8, 16]).grid(row=3, column=1, padx=5, pady=2)

        ttk.Label(vae_frame, text="KL weight (β):").grid(row=4, column=0, sticky=tk.W, padx=5, pady=2)
        self.vae_kl_var = tk.DoubleVar(value=1e-4)
        ttk.Entry(vae_frame, textvariable=self.vae_kl_var).grid(row=4, column=1, padx=5, pady=2)
        ttk.Label(vae_frame, text="(0 = no KL, small values like 1e-4 recommended)",
                  foreground="gray").grid(row=4, column=2, sticky=tk.W, padx=5)

        ttk.Label(vae_frame, text="CoordConv:").grid(row=5, column=0, sticky=tk.W, padx=5, pady=2)
        self.vae_coordconv_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(vae_frame, variable=self.vae_coordconv_var).grid(row=5, column=1, sticky=tk.W, padx=5, pady=2)
        ttk.Label(vae_frame, text="(add x,y coords as input channels)",
                  foreground="gray").grid(row=5, column=2, sticky=tk.W, padx=5)

        ttk.Label(vae_frame, text="Epochs:").grid(row=6, column=0, sticky=tk.W, padx=5, pady=2)
        self.vae_epochs_var = tk.IntVar(value=50)
        ttk.Entry(vae_frame, textvariable=self.vae_epochs_var).grid(row=6, column=1, padx=5, pady=2)

        ttk.Label(vae_frame, text="Learning rate:").grid(row=7, column=0, sticky=tk.W, padx=5, pady=2)
        self.vae_lr_var = tk.DoubleVar(value=1e-3)
        ttk.Entry(vae_frame, textvariable=self.vae_lr_var).grid(row=7, column=1, padx=5, pady=2)

        wm_frame = ttk.LabelFrame(frame, text="Diffusion Forcing World Model"); wm_frame.pack(fill=tk.X, pady=5)
        ttk.Label(wm_frame, text="Context frames:").grid(row=0, column=0, sticky=tk.W, padx=5, pady=2)
        self.num_context_var = tk.IntVar(value=4)
        ttk.Combobox(wm_frame, textvariable=self.num_context_var, values=[2, 4, 8, 16],
                     state='readonly').grid(row=0, column=1, padx=5, pady=2)

        ttk.Label(wm_frame, text="Hidden channels:").grid(row=1, column=0, sticky=tk.W, padx=5, pady=2)
        self.wm_hidden_var = tk.IntVar(value=64)
        ttk.Combobox(wm_frame, textvariable=self.wm_hidden_var, values=[32, 64, 128, 256]).grid(row=1, column=1, padx=5, pady=2)

        ttk.Label(wm_frame, text="Num blocks:").grid(row=2, column=0, sticky=tk.W, padx=5, pady=2)
        self.wm_blocks_var = tk.IntVar(value=6)
        ttk.Combobox(wm_frame, textvariable=self.wm_blocks_var, values=[4, 6, 8, 12]).grid(row=2, column=1, padx=5, pady=2)

        ttk.Label(wm_frame, text="CFG dropout:").grid(row=3, column=0, sticky=tk.W, padx=5, pady=2)
        self.cfg_dropout_var = tk.DoubleVar(value=0.1)
        ttk.Combobox(wm_frame, textvariable=self.cfg_dropout_var, values=[0.0, 0.1, 0.2, 0.3]).grid(row=3, column=1, padx=5, pady=2)

        ttk.Label(wm_frame, text="CoordConv:").grid(row=4, column=0, sticky=tk.W, padx=5, pady=2)
        self.wm_coordconv_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(wm_frame, variable=self.wm_coordconv_var).grid(row=4, column=1, sticky=tk.W, padx=5, pady=2)
        ttk.Label(wm_frame, text="(add x,y coords to WM input)",
                  foreground="gray").grid(row=4, column=2, sticky=tk.W, padx=5)

        df_frame = ttk.LabelFrame(frame, text="Diffusion Forcing Training"); df_frame.pack(fill=tk.X, pady=5)
        ttk.Label(df_frame, text="Noise prob:").grid(row=0, column=0, sticky=tk.W, padx=5, pady=2)
        self.df_noise_prob_var = tk.DoubleVar(value=0.5)
        ttk.Scale(df_frame, from_=0.0, to=1.0, orient=tk.HORIZONTAL,
                  variable=self.df_noise_prob_var).grid(row=0, column=1, padx=5, pady=2, sticky=tk.W)
        ttk.Label(df_frame, text="(prob of adding noise to context during training)",
                  foreground="gray").grid(row=0, column=2, sticky=tk.W, padx=5)

        ttk.Label(df_frame, text="Noise range:").grid(row=1, column=0, sticky=tk.W, padx=5, pady=2)
        self.df_noise_min_var = tk.DoubleVar(value=0.05)
        ttk.Entry(df_frame, textvariable=self.df_noise_min_var, width=8).grid(row=1, column=1, sticky=tk.W, padx=5, pady=2)
        ttk.Label(df_frame, text="min", foreground="gray").grid(row=1, column=2, sticky=tk.W, padx=5)
        
        self.df_noise_max_var = tk.DoubleVar(value=0.3)
        ttk.Entry(df_frame, textvariable=self.df_noise_max_var, width=8).grid(row=1, column=3, sticky=tk.W, padx=5, pady=2)
        ttk.Label(df_frame, text="max (sampled uniformly)", foreground="gray").grid(row=1, column=4, sticky=tk.W, padx=5)

        ttk.Label(wm_frame, text="Epochs:").grid(row=5, column=0, sticky=tk.W, padx=5, pady=2)
        self.wm_epochs_var = tk.IntVar(value=50)
        ttk.Entry(wm_frame, textvariable=self.wm_epochs_var).grid(row=5, column=1, padx=5, pady=2)

        ttk.Label(wm_frame, text="Learning rate:").grid(row=6, column=0, sticky=tk.W, padx=5, pady=2)
        self.wm_lr_var = tk.DoubleVar(value=1e-4)
        ttk.Entry(wm_frame, textvariable=self.wm_lr_var).grid(row=6, column=1, padx=5, pady=2)

        key_frame = ttk.LabelFrame(frame, text="Button → Key Mapping (applies to every loaded video)")
        key_frame.pack(fill=tk.X, pady=5)
        self.key_map_frame = ttk.Frame(key_frame)
        self.key_map_frame.pack(fill=tk.X, padx=5, pady=5)
        self._rebuild_key_mapping_ui()

    # ---- Inference tab ----
    def setup_inference_tab(self, parent):
        frame = ttk.Frame(parent); frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.inference_canvas = tk.Canvas(frame, width=512, height=512, bg='black')
        self.inference_canvas.pack(side=tk.LEFT, padx=10)
        self.inference_canvas.bind('<Button-1>', lambda e: self.inference_canvas.focus_set())

        panel = ttk.Frame(frame); panel.pack(side=tk.LEFT, fill=tk.Y, padx=10)
        self.inference_status = ttk.Label(panel, text="Ready"); self.inference_status.pack(anchor=tk.W, pady=5)

        wait_frame = ttk.LabelFrame(panel, text="Frame Control"); wait_frame.pack(fill=tk.X, pady=5)
        self.frame_wait_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(wait_frame, text="Frame wait (step per input)",
                        variable=self.frame_wait_var).pack(anchor=tk.W, padx=5, pady=2)
        ttk.Button(wait_frame, text="Step (0 action)",
                   command=self.step_one_frame).pack(fill=tk.X, padx=5, pady=2)

        solver_frame = ttk.LabelFrame(panel, text="ODE Solver")
        solver_frame.pack(fill=tk.X, pady=5)
        self.solver_var = tk.StringVar(value="Euler")
        ttk.Radiobutton(solver_frame, text="Euler", variable=self.solver_var, 
                        value="Euler").pack(anchor=tk.W, padx=5, pady=2)
        ttk.Radiobutton(solver_frame, text="Heun", variable=self.solver_var, 
                        value="Heun").pack(anchor=tk.W, padx=5, pady=2)
        ttk.Radiobutton(solver_frame, text="Midpoint", variable=self.solver_var, 
                        value="Midpoint").pack(anchor=tk.W, padx=5, pady=2)

        steps_frame = ttk.LabelFrame(panel, text="Inference Steps")
        steps_frame.pack(fill=tk.X, pady=5)
        self.num_steps_var = tk.IntVar(value=10)
        steps_label = ttk.Label(steps_frame, text="Steps = 10"); steps_label.pack(anchor=tk.W, padx=5)
        def on_steps_change(val): steps_label.config(text=f"Steps = {int(float(val))}")
        ttk.Scale(steps_frame, from_=1, to=50, orient=tk.HORIZONTAL,
                  variable=self.num_steps_var, command=on_steps_change).pack(fill=tk.X, padx=5, pady=2)

        cfg_frame = ttk.LabelFrame(panel, text="Classifier-Free Guidance (CFG)")
        cfg_frame.pack(fill=tk.X, pady=5)
        self.cfg_scale_var = tk.DoubleVar(value=1.0)
        cfg_label = ttk.Label(cfg_frame, text="CFG = 1.00"); cfg_label.pack(anchor=tk.W, padx=5)
        def on_cfg_change(val): cfg_label.config(text=f"CFG = {float(val):.2f}")
        ttk.Scale(cfg_frame, from_=1.0, to=5.0, orient=tk.HORIZONTAL,
                  variable=self.cfg_scale_var, command=on_cfg_change).pack(fill=tk.X, padx=5, pady=2)
        ttk.Label(cfg_frame, text="1.0 = no guidance  |  >1 = stronger conditioning",
                  foreground="gray").pack(anchor=tk.W, padx=5, pady=2)

        df_frame = ttk.LabelFrame(panel, text="Diffusion Forcing (Inference)")
        df_frame.pack(fill=tk.X, pady=5)
        self.context_noise_var = tk.DoubleVar(value=0.1)
        noise_label = ttk.Label(df_frame, text="Context noise = 0.10"); noise_label.pack(anchor=tk.W, padx=5)
        def on_noise_change(val): noise_label.config(text=f"Context noise = {float(val):.2f}")
        ttk.Scale(df_frame, from_=0.0, to=1.0, orient=tk.HORIZONTAL,
                  variable=self.context_noise_var, command=on_noise_change).pack(fill=tk.X, padx=5, pady=2)
        ttk.Label(df_frame, text="0.0 = clean context  |  >0 = noisy (prevents divergence)",
                  foreground="gray").pack(anchor=tk.W, padx=5, pady=2)

        ttk.Button(panel, text="Start Dream", command=self.start_inference).pack(fill=tk.X, pady=2)
        ttk.Button(panel, text="Stop Dream", command=self.stop_inference).pack(fill=tk.X, pady=2)
        ttk.Button(panel, text="Reset Dream", command=self.reset_inference).pack(fill=tk.X, pady=2)

        ttk.Label(panel,
                  text=("Use the keys assigned in Settings to\n"
                        "control the dream.\n"
                        "The currently selected video seeds\n"
                        "the dream (see Dataset tab).\n\n"
                        "Context noise > 0 stabilizes long rollouts\n"
                        "by treating predictions as slightly noisy."),
                  justify=tk.LEFT, foreground="gray").pack(anchor=tk.W, pady=10)

        self._render_inference_blank()

    def _render_inference_blank(self):
        blank = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        self.display_frame(blank, self.inference_canvas, 'inference_photo')

    # ---- Key mapping UI ----
    def _rebuild_key_mapping_ui(self):
        for w in self.key_map_frame.winfo_children():
            w.destroy()
        if not self.button_to_key:
            ttk.Label(self.key_map_frame,
                      text="(No buttons yet — add a video with a CSV first.)",
                      foreground="gray").pack(anchor=tk.W)
            return

        header = ttk.Frame(self.key_map_frame)
        header.pack(fill=tk.X, pady=(0, 2))
        ttk.Label(header, text="Button", width=22).pack(side=tk.LEFT)
        ttk.Label(header, text="Key").pack(side=tk.LEFT, padx=6)

        for name in sorted(self.button_to_key.keys()):
            row = ttk.Frame(self.key_map_frame)
            row.pack(fill=tk.X, pady=1)
            ttk.Label(row, text=name, width=22).pack(side=tk.LEFT)
            var = tk.StringVar(value=self.button_to_key.get(name, ""))
            combo = ttk.Combobox(row, textvariable=var, values=KEY_CHOICES,
                                 state='readonly', width=16)
            combo.pack(side=tk.LEFT, padx=6)
            combo.bind('<<ComboboxSelected>>',
                       lambda e, n=name, v=var: self._set_button_key(n, v.get()))

    def _set_button_key(self, name, key):
        self.button_to_key[name] = key

    # ========== Video management ==========
    def _global_button_names(self):
        names = set()
        for v in self.videos:
            names |= set(v.button_names)
        return sorted(names)

    def _global_action_dim(self):
        return max(1, len(self._global_button_names()))

    def _sync_button_keys(self):
        global_names = set(self._global_button_names())
        new_map = {}
        for name in global_names:
            new_map[name] = self.button_to_key.get(name, "")
        self.button_to_key = new_map
        self._rebuild_key_mapping_ui()

    def _refresh_video_tree(self):
        self.video_tree.delete(*self.video_tree.get_children())
        for i, v in enumerate(self.videos):
            n_frames = len(v.frames_data)
            raw = v.total_raw_frames
            start = v.start_frame
            end = "end" if v.end_frame is None else str(v.end_frame)
            self.video_tree.insert("", "end", iid=str(i), values=(
                v.name,
                f"{start}–{end}  (raw {raw})",
                f"{v.stride}",
                f"{n_frames}",
                ", ".join(v.button_names) if v.button_names else "(none)",
            ))
        if 0 <= self.current_video_idx < len(self.videos):
            iid = str(self.current_video_idx)
            if self.video_tree.exists(iid):
                self.video_tree.selection_set(iid)
                self.video_tree.focus(iid)

    def _on_video_tree_select(self, _event=None):
        sel = self.video_tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        if 0 <= idx < len(self.videos):
            self._set_current_video(idx)

    def _set_current_video(self, idx):
        self.current_video_idx = idx
        self.game = self.videos[idx]
        self._playback_running = False
        self._render_record_view()
        self.playback_status.config(text=self.game.status_text())

    def selected_video_index(self):
        sel = self.video_tree.selection()
        if not sel:
            return None
        try:
            return int(sel[0])
        except (ValueError, IndexError):
            return None

    def add_video(self):
        if cv2 is None:
            messagebox.showerror("OpenCV not installed",
                                 "pip install opencv-python")
            return
        video_path = filedialog.askopenfilename(
            title="Select video",
            filetypes=[("Video / GIF files",
                        "*.mp4 *.avi *.mov *.mkv *.webm *.gif *.m4v *.mpg *.mpeg"),
                       ("All files", "*.*")])
        if not video_path:
            return
        csv_path = filedialog.askopenfilename(
            title="Select button-press CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if not csv_path:
            return

        img_size = int(self.img_size_var.get()) if hasattr(self, 'img_size_var') else self.img_size
        self.img_size = img_size
        try:
            v = LoadedVideo(video_path, csv_path, img_size)
        except Exception as e:
            messagebox.showerror("Load failed", str(e))
            return

        self.videos.append(v)
        self._sync_button_keys()
        self._refresh_video_tree()
        self._set_current_video(len(self.videos) - 1)
        self._update_dataset_info()

        EditVideoDialog(self.root, v, on_save=self._on_video_edited)

    def edit_selected_video(self):
        idx = self.selected_video_index()
        if idx is None:
            messagebox.showinfo("Select a video", "Pick a video in the list first.")
            return
        EditVideoDialog(self.root, self.videos[idx], on_save=self._on_video_edited)

    def _on_video_edited(self):
        self._refresh_video_tree()
        self._update_dataset_info()
        if 0 <= self.current_video_idx < len(self.videos):
            self._render_record_view()
            self.playback_status.config(text=self.videos[self.current_video_idx].status_text())

    def remove_selected_video(self):
        idx = self.selected_video_index()
        if idx is None:
            return
        del self.videos[idx]
        if self.current_video_idx >= len(self.videos):
            self.current_video_idx = len(self.videos) - 1
        self._sync_button_keys()
        self._refresh_video_tree()
        self._update_dataset_info()
        if 0 <= self.current_video_idx < len(self.videos):
            self._set_current_video(self.current_video_idx)
        else:
            self.game = None
            self.playback_status.config(text="(no video)")
            self._render_record_view()

    def clear_all_videos(self):
        if not self.videos:
            return
        if not messagebox.askyesno("Clear all videos",
                                   "Remove all loaded videos from the list?"):
            return
        self.videos = []
        self.current_video_idx = -1
        self.game = None
        self.button_to_key = {}
        self._rebuild_key_mapping_ui()
        self._refresh_video_tree()
        self._update_dataset_info()
        self.playback_status.config(text="(no video)")
        self._render_record_view()

    # ========== Playback ==========
    def toggle_playback(self):
        if self.game is None or not self.game.frames_data:
            messagebox.showinfo("No video", "Select a video first.")
            return
        self._playback_running = not self._playback_running
        if self._playback_running:
            self._playback_tick()

    def reset_playback(self):
        if self.game is None:
            return
        self._playback_running = False
        self.game.reset()
        self._render_record_view()
        self.playback_status.config(text=self.game.status_text())

    def _playback_tick(self):
        if not self._playback_running:
            return
        if self.game is None or not self.game.frames_data:
            self._playback_running = False
            return
        self.display_frame(self.game.render(), self.record_canvas, 'record_photo')
        self.playback_status.config(text=self.game.status_text())
        self.game.current_idx = (self.game.current_idx + 1) % len(self.game.frames_data)
        interval = 40
        try:
            if self.game.fps > 0:
                interval = max(15, int(1000 * self.game.stride / self.game.fps))
        except Exception:
            pass
        self.root.after(interval, self._playback_tick)

    # ========== Dataset info ==========
    def _update_dataset_info(self):
        if not self.videos:
            self.dataset_info.config(text="(no videos loaded)")
            return
        total = sum(len(v.frames_data) for v in self.videos)
        names = self._global_button_names()
        lines = [f"Total processed frames: {total}",
                 f"Action dim (global): {max(1, len(names))}",
                 f"Buttons: {', '.join(names) if names else '(none)'}"]
        self.dataset_info.config(text="\n".join(lines))

    def _all_frames_concat(self):
        out = []
        for v in self.videos:
            out.extend(v.frames_data)
        return out

    def _build_concat_data(self):
        names = self._global_button_names()
        action_dim = max(1, len(names))
        name_to_idx = {n: i for i, n in enumerate(names)}
        frames_all = []
        actions_all = []
        segment_starts = []
        for v in self.videos:
            if not v.frames_data:
                continue
            segment_starts.append(len(frames_all))
            for frame, act in zip(v.frames_data, v.actions_data):
                new_act = np.zeros(action_dim, dtype=np.float32)
                for j, name in enumerate(v.button_names):
                    if act[j] > 0.5 and name in name_to_idx:
                        new_act[name_to_idx[name]] = 1.0
                frames_all.append(frame)
                actions_all.append(new_act)
        if not frames_all:
            return [], np.zeros((0, action_dim), dtype=np.float32), [], names
        return frames_all, np.stack(actions_all), segment_starts, names

    # ========== Key input ==========
    def on_key_press(self, event):
        focused = self.root.focus_get()
        if isinstance(focused, (tk.Entry, ttk.Entry, ttk.Combobox)):
            return
        ks = event.keysym
        if len(ks) == 1 and ks.isalpha():
            ks = ks.lower()
        self.keys[ks] = True
        if ks in ('Up', 'Down', 'Left', 'Right', 'space'):
            return "break"

    def on_key_release(self, event):
        focused = self.root.focus_get()
        if isinstance(focused, (tk.Entry, ttk.Entry, ttk.Combobox)):
            return
        ks = event.keysym
        if len(ks) == 1 and ks.isalpha():
            ks = ks.lower()
        self.keys[ks] = False
        if ks in ('Up', 'Down', 'Left', 'Right', 'space'):
            return "break"

    def _read_global_action(self):
        names = self._global_button_names()
        action = np.zeros(max(1, len(names)), dtype=np.float32)
        for i, name in enumerate(names):
            key = self.button_to_key.get(name)
            if key and self.keys.get(key):
                action[i] = 1.0
        return action

    def _global_zero_action(self):
        return np.zeros(self._global_action_dim(), dtype=np.float32)

    # ========== Rendering helpers ==========
    def _render_record_view(self):
        if self.game is not None:
            frame = self.game.render()
        else:
            frame = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        self.display_frame(frame, self.record_canvas, 'record_photo')

    def display_frame(self, frame, canvas, photo_attr, size=512):
        img = Image.fromarray(frame).resize((size, size), Image.NEAREST)
        photo = ImageTk.PhotoImage(img)
        setattr(self, photo_attr, photo)
        canvas.delete("frame")
        canvas.create_image(0, 0, anchor=tk.NW, image=photo, tags="frame")

    def _make_compare_grid(self, left_t, right_t, size=128):
        left = left_t.detach().cpu().permute(0, 2, 3, 1).numpy()
        right = right_t.detach().cpu().permute(0, 2, 3, 1).numpy()
        n = left.shape[0]
        grid = np.zeros((n * size, 2 * size, 3), dtype=np.uint8)
        for i in range(n):
            l = (left[i] * 255).clip(0, 255).astype(np.uint8)
            r = (right[i] * 255).clip(0, 255).astype(np.uint8)
            grid[i * size:(i + 1) * size, :size] = np.array(
                Image.fromarray(l).resize((size, size), Image.NEAREST))
            grid[i * size:(i + 1) * size, size:] = np.array(
                Image.fromarray(r).resize((size, size), Image.NEAREST))
        return Image.fromarray(grid)

    def _preview_schedule(self, epochs):
        freq = 5 if epochs >= 5 else 1
        def should(epoch):
            return epoch == 0 or (epoch + 1) % freq == 0 or epoch == epochs - 1
        return should

    # ========== VAE ==========
    def init_vae(self):
        base_ch = self.vae_base_var.get()
        latent_ch = self.vae_latent_ch_var.get()
        latent_size = self.vae_latent_size_var.get()
        img_size = int(self.img_size_var.get())
        use_coordconv = self.vae_coordconv_var.get()
        
        if img_size % latent_size != 0:
            messagebox.showerror("Error", f"img_size {img_size} must be divisible by latent_size {latent_size}.")
            return
        
        self.img_size = img_size
        self.vae = SpatialVAE(in_channels=3, base_channels=base_ch,
                              latent_channels=latent_ch, latent_size=latent_size, 
                              img_size=img_size, use_coordconv=use_coordconv).to(self.device)
        n_params = sum(p.numel() for p in self.vae.parameters())
        self.vae_status.config(text=f"VAE initialized (latent={latent_ch}x{latent_size}x{latent_size}, size={img_size}, coordconv={use_coordconv})")
        self.vae_config_label.config(text=f"params={n_params:,}")
        if self.wm is not None and (self.wm.latent_channels != latent_ch or self.wm.latent_size != latent_size):
            self.wm = None
            self.wm_status.config(text="Not initialized (reinit WM)")

    def start_vae_training(self):
        if self.vae is None:
            messagebox.showerror("Error", "Initialize VAE weights first.")
            return
        frames_list = self._all_frames_concat()
        if len(frames_list) < 20:
            messagebox.showerror("Error", "Need at least 20 frames across all videos.")
            return
        if self.vae_stop_event is not None:
            self.vae_stop_event.set()

        epochs = self.vae_epochs_var.get()
        lr = self.vae_lr_var.get()
        kl_weight = float(self.vae_kl_var.get())
        size = self.vae.img_size

        frames_np = np.stack([to_vae_size(f, size) for f in frames_list]
                             ).astype(np.float32) / 255.0
        frames_t = torch.from_numpy(frames_np).permute(0, 3, 1, 2).contiguous()
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(frames_t), batch_size=32, shuffle=True)

        preview_rng = np.random.RandomState(42)
        preview_idx = preview_rng.choice(len(frames_t), min(4, len(frames_t)), replace=False)
        preview_frames_cpu = frames_t[preview_idx]

        optimizer = torch.optim.Adam(self.vae.parameters(), lr=lr)
        stop_event = threading.Event()
        self.vae_stop_event = stop_event
        q = queue.Queue(); self.vae_queue = q
        vae = self.vae
        should_preview = self._preview_schedule(epochs)

        def train():
            vae.train()
            for epoch in range(epochs):
                if stop_event.is_set():
                    q.put(('done', True)); return
                total_loss = 0
                for batch in loader:
                    x = batch[0].to(self.device)
                    recon, z = vae(x)
                    recon_loss = F.mse_loss(recon, x)
                    
                    if kl_weight > 0:
                        # Approximate KL: assume z is approximately normal
                        # For deterministic encoder, use a simple regularizer
                        kl_loss = 0.5 * torch.mean(z.pow(2))
                        loss = recon_loss + kl_weight * kl_loss
                    else:
                        loss = recon_loss
                    
                    optimizer.zero_grad(); loss.backward(); optimizer.step()
                    total_loss += loss.item()
                avg_loss = total_loss / len(loader)
                q.put(('progress', epoch + 1, epochs, avg_loss))
                if should_preview(epoch):
                    vae.eval()
                    pv = preview_frames_cpu.to(self.device)
                    with torch.no_grad():
                        recon_pv, _ = vae(pv)
                    q.put(('preview', self._make_compare_grid(pv, recon_pv)))
                    vae.train()
            vae.eval(); q.put(('done', False))

        threading.Thread(target=train, daemon=True).start()
        self.poll_vae_queue()

    def stop_vae_training(self):
        if self.vae_stop_event is not None:
            self.vae_stop_event.set()

    def poll_vae_queue(self):
        q = self.vae_queue
        if q is None:
            return
        try:
            while True:
                msg = q.get_nowait()
                if msg[0] == 'progress':
                    _, epoch, total, loss = msg
                    self.vae_progress['value'] = epoch / total * 100
                    self.vae_status.config(text=f"Epoch {epoch}/{total}  Loss: {loss:.4f}")
                elif msg[0] == 'preview':
                    img = msg[1]
                    photo = ImageTk.PhotoImage(img)
                    self.vae_photo = photo
                    self.vae_canvas.delete("all")
                    self.vae_canvas.config(width=img.width, height=img.height)
                    self.vae_canvas.create_image(0, 0, anchor=tk.NW, image=photo)
                elif msg[0] == 'done':
                    if msg[1]:
                        self.vae_status.config(text="Stopped")
                    else:
                        self.vae_progress['value'] = 100
                        self.vae_status.config(text="Training complete!")
                    return
        except queue.Empty:
            pass
        self.root.after(100, self.poll_vae_queue)

    def save_vae(self):
        if self.vae is None:
            messagebox.showinfo("Info", "No VAE to save. Initialize first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".pt",
                                            filetypes=[("PyTorch", "*.pt")])
        if not path:
            return
        torch.save({'config': self.vae.get_config(),
                    'state_dict': self.vae.state_dict()}, path)
        messagebox.showinfo("Saved", f"VAE saved to {path}")

    def load_vae(self):
        path = filedialog.askopenfilename(filetypes=[("PyTorch", "*.pt")])
        if not path:
            return
        try:
            ck = torch.load(path, map_location=self.device, weights_only=False)
            self.vae = SpatialVAE(**ck['config']).to(self.device)
            self.vae.load_state_dict(ck['state_dict'])
            self.vae.eval()
            cfg = ck['config']
            self.vae_status.config(
                text=f"VAE loaded (latent={cfg['latent_channels']}x{cfg['latent_size']}x{cfg['latent_size']}, size={cfg['img_size']})")
            self.vae_config_label.config(
                text=f"params={sum(p.numel() for p in self.vae.parameters()):,}")
            if self.wm is not None and (self.wm.latent_channels != cfg['latent_channels'] or 
                                        self.wm.latent_size != cfg['latent_size']):
                self.wm = None
                self.wm_status.config(text="Not initialized (reinit WM)")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load VAE: {e}")

    def export_vae_onnx(self):
        if self.vae is None or not isinstance(self.vae, SpatialVAE):
            messagebox.showerror("Error", "Initialize or load a PyTorch VAE first.")
            return
        
        dir_path = filedialog.askdirectory(title="Select directory for ONNX export")
        if not dir_path:
            return
        
        try:
            self.vae.eval()
            img_size = self.vae.img_size
            dummy_input = torch.randn(1, 3, img_size, img_size, device=self.device)
            
            # Export encoder
            class EncoderWrapper(nn.Module):
                def __init__(self, vae):
                    super().__init__()
                    self.vae = vae
                def forward(self, x):
                    return self.vae.encode(x)
            
            enc_wrapper = EncoderWrapper(self.vae).to(self.device)
            enc_path = os.path.join(dir_path, "vae_encoder.onnx")
            torch.onnx.export(enc_wrapper, dummy_input, enc_path,
                            export_params=True, opset_version=14,
                            do_constant_folding=True,
                            input_names=['input'], output_names=['output'],
                            dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}})
            
            # Export decoder
            latent_size = self.vae.latent_size
            latent_ch = self.vae.latent_channels
            dummy_z = torch.randn(1, latent_ch, latent_size, latent_size, device=self.device)
            
            class DecoderWrapper(nn.Module):
                def __init__(self, vae):
                    super().__init__()
                    self.vae = vae
                def forward(self, z):
                    return self.vae.decode(z)
            
            dec_wrapper = DecoderWrapper(self.vae).to(self.device)
            dec_path = os.path.join(dir_path, "vae_decoder.onnx")
            torch.onnx.export(dec_wrapper, dummy_z, dec_path,
                            export_params=True, opset_version=14,
                            do_constant_folding=True,
                            input_names=['input'], output_names=['output'],
                            dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}})
            
            # Save config
            import json
            cfg_path = os.path.join(dir_path, "vae_config.json")
            with open(cfg_path, 'w') as f:
                json.dump(self.vae.get_config(), f)
            
            messagebox.showinfo("Exported", f"VAE exported to:\n{enc_path}\n{dec_path}\n{cfg_path}")
        except Exception as e:
            messagebox.showerror("Export failed", str(e))

    def import_vae_onnx(self):
        if not HAS_ONNX:
            messagebox.showerror("Error", "ONNX not installed. Run: pip install onnx onnxruntime")
            return
        
        enc_path = filedialog.askopenfilename(title="Select encoder ONNX", filetypes=[("ONNX", "*.onnx")])
        if not enc_path:
            return
        dec_path = filedialog.askopenfilename(title="Select decoder ONNX", filetypes=[("ONNX", "*.onnx")])
        if not dec_path:
            return
        
        dir_path = os.path.dirname(enc_path)
        cfg_path = os.path.join(dir_path, "vae_config.json")
        
        if not os.path.exists(cfg_path):
            messagebox.showerror("Error", f"Config file not found: {cfg_path}")
            return
        
        try:
            import json
            with open(cfg_path, 'r') as f:
                config = json.load(f)
            
            self.vae = ONNXVAEWrapper(enc_path, dec_path, config, self.device)
            self.vae_status.config(text=f"VAE loaded (ONNX, latent={config['latent_channels']}x{config['latent_size']}x{config['latent_size']})")
            self.vae_config_label.config(text="ONNX inference mode")
            
            if self.wm is not None and (self.wm.latent_channels != config['latent_channels'] or 
                                        self.wm.latent_size != config['latent_size']):
                self.wm = None
                self.wm_status.config(text="Not initialized (reinit WM)")
        except Exception as e:
            messagebox.showerror("Import failed", str(e))

    # ========== WM ==========
    def init_wm(self):
        if self.vae is None:
            messagebox.showerror("Error", "Initialize VAE first.")
            return
        num_context = self.num_context_var.get()
        hidden_ch = self.wm_hidden_var.get()
        num_blocks = self.wm_blocks_var.get()
        cfg_dropout = float(self.cfg_dropout_var.get())
        action_dim = self._global_action_dim()
        use_coordconv = self.wm_coordconv_var.get()

        self.wm = ResConvFlowModel(
            latent_channels=self.vae.latent_channels,
            latent_size=self.vae.latent_size,
            action_dim=action_dim,
            num_context=num_context,
            hidden_channels=hidden_ch,
            num_blocks=num_blocks,
            cfg_dropout=cfg_dropout,
            use_coordconv=use_coordconv,
        ).to(self.device)

        n_params = sum(p.numel() for p in self.wm.parameters() if p.requires_grad)
        self.wm_status.config(
            text=f"WM initialized (context={num_context}, latent={self.vae.latent_channels}x{self.vae.latent_size}x{self.vae.latent_size}, act={action_dim}, coordconv={use_coordconv})")
        self.wm_config_label.config(
            text=(f"context={num_context}  hidden={hidden_ch}  blocks={num_blocks}  "
                  f"cfg_dropout={cfg_dropout}  act_dim={action_dim}  params={n_params:,}"))

    def start_wm_training(self):
        if self.vae is None:
            messagebox.showerror("Error", "Initialize VAE first.")
            return
        if self.wm is None:
            messagebox.showerror("Error", "Initialize WM weights first.")
            return
        if self.wm.action_dim != self._global_action_dim():
            messagebox.showerror("Error",
                f"WM action_dim={self.wm.action_dim} ≠ dataset action_dim="
                f"{self._global_action_dim()}. Reinitialize WM.")
            return

        frames_list, actions_arr, segment_starts, button_names = self._build_concat_data()
        if len(frames_list) < 20:
            messagebox.showerror("Error", "Need at least 20 transitions across all videos.")
            return

        epochs = self.wm_epochs_var.get()
        lr = self.wm_lr_var.get()
        num_context = self.wm.num_context

        if len(frames_list) < num_context + 1:
            messagebox.showerror("Error",
                f"Need at least {num_context + 1} frames (have {len(frames_list)}).")
            return

        if self.wm_stop_event is not None:
            self.wm_stop_event.set()

        self.vae.eval()
        size = self.vae.img_size
        frames_np = np.stack([to_vae_size(f, size) for f in frames_list]
                             ).astype(np.float32) / 255.0
        frames_t = torch.from_numpy(frames_np).permute(0, 3, 1, 2).contiguous()

        latents = []
        with torch.no_grad():
            for i in range(0, len(frames_t), 64):
                z = self.vae.encode(frames_t[i:i + 64].to(self.device))
                latents.append(z.cpu())
        latents = torch.cat(latents)
        actions_t = torch.from_numpy(actions_arr.astype(np.float32))

        dataset = FlowDataset(latents, actions_t, num_context=num_context, 
                              segment_starts=segment_starts)
        if len(dataset) == 0:
            messagebox.showerror("Error",
                "No valid windows — videos too short for context length.")
            return

        loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)

        boundaries = list(segment_starts) + [len(frames_t)]
        valid_transitions = []
        for i in range(len(boundaries) - 1):
            for s in range(boundaries[i] + num_context, boundaries[i + 1]):
                valid_transitions.append(s)
        if not valid_transitions:
            valid_transitions = [num_context]

        preview_rng = np.random.RandomState(42)
        preview_idx = preview_rng.choice(valid_transitions,
                                         min(4, len(valid_transitions)),
                                         replace=False)
        
        preview_context_cpu = []
        preview_action_cpu = []
        preview_target_cpu = []
        for idx in preview_idx:
            context_start = idx - num_context
            z_context = latents[context_start:idx]
            action = actions_t[idx - 1]
            z_target = latents[idx]
            preview_context_cpu.append(z_context)
            preview_action_cpu.append(action)
            preview_target_cpu.append(z_target)
        
        preview_context_cpu = torch.stack(preview_context_cpu)
        preview_action_cpu = torch.stack(preview_action_cpu)
        preview_target_cpu = torch.stack(preview_target_cpu)
        preview_next_raw_cpu = frames_t[preview_idx]

        optimizer = torch.optim.Adam(self.wm.parameters(), lr=lr)
        stop_event = threading.Event()
        self.wm_stop_event = stop_event
        q = queue.Queue(); self.wm_queue = q
        wm = self.wm; vae = self.vae
        should_preview = self._preview_schedule(epochs)
        
        # Diffusion Forcing training settings
        df_noise_prob = float(self.df_noise_prob_var.get())
        df_noise_min = float(self.df_noise_min_var.get())
        df_noise_max = float(self.df_noise_max_var.get())

        def train():
            wm.train()
            for epoch in range(epochs):
                if stop_event.is_set():
                    q.put(('done', True)); return
                total_loss = 0
                for batch in loader:
                    z_context, action, z_target = [b.to(self.device) for b in batch]
                    B = z_target.shape[0]
                    
                    t = torch.rand(B, device=self.device)
                    noise = torch.randn_like(z_target)
                    z_noisy = (1 - t.view(-1, 1, 1, 1)) * z_target + t.view(-1, 1, 1, 1) * noise
                    v_target = noise - z_target
                    
                    # Diffusion Forcing: optionally add noise to context during training
                    if random.random() < df_noise_prob:
                        context_noise = random.uniform(df_noise_min, df_noise_max)
                    else:
                        context_noise = 0.0
                    
                    v_pred = wm(z_noisy, t, z_context, action, context_noise_level=context_noise)
                    
                    loss = F.mse_loss(v_pred, v_target)
                    
                    optimizer.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
                    optimizer.step(); total_loss += loss.item()
                avg_loss = total_loss / len(loader)
                q.put(('progress', epoch + 1, epochs, avg_loss))
                if should_preview(epoch):
                    wm.eval()
                    pc = preview_context_cpu.to(self.device)
                    pa = preview_action_cpu.to(self.device)
                    pnext = preview_next_raw_cpu.to(self.device)
                    
                    z_init = torch.randn_like(preview_target_cpu).to(self.device)
                    num_steps = 10
                    with torch.no_grad():
                        z_pred = euler_solver(wm, z_init, pc, pa, num_steps, 1.0, self.device, context_noise=0.0)
                        pred_frames = vae.decode(z_pred)
                    q.put(('preview', self._make_compare_grid(pnext, pred_frames)))
                    wm.train()
            wm.eval(); q.put(('done', False))

        threading.Thread(target=train, daemon=True).start()
        self.poll_wm_queue()

    def stop_wm_training(self):
        if self.wm_stop_event is not None:
            self.wm_stop_event.set()

    def poll_wm_queue(self):
        q = self.wm_queue
        if q is None:
            return
        try:
            while True:
                msg = q.get_nowait()
                if msg[0] == 'progress':
                    _, epoch, total, loss = msg
                    self.wm_progress['value'] = epoch / total * 100
                    self.wm_status.config(text=f"Epoch {epoch}/{total}  Loss: {loss:.4f}")
                elif msg[0] == 'preview':
                    img = msg[1]
                    photo = ImageTk.PhotoImage(img)
                    self.wm_photo = photo
                    self.wm_canvas.delete("all")
                    self.wm_canvas.config(width=img.width, height=img.height)
                    self.wm_canvas.create_image(0, 0, anchor=tk.NW, image=photo)
                elif msg[0] == 'done':
                    if msg[1]:
                        self.wm_status.config(text="Stopped")
                    else:
                        self.wm_progress['value'] = 100
                        self.wm_status.config(text="Training complete!")
                    return
        except queue.Empty:
            pass
        self.root.after(100, self.poll_wm_queue)

    def save_wm(self):
        if self.wm is None:
            messagebox.showinfo("Info", "No WM to save. Initialize first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".pt",
                                            filetypes=[("PyTorch", "*.pt")])
        if not path:
            return
        torch.save({'config': self.wm.get_config(),
                    'state_dict': self.wm.state_dict()}, path)
        messagebox.showinfo("Saved", f"WM saved to {path}")

    def load_wm(self):
        path = filedialog.askopenfilename(filetypes=[("PyTorch", "*.pt")])
        if not path:
            return
        try:
            ck = torch.load(path, map_location=self.device, weights_only=False)
            cfg = ck['config']
            current_dim = self._global_action_dim()
            if cfg['action_dim'] != current_dim:
                messagebox.showerror("Action mismatch",
                    f"WM trained with action_dim={cfg['action_dim']} "
                    f"but current videos need action_dim={current_dim}.")
                return
            self.wm = ResConvFlowModel(**cfg).to(self.device)
            self.wm.load_state_dict(ck['state_dict'])
            self.wm.eval()
            self.wm_status.config(
                text=f"WM loaded (context={cfg['num_context']}, act={cfg['action_dim']})")
            self.wm_config_label.config(
                text=f"context={cfg['num_context']} hidden={cfg['hidden_channels']} "
                     f"blocks={len(self.wm.blocks)} cfg_dropout={cfg['cfg_dropout']} "
                     f"act_dim={cfg['action_dim']} "
                     f"params={sum(p.numel() for p in self.wm.parameters()):,}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load WM: {e}")

    def export_wm_onnx(self):
        if self.wm is None or not isinstance(self.wm, ResConvFlowModel):
            messagebox.showerror("Error", "Initialize or load a PyTorch WM first.")
            return
        
        path = filedialog.asksaveasfilename(defaultextension=".onnx",
                                            filetypes=[("ONNX", "*.onnx")])
        if not path:
            return
        
        try:
            self.wm.eval()
            latent_ch = self.wm.latent_channels
            latent_size = self.wm.latent_size
            num_context = self.wm.num_context
            action_dim = self.wm.action_dim
            
            # Create dummy inputs
            dummy_z_noisy = torch.randn(1, latent_ch, latent_size, latent_size, device=self.device)
            dummy_t = torch.randn(1, device=self.device)
            dummy_z_context = torch.randn(1, num_context, latent_ch, latent_size, latent_size, device=self.device)
            dummy_action = torch.randn(1, action_dim, device=self.device)
            
            # Wrapper to handle the preprocessing
            class WMWrapper(nn.Module):
                def __init__(self, wm):
                    super().__init__()
                    self.wm = wm
                
                def forward(self, x_concat, t):
                    # x_concat already has context, noisy, action, and optionally coords concatenated
                    B = x_concat.shape[0]
                    H, W = x_concat.shape[2], x_concat.shape[3]
                    
                    t_emb = self.wm.time_embed(t).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)
                    h = self.wm.input_proj(x_concat) + t_emb
                    
                    for block in self.wm.blocks:
                        h = block(h)
                    
                    return self.wm.output_proj(h)
            
            wrapper = WMWrapper(self.wm).to(self.device)
            
            # Prepare concatenated input
            z_context_flat = dummy_z_context.reshape(1, -1, latent_size, latent_size)
            action_spatial = dummy_action.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, latent_size, latent_size)
            x_concat = torch.cat([z_context_flat, dummy_z_noisy, action_spatial], dim=1)
            
            if self.wm.use_coordconv:
                from utilities import make_coord_grid
                coords = make_coord_grid(1, latent_size, latent_size, self.device)
                x_concat = torch.cat([x_concat, coords], dim=1)
            
            torch.onnx.export(wrapper, (x_concat, dummy_t), path,
                            export_params=True, opset_version=14,
                            do_constant_folding=True,
                            input_names=['x_concat', 't'], output_names=['velocity'],
                            dynamic_axes={'x_concat': {0: 'batch_size'}, 't': {0: 'batch_size'},
                                        'velocity': {0: 'batch_size'}})
            
            # Save config
            import json
            cfg_path = path.replace('.onnx', '_config.json')
            with open(cfg_path, 'w') as f:
                json.dump(self.wm.get_config(), f)
            
            messagebox.showinfo("Exported", f"WM exported to:\n{path}\n{cfg_path}")
        except Exception as e:
            messagebox.showerror("Export failed", str(e))

    def import_wm_onnx(self):
        if not HAS_ONNX:
            messagebox.showerror("Error", "ONNX not installed. Run: pip install onnx onnxruntime")
            return
        
        onnx_path = filedialog.askopenfilename(title="Select WM ONNX", filetypes=[("ONNX", "*.onnx")])
        if not onnx_path:
            return
        
        cfg_path = onnx_path.replace('.onnx', '_config.json')
        if not os.path.exists(cfg_path):
            messagebox.showerror("Error", f"Config file not found: {cfg_path}")
            return
        
        try:
            import json
            with open(cfg_path, 'r') as f:
                config = json.load(f)
            
            current_dim = self._global_action_dim()
            if config['action_dim'] != current_dim:
                messagebox.showerror("Action mismatch",
                    f"WM trained with action_dim={config['action_dim']} "
                    f"but current videos need action_dim={current_dim}.")
                return
            
            self.wm = ONNXWMWrapper(onnx_path, config, self.device)
            self.wm_status.config(
                text=f"WM loaded (ONNX, context={config['num_context']}, act={config['action_dim']})")
            self.wm_config_label.config(text="ONNX inference mode")
        except Exception as e:
            messagebox.showerror("Import failed", str(e))

    # ========== Inference ==========
    def _encode_frame_to_z(self):
        if self.game is None:
            return False
        size = self.vae.img_size
        frame = to_vae_size(self.game.render(), size)
        frame_t = (torch.from_numpy(frame.astype(np.float32) / 255.0)
                   .permute(2, 0, 1).contiguous().unsqueeze(0).to(self.device))
        with torch.no_grad():
            z = self.vae.encode(frame_t)
        return z.squeeze(0)

    def start_inference(self):
        if self.vae is None or self.wm is None:
            messagebox.showerror("Error", "Load/init VAE and WM first.")
            return
        if self.game is None:
            messagebox.showerror("Error", "Select a video first (Dataset tab).")
            return
        if self.inference_running:
            return
        if self.wm.action_dim != self._global_action_dim():
            messagebox.showerror("Error",
                f"WM action_dim={self.wm.action_dim} ≠ dataset action_dim="
                f"{self._global_action_dim()}.")
            return

        self._playback_running = False
        self.vae.eval(); self.wm.eval()
        self.advance_one_frame = False

        num_context = self.wm.num_context
        self.z_context_buffer = []
        
        orig_idx = self.game.current_idx
        for i in range(num_context):
            frame_idx = max(0, orig_idx - num_context + i)
            self.game.current_idx = frame_idx
            z = self._encode_frame_to_z()
            if z is not False:
                self.z_context_buffer.append(z)
        
        self.game.current_idx = orig_idx
        
        if len(self.z_context_buffer) < num_context:
            messagebox.showerror("Error", f"Need at least {num_context} frames for context.")
            return

        self.inference_running = True
        solver = self.solver_var.get()
        num_steps = int(self.num_steps_var.get())
        cfg_scale = float(self.cfg_scale_var.get())
        context_noise = float(self.context_noise_var.get())
        self.inference_status.config(
            text=f"Dreaming ({solver}, {num_steps} steps, CFG={cfg_scale:.2f}, noise={context_noise:.2f})")
        self.inference_tick()

    def stop_inference(self):
        self.inference_running = False
        self.inference_status.config(text="Stopped")

    def reset_inference(self):
        if self.vae is None or self.wm is None:
            return
        if self.game is None:
            return
        self.vae.eval(); self.wm.eval()
        self.z_context_buffer = None
        self.inference_status.config(text="Dream reset")

    def step_one_frame(self):
        self.advance_one_frame = True

    def inference_tick(self):
        if not self.inference_running:
            return
        if self.frame_wait_var.get():
            action = self._read_global_action()
            if not action.any() and not self.advance_one_frame:
                self.root.after(30, self.inference_tick)
                return
            if self.advance_one_frame:
                action = self._global_zero_action()
                self.advance_one_frame = False
        else:
            action = self._read_global_action()

        a_t = torch.from_numpy(np.asarray(action, dtype=np.float32)
                               ).unsqueeze(0).to(self.device)
        
        num_context = self.wm.num_context
        z_context = torch.stack(self.z_context_buffer[-num_context:]).unsqueeze(0).to(self.device)
        
        solver = self.solver_var.get()
        num_steps = int(self.num_steps_var.get())
        cfg_scale = float(self.cfg_scale_var.get())
        context_noise = float(self.context_noise_var.get())
        
        z_init = torch.randn(1, self.vae.latent_channels, self.vae.latent_size, self.vae.latent_size, device=self.device)
        
        with torch.no_grad():
            if solver == "Euler":
                z_pred = euler_solver(self.wm, z_init, z_context, a_t, num_steps, cfg_scale, self.device, context_noise=context_noise)
            elif solver == "Heun":
                z_pred = heun_solver(self.wm, z_init, z_context, a_t, num_steps, cfg_scale, self.device, context_noise=context_noise)
            elif solver == "Midpoint":
                z_pred = midpoint_solver(self.wm, z_init, z_context, a_t, num_steps, cfg_scale, self.device, context_noise=context_noise)
            else:
                z_pred = euler_solver(self.wm, z_init, z_context, a_t, num_steps, cfg_scale, self.device, context_noise=context_noise)
            
            recon = self.vae.decode(z_pred)

        self.z_context_buffer.append(z_pred.squeeze(0).cpu())
        if len(self.z_context_buffer) > num_context * 2:
            self.z_context_buffer = self.z_context_buffer[-num_context:]

        frame = (recon.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255
                 ).clip(0, 255).astype(np.uint8)
        self.display_frame(frame, self.inference_canvas, 'inference_photo')
        self.root.after(50, self.inference_tick)

if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()