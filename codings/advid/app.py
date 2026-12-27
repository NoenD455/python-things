import math
import os
import copy
import queue
import threading
import numpy as np
import torch
import torch.nn.functional as F
import tkinter as tk
from tkinter import ttk, filedialog, simpledialog, messagebox
from PIL import Image, ImageTk
import imageio
from model import (SmallUNet, solve_ode_fixed, solve_ode_ar, to_tensor_video, n_params)

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".gif", ".webm"}
INTERP_METHODS = {"Nearest": Image.NEAREST, "Bilinear": Image.BILINEAR, "Lanczos": Image.LANCZOS}

class ScrollableFrame(ttk.Frame):
    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        self.canvas = tk.Canvas(self, borderwidth=0, highlightthickness=0, bg="#f0f0f0")
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.scrollable_frame = ttk.Frame(self.canvas)
        self.scrollable_frame.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self._window = self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)
        self.canvas.bind_all("<Button-4>", lambda e: self.canvas.yview_scroll(-3, "units"))
        self.canvas.bind_all("<Button-5>", lambda e: self.canvas.yview_scroll(3, "units"))

    def _on_canvas_configure(self, event):
        self.canvas.itemconfig(self._window, width=event.width)

    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

def grid_video(vid_tensor, ncols=4, scale=2):
    F, C, H, W = vid_tensor.shape
    if C == 1:
        vid_tensor = vid_tensor.repeat(1, 3, 1, 1)
    imgs_u8 = ((vid_tensor.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    nrows = math.ceil(F / ncols)
    canvas = np.zeros((nrows * H, ncols * W, 3), np.uint8)
    for i in range(F):
        r, c = divmod(i, ncols)
        canvas[r * H:(r + 1) * H, c * W:(c + 1) * W] = imgs_u8[i]
    im = Image.fromarray(canvas)
    return im.resize((im.width * scale, im.height * scale), Image.NEAREST)

class VideoPlayer:
    def __init__(self, parent):
        self.label = ttk.Label(parent)
        self.label.pack(anchor="w", pady=4)
        self.frames = []
        self.current = 0
        self.playing = False
        self.delay = 100
        self._after_id = None

    def load(self, pil_frames):
        self.pause()
        self.frames = pil_frames
        self.current = 0
        if self.frames:
            self.show_frame()

    def show_single_frame(self, pil_img):
        self.pause()
        photo = ImageTk.PhotoImage(pil_img)
        self.label.configure(image=photo)
        self.label.image = photo

    def play(self):
        if not self.frames:
            return
        self.playing = True
        self.advance()

    def pause(self):
        self.playing = False
        if self._after_id:
            self.label.after_cancel(self._after_id)
            self._after_id = None

    def advance(self):
        if not self.playing or not self.frames:
            self.playing = False
            return
        self.show_frame()
        self.current = (self.current + 1) % len(self.frames)
        self._after_id = self.label.after(self.delay, self.advance)

    def show_frame(self):
        if not self.frames:
            return
        img = self.frames[self.current]
        photo = ImageTk.PhotoImage(img)
        self.label.configure(image=photo)
        self.label.image = photo

class LossPlot:
    W, H, P = 560, 170, 30
    def __init__(self, parent, title):
        ttk.Label(parent, text=title).pack(anchor="w")
        self.c = tk.Canvas(parent, width=self.W, height=self.H, bg="white", highlightthickness=1, highlightbackground="gray")
        self.c.pack(anchor="w", pady=(0, 6))
        self.draw([])

    def draw(self, pts):
        c, W, H, P = self.c, self.W, self.H, self.P
        c.delete("all")
        if len(pts) < 2:
            c.create_text(W // 2, H // 2, text="waiting for data", fill="gray")
            return
        latest = pts[-1]
        if len(pts) > 800: pts = pts[::len(pts) // 800 + 1]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        if y1 == y0: y1 = y0 + 1e-8
        X = lambda x: P + (x - x0) / max(x1 - x0, 1) * (W - 2 * P)
        Y = lambda y: H - P - (y - y0) / (y1 - y0) * (H - 2 * P)
        c.create_line(P, H - P, W - P, H - P, fill="gray")
        c.create_line(P, P, P, H - P, fill="gray")
        coords = [v for x, y in zip(xs, ys) for v in (X(x), Y(y))]
        c.create_line(*coords, fill="#c0392b", width=2)
        c.create_text(P + 4, P, anchor="nw", text=f"max {y1:.5f}")
        c.create_text(P + 4, H - P - 2, anchor="sw", text=f"min {y0:.5f}")
        c.create_text(W - P, H - 10, anchor="e", text=f"step {latest[0]}")
        c.create_text(W - P - 4, P, anchor="ne", text=f"latest {latest[1]:.5f}")

def load_videos(paths, q, width, height, frames, stride, channels_per_frame, class_idx, crop=True, interp="Lanczos"):
    out = []
    mode = "RGB" if channels_per_frame == 3 else "L"
    interp_method = INTERP_METHODS.get(interp, Image.LANCZOS)
    for p in paths:
        try:
            reader = imageio.get_reader(p)
            all_frames = []
            try:
                for frame in reader:
                    all_frames.append(frame)
            except Exception:
                pass
            reader.close()
            all_frames = all_frames[::stride]
            if len(all_frames) < frames:
                q.put(("data_status", f"skipped {os.path.basename(p)}: too short after stride ({len(all_frames)} < {frames})"))
                continue
            
            vid_data = []
            for frame in all_frames:
                if len(frame.shape) == 2:
                    frame = np.stack([frame] * 3, axis=-1)
                elif frame.shape[-1] == 4:
                    frame = frame[..., :3]
                pil_img = Image.fromarray(frame).convert(mode)
                if crop:
                    w, h = pil_img.size
                    s = min(w, h)
                    left, top = (w - s) // 2, (h - s) // 2
                    pil_img = pil_img.crop((left, top, left + s, top + s))
                pil_img = pil_img.resize((width, height), interp_method)
                arr = np.asarray(pil_img, dtype=np.uint8)
                if channels_per_frame == 1:
                    arr = np.expand_dims(arr, axis=-1)
                vid_data.append(arr)
            
            full_video = np.stack(vid_data)
            out.append((full_video, class_idx))
        except Exception as e:
            q.put(("data_status", f"skipped {os.path.basename(p)}: {e}"))
            
    if not out:
        q.put(("data", None))
        q.put(("data_status", "no readable videos were loaded"))
        return
    q.put(("data", out))

def folder_paths(folder):
    return [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if os.path.splitext(f)[1].lower() in VIDEO_EXTS]

def train_worker(cfg, model, ema_model, data, q, stop):
    try:
        torch.manual_seed(cfg["seed"])
        rng = np.random.default_rng(cfg["seed"])
        model.requires_grad_(True)
        ema_model.requires_grad_(False)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])

        q.put(("log", f"training Video Rectified Flow model ({cfg['mode']}) for {cfg['steps']} steps"))
        
        buf = []
        ema_decay = cfg["ema_decay"]
        C_pf = cfg["channels_per_frame"]
        num_frames = cfg["frames"]
        ar_frames_per_step = cfg.get("ar_frames_per_step", 1)

        if cfg["mode"] == "autoregressive":
            if ar_frames_per_step >= num_frames:
                raise ValueError("ar_frames_per_step must be less than total frames in window")
            context_frames = num_frames - ar_frames_per_step
        else:
            context_frames = 0

        def loss_fn(pred, target):
            l1 = F.l1_loss(pred, target) if cfg["w_l1"] > 0 else 0
            l2 = F.mse_loss(pred, target) if cfg["w_l2"] > 0 else 0
            return cfg["w_l1"] * l1 + cfg["w_l2"] * l2

        for step in range(1, cfg["steps"] + 1):
            if stop.is_set():
                q.put(("log", f"stopped at step {step - 1}"))
                break

            indices = rng.integers(0, len(data), cfg["batch"])
            batch_clips = []
            for i in indices:
                full_vid = data[i][0]
                N = full_vid.shape[0]
                if N <= num_frames:
                    start = 0
                else:
                    start = rng.integers(0, N - num_frames + 1)
                clip = full_vid[start : start + num_frames]
                batch_clips.append(clip)

            x0 = to_tensor_video(np.stack(batch_clips))
            B = x0.shape[0]
            class_idx = torch.tensor([data[i][1] for i in indices], device=x0.device, dtype=torch.long)

            if cfg["num_classes"] > 1 and cfg["cfg_dropout"] > 0:
                non_none_mask = class_idx != 0
                if non_none_mask.any():
                    dropout_mask = torch.rand(B, device=x0.device) < cfg["cfg_dropout"]
                    dropout_mask = dropout_mask & non_none_mask
                    class_idx = torch.where(dropout_mask, torch.full_like(class_idx, cfg["num_classes"]), class_idx)

            aug = None

            if cfg["mode"] == "fixed":
                t = torch.rand(B, device=x0.device)
                noise = torch.randn_like(x0)
                t_expand = t.view(-1, 1, 1, 1)
                x_t = (1 - t_expand) * x0 + t_expand * noise
                target_v = noise - x0
                pred_v = model(x_t, t, class_idx=class_idx, aug=aug)
                loss = loss_fn(pred_v, target_v)
            else:
                x0_5d = x0.view(B, num_frames, C_pf, cfg["height"], cfg["width"])
                x_target_5d = x0_5d[:, -ar_frames_per_step:]
                x_ctx_5d = x0_5d[:, :-ar_frames_per_step]

                x_target = x_target_5d.reshape(B, -1, cfg["height"], cfg["width"])
                x_ctx = x_ctx_5d.reshape(B, -1, cfg["height"], cfg["width"])

                t = torch.rand(B, device=x0.device)
                noise_target = torch.randn_like(x_target)
                t_expand = t.view(-1, 1, 1, 1)
                x_t = (1 - t_expand) * x_target + t_expand * noise_target

                df_sigma = cfg["df_train_sigma"]
                sigma = torch.zeros(B, num_frames, device=x0.device)
                sigma[:, -ar_frames_per_step:] = t.unsqueeze(1)

                if df_sigma > 0:
                    sigma[:, :-ar_frames_per_step] = df_sigma
                    noise_ctx = torch.randn_like(x_ctx)
                    x_ctx_noisy = x_ctx + df_sigma * noise_ctx
                else:
                    x_ctx_noisy = x_ctx

                x_in = torch.cat([x_ctx_noisy, x_t], dim=1)
                pred_v = model(x_in, t, sigma=sigma, class_idx=class_idx, aug=aug)
                target_v = noise_target - x_target
                loss = loss_fn(pred_v, target_v)

            opt.zero_grad()
            loss.backward()
            opt.step()

            if ema_decay > 0.0:
                with torch.no_grad():
                    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                        p_ema.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)

            buf.append((step, loss.item()))
            if len(buf) >= 10:
                q.put(("loss", buf))
                buf = []

            if step % cfg["preview"] == 0 or step == cfg["steps"]:
                with torch.no_grad():
                    if cfg["mode"] == "fixed":
                        init = torch.randn(1, C_pf * num_frames, cfg["height"], cfg["width"])
                        imgs = solve_ode_fixed(ema_model, init, steps=cfg["preview_steps"], solver=cfg["preview_solver"])
                        imgs = imgs.view(num_frames, C_pf, cfg["height"], cfg["width"])
                    else:
                        gen_frames = num_frames * 2
                        imgs = solve_ode_ar(ema_model, frames_to_gen=gen_frames, context_frames=num_frames - ar_frames_per_step,
                                           ar_frames_per_step=ar_frames_per_step,
                                           steps=cfg["preview_steps"], H=cfg["height"], W=cfg["width"],
                                           channels_per_frame=C_pf, device=x0.device)
                        imgs = imgs.view(gen_frames, C_pf, cfg["height"], cfg["width"])
                q.put(("preview", imgs))
                q.put(("log", f"step {step} loss {loss.item():.5f} | preview generated"))

        if buf: q.put(("loss", buf))
        q.put(("log", "training finished"))
    except Exception as e:
        q.put(("log", f"error: {e}"))

def sample_worker(model, cfg, q):
    try:
        C_pf = cfg["channels_per_frame"]
        num_frames = cfg["frames"]
        H, W = cfg["height"], cfg["width"]
        inf_steps = cfg["df_steps"] if cfg["mode"] == "autoregressive" else cfg["inf_steps"]
        inf_stoch = cfg["df_stoch"] if cfg["mode"] == "autoregressive" else cfg["stoch"]
        ar_frames_per_step = cfg.get("ar_frames_per_step", 1)

        def cb_fixed(i, x_curr):
            q.put(("step_status", f"Denoising step {i+1}/{inf_steps}...", cfg["mode"]))
            if cfg["show_process"]:
                reshaped = x_curr.view(num_frames, C_pf, H, W)
                last_frame = reshaped[-1:]
                q.put(("step", i, last_frame, cfg["mode"], inf_steps))

        def cb_ar(k, buffer):
            q.put(("step_status", f"Generated up to frame {k+1}/{cfg['frames_to_generate']}...", cfg["mode"]))
            if cfg["show_process"]:
                new_frame = buffer[:, k:k+1]
                q.put(("step", k, new_frame, cfg["mode"], cfg["frames_to_generate"]))

        if cfg["mode"] == "fixed":
            init = torch.randn(1, C_pf * num_frames, H, W)
            final = solve_ode_fixed(model, init, steps=inf_steps, solver=cfg["solver"], stoch=inf_stoch,
                                   class_idx=torch.tensor([cfg["class_idx"]]), cfg_scale=cfg["cfg_scale"],
                                   uncond_class_idx=model.num_classes, callback=cb_fixed)
            final = final.view(num_frames, C_pf, H, W)
        else:
            final = solve_ode_ar(model, frames_to_gen=cfg["frames_to_generate"], 
                                context_frames=num_frames - ar_frames_per_step,
                                ar_frames_per_step=ar_frames_per_step,
                                steps=inf_steps, H=H, W=W, channels_per_frame=C_pf, stoch=inf_stoch,
                                df_inf_sigma=cfg["df_inf_sigma"], callback=cb_ar,
                                solver=cfg["solver"], class_idx=torch.tensor([cfg["class_idx"]]),
                                cfg_scale=cfg["cfg_scale"], uncond_class_idx=model.num_classes)
            final = final.view(cfg["frames_to_generate"], C_pf, H, W)

        q.put(("final", final))
    except Exception as e:
        q.put(("status", f"error: {e}"))

class App:
    def __init__(self, root):
        self.root = root
        root.title("Tiny Video Rectified Flow U-Net")
        self.q = queue.Queue()
        self.stop = threading.Event()
        self.vars = {}
        self.data = []
        self.classes = ["none", "default"]
        self.model = None
        self.ema_model = None
        self.thread = None
        self.loss_hist = []
        self.generated_frames = []
        self.crop_mode_var = tk.BooleanVar(value=True)
        self.interp_var = tk.StringVar(value="Lanczos")
        self.show_process_var = tk.BooleanVar(value=False)
        self.mode_var = tk.StringVar(value="fixed")
        self.embed_t_var = tk.BooleanVar(value=True)
        self.up_method_var = tk.StringVar(value="transpose")

        settings_fields = [
            ("channels", "Channels per level (comma-sep)", "32,64,128"),
            ("width", "Image width", "32"),
            ("height", "Image height", "32"),
            ("channels_per_frame", "Channels per frame (1 or 3)", "1"),
            ("frames", "Frames (Fixed) / Window Size (AR)", "7"),
            ("ar_frames_per_step", "AR frames per step", "1"),
            ("df_train_sigma", "DF Noise Sigma (Train)", "0.5"),
            ("cfg_dropout", "CFG Dropout", "0.1"),
            ("w_l1", "Loss weight L1", "0.0"), ("w_l2", "Loss weight L2", "1.0"),
            ("lr", "Learning rate", "0.001"), ("batch", "Batch size", "4"),
            ("steps", "Training steps", "3000"), ("preview", "Preview every N steps", "250"),
            ("ema_decay", "EMA decay", "0.99"), ("seed", "Seed", "0"),
        ]
        for key, _, default in settings_fields:
            self.vars[key] = tk.StringVar(value=default)

        self.vars["frame_stride"] = tk.StringVar(value="1")

        infer_fields = [
            ("inf_steps", "Inference steps", "20"), ("stoch", "Stochasticity (SDE)", "0.0"),
            ("cfg_scale", "CFG scale", "3.0"),
            ("df_steps", "DF Steps (AR mode)", "10"), ("df_stoch", "DF Stoch (AR mode)", "0.0"),
            ("df_inf_sigma", "DF Noise Sigma (Inference)", "0.0"),
            ("frames_to_generate", "Frames to generate (AR only)", "16")
        ]
        for key, _, default in infer_fields:
            self.vars[key] = tk.StringVar(value=default)

        self.aug_vars = {}
        aug_fields = [
            ("zoom_prob", "Zoom prob", "0.0"), ("zoom_max", "Max zoom %", "0.2"),
            ("rot_prob", "Rotation prob", "0.0"), ("rot_max", "Max rotation (deg)", "15.0"),
            ("offset_prob", "Offset prob", "0.0"), ("offset_max", "Max offset", "0.2"),
            ("color_prob", "Color prob", "0.0"), ("color_max", "Max color shift", "0.3"),
            ("hflip_prob", "H-flip prob", "0.0"), ("vflip_prob", "V-flip prob", "0.0"),
        ]
        for key, _, default in aug_fields:
            self.aug_vars[key] = tk.StringVar(value=default)

        self.aug_pad_vars = {}
        for key in ["zoom", "rot", "offset"]:
            self.aug_pad_vars[key] = tk.StringVar(value="zeros")

        self.tell_aug_vars = {}
        for key in ["zoom", "rot", "offset", "color", "hflip", "vflip"]:
            self.tell_aug_vars[key] = tk.BooleanVar(value=False)

        self.offset_wrap_var = tk.BooleanVar(value=False)
        self.use_aug_var = tk.BooleanVar(value=False)
        self.preview_steps_var = tk.StringVar(value="20")
        self.preview_solver_var = tk.StringVar(value="Euler")

        self.layer_attn_vars = []
        self.layer_heads_vars = []
        self.layer_coordconv_vars = []
        self.layer_pad_vars = []

        nb = ttk.Notebook(root)
        nb.pack(fill="both", expand=True)
        for name, build in [("Dataset", self.build_dataset), ("Settings", self.build_settings),
                            ("Training", self.build_training), ("Inference", self.build_inference)]:
            f = ttk.Frame(nb, padding=8)
            nb.add(f, text=name)
            build(f)

        self.poll()
        self.root.after(100, self.rebuild_layer_controls)

    def poll(self):
        try:
            while True:
                tag, *payload = self.q.get_nowait()
                getattr(self, f"on_{tag}")(*payload)
        except queue.Empty:
            pass
        self.root.after(60, self.poll)

    def log(self, box, text):
        box.insert("end", text + "\n")
        box.see("end")

    def parse_channels(self, channels_str):
        try:
            channels = [int(x.strip()) for x in channels_str.split(",") if x.strip()]
            if len(channels) < 1:
                raise ValueError("Need at least 1 level")
            if any(ch < 1 for ch in channels):
                raise ValueError("All channels must be >= 1")
            return channels
        except Exception:
            raise ValueError("Invalid channels format. Use comma-separated integers like: 32,64,128")

    def rebuild_layer_controls(self):
        if not hasattr(self, 'layer_controls_frame'):
            return
        for widget in self.layer_controls_frame.winfo_children():
            widget.destroy()
        try:
            channels = self.parse_channels(self.vars["channels"].get())
        except ValueError:
            ttk.Label(self.layer_controls_frame, text="(enter valid channels)", foreground="red").pack(anchor="w")
            return

        self.layer_attn_vars = []
        self.layer_heads_vars = []
        self.layer_coordconv_vars = []
        self.layer_pad_vars = []

        header = ttk.Frame(self.layer_controls_frame)
        header.pack(fill="x", pady=(4, 2))
        ttk.Label(header, text="Layer", width=14).pack(side="left")
        ttk.Label(header, text="Attn", width=6).pack(side="left", padx=4)
        ttk.Label(header, text="Heads", width=6).pack(side="left", padx=4)
        ttk.Label(header, text="CoordConv", width=10).pack(side="left", padx=4)
        ttk.Label(header, text="Padding", width=10).pack(side="left", padx=4)
        ttk.Separator(self.layer_controls_frame, orient="horizontal").pack(fill="x", pady=2)

        for i, ch in enumerate(channels):
            row = ttk.Frame(self.layer_controls_frame)
            row.pack(fill="x", pady=1)
            ttk.Label(row, text=f"Layer {i} ({ch}ch)", width=14).pack(side="left")
            
            default_attn = (i == len(channels) - 1) and len(channels) > 1
            attn_var = tk.BooleanVar(value=default_attn)
            heads_var = tk.StringVar(value="4")
            cc_var = tk.BooleanVar(value=(i == 0))
            pad_var = tk.StringVar(value="zeros")

            self.layer_attn_vars.append(attn_var)
            self.layer_heads_vars.append(heads_var)
            self.layer_coordconv_vars.append(cc_var)
            self.layer_pad_vars.append(pad_var)

            ttk.Checkbutton(row, variable=attn_var).pack(side="left", padx=4)
            ttk.Entry(row, textvariable=heads_var, width=5).pack(side="left", padx=4)
            ttk.Checkbutton(row, variable=cc_var).pack(side="left", padx=4)
            ttk.Combobox(row, textvariable=pad_var, values=["zeros", "reflect", "replicate", "circular"], state="readonly", width=10).pack(side="left", padx=4)

        n_layers = len(channels)
        width = int(self.vars["width"].get() or 32)
        height = int(self.vars["height"].get() or 32)
        bneck_w = width // (2 ** (n_layers - 1))
        bneck_h = height // (2 ** (n_layers - 1))
        info_text = f"Bottleneck size: {bneck_w}x{bneck_h} | {n_layers} layer(s), {n_layers-1} downsample(s)"
        if bneck_w < 1 or bneck_h < 1:
            info_text += " WARNING: resolution too small for this many layers!"
        ttk.Label(self.layer_controls_frame, text=info_text, foreground="gray").pack(anchor="w", pady=(6, 2))

    def read_settings(self):
        v = self.vars
        av = self.aug_vars
        channels_list = self.parse_channels(v["channels"].get())
        n_layers = len(channels_list)
        coordconv_per_layer = [False] * n_layers
        attn_per_layer = [False] * n_layers
        heads_per_layer = [4] * n_layers
        pad_per_layer = ['zeros'] * n_layers

        if len(self.layer_coordconv_vars) == n_layers:
            coordconv_per_layer = [var.get() for var in self.layer_coordconv_vars]
            attn_per_layer = [var.get() for var in self.layer_attn_vars]
            pad_per_layer = [var.get() for var in self.layer_pad_vars]
            for i, var in enumerate(self.layer_heads_vars):
                try:
                    heads_per_layer[i] = max(1, int(var.get()))
                except ValueError:
                    heads_per_layer[i] = 4

        for i, (ch, heads) in enumerate(zip(channels_list, heads_per_layer)):
            if ch % heads != 0:
                h = heads
                while ch % h != 0 and h > 1:
                    h -= 1
                heads_per_layer[i] = h

        d = dict(
            channels_list=channels_list,
            coordconv_per_layer=coordconv_per_layer,
            attn_per_layer=attn_per_layer,
            heads_per_layer=heads_per_layer,
            pad_per_layer=pad_per_layer,
            up_method=self.up_method_var.get(),
            width=int(v["width"].get()),
            height=int(v["height"].get()),
            channels_per_frame=int(v["channels_per_frame"].get()),
            frames=int(v["frames"].get()),
            ar_frames_per_step=int(v["ar_frames_per_step"].get()),
            df_train_sigma=float(v["df_train_sigma"].get()),
            cfg_dropout=float(v["cfg_dropout"].get()),
            w_l1=float(v["w_l1"].get()), w_l2=float(v["w_l2"].get()),
            lr=float(v["lr"].get()), batch=int(v["batch"].get()),
            steps=int(v["steps"].get()), preview=int(v["preview"].get()),
            ema_decay=float(v["ema_decay"].get()), seed=int(v["seed"].get()),
            embed_t=self.embed_t_var.get(), num_classes=len(self.classes),
            mode=self.mode_var.get(),
            use_aug=self.use_aug_var.get(),
            zoom_prob=float(av["zoom_prob"].get()), zoom_max=float(av["zoom_max"].get()),
            rot_prob=float(av["rot_prob"].get()), rot_max=float(av["rot_max"].get()),
            offset_prob=float(av["offset_prob"].get()), offset_max=float(av["offset_max"].get()),
            offset_wrap=self.offset_wrap_var.get(), color_prob=float(av["color_prob"].get()),
            color_max=float(av["color_max"].get()), hflip_prob=float(av["hflip_prob"].get()),
            vflip_prob=float(av["vflip_prob"].get()),
            zoom_pad=self.aug_pad_vars["zoom"].get(),
            rot_pad=self.aug_pad_vars["rot"].get(),
            offset_pad=self.aug_pad_vars["offset"].get(),
            preview_steps=int(self.preview_steps_var.get()),
            preview_solver=self.preview_solver_var.get(),
            classes=self.classes,
            tell_aug=[
                self.tell_aug_vars["zoom"].get(),
                self.tell_aug_vars["rot"].get(),
                self.tell_aug_vars["offset"].get(),
                self.tell_aug_vars["color"].get(),
                self.tell_aug_vars["hflip"].get(),
                self.tell_aug_vars["vflip"].get(),
            ]
        )

        if d["channels_per_frame"] not in (1, 3):
            raise ValueError("channels_per_frame must be 1 or 3")
        if d["frames"] < 2:
            raise ValueError("frames must be at least 2")
        if d["ar_frames_per_step"] < 1:
            raise ValueError("ar_frames_per_step must be at least 1")
        if d["mode"] == "autoregressive" and d["ar_frames_per_step"] >= d["frames"]:
            raise ValueError("ar_frames_per_step must be less than frames")
        return d

    def read_inference(self):
        v = self.vars
        d = dict(
            inf_steps=int(v["inf_steps"].get()), stoch=float(v["stoch"].get()),
            df_steps=int(v["df_steps"].get()), df_stoch=float(v["df_stoch"].get()),
            df_inf_sigma=float(v["df_inf_sigma"].get()),
            cfg_scale=float(v["cfg_scale"].get()),
            frames_to_generate=int(v["frames_to_generate"].get()),
            solver=self.solver_var.get(),
            channels_per_frame=int(v["channels_per_frame"].get()),
            frames=int(v["frames"].get()),
            ar_frames_per_step=int(v["ar_frames_per_step"].get()),
            width=int(v["width"].get()), height=int(v["height"].get()),
            class_idx=self.class_var_inf.get(),
            mode=self.mode_var.get(),
            show_process=self.show_process_var.get()
        )
        if d["inf_steps"] < 1:
            raise ValueError("inference steps must be at least 1")
        return d

    def update_inference_classes(self):
        if not hasattr(self, 'inf_class_dropdown'):
            return
        self.inf_class_dropdown['values'] = self.classes
        current = self.inf_class_dropdown.get()
        if current not in self.classes:
            self.inf_class_dropdown.set(self.classes[0])

    def build_dataset(self, f):
        ttk.Label(f, text="Manage classes and load videos/GIFs for each class.").pack(anchor="w")
        
        stride_frame = ttk.Frame(f)
        stride_frame.pack(anchor="w", pady=6)
        ttk.Label(stride_frame, text="Frame Stride (subsample frames):").pack(side="left")
        ttk.Entry(stride_frame, textvariable=self.vars["frame_stride"], width=6).pack(side="left", padx=6)

        mode_frame = ttk.Frame(f)
        mode_frame.pack(anchor="w", pady=4)
        ttk.Radiobutton(mode_frame, text="1:1 center-crop + resize", variable=self.crop_mode_var, value=True).pack(anchor="w")
        ttk.Radiobutton(mode_frame, text="Stretch to fit", variable=self.crop_mode_var, value=False).pack(anchor="w")

        interp_frame = ttk.Frame(f)
        interp_frame.pack(anchor="w", pady=4)
        ttk.Label(interp_frame, text="Resize interpolation:").pack(side="left")
        ttk.Combobox(interp_frame, textvariable=self.interp_var, values=["Nearest", "Bilinear", "Lanczos"], state="readonly", width=10).pack(side="left", padx=6)

        class_frame = ttk.Frame(f)
        class_frame.pack(anchor="w", pady=6)
        ttk.Label(class_frame, text="Class:").pack(side="left")
        dataset_classes = [c for c in self.classes if c != "none"]
        self.class_var = tk.StringVar(value=dataset_classes[0] if dataset_classes else "")
        self.class_dropdown = ttk.Combobox(class_frame, textvariable=self.class_var, values=dataset_classes, state="readonly", width=15)
        self.class_dropdown.pack(side="left", padx=4)
        ttk.Button(class_frame, text="+", width=3, command=self.add_class).pack(side="left", padx=2)
        ttk.Button(class_frame, text="-", width=3, command=self.remove_class).pack(side="left", padx=2)

        bar = ttk.Frame(f)
        bar.pack(anchor="w", pady=6)
        ttk.Button(bar, text="Choose folder...", command=self.choose_folder).pack(side="left")
        ttk.Button(bar, text="Choose videos...", command=self.choose_videos).pack(side="left", padx=6)

        self.data_status = ttk.Label(f, text="No dataset loaded")
        self.data_status.pack(anchor="w")
        self.data_label = ttk.Label(f)
        self.data_label.pack(pady=6)

    def add_class(self):
        name = simpledialog.askstring("Add Class", "Enter class name:", parent=self.root)
        if name and name not in self.classes and name != "none":
            self.classes.append(name)
            dataset_classes = [c for c in self.classes if c != "none"]
            self.class_dropdown['values'] = dataset_classes
            if not self.class_var.get() or self.class_var.get() not in dataset_classes:
                self.class_var.set(dataset_classes[0] if dataset_classes else "")
            self.update_inference_classes()

    def remove_class(self):
        current = self.class_var.get()
        if current == "none" or not current:
            return messagebox.showwarning("Warning", "Select a class to remove")
        if messagebox.askyesno("Confirm", f"Remove class '{current}'?"):
            class_idx = self.classes.index(current)
            self.classes.remove(current)
            self.data = [(vid, c) for vid, c in self.data if c != class_idx]
            self.data = [(vid, c if c < class_idx else c - 1) for vid, c in self.data]
            dataset_classes = [c for c in self.classes if c != "none"]
            self.class_dropdown['values'] = dataset_classes
            if self.class_var.get() not in dataset_classes:
                self.class_var.set(dataset_classes[0] if dataset_classes else "")
            self.update_inference_classes()

    def choose_folder(self):
        folder = filedialog.askdirectory()
        if not folder:
            return
        self.load_paths(folder_paths(folder))

    def choose_videos(self):
        files = filedialog.askopenfilenames(title="Select videos", filetypes=[("Videos", " ".join("*" + e for e in sorted(VIDEO_EXTS))), ("All files", "*.*")])
        if not files:
            return
        self.load_paths(list(files))

    def load_paths(self, paths):
        if not paths:
            return self.data_status.config(text="No video files found")
        current_class = self.class_var.get()
        if current_class == "none" or current_class not in self.classes:
            return self.data_status.config(text="Select a valid class first")
        class_idx = self.classes.index(current_class)
        self.data_status.config(text=f"Loading {len(paths)} files for class '{current_class}'...")
        
        width = int(self.vars["width"].get())
        height = int(self.vars["height"].get())
        frames = int(self.vars["frames"].get())
        stride = int(self.vars["frame_stride"].get())
        channels_per_frame = int(self.vars["channels_per_frame"].get())
        crop = self.crop_mode_var.get()
        interp = self.interp_var.get()

        threading.Thread(target=load_videos, args=(paths, self.q, width, height, frames, stride, channels_per_frame, class_idx, crop, interp), daemon=True).start()

    def on_data(self, new_data):
        if new_data is None:
            return self.data_status.config(text="No videos loaded")
        new_class_idx = new_data[0][1]
        self.data = [d for d in self.data if d[1] != new_class_idx]
        self.data.extend(new_data)
        
        if len(self.data) > 0:
            preview_vid = self.data[0][0]
            preview_frame = preview_vid[0]
            if preview_frame.shape[-1] == 1:
                preview_frame = preview_frame.squeeze(-1)
            pil_img = Image.fromarray(preview_frame).resize((preview_frame.shape[1] * 4, preview_frame.shape[0] * 4), Image.NEAREST)
            photo = ImageTk.PhotoImage(pil_img)
            self.data_label.configure(image=photo)
            self.data_label.image = photo
            
        self.data_status.config(text=f"Total: {len(self.data)} videos")

    def on_data_status(self, text):
        self.data_status.config(text=text)

    def build_settings(self, f):
        scroll = ScrollableFrame(f)
        scroll.pack(fill="both", expand=True)
        inner = scroll.scrollable_frame

        columns = ttk.Frame(inner)
        columns.pack(fill="x", padx=4, pady=4)
        left = ttk.Frame(columns)
        left.pack(side="left", anchor="n", padx=(0, 12))
        right = ttk.Frame(columns)
        right.pack(side="left", anchor="n")

        ttk.Label(left, text="Basic Settings", font=("", 10, "bold")).pack(anchor="w", pady=(0, 4))
        settings_fields = [
            ("channels", "Channels per level", "32,64,128"),
            ("width", "Image width", "32"),
            ("height", "Image height", "32"),
            ("channels_per_frame", "Channels per frame", "1"),
            ("frames", "Frames (Fixed) / Window (AR)", "7"),
            ("ar_frames_per_step", "AR frames per step", "1"),
            ("df_train_sigma", "DF Noise Sigma (Train)", "0.5"),
            ("cfg_dropout", "CFG Dropout", "0.1"),
            ("w_l1", "Loss weight L1", "0.0"), ("w_l2", "Loss weight L2", "1.0"),
            ("lr", "Learning rate", "0.001"), ("batch", "Batch size", "4"),
            ("steps", "Training steps", "3000"), ("preview", "Preview every N steps", "250"),
            ("ema_decay", "EMA decay", "0.99"), ("seed", "Seed", "0"),
        ]
        form_frame = ttk.Frame(left)
        form_frame.pack(anchor="w", fill="x")
        for r, (key, label, _) in enumerate(settings_fields):
            ttk.Label(form_frame, text=label).grid(row=r, column=0, sticky="w", pady=2)
            ttk.Entry(form_frame, textvariable=self.vars[key], width=12).grid(row=r, column=1, padx=6, sticky="w")

        self.model_params = ttk.Label(left, text="")
        self.model_params.pack(anchor="w", pady=6)

        ttk.Checkbutton(left, text="Embed Timesteps (Required for RF)", variable=self.embed_t_var).pack(anchor="w", pady=4)
        ttk.Separator(left, orient="horizontal").pack(fill="x", pady=8)

        ttk.Label(left, text="Generation Mode:", font=("", 10, "bold")).pack(anchor="w")
        ttk.Radiobutton(left, text="Fixed Length Flow", variable=self.mode_var, value="fixed").pack(anchor="w")
        ttk.Radiobutton(left, text="Autoregressive (Diffusion Forcing)", variable=self.mode_var, value="autoregressive").pack(anchor="w")

        ttk.Separator(left, orient="horizontal").pack(fill="x", pady=8)
        ttk.Label(left, text="Upsample method:").pack(anchor="w")
        ttk.Combobox(left, textvariable=self.up_method_var, values=["transpose", "bilinear"], state="readonly", width=12).pack(anchor="w")
        ttk.Label(left, text="(Bilinear supports custom padding; Transpose uses zeros)", foreground="gray").pack(anchor="w")

        ttk.Separator(left, orient="horizontal").pack(fill="x", pady=8)
        ttk.Label(left, text="Per-Layer Configuration", font=("", 10, "bold")).pack(anchor="w")
        ttk.Label(left, text="(Changes when 'Channels per level' is edited)", foreground="gray").pack(anchor="w")
        self.layer_controls_frame = ttk.Frame(left)
        self.layer_controls_frame.pack(anchor="w", pady=4, fill="x")

        ttk.Label(right, text="Augmentations", font=("", 10, "bold")).pack(anchor="w", pady=(0, 4))
        ttk.Checkbutton(right, text="Enable augmentations", variable=self.use_aug_var).pack(anchor="w", pady=2)
        
        aug_frame = ttk.Frame(right)
        aug_frame.pack(anchor="w", pady=4)
        aug_fields = [
            ("zoom_prob", "Zoom prob", "0.0"), ("zoom_max", "Max zoom %", "0.2"),
            ("rot_prob", "Rotation prob", "0.0"), ("rot_max", "Max rotation (deg)", "15.0"),
            ("offset_prob", "Offset prob", "0.0"), ("offset_max", "Max offset", "0.2"),
            ("color_prob", "Color prob", "0.0"), ("color_max", "Max color shift", "0.3"),
            ("hflip_prob", "H-flip prob", "0.0"), ("vflip_prob", "V-flip prob", "0.0"),
        ]
        for r, (key, label, default) in enumerate(aug_fields):
            ttk.Label(aug_frame, text=label).grid(row=r, column=0, sticky="w", pady=2)
            ttk.Entry(aug_frame, textvariable=self.aug_vars[key], width=8).grid(row=r, column=1, padx=4, sticky="w")

        ttk.Checkbutton(right, text="Offset: wraparound (vs. zero-pad)", variable=self.offset_wrap_var).pack(anchor="w", pady=4)
        
        ttk.Label(right, text="Augmentation Padding:", font=("", 9, "bold")).pack(anchor="w", pady=(8, 0))
        pad_frame = ttk.Frame(right)
        pad_frame.pack(anchor="w", pady=2)
        for r, (key, label) in enumerate([("zoom", "Zoom"), ("rot", "Rotation"), ("offset", "Offset")]):
            ttk.Label(pad_frame, text=label).grid(row=r, column=0, sticky="w", padx=4)
            ttk.Combobox(pad_frame, textvariable=self.aug_pad_vars[key], values=["zeros", "reflect", "replicate", "circular"], state="readonly", width=10).grid(row=r, column=1, padx=4)

        ttk.Separator(right, orient="horizontal").pack(fill="x", pady=8)
        ttk.Label(right, text="Tell model about augmentation:").pack(anchor="w")
        tell_frame = ttk.Frame(right)
        tell_frame.pack(anchor="w", pady=2)
        for r, (key, label) in enumerate([("zoom", "Zoom"), ("rot", "Rotation"), ("offset", "Offset"),
                                          ("color", "Color"), ("hflip", "H-flip"), ("vflip", "V-flip")]):
            ttk.Checkbutton(tell_frame, text=label, variable=self.tell_aug_vars[key]).grid(row=r, column=0, sticky="w", padx=4)

        def on_channels_change(*_):
            self.rebuild_layer_controls()
            self.update_model_params()

        self.vars["channels"].trace_add("write", on_channels_change)
        for k in ("width", "height", "channels_per_frame", "frames", "ar_frames_per_step"):
            self.vars[k].trace_add("write", self.update_model_params)
        self.embed_t_var.trace_add("write", self.update_model_params)
        self.up_method_var.trace_add("write", self.update_model_params)
        self.mode_var.trace_add("write", self.update_model_params)

        self.update_model_params()

    def update_model_params(self, *_):
        try:
            channels_list = self.parse_channels(self.vars["channels"].get())
            n_layers = len(channels_list)
            width = int(self.vars["width"].get())
            height = int(self.vars["height"].get())
            c_pf = int(self.vars["channels_per_frame"].get())
            frames = int(self.vars["frames"].get())
            ar_frames_per_step = int(self.vars["ar_frames_per_step"].get())
            
            if width < 1 or height < 1 or c_pf not in (1, 3):
                raise ValueError

            coordconv_per_layer = [False] * n_layers
            attn_per_layer = [False] * n_layers
            heads_per_layer = [4] * n_layers
            pad_per_layer = ['zeros'] * n_layers

            if len(self.layer_coordconv_vars) == n_layers:
                coordconv_per_layer = [var.get() for var in self.layer_coordconv_vars]
                attn_per_layer = [var.get() for var in self.layer_attn_vars]
                pad_per_layer = [var.get() for var in self.layer_pad_vars]
                for i, var in enumerate(self.layer_heads_vars):
                    try:
                        heads_per_layer[i] = max(1, int(var.get()))
                    except ValueError:
                        heads_per_layer[i] = 4

            for i, (ch, heads) in enumerate(zip(channels_list, heads_per_layer)):
                if ch % heads != 0:
                    h = heads
                    while ch % h != 0 and h > 1:
                        h -= 1
                    heads_per_layer[i] = h

            m = SmallUNet(c_pf, frames, channels_list, coordconv_per_layer, attn_per_layer,
                          heads_per_layer, self.embed_t_var.get(),
                          num_classes=len(self.classes), mode=self.mode_var.get(),
                          pad_per_layer=pad_per_layer, up_method=self.up_method_var.get(),
                          ar_frames_per_step=ar_frames_per_step)
            n = n_params(m)
            warn = " (over 10M)" if n > 10_000_000 else ""
            self.model_params.config(text=f"Model params: {n:,}{warn}")
        except Exception:
            self.model_params.config(text="Enter valid numbers")

    def build_training(self, f):
        top = ttk.Frame(f)
        top.pack(anchor="w", fill="x")
        left = ttk.Frame(top)
        left.pack(side="left", anchor="n")
        right = ttk.Frame(top)
        right.pack(side="left", anchor="n", padx=16)

        bar = ttk.Frame(left)
        bar.pack(anchor="w")
        ttk.Button(bar, text="Initialize model", command=self.init_model).pack(side="left")
        ttk.Button(bar, text="Start training", command=self.start_train).pack(side="left", padx=6)
        ttk.Button(bar, text="Stop", command=self.stop.set).pack(side="left")

        io_bar = ttk.Frame(left)
        io_bar.pack(anchor="w", pady=6)
        ttk.Button(io_bar, text="Save model", command=self.save_model).pack(side="left")
        ttk.Button(io_bar, text="Load model", command=self.load_model).pack(side="left", padx=6)

        prev_frame = ttk.LabelFrame(left, text="Preview Settings", padding=6)
        prev_frame.pack(anchor="w", pady=6, fill="x")
        ttk.Label(prev_frame, text="Steps:").grid(row=0, column=0, sticky="w")
        ttk.Entry(prev_frame, textvariable=self.preview_steps_var, width=6).grid(row=0, column=1, padx=4)
        ttk.Label(prev_frame, text="Solver:").grid(row=0, column=2, sticky="w", padx=(10, 0))
        ttk.Combobox(prev_frame, textvariable=self.preview_solver_var, values=["Euler", "Midpoint", "Heun", "RK4"], state="readonly", width=8).grid(row=0, column=3, padx=4)

        self.plot = LossPlot(right, "Loss per step")
        self.preview_label = ttk.Label(right)
        self.preview_label.pack(anchor="w")

        self.log_box = tk.Text(f, height=8, width=90)
        self.log_box.pack(fill="x", pady=6)

    def save_model(self):
        if self.model is None:
            return self.log(self.log_box, "initialize a model first")
        path = filedialog.asksaveasfilename(defaultextension=".pth", filetypes=[("PyTorch", "*.pth *.pt")])
        if not path:
            return
        try:
            hp = self.read_settings()
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'ema_state_dict': self.ema_model.state_dict() if self.ema_model else None,
                'hyperparams': hp,
                'classes': self.classes,
            }, path)
            self.log(self.log_box, f"model saved to {path}")
        except Exception as e:
            self.log(self.log_box, f"save error: {e}")

    def load_model(self):
        path = filedialog.askopenfilename(filetypes=[("PyTorch", "*.pth *.pt")])
        if not path:
            return
        try:
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
            if 'classes' in checkpoint:
                self.classes = checkpoint['classes']
                dataset_classes = [c for c in self.classes if c != "none"]
                if hasattr(self, 'class_dropdown'):
                    self.class_dropdown['values'] = dataset_classes
                    if self.class_var.get() not in dataset_classes:
                        self.class_var.set(dataset_classes[0] if dataset_classes else "")
                self.update_inference_classes()

            if 'hyperparams' in checkpoint:
                hp = checkpoint['hyperparams']
                for k, v in hp.items():
                    if k in self.vars and k not in ("channels",):
                        self.vars[k].set(str(v))
                if 'channels_list' in hp:
                    self.vars["channels"].set(",".join(map(str, hp['channels_list'])))
                    self.rebuild_layer_controls()
                self._restore_layer_settings(hp)
                if 'embed_t' in hp: self.embed_t_var.set(hp['embed_t'])
                if 'use_aug' in hp: self.use_aug_var.set(hp['use_aug'])
                if 'mode' in hp: self.mode_var.set(hp['mode'])
                if 'up_method' in hp: self.up_method_var.set(hp['up_method'])
                if 'preview_steps' in hp: self.preview_steps_var.set(str(hp['preview_steps']))
                if 'preview_solver' in hp: self.preview_solver_var.set(hp['preview_solver'])
                if 'zoom_pad' in hp: self.aug_pad_vars["zoom"].set(hp['zoom_pad'])
                if 'rot_pad' in hp: self.aug_pad_vars["rot"].set(hp['rot_pad'])
                if 'offset_pad' in hp: self.aug_pad_vars["offset"].set(hp['offset_pad'])
                if 'offset_wrap' in hp: self.offset_wrap_var.set(hp['offset_wrap'])
                for k in ["zoom", "rot", "offset", "color", "hflip", "vflip"]:
                    if f"{k}_prob" in hp: self.aug_vars[f"{k}_prob"].set(str(hp[f"{k}_prob"]))
                    if f"{k}_max" in hp: self.aug_vars[f"{k}_max"].set(str(hp[f"{k}_max"]))
                if 'tell_aug' in hp and len(hp['tell_aug']) == 6:
                    for i, k in enumerate(["zoom", "rot", "offset", "color", "hflip", "vflip"]):
                        self.tell_aug_vars[k].set(hp['tell_aug'][i])

            self.init_model()
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            if 'ema_state_dict' in checkpoint and checkpoint['ema_state_dict']:
                self.ema_model.load_state_dict(checkpoint['ema_state_dict'])
            self.log(self.log_box, f"model loaded from {path}")
        except Exception as e:
            self.log(self.log_box, f"load error: {e}")

    def _restore_layer_settings(self, hp):
        n_layers = len(hp.get('channels_list', []))
        if (len(self.layer_attn_vars) == n_layers and
            'attn_per_layer' in hp and 'heads_per_layer' in hp and 'coordconv_per_layer' in hp):
            for i in range(n_layers):
                self.layer_attn_vars[i].set(hp['attn_per_layer'][i])
                self.layer_heads_vars[i].set(str(hp['heads_per_layer'][i]))
                self.layer_coordconv_vars[i].set(hp['coordconv_per_layer'][i])
            if 'pad_per_layer' in hp and len(self.layer_pad_vars) == n_layers:
                for i in range(n_layers):
                    self.layer_pad_vars[i].set(hp['pad_per_layer'][i])
            self.update_model_params()

    def init_model(self):
        try:
            cfg = self.read_settings()
        except ValueError as e:
            return self.log(self.log_box, f"settings error: {e}")

        if self.thread and self.thread.is_alive():
            return self.log(self.log_box, "stop training first")

        torch.manual_seed(cfg["seed"])
        self.model = SmallUNet(cfg["channels_per_frame"], cfg["frames"], cfg["channels_list"],
                               cfg["coordconv_per_layer"], cfg["attn_per_layer"],
                               cfg["heads_per_layer"], cfg["embed_t"],
                               num_classes=cfg["num_classes"], mode=cfg["mode"],
                               pad_per_layer=cfg["pad_per_layer"], up_method=cfg["up_method"],
                               ar_frames_per_step=cfg["ar_frames_per_step"])
        self.ema_model = copy.deepcopy(self.model)
        self.ema_model.requires_grad_(False)
        self.ema_model.eval()

        self.loss_hist = []
        self.plot.draw([])
        self.log(self.log_box, f"model initialized ({n_params(self.model):,} params, mode: {cfg['mode']}, {len(cfg['channels_list'])} layers)")

    def start_train(self):
        if not self.data:
            return self.log(self.log_box, "load a dataset first")
        if self.model is None:
            return self.log(self.log_box, "initialize the model first")
        if self.thread and self.thread.is_alive():
            return self.log(self.log_box, "already training")

        try:
            cfg = self.read_settings()
        except ValueError as e:
            return self.log(self.log_box, f"settings error: {e}")

        self.stop.clear()
        self.loss_hist = []
        self.plot.draw([])
        self.thread = threading.Thread(target=train_worker, args=(cfg, self.model, self.ema_model, self.data, self.q, self.stop), daemon=True)
        self.thread.start()

    def on_log(self, text):
        self.log(self.log_box, text)

    def on_loss(self, batch):
        self.loss_hist.extend(batch)
        self.plot.draw(self.loss_hist)

    def on_preview(self, vid_tensor):
        pil_img = grid_video(vid_tensor, ncols=4, scale=2)
        photo = ImageTk.PhotoImage(pil_img)
        self.preview_label.configure(image=photo)
        self.preview_label.image = photo

    def build_inference(self, f):
        top = ttk.Frame(f)
        top.pack(anchor="w", fill="x")
        left = ttk.Frame(top)
        left.pack(side="left", anchor="n")
        right = ttk.Frame(top)
        right.pack(side="left", anchor="n", padx=16)

        infer_fields = [
            ("inf_steps", "Inference steps", "20"), ("stoch", "Stochasticity (SDE)", "0.0"),
            ("cfg_scale", "CFG scale", "3.0"),
            ("df_steps", "DF Steps (AR mode)", "10"), ("df_stoch", "DF Stoch (AR mode)", "0.0"),
            ("df_inf_sigma", "DF Noise Sigma (Inf)", "0.0")
        ]
        r = 0
        for key, label, default in infer_fields:
            ttk.Label(left, text=label).grid(row=r, column=0, sticky="w", pady=2)
            ttk.Entry(left, textvariable=self.vars[key], width=12).grid(row=r, column=1, padx=6, sticky="w")
            r += 1

        ttk.Label(right, text="Generate class:").pack(anchor="w", pady=(0, 2))
        self.class_var_inf = tk.IntVar(value=0)
        self.inf_class_dropdown = ttk.Combobox(right, values=self.classes, state="readonly", width=15)
        self.inf_class_dropdown.pack(anchor="w")

        def _on_class_selected(_e=None):
            name = self.inf_class_dropdown.get()
            if name in self.classes:
                self.class_var_inf.set(self.classes.index(name))

        self.inf_class_dropdown.bind("<<ComboboxSelected>>", _on_class_selected)
        if self.classes:
            self.inf_class_dropdown.set(self.classes[0])
            self.class_var_inf.set(0)

        ttk.Label(right, text="ODE/SDE Solver:").pack(anchor="w", pady=(8, 4))
        self.solver_var = tk.StringVar(value="Euler")
        ttk.Combobox(right, textvariable=self.solver_var, values=["Euler", "Midpoint", "Heun", "RK4"], state="readonly", width=10).pack(anchor="w")

        ttk.Separator(right, orient="horizontal").pack(fill="x", pady=8)
        ttk.Label(right, text="Frames to generate (AR mode):").pack(anchor="w")
        ttk.Entry(right, textvariable=self.vars["frames_to_generate"], width=8).pack(anchor="w")

        ttk.Checkbutton(right, text="Show generation process", variable=self.show_process_var).pack(anchor="w", pady=(10, 0))

        bar = ttk.Frame(f)
        bar.pack(anchor="w", pady=10)
        ttk.Button(bar, text="Generate Video", command=self.run_sample).pack(side="left")
        ttk.Button(bar, text="Save as GIF/MP4", command=self.save_video).pack(side="left", padx=6)

        self.player_controls = ttk.Frame(f)
        self.player_controls.pack(anchor="w")
        ttk.Button(self.player_controls, text="Play", command=self.play_video).pack(side="left", padx=4)
        ttk.Button(self.player_controls, text="Pause", command=self.pause_video).pack(side="left", padx=4)

        self.inf_status = ttk.Label(f, text="")
        self.inf_status.pack(anchor="w", pady=4)
        self.step_label = ttk.Label(f, text="")
        self.step_label.pack(anchor="w")

        ttk.Label(f, text="Generated Video:").pack(anchor="w", pady=(8, 0))
        self.video_player = VideoPlayer(f)

    def play_video(self):
        self.video_player.play()

    def pause_video(self):
        self.video_player.pause()

    def run_sample(self):
        if self.ema_model is None:
            return self.inf_status.config(text="initialize and train the model first")
        try:
            cfg = self.read_inference()
            class_name = self.inf_class_dropdown.get()
            if class_name in self.classes:
                cfg["class_idx"] = self.classes.index(class_name)
            else:
                return self.inf_status.config(text="select a valid class first")
        except ValueError as e:
            return self.inf_status.config(text=f"settings error: {e}")

        if cfg["cfg_scale"] > 1.0 and self.model.num_classes <= 1:
            self.inf_status.config(text="warning: CFG needs >1 class to work")

        self.inf_status.config(text=f"sampling with {cfg['solver']} solver...")
        self.video_player.pause()
        self.generated_frames = []
        threading.Thread(target=sample_worker, args=(self.ema_model, cfg, self.q), daemon=True).start()

    def on_step_status(self, text, mode):
        self.step_label.config(text=text)

    def on_step(self, i, tensor, mode, total):
        if tensor.dim() == 5:
            frame = tensor[0, -1]
        elif tensor.dim() == 4:
            frame = tensor[-1]
        else:
            frame = tensor
            
        C, H, W = frame.shape
        if C == 1:
            frame = frame.repeat(3, 1, 1)
        img_np = ((frame.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
        pil_img = Image.fromarray(img_np).resize((W * 4, H * 4), Image.NEAREST)
        self.video_player.show_single_frame(pil_img)

    def on_final(self, vid_tensor):
        F_frames, C, H, W = vid_tensor.shape
        pil_frames = []
        for i in range(F_frames):
            frame = vid_tensor[i]
            if C == 1:
                frame = frame.repeat(3, 1, 1)
            img_np = ((frame.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
            pil_img = Image.fromarray(img_np).resize((W * 4, H * 4), Image.NEAREST)
            pil_frames.append(pil_img)
            
        self.generated_frames = pil_frames
        self.video_player.load(pil_frames)
        self.inf_status.config(text="generation complete — use Play/Pause to watch")
        self.step_label.config(text="")

    def save_video(self):
        if not self.generated_frames:
            return messagebox.showwarning("Warning", "Generate a video first")
        path = filedialog.asksaveasfilename(defaultextension=".gif", filetypes=[("GIF", "*.gif"), ("MP4", "*.mp4")])
        if not path:
            return
        try:
            frames_np = [np.asarray(f) for f in self.generated_frames]
            imageio.mimsave(path, frames_np, fps=10)
            self.inf_status.config(text=f"Video saved to {path}")
        except Exception as e:
            self.inf_status.config(text=f"Save error: {e}")

    def on_status(self, text):
        self.inf_status.config(text=text)

if __name__ == "__main__":
    root = tk.Tk()
    root.geometry("900x700")
    App(root)
    root.mainloop()