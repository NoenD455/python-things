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
from model import (SmallUNet, solve_ode, to_tensor, to_uint8, n_params, BatchAugmenter)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
INTERP_METHODS = {"Nearest": Image.NEAREST, "Bilinear": Image.BILINEAR, "Lanczos": Image.LANCZOS}

def grid(imgs_u8, ncols=4, scale=2):
    n, h, w, _ = imgs_u8.shape
    nrows = math.ceil(n / ncols)
    canvas = np.zeros((nrows * h, ncols * w, 3), np.uint8)
    for i in range(n):
        r, c = divmod(i, ncols)
        canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = imgs_u8[i]
    im = Image.fromarray(canvas)
    return im.resize((im.width * scale, im.height * scale), Image.NEAREST)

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

def load_images(paths, q, width, height, class_idx, crop=True, interp="Lanczos"):
    interp_method = INTERP_METHODS.get(interp, Image.LANCZOS)
    out = []
    for p in paths:
        try:
            im = Image.open(p).convert("RGB")
        except Exception as e:
            q.put(("data_status", f"skipped {os.path.basename(p)}: {e}"))
            continue
        if crop:
            w, h = im.size
            s = min(w, h)
            left, top = (w - s) // 2, (h - s) // 2
            im = im.crop((left, top, left + s, top + s))
            im = im.resize((width, height), interp_method)
        else:
            im = im.resize((width, height), interp_method)
        out.append((np.asarray(im, dtype=np.uint8), class_idx))
    if not out:
        q.put(("data", None))
        q.put(("data_status", "no readable images were loaded"))
        return
    q.put(("data", out))

def folder_paths(folder):
    return [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if os.path.splitext(f)[1].lower() in IMAGE_EXTS]

def train_worker(cfg, model, ema_model, data, q, stop):
    try:
        torch.manual_seed(cfg["seed"])
        rng = np.random.default_rng(cfg["seed"])
        model.requires_grad_(True)
        ema_model.requires_grad_(False)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
        
        q.put(("log", f"training Rectified Flow model for {cfg['steps']} steps"))
        if cfg["num_classes"] > 1:
            q.put(("log", f"using adaGN + CFG with {cfg['num_classes']} classes"))
            
        buf = []
        ema_decay = cfg["ema_decay"]
        augmenter = BatchAugmenter(cfg) if cfg.get("use_aug", False) else None
        
        def loss_fn(pred, target):
            l1 = F.l1_loss(pred, target) if cfg["w_l1"] > 0 else 0
            l2 = F.mse_loss(pred, target) if cfg["w_l2"] > 0 else 0
            return cfg["w_l1"] * l1 + cfg["w_l2"] * l2

        for step in range(1, cfg["steps"] + 1):
            if stop.is_set():
                q.put(("log", f"stopped at step {step - 1}"))
                break
                
            indices = rng.integers(0, len(data), cfg["batch"])
            batch_data = [data[i] for i in indices]
            x0_list = [d[0] for d in batch_data]
            class_list = [d[1] for d in batch_data]
            
            target_h = cfg["height"]
            target_w = cfg["width"]
            resized_list = []
            for img in x0_list:
                if img.shape[0] != target_h or img.shape[1] != target_w:
                    pil_img = Image.fromarray(img)
                    pil_img = pil_img.resize((target_w, target_h), Image.LANCZOS)
                    resized_list.append(np.asarray(pil_img, dtype=np.uint8))
                else:
                    resized_list.append(img)
                    
            x0 = to_tensor(np.stack(resized_list))
            if cfg["img_ch"] == 1:
                x0 = x0.mean(dim=1, keepdim=True)
                
            class_idx = torch.tensor(class_list, device=x0.device, dtype=torch.long)
            if cfg["num_classes"] > 1 and cfg["cfg_dropout"] > 0:
                non_none_mask = class_idx != 0
                if non_none_mask.any():
                    dropout_mask = torch.rand(cfg["batch"], device=x0.device) < cfg["cfg_dropout"]
                    dropout_mask = dropout_mask & non_none_mask
                    class_idx = torch.where(dropout_mask, torch.full_like(class_idx, cfg["num_classes"]), class_idx)
                    
            aug = None
            if augmenter is not None:
                x0, aug = augmenter(x0)
                if aug is not None:
                    tell_mask = torch.tensor(cfg["tell_aug"], device=x0.device, dtype=torch.float32)
                    aug = aug * tell_mask
                    if not tell_mask.any():
                        aug = None
                        
            t = torch.rand(x0.size(0), device=x0.device)
            noise = torch.randn_like(x0)
            t_expand = t.view(-1, 1, 1, 1)
            x_t = (1 - t_expand) * x0 + t_expand * noise
            target_v = noise - x0
            pred_v = model(x_t, t, class_idx=class_idx, aug=aug)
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
                    n_imgs = 18
                    init = torch.randn(n_imgs, cfg["img_ch"], cfg["height"], cfg["width"])
                    class_indices = torch.zeros(n_imgs, dtype=torch.long)
                    class_indices[0:6] = 0
                    fixed_class = 1 if cfg["num_classes"] > 1 else 0
                    class_indices[6:12] = fixed_class
                    if cfg["num_classes"] > 1:
                        class_indices[12:18] = torch.randint(1, cfg["num_classes"], (6,))
                    if not cfg.get("preview_class_cond", True):
                        class_indices = None
                    aug_input = None
                    if cfg.get("use_aug") and cfg.get("preview_aug_cond", False):
                        aug_input = torch.zeros(n_imgs, 7)
                    imgs = solve_ode(ema_model, init, steps=cfg["preview_steps"],
                                     solver=cfg["preview_solver"],
                                     class_idx=class_indices, aug=aug_input)
                q.put(("preview", to_uint8(imgs)))
                class_name = cfg["classes"][fixed_class] if fixed_class < len(cfg["classes"]) else "none"
                q.put(("log", f"step {step} loss {loss.item():.5f} | preview: uncond | {class_name} | random"))
                
        if buf: q.put(("loss", buf))
        q.put(("log", "training finished"))
    except Exception as e:
        q.put(("log", f"error: {e}"))

def sample_worker(model, cfg, q):
    try:
        def cb(i, x0):
            if cfg["show_process"]:
                q.put(("step", i, to_uint8(x0)))
                
        init = torch.randn(cfg["n_images"], cfg["img_ch"], cfg["height"], cfg["width"])
        class_idx = torch.full((cfg["n_images"],), cfg["class_idx"], device=init.device, dtype=torch.long)
        aug = None
        if cfg.get("use_aug_inference", False):
            aug_vals = cfg.get("aug_inference", [0.0] * 7)
            aug = torch.tensor([aug_vals] * cfg["n_images"], device=init.device, dtype=torch.float32)
            
        final = solve_ode(model, init, steps=cfg["inf_steps"], solver=cfg["solver"],
                         stoch=cfg["stoch"], callback=cb,
                         class_idx=class_idx, cfg_scale=cfg["cfg_scale"],
                         uncond_class_idx=model.num_classes, aug=aug)
        q.put(("final", to_uint8(final)))
    except Exception as e:
        q.put(("status", f"error: {e}"))

class App:
    def __init__(self, root):
        self.root = root
        root.title("Tiny Rectified Flow U-Net")
        self.q = queue.Queue()
        self.stop = threading.Event()
        self.vars = {}
        self.data = []
        self.classes = ["none", "default"]
        self.model = None
        self.ema_model = None
        self.thread = None
        self.loss_hist = []
        self.embed_t_var = tk.BooleanVar(value=True)
        self.show_process_var = tk.BooleanVar(value=False)
        self.crop_mode_var = tk.BooleanVar(value=True)
        self.interp_var = tk.StringVar(value="Lanczos")
        self.up_method_var = tk.StringVar(value="transpose")
        
        settings_fields = [
            ("channels", "Channels per level (comma-sep)", "32,64,128"),
            ("width", "Image width", "32"),
            ("height", "Image height", "32"), ("img_ch", "Image channels (1 or 3)", "1"),
            ("w_l1", "Loss weight L1", "0.0"), ("w_l2", "Loss weight L2", "1.0"),
            ("lr", "Learning rate", "0.001"), ("batch", "Batch size", "64"),
            ("steps", "Training steps", "3000"), ("preview", "Preview every N steps", "250"),
            ("ema_decay", "EMA decay (0 to disable)", "0.99"),
            ("cfg_dropout", "CFG dropout (0 to disable)", "0.1"), ("seed", "Seed", "0"),
        ]
        for key, _, default in settings_fields:
            self.vars[key] = tk.StringVar(value=default)
            
        infer_fields = [
            ("inf_steps", "Inference steps", "20"), ("stoch", "Stochasticity (SDE)", "0.0"),
            ("n_images", "Images to generate", "4"), ("cfg_scale", "CFG scale", "3.0"),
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
        self.inf_aug_vars = {}
        for key, _, from_, to in [("zoom", "Zoom", 0.0, 2.0), ("rot", "Rotation", -180.0, 180.0),
                                  ("off_x", "Offset X", -1.0, 1.0), ("off_y", "Offset Y", -1.0, 1.0),
                                  ("color", "Color", -1.0, 1.0), ("hflip", "H-flip", 0.0, 1.0),
                                  ("vflip", "V-flip", 0.0, 1.0)]:
            self.inf_aug_vars[key] = tk.DoubleVar(value=0.0)
            
        self.use_aug_inf_var = tk.BooleanVar(value=False)
        self.preview_steps_var = tk.StringVar(value="20")
        self.preview_solver_var = tk.StringVar(value="Euler")
        self.preview_class_cond_var = tk.BooleanVar(value=True)
        self.preview_aug_cond_var = tk.BooleanVar(value=False)
        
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

    def show(self, label, pil_img):
        photo = ImageTk.PhotoImage(pil_img)
        label.configure(image=photo)
        label.image = photo

    def log(self, box, text):
        box.insert("end", text + "\n")
        box.see("end")

    def form(self, parent, fields, row0=0):
        for r, (key, label, _) in enumerate(fields, start=row0):
            ttk.Label(parent, text=label).grid(row=r, column=0, sticky="w", pady=2)
            ttk.Entry(parent, textvariable=self.vars[key], width=14).grid(row=r, column=1, padx=6, sticky="w")
        return row0 + len(fields)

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
            img_ch=int(v["img_ch"].get()),
            w_l1=float(v["w_l1"].get()), w_l2=float(v["w_l2"].get()),
            lr=float(v["lr"].get()), batch=int(v["batch"].get()),
            steps=int(v["steps"].get()), preview=int(v["preview"].get()),
            ema_decay=float(v["ema_decay"].get()), cfg_dropout=float(v["cfg_dropout"].get()),
            seed=int(v["seed"].get()),
            embed_t=self.embed_t_var.get(), num_classes=len(self.classes),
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
            preview_class_cond=self.preview_class_cond_var.get(),
            preview_aug_cond=self.preview_aug_cond_var.get(),
            classes=self.classes,
            tell_aug=[
                self.tell_aug_vars["zoom"].get(),
                self.tell_aug_vars["rot"].get(),
                self.tell_aug_vars["offset"].get(),
                self.tell_aug_vars["offset"].get(),
                self.tell_aug_vars["color"].get(),
                self.tell_aug_vars["hflip"].get(),
                self.tell_aug_vars["vflip"].get(),
            ]
        )
        if d["img_ch"] not in (1, 3): raise ValueError("img_ch must be 1 or 3")
        if not (0.0 <= d["ema_decay"] <= 1.0): raise ValueError("ema_decay must be between 0 and 1")
        n_down = n_layers - 1
        if d["width"] % (2 ** n_down) != 0 or d["height"] % (2 ** n_down) != 0:
            raise ValueError(f"Width/height must be divisible by {2 ** n_down} for {n_layers} layers")
        return d

    def read_inference(self):
        v = self.vars
        d = dict(
            inf_steps=int(v["inf_steps"].get()), stoch=float(v["stoch"].get()),
            n_images=int(v["n_images"].get()), cfg_scale=float(v["cfg_scale"].get()),
            show_process=self.show_process_var.get(), solver=self.solver_var.get(),
            img_ch=int(v["img_ch"].get()), width=int(v["width"].get()),
            height=int(v["height"].get()), class_idx=self.class_var_inf.get(),
            use_aug_inference=self.use_aug_inf_var.get(),
            aug_inference=[self.inf_aug_vars[k].get() for k in ["zoom", "rot", "off_x", "off_y", "color", "hflip", "vflip"]]
        )
        if d["inf_steps"] < 1: raise ValueError("inference steps must be at least 1")
        if d["n_images"] < 1: raise ValueError("must generate at least 1 image")
        if d["img_ch"] not in (1, 3): raise ValueError("img_ch must be 1 or 3")
        return d

    def update_inf_class_dropdown(self):
        if hasattr(self, 'inf_class_dropdown'):
            self.inf_class_dropdown['values'] = self.classes
            if self.class_var_inf.get() not in self.classes:
                self.class_var_inf.set(self.classes[0] if self.classes else "")

    def update_dataset_class_dropdown(self):
        if hasattr(self, 'class_dropdown'):
            dataset_classes = [c for c in self.classes if c != "none"]
            self.class_dropdown['values'] = dataset_classes
            if self.class_var.get() not in dataset_classes:
                self.class_var.set(dataset_classes[0] if dataset_classes else "")

    def build_dataset(self, f):
        ttk.Label(f, text="Manage classes and load images for each class.").pack(anchor="w")
        class_frame = ttk.Frame(f)
        class_frame.pack(anchor="w", pady=6)
        ttk.Label(class_frame, text="Class:").pack(side="left")
        dataset_classes = [c for c in self.classes if c != "none"]
        self.class_var = tk.StringVar(value=dataset_classes[0] if dataset_classes else "")
        self.class_dropdown = ttk.Combobox(class_frame, textvariable=self.class_var, values=dataset_classes, state="readonly", width=15)
        self.class_dropdown.pack(side="left", padx=4)
        ttk.Button(class_frame, text="+", width=3, command=self.add_class).pack(side="left", padx=2)
        ttk.Button(class_frame, text="-", width=3, command=self.remove_class).pack(side="left", padx=2)
        ttk.Button(class_frame, text="Rename", command=self.rename_class).pack(side="left", padx=2)
        
        mode_frame = ttk.Frame(f)
        mode_frame.pack(anchor="w", pady=4)
        ttk.Radiobutton(mode_frame, text="1:1 center-crop + resize", variable=self.crop_mode_var, value=True).pack(anchor="w")
        ttk.Radiobutton(mode_frame, text="Stretch to fit", variable=self.crop_mode_var, value=False).pack(anchor="w")
        
        interp_frame = ttk.Frame(f)
        interp_frame.pack(anchor="w", pady=4)
        ttk.Label(interp_frame, text="Resize interpolation:").pack(side="left")
        ttk.Combobox(interp_frame, textvariable=self.interp_var, values=["Nearest", "Bilinear", "Lanczos"], state="readonly", width=10).pack(side="left", padx=6)
        
        bar = ttk.Frame(f)
        bar.pack(anchor="w", pady=6)
        ttk.Button(bar, text="Choose folder...", command=self.choose_folder).pack(side="left")
        ttk.Button(bar, text="Choose images...", command=self.choose_images).pack(side="left", padx=6)
        
        self.data_status = ttk.Label(f, text="No dataset loaded")
        self.data_status.pack(anchor="w")
        self.data_label = ttk.Label(f)
        self.data_label.pack(pady=6)

    def add_class(self):
        name = simpledialog.askstring("Add Class", "Enter class name:", parent=self.root)
        if name and name not in self.classes and name != "none":
            self.classes.append(name)
            self.update_dataset_class_dropdown()
            self.update_inf_class_dropdown()

    def remove_class(self):
        current = self.class_var.get()
        if current == "none" or current not in self.classes:
            messagebox.showwarning("Warning", "Cannot remove the 'none' class")
            return
        if len([c for c in self.classes if c != "none"]) <= 1:
            messagebox.showwarning("Warning", "Cannot remove the last usable class")
            return
        if messagebox.askyesno("Confirm", f"Remove class '{current}'?"):
            class_idx = self.classes.index(current)
            self.classes.remove(current)
            self.data = [(img, c) for img, c in self.data if c != class_idx]
            self.data = [(img, c if c < class_idx else c - 1) for img, c in self.data]
            self.update_dataset_class_dropdown()
            self.update_inf_class_dropdown()

    def rename_class(self):
        current = self.class_var.get()
        if current == "none":
            messagebox.showwarning("Warning", "Cannot rename the 'none' class")
            return
        new_name = simpledialog.askstring("Rename Class", f"New name for '{current}':", initialvalue=current, parent=self.root)
        if new_name and new_name != current and new_name not in self.classes and new_name != "none":
            idx = self.classes.index(current)
            self.classes[idx] = new_name
            self.update_dataset_class_dropdown()
            self.update_inf_class_dropdown()

    def choose_folder(self):
        folder = filedialog.askdirectory()
        if not folder: return
        self.load_paths(folder_paths(folder))

    def choose_images(self):
        files = filedialog.askopenfilenames(title="Select images", filetypes=[("Images", " ".join("*" + e for e in sorted(IMAGE_EXTS))), ("All files", "*.*")])
        if not files: return
        self.load_paths(list(files))

    def load_paths(self, paths):
        if not paths: return self.data_status.config(text="No image files found")
        current_class = self.class_var.get()
        if current_class == "none" or current_class not in self.classes:
            return self.data_status.config(text="Select a valid class first")
        class_idx = self.classes.index(current_class)
        self.data_status.config(text=f"Loading {len(paths)} files for class '{current_class}'...")
        width = int(self.vars["width"].get())
        height = int(self.vars["height"].get())
        crop = self.crop_mode_var.get()
        interp = self.interp_var.get()
        threading.Thread(target=load_images, args=(paths, self.q, width, height, class_idx, crop, interp), daemon=True).start()

    def on_data(self, new_data):
        if new_data is None: return self.data_status.config(text="No images loaded")
        new_class_idx = new_data[0][1]
        self.data = [d for d in self.data if d[1] != new_class_idx]
        self.data.extend(new_data)
        if len(self.data) > 0:
            idx = np.random.default_rng(0).choice(len(self.data), min(16, len(self.data)), replace=False)
            preview = [self.data[i][0] for i in idx]
            target_h = int(self.vars["height"].get())
            target_w = int(self.vars["width"].get())
            resized_preview = []
            for img in preview:
                if img.shape[0] != target_h or img.shape[1] != target_w:
                    pil_img = Image.fromarray(img)
                    pil_img = pil_img.resize((target_w, target_h), Image.LANCZOS)
                    resized_preview.append(np.asarray(pil_img, dtype=np.uint8))
                else:
                    resized_preview.append(img)
            self.show(self.data_label, grid(np.stack(resized_preview), ncols=4, scale=2))
        class_counts = {}
        for _, c in self.data:
            name = self.classes[c] if c < len(self.classes) else f"class_{c}"
            class_counts[name] = class_counts.get(name, 0) + 1
        count_str = ", ".join([f"{k}: {v}" for k, v in class_counts.items()])
        self.data_status.config(text=f"Total: {len(self.data)} images ({count_str})")

    def on_data_status(self, text): self.data_status.config(text=text)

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
            ("height", "Image height", "32"), ("img_ch", "Image channels (1 or 3)", "1"),
            ("w_l1", "Loss weight L1", "0.0"), ("w_l2", "Loss weight L2", "1.0"),
            ("lr", "Learning rate", "0.001"), ("batch", "Batch size", "64"),
            ("steps", "Training steps", "3000"), ("preview", "Preview every N steps", "250"),
            ("ema_decay", "EMA decay (0 to disable)", "0.99"), ("cfg_dropout", "CFG dropout", "0.1"),
            ("seed", "Seed", "0"),
        ]
        form_frame = ttk.Frame(left)
        form_frame.pack(anchor="w", fill="x")
        n = self.form(form_frame, settings_fields)
        
        self.model_params = ttk.Label(left, text="")
        self.model_params.pack(anchor="w", pady=6)
        ttk.Checkbutton(left, text="Embed Timesteps (Required for RF)", variable=self.embed_t_var).pack(anchor="w", pady=4)
        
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
            ttk.Combobox(pad_frame, textvariable=self.aug_pad_vars[key], 
                         values=["zeros", "reflect", "replicate", "circular"], 
                         state="readonly", width=10).grid(row=r, column=1, padx=4)
                         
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
        for k in ("width", "height", "img_ch"):
            self.vars[k].trace_add("write", self.update_model_params)
        self.embed_t_var.trace_add("write", self.update_model_params)
        self.up_method_var.trace_add("write", self.update_model_params)
        self.update_model_params()

    def update_model_params(self, *_):
        try:
            channels_list = self.parse_channels(self.vars["channels"].get())
            n_layers = len(channels_list)
            width = int(self.vars["width"].get())
            height = int(self.vars["height"].get())
            img_ch = int(self.vars["img_ch"].get())
            if width < 1 or height < 1 or img_ch not in (1, 3): raise ValueError
            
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
                    
            m = SmallUNet(img_ch, channels_list, coordconv_per_layer, attn_per_layer,
                         heads_per_layer, self.embed_t_var.get(),
                         num_classes=len(self.classes), pad_per_layer=pad_per_layer,
                         up_method=self.up_method_var.get(), use_aug_cond=self.use_aug_var.get())
            n = n_params(m)
            warn = " (over 10M)" if n > 10_000_000 else ""
            self.model_params.config(text=f"Model params: {n:,}{warn}")
        except Exception:
            self.model_params.config(text="Enter valid numbers for channels/resolution")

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
        ttk.Label(prev_frame, text="Solver:").grid(row=0, column=2, sticky="w", padx=(10,0))
        ttk.Combobox(prev_frame, textvariable=self.preview_solver_var, values=["Euler", "Heun", "Midpoint", "RK4"], state="readonly", width=8).grid(row=0, column=3, padx=4)
        ttk.Checkbutton(prev_frame, text="Pass class cond", variable=self.preview_class_cond_var).grid(row=1, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(prev_frame, text="Pass aug cond", variable=self.preview_aug_cond_var).grid(row=1, column=2, columnspan=2, sticky="w")
        
        self.plot = LossPlot(right, "Loss per step (Velocity MSE/L1)")
        self.preview_label = ttk.Label(right)
        self.preview_label.pack(anchor="w")
        
        self.log_box = tk.Text(f, height=8, width=90)
        self.log_box.pack(fill="x", pady=6)

    def save_model(self):
        if self.model is None: return self.log(self.log_box, "initialize a model first")
        path = filedialog.asksaveasfilename(defaultextension=".pth", filetypes=[("PyTorch", "*.pth *.pt")])
        if not path: return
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
        if not path: return
        try:
            checkpoint = torch.load(path, map_location='cpu')
            if 'classes' in checkpoint:
                self.classes = checkpoint['classes']
                self.update_inf_class_dropdown()
                self.update_dataset_class_dropdown()
                
            if 'hyperparams' in checkpoint:
                hp = checkpoint['hyperparams']
                
                # 1. Restore basic vars
                for k, v in hp.items():
                    if k in self.vars and k not in ("channels",):
                        self.vars[k].set(str(v))
                        
                # 2. Restore channels and force immediate rebuild of layer controls
                if 'channels_list' in hp:
                    self.vars["channels"].set(",".join(map(str, hp['channels_list'])))
                    self.rebuild_layer_controls()
                    
                # 3. Restore per-layer settings
                self._restore_layer_settings(hp)
                
                # 4. Restore other architecture-affecting settings
                if 'embed_t' in hp: self.embed_t_var.set(hp['embed_t'])
                if 'use_aug' in hp: self.use_aug_var.set(hp['use_aug'])
                if 'up_method' in hp: self.up_method_var.set(hp['up_method'])
                
                # 5. Restore preview & augmentation UI states
                if 'preview_steps' in hp: self.preview_steps_var.set(str(hp['preview_steps']))
                if 'preview_solver' in hp: self.preview_solver_var.set(hp['preview_solver'])
                if 'preview_class_cond' in hp: self.preview_class_cond_var.set(hp['preview_class_cond'])
                if 'preview_aug_cond' in hp: self.preview_aug_cond_var.set(hp['preview_aug_cond'])
                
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
                        
            # 6. NOW init the model with fully restored settings
            self.init_model()
            
            # 7. Load weights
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
        try: cfg = self.read_settings()
        except ValueError as e: return self.log(self.log_box, f"settings error: {e}")
        if self.thread and self.thread.is_alive(): return self.log(self.log_box, "stop training before re-initializing")
        torch.manual_seed(cfg["seed"])
        self.model = SmallUNet(cfg["img_ch"], cfg["channels_list"],
                              cfg["coordconv_per_layer"], cfg["attn_per_layer"],
                              cfg["heads_per_layer"], cfg["embed_t"],
                              num_classes=cfg["num_classes"],
                              pad_per_layer=cfg["pad_per_layer"],
                              up_method=cfg["up_method"],
                              use_aug_cond=cfg["use_aug"])
        self.ema_model = copy.deepcopy(self.model)
        self.ema_model.requires_grad_(False)
        self.ema_model.eval()
        self.loss_hist = []
        self.plot.draw([])
        self.log(self.log_box, f"model initialized ({n_params(self.model):,} params, {cfg['num_classes']} classes, {len(cfg['channels_list'])} layers)")

    def start_train(self):
        if not self.data: return self.log(self.log_box, "load a dataset first")
        if self.model is None: return self.log(self.log_box, "initialize the model first")
        if self.thread and self.thread.is_alive(): return self.log(self.log_box, "already training")
        try: cfg = self.read_settings()
        except ValueError as e: return self.log(self.log_box, f"settings error: {e}")
        self.stop.clear()
        self.loss_hist = []
        self.plot.draw([])
        self.thread = threading.Thread(target=train_worker, args=(cfg, self.model, self.ema_model, self.data, self.q, self.stop), daemon=True)
        self.thread.start()

    def on_log(self, text): self.log(self.log_box, text)
    def on_loss(self, batch):
        self.loss_hist.extend(batch)
        self.plot.draw(self.loss_hist)
    def on_preview(self, arr): self.show(self.preview_label, grid(arr, ncols=6, scale=2))

    def build_inference(self, f):
        top = ttk.Frame(f)
        top.pack(anchor="w", fill="x")
        left = ttk.Frame(top)
        left.pack(side="left", anchor="n")
        right = ttk.Frame(top)
        right.pack(side="left", anchor="n", padx=16)
        
        infer_fields = [("inf_steps", "Inference steps", "20"), ("stoch", "Stochasticity (SDE)", "0.0"),
                        ("n_images", "Images to generate", "4"), ("cfg_scale", "CFG scale", "3.0")]
        self.form(left, infer_fields)
        
        ttk.Label(right, text="Generate class:").pack(anchor="w", pady=(0, 2))
        self.class_var_inf = tk.StringVar(value=self.classes[0] if self.classes else "none")
        self.inf_class_dropdown = ttk.Combobox(right, textvariable=self.class_var_inf, values=self.classes, state="readonly", width=15)
        self.inf_class_dropdown.pack(anchor="w")
        
        ttk.Label(right, text="ODE/SDE Solver:").pack(anchor="w", pady=(8, 4))
        self.solver_var = tk.StringVar(value="Euler")
        ttk.Combobox(right, textvariable=self.solver_var, values=["Euler", "Heun", "Midpoint", "RK4"], state="readonly", width=10).pack(anchor="w")
        ttk.Checkbutton(right, text="Show generation process", variable=self.show_process_var).pack(anchor="w", pady=(10, 0))
        
        ttk.Separator(right, orient="horizontal").pack(fill="x", pady=8)
        ttk.Checkbutton(right, text="Use augmentation input", variable=self.use_aug_inf_var).pack(anchor="w")
        ttk.Button(right, text="Extras...", command=self.open_extras).pack(anchor="w", pady=4)
        
        bar = ttk.Frame(f)
        bar.pack(anchor="w", pady=10)
        ttk.Button(bar, text="Generate", command=self.run_sample).pack(side="left")
        
        self.inf_status = ttk.Label(f, text="")
        self.inf_status.pack(anchor="w", pady=4)
        ttk.Label(f, text="Step-by-step process (if enabled):").pack(anchor="w")
        self.strip_label = ttk.Label(f)
        self.strip_label.pack(anchor="w")
        ttk.Label(f, text="Final generated images:").pack(anchor="w", pady=(8, 0))
        self.final_label = ttk.Label(f)
        self.final_label.pack(anchor="w")

    def open_extras(self):
        win = tk.Toplevel(self.root)
        win.title("Inference Augmentation")
        win.geometry("350x450")
        frame = ttk.Frame(win, padding=10)
        frame.pack(fill="both", expand=True)
        fields = [("zoom", "Zoom amount", 0.0, 2.0), ("rot", "Rotation (deg)", -180.0, 180.0),
                  ("off_x", "Offset X", -1.0, 1.0), ("off_y", "Offset Y", -1.0, 1.0),
                  ("color", "Color shift", -1.0, 1.0), ("hflip", "H-flip", 0.0, 1.0), ("vflip", "V-flip", 0.0, 1.0)]
        self.inf_aug_display_vars = {}
        for r, (key, label, from_, to) in enumerate(fields):
            ttk.Label(frame, text=label).grid(row=r, column=0, sticky="w", pady=4)
            display_var = tk.StringVar(value=f"{self.inf_aug_vars[key].get():.2f}")
            self.inf_aug_display_vars[key] = display_var
            scale = ttk.Scale(frame, from_=from_, to=to, variable=self.inf_aug_vars[key], orient="horizontal", command=lambda val, k=key: self.update_aug_display(k, float(val)))
            scale.grid(row=r, column=1, padx=4, sticky="ew")
            val_label = ttk.Label(frame, textvariable=display_var, width=8)
            val_label.grid(row=r, column=2, padx=4)
        frame.columnconfigure(1, weight=1)
        def reset_all():
            for key in self.inf_aug_vars:
                self.inf_aug_vars[key].set(0.0)
                if key in self.inf_aug_display_vars: self.inf_aug_display_vars[key].set("0.00")
        ttk.Button(frame, text="Reset all to 0", command=reset_all).grid(row=len(fields), column=0, columnspan=3, pady=10)

    def update_aug_display(self, key, value):
        if hasattr(self, 'inf_aug_display_vars') and key in self.inf_aug_display_vars:
            self.inf_aug_display_vars[key].set(f"{value:.2f}")

    def run_sample(self):
        if self.ema_model is None: return self.inf_status.config(text="initialize and train the model first")
        try:
            cfg = self.read_inference()
            class_name = self.class_var_inf.get()
            cfg["class_idx"] = self.classes.index(class_name) if class_name in self.classes else 0
        except ValueError as e: return self.inf_status.config(text=f"settings error: {e}")
        self.inf_status.config(text=f"sampling with {cfg['solver']} solver ({cfg['inf_steps']} steps)...")
        threading.Thread(target=sample_worker, args=(self.ema_model, cfg, self.q), daemon=True).start()

    def on_step(self, i, arr): self.show(self.strip_label, grid(arr, ncols=len(arr), scale=2))
    def on_final(self, arr):
        self.show(self.final_label, grid(arr, ncols=int(math.sqrt(len(arr))) + 1, scale=2))
        self.inf_status.config(text="generation complete")
    def on_status(self, text): self.inf_status.config(text=text)

if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()