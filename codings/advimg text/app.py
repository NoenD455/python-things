import math
import os
import copy
import csv
import queue
import threading
import numpy as np
import torch
import torch.nn.functional as F
import tkinter as tk
from tkinter import ttk, filedialog, simpledialog, messagebox
from PIL import Image, ImageTk
from model import (SmallUNet, BiLSTMTextEncoder, TextTokenizer, solve_ode,
                   to_tensor, to_uint8, n_params, BatchAugmenter)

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
        self.c = tk.Canvas(parent, width=self.W, height=self.H, bg="white",
                         highlightthickness=1, highlightbackground="gray")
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

def load_images(paths, q, width, height, labels_list, crop=True, interp="Lanczos", is_csv=False):
    interp_method = INTERP_METHODS.get(interp, Image.LANCZOS)
    out = []
    for p, labels in zip(paths, labels_list):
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
        out.append({'image': np.asarray(im, dtype=np.uint8), 'labels': labels, 'path': p, 'is_csv': is_csv})
    if not out:
        q.put(("data", None))
        q.put(("data_status", "no readable images were loaded"))
        return
    q.put(("data", out))

def parse_filename_label(path):
    name = os.path.splitext(os.path.basename(path))[0]
    return name.replace('_', ' ').replace('-', ' ').strip()

def parse_csv(csv_path):
    pairs = []
    folder = os.path.dirname(os.path.abspath(csv_path))
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        for i, row in enumerate(reader):
            if not row or not row[0].strip(): continue
            if i == 0 and row[0].strip().lower() in ('filename', 'image', 'path', 'file'):
                continue
            img_name = row[0].strip()
            label = row[1].strip() if len(row) > 1 else ""
            img_path = os.path.normpath(os.path.join(folder, img_name))
            if not os.path.exists(img_path):
                found = False
                try:
                    for f_name in os.listdir(folder):
                        if f_name.endswith(img_name) or img_name.endswith(f_name):
                            img_path = os.path.join(folder, f_name)
                            found = True
                            break
                except Exception:
                    pass
                if not found:
                    for sub in os.listdir(folder):
                        sub_path = os.path.join(folder, sub)
                        if os.path.isdir(sub_path):
                            candidate = os.path.join(sub_path, img_name)
                            if os.path.exists(candidate):
                                img_path = candidate
                                found = True
                                break
                if not found:
                    continue
            pairs.append((img_path, label))
    return pairs

def filename_paths(folder):
    paths = []
    for f in sorted(os.listdir(folder)):
        if os.path.splitext(f)[1].lower() in IMAGE_EXTS:
            paths.append(os.path.join(folder, f))
    return paths

def lstm_worker(cfg, lstm, tokenizer, texts, q, stop):
    try:
        torch.manual_seed(cfg["seed"])
        lstm.train()
        opt = torch.optim.AdamW(lstm.parameters(), lr=cfg["lstm_lr"])
        encoded = [tokenizer.encode(t) for t in texts]
        encoded_tensor = torch.tensor(encoded, dtype=torch.long)
        q.put(("log", f"training Bi-LSTM for {cfg['lstm_steps']} steps on {len(texts)} texts"))
        buf = []
        rng = np.random.default_rng(cfg["seed"])
        for step in range(1, cfg["lstm_steps"] + 1):
            if stop.is_set():
                q.put(("log", f"lstm stopped at step {step - 1}"))
                break
            indices = rng.integers(0, len(encoded_tensor), cfg["lstm_batch"])
            batch = encoded_tensor[indices]
            loss = lstm.compute_mlm_loss(batch, mask_ratio=cfg["mask_ratio"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            buf.append((step, loss.item()))
            if len(buf) >= 10:
                q.put(("lstm_loss", buf))
                buf = []
            if step % cfg["lstm_log_every"] == 0 or step == cfg["lstm_steps"]:
                q.put(("log", f"lstm step {step} loss {loss.item():.5f}"))
        if buf: q.put(("lstm_loss", buf))
        q.put(("log", "lstm training finished"))
    except Exception as e:
        q.put(("log", f"lstm error: {e}"))

def train_worker(cfg, model, ema_model, lstm, tokenizer, data, q, stop):
    try:
        torch.manual_seed(cfg["seed"])
        rng = np.random.default_rng(cfg["seed"])
        model.requires_grad_(True)
        ema_model.requires_grad_(False)
        params = list(model.parameters())
        if lstm is not None and cfg.get("train_lstm_with_flow", False):
            lstm.train()
            params += list(lstm.parameters())
        elif lstm is not None:
            lstm.eval()
        opt = torch.optim.AdamW(params, lr=cfg["lr"])
        q.put(("log", f"training Rectified Flow model for {cfg['steps']} steps"))
        if cfg.get("use_text_cond", False):
            q.put(("log", f"using text conditioning with Bi-LSTM (adaGN + cross-attention)"))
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
            x0_list = [d['image'] for d in batch_data]
            text_list = []
            for d in batch_data:
                if d['labels']:
                    selected_label = d['labels'][rng.integers(0, len(d['labels']))]
                    text_list.append(selected_label)
                else:
                    text_list.append("")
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
            text_ctx = None
            if cfg.get("use_text_cond", False) and lstm is not None:
                token_ids = [tokenizer.encode(t) for t in text_list]
                token_tensor = torch.tensor(token_ids, device=x0.device, dtype=torch.long)
                with torch.set_grad_enabled(cfg.get("train_lstm_with_flow", False)):
                    text_seq, text_pool, pad_mask = lstm(token_tensor, return_pool=True)
                    text_ctx = (text_seq, text_pool, pad_mask)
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
            pred_v = model(x_t, t, text_ctx=text_ctx, aug=aug)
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
                    text_ctx_preview = None
                    if cfg.get("use_text_cond", False) and lstm is not None:
                        prompts = []
                        prompts.extend([""] * 6)
                        default_prompt = cfg.get("default_prompt", "")
                        prompts.extend([default_prompt] * 6)
                        all_texts = [d['labels'][0] if d['labels'] else "" for d in data]
                        for _ in range(6):
                            rand_text = tokenizer.markov_generate(all_texts, length=8, order=2)
                            prompts.append(rand_text)
                        token_ids = [tokenizer.encode(p) for p in prompts]
                        token_tensor = torch.tensor(token_ids, device=init.device, dtype=torch.long)
                        text_seq, text_pool, pad_mask = lstm(token_tensor, return_pool=True)
                        text_ctx_preview = (text_seq, text_pool, pad_mask)
                    aug_input = None
                    if cfg.get("use_aug") and cfg.get("preview_aug_cond", False):
                        aug_input = torch.zeros(n_imgs, 7)
                    imgs = solve_ode(ema_model, init, steps=cfg["preview_steps"],
                                    solver=cfg["preview_solver"],
                                    text_ctx=text_ctx_preview, aug=aug_input)
                q.put(("preview", to_uint8(imgs)))
                q.put(("log", f"step {step} loss {loss.item():.5f} | preview: null | default | random"))
        if buf: q.put(("loss", buf))
        q.put(("log", "training finished"))
    except Exception as e:
        q.put(("log", f"error: {e}"))

def sample_worker(model, lstm, tokenizer, cfg, q):
    try:
        def cb(i, x0):
            if cfg["show_process"]:
                q.put(("step", i, to_uint8(x0)))
        init = torch.randn(cfg["n_images"], cfg["img_ch"], cfg["height"], cfg["width"])
        text_ctx = None
        if cfg.get("use_text_cond", False) and lstm is not None:
            prompts = [cfg["prompt"]] * cfg["n_images"]
            token_ids = [tokenizer.encode(p) for p in prompts]
            token_tensor = torch.tensor(token_ids, device=init.device, dtype=torch.long)
            text_seq, text_pool, pad_mask = lstm(token_tensor, return_pool=True)
            text_ctx = (text_seq, text_pool, pad_mask)
        uncond_text_ctx = None
        if cfg.get("use_text_cond", False) and lstm is not None and cfg.get("text_cfg_scale", 1.0) > 1.0:
            uncond_prompts = [""] * cfg["n_images"]
            uncond_ids = [tokenizer.encode(p) for p in uncond_prompts]
            uncond_tensor = torch.tensor(uncond_ids, device=init.device, dtype=torch.long)
            uncond_seq, uncond_pool, uncond_mask = lstm(uncond_tensor, return_pool=True)
            uncond_text_ctx = (uncond_seq, uncond_pool, uncond_mask)
        aug = None
        if cfg.get("use_aug_inference", False):
            aug_vals = cfg.get("aug_inference", [0.0] * 7)
            aug = torch.tensor([aug_vals] * cfg["n_images"], device=init.device, dtype=torch.float32)
        final = solve_ode(model, init, steps=cfg["inf_steps"], solver=cfg["solver"],
                         stoch=cfg["stoch"], callback=cb,
                         text_ctx=text_ctx,
                         text_cfg_scale=cfg.get("text_cfg_scale", 1.0),
                         uncond_text_ctx=uncond_text_ctx,
                         aug=aug)
        q.put(("final", to_uint8(final)))
    except Exception as e:
        q.put(("status", f"error: {e}"))

class App:
    def __init__(self, root):
        self.root = root
        root.title("Tiny Rectified Flow U-Net with Text Conditioning")
        self.q = queue.Queue()
        self.stop = threading.Event()
        self.lstm_stop = threading.Event()
        self.vars = {}
        self.data = []
        self.model = None
        self.ema_model = None
        self.lstm = None
        self.tokenizer = TextTokenizer(mode='char', max_len=32)
        self.thread = None
        self.lstm_thread = None
        self.loss_hist = []
        self.lstm_loss_hist = []
        self.embed_t_var = tk.BooleanVar(value=True)
        self.show_process_var = tk.BooleanVar(value=False)
        self.crop_mode_var = tk.BooleanVar(value=True)
        self.interp_var = tk.StringVar(value="Lanczos")
        self.use_text_cond_var = tk.BooleanVar(value=True)
        self.train_lstm_with_flow_var = tk.BooleanVar(value=False)
        self.up_method_var = tk.StringVar(value="transpose")

        settings_fields = [
            ("channels", "Channels per level (comma-sep)", "32,64,128"),
            ("width", "Image width", "32"),
            ("height", "Image height", "32"), ("img_ch", "Image channels (1 or 3)", "1"),
            ("w_l1", "Loss weight L1", "0.0"), ("w_l2", "Loss weight L2", "1.0"),
            ("lr", "Learning rate", "0.001"), ("batch", "Batch size", "64"),
            ("steps", "Training steps", "3000"), ("preview", "Preview every N steps", "250"),
            ("ema_decay", "EMA decay (0 to disable)", "0.99"),
            ("seed", "Seed", "0"),
        ]
        for key, _, default in settings_fields:
            self.vars[key] = tk.StringVar(value=default)

        infer_fields = [
            ("inf_steps", "Inference steps", "20"), ("stoch", "Stochasticity (SDE)", "0.0"),
            ("n_images", "Images to generate", "4"), ("text_cfg_scale", "Text CFG scale", "3.0"),
        ]
        for key, _, default in infer_fields:
            self.vars[key] = tk.StringVar(value=default)

        self.tok_mode_var = tk.StringVar(value="char")
        self.tok_max_len_var = tk.StringVar(value="32")
        self.lstm_embed_var = tk.StringVar(value="32")
        self.lstm_hidden_var = tk.StringVar(value="64")
        self.lstm_layers_var = tk.StringVar(value="1")
        self.lstm_lr_var = tk.StringVar(value="0.001")
        self.lstm_steps_var = tk.StringVar(value="1000")
        self.lstm_batch_var = tk.StringVar(value="32")
        self.lstm_mask_var = tk.StringVar(value="0.15")
        self.lstm_log_var = tk.StringVar(value="100")
        self.default_prompt_var = tk.StringVar(value="leather pickaxe")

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
        self.preview_aug_cond_var = tk.BooleanVar(value=False)

        self.layer_attn_vars = []
        self.layer_heads_vars = []
        self.layer_coordconv_vars = []
        self.layer_pad_vars = []

        nb = ttk.Notebook(root)
        nb.pack(fill="both", expand=True)
        for name, build in [("Dataset", self.build_dataset), ("Settings", self.build_settings),
                           ("Text Encoder", self.build_text_encoder),
                           ("Flow Training", self.build_training),
                           ("Inference", self.build_inference)]:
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
            ema_decay=float(v["ema_decay"].get()),
            seed=int(v["seed"].get()),
            embed_t=self.embed_t_var.get(), num_classes=1,
            use_aug=self.use_aug_var.get(),
            use_text_cond=self.use_text_cond_var.get(),
            train_lstm_with_flow=self.train_lstm_with_flow_var.get(),
            default_prompt=self.default_prompt_var.get(),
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
            preview_aug_cond=self.preview_aug_cond_var.get(),
            tell_aug=[
                self.tell_aug_vars["zoom"].get(),
                self.tell_aug_vars["rot"].get(),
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

    def read_lstm_settings(self):
        return dict(
            embed_dim=int(self.lstm_embed_var.get()),
            hidden_dim=int(self.lstm_hidden_var.get()),
            num_layers=int(self.lstm_layers_var.get()),
            lstm_lr=float(self.lstm_lr_var.get()),
            lstm_steps=int(self.lstm_steps_var.get()),
            lstm_batch=int(self.lstm_batch_var.get()),
            mask_ratio=float(self.lstm_mask_var.get()),
            lstm_log_every=int(self.lstm_log_var.get()),
            seed=int(self.vars["seed"].get()),
        )

    def read_inference(self):
        v = self.vars
        d = dict(
            inf_steps=int(v["inf_steps"].get()), stoch=float(v["stoch"].get()),
            n_images=int(v["n_images"].get()),
            text_cfg_scale=float(v["text_cfg_scale"].get()),
            show_process=self.show_process_var.get(), solver=self.solver_var.get(),
            img_ch=int(v["img_ch"].get()), width=int(v["width"].get()),
            height=int(v["height"].get()),
            prompt=self.prompt_var.get(),
            use_text_cond=self.use_text_cond_var.get(),
            use_aug_inference=self.use_aug_inf_var.get(),
            aug_inference=[self.inf_aug_vars[k].get() for k in ["zoom", "rot", "off_x", "off_y", "color", "hflip", "vflip"]]
        )
        if d["inf_steps"] < 1: raise ValueError("inference steps must be at least 1")
        if d["n_images"] < 1: raise ValueError("must generate at least 1 image")
        if d["img_ch"] not in (1, 3): raise ValueError("img_ch must be 1 or 3")
        return d

    def build_dataset(self, f):
        ttk.Label(f, text="Load images with text labels (multiple sources supported)").pack(anchor="w")
        bar = ttk.Frame(f)
        bar.pack(anchor="w", pady=6)
        ttk.Button(bar, text="Add folder (filename labels)", command=self.choose_folder).pack(side="left")
        ttk.Button(bar, text="Add CSV", command=self.choose_csv).pack(side="left", padx=6)
        ttk.Button(bar, text="Add images (filename labels)", command=self.choose_images).pack(side="left")
        ttk.Button(bar, text="Clear all data", command=self.clear_data).pack(side="left", padx=6)
        mode_frame = ttk.Frame(f)
        mode_frame.pack(anchor="w", pady=4)
        ttk.Radiobutton(mode_frame, text="1:1 center-crop + resize", variable=self.crop_mode_var, value=True).pack(anchor="w")
        ttk.Radiobutton(mode_frame, text="Stretch to fit", variable=self.crop_mode_var, value=False).pack(anchor="w")
        interp_frame = ttk.Frame(f)
        interp_frame.pack(anchor="w", pady=4)
        ttk.Label(interp_frame, text="Resize interpolation:").pack(side="left")
        ttk.Combobox(interp_frame, textvariable=self.interp_var, values=["Nearest", "Bilinear", "Lanczos"],
                    state="readonly", width=10).pack(side="left", padx=6)
        self.data_status = ttk.Label(f, text="No dataset loaded")
        self.data_status.pack(anchor="w")
        self.data_label = ttk.Label(f)
        self.data_label.pack(pady=6)

    def clear_data(self):
        if messagebox.askyesno("Confirm", "Clear all loaded data?"):
            self.data = []
            self.data_status.config(text="No dataset loaded")
            self.data_label.configure(image='')
            self.data_label.image = None

    def choose_folder(self):
        folder = filedialog.askdirectory()
        if not folder: return
        paths = filename_paths(folder)
        labels_list = [[parse_filename_label(p)] for p in paths]
        self.load_paths(paths, labels_list, is_csv=False)

    def choose_csv(self):
        path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
        if not path: return
        pairs = parse_csv(path)
        if not pairs:
            self.data_status.config(text="No valid pairs found in CSV")
            return
        img_to_labels = {}
        for img_path, label in pairs:
            if img_path not in img_to_labels:
                img_to_labels[img_path] = []
            if label:
                img_to_labels[img_path].append(label)
            else:
                img_to_labels[img_path].append("")
        paths = list(img_to_labels.keys())
        labels_list = [img_to_labels[p] for p in paths]
        self.load_paths(paths, labels_list, is_csv=True, source_name=os.path.basename(path))

    def choose_images(self):
        files = filedialog.askopenfilenames(
            title="Select images",
            filetypes=[("Images", " ".join("*" + e for e in sorted(IMAGE_EXTS))), ("All files", "*.*")]
        )
        if not files: return
        paths = list(files)
        labels_list = [[parse_filename_label(p)] for p in paths]
        self.load_paths(paths, labels_list, is_csv=False)

    def load_paths(self, paths, labels_list, is_csv=False, source_name=None):
        if not paths: return self.data_status.config(text="No image files found")
        width = int(self.vars["width"].get())
        height = int(self.vars["height"].get())
        crop = self.crop_mode_var.get()
        interp = self.interp_var.get()
        source_str = f" from {source_name}" if source_name else ""
        self.data_status.config(text=f"Loading {len(paths)} files{source_str}...")
        threading.Thread(target=load_images, args=(paths, self.q, width, height, labels_list, crop, interp, is_csv), daemon=True).start()

    def on_data(self, new_data):
        if new_data is None: return self.data_status.config(text="No images loaded")
        existing_paths = {d['path']: i for i, d in enumerate(self.data)}
        for item in new_data:
            path = item['path']
            is_csv = item.get('is_csv', False)
            if path in existing_paths:
                idx = existing_paths[path]
                if is_csv:
                    self.data[idx]['labels'] = item['labels']
                    self.data[idx]['is_csv'] = True
                else:
                    if not self.data[idx].get('is_csv', False):
                        existing_labels = set(self.data[idx]['labels'])
                        for label in item['labels']:
                            if label not in existing_labels:
                                self.data[idx]['labels'].append(label)
            else:
                self.data.append(item)
                existing_paths[path] = len(self.data) - 1
        if len(self.data) > 0:
            idx = np.random.default_rng(0).choice(len(self.data), min(16, len(self.data)), replace=False)
            preview = [self.data[i]['image'] for i in idx]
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
        multi_label_count = sum(1 for d in self.data if len(d['labels']) > 1)
        self.data_status.config(text=f"Total: {len(self.data)} images, {multi_label_count} with multiple labels")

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
            ("ema_decay", "EMA decay (0 to disable)", "0.99"),
            ("seed", "Seed", "0"),
        ]
        form_frame = ttk.Frame(left)
        form_frame.pack(anchor="w", fill="x")
        self.form(form_frame, settings_fields)

        self.model_params = ttk.Label(left, text="")
        self.model_params.pack(anchor="w", pady=6)
        ttk.Checkbutton(left, text="Embed Timesteps (Required for RF)", variable=self.embed_t_var).pack(anchor="w", pady=4)

        ttk.Separator(left, orient="horizontal").pack(fill="x", pady=8)
        ttk.Label(left, text="Upsample method:").pack(anchor="w")
        ttk.Combobox(left, textvariable=self.up_method_var, values=["transpose", "bilinear"], state="readonly", width=12).pack(anchor="w")
        ttk.Label(left, text="(Bilinear supports custom padding; Transpose uses zeros)", foreground="gray").pack(anchor="w")

        ttk.Separator(left, orient="horizontal").pack(fill="x", pady=8)
        ttk.Label(left, text="Text Conditioning:", font=("", 10, "bold")).pack(anchor="w")
        ttk.Checkbutton(left, text="Enable text conditioning (adaGN + cross-attention)",
                       variable=self.use_text_cond_var).pack(anchor="w", pady=2)
        ttk.Checkbutton(left, text="Train LSTM jointly with flow model",
                       variable=self.train_lstm_with_flow_var).pack(anchor="w", pady=2)

        ttk.Separator(left, orient="horizontal").pack(fill="x", pady=8)
        ttk.Label(left, text="Per-Layer Configuration", font=("", 10, "bold")).pack(anchor="w")
        ttk.Label(left, text="(Changes when 'Channels per level' is edited)", foreground="gray").pack(anchor="w")
        self.layer_controls_frame = ttk.Frame(left)
        self.layer_controls_frame.pack(anchor="w", pady=4, fill="x")

        ttk.Label(right, text="Tokenizer:", font=("", 10, "bold")).pack(anchor="w")
        tok_frame = ttk.Frame(right)
        tok_frame.pack(anchor="w", pady=4)
        ttk.Label(tok_frame, text="Mode:").grid(row=0, column=0, sticky="w")
        ttk.Combobox(tok_frame, textvariable=self.tok_mode_var, values=["char", "word", "bpe"],
                    state="readonly", width=8).grid(row=0, column=1, padx=4)
        ttk.Label(tok_frame, text="Max len:").grid(row=1, column=0, sticky="w")
        ttk.Entry(tok_frame, textvariable=self.tok_max_len_var, width=8).grid(row=1, column=1, padx=4)

        ttk.Separator(right, orient="horizontal").pack(fill="x", pady=8)
        ttk.Label(right, text="Bi-LSTM:", font=("", 10, "bold")).pack(anchor="w")
        lstm_frame = ttk.Frame(right)
        lstm_frame.pack(anchor="w", pady=4)
        lstm_fields = [
            ("Embed dim", self.lstm_embed_var),
            ("Hidden dim", self.lstm_hidden_var),
            ("Layers", self.lstm_layers_var),
        ]
        for r, (label, var) in enumerate(lstm_fields):
            ttk.Label(lstm_frame, text=label).grid(row=r, column=0, sticky="w", pady=2)
            ttk.Entry(lstm_frame, textvariable=var, width=8).grid(row=r, column=1, padx=4, sticky="w")

        ttk.Separator(right, orient="horizontal").pack(fill="x", pady=8)
        ttk.Label(right, text="Default prompt for previews:").pack(anchor="w")
        ttk.Entry(right, textvariable=self.default_prompt_var, width=30).pack(anchor="w", pady=4)

        ttk.Separator(right, orient="horizontal").pack(fill="x", pady=8)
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
        self.use_text_cond_var.trace_add("write", self.update_model_params)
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
            use_text = self.use_text_cond_var.get()
            text_dim = int(self.lstm_hidden_var.get()) * 2 if use_text else 128
            m = SmallUNet(img_ch, channels_list, coordconv_per_layer, attn_per_layer,
                         heads_per_layer, self.embed_t_var.get(),
                         num_classes=1, use_aug_cond=self.use_aug_var.get(),
                         use_text_cond=use_text, text_dim=text_dim,
                         pad_per_layer=pad_per_layer, up_method=self.up_method_var.get())
            n = n_params(m)
            warn = " (over 10M)" if n > 10_000_000 else ""
            self.model_params.config(text=f"Model params: {n:,}{warn}")
        except Exception:
            self.model_params.config(text="Enter valid numbers for channels/resolution")

    def build_text_encoder(self, f):
        top = ttk.Frame(f)
        top.pack(anchor="w", fill="x")
        left = ttk.Frame(top)
        left.pack(side="left", anchor="n")
        right = ttk.Frame(top)
        right.pack(side="left", anchor="n", padx=16)
        ttk.Label(left, text="Bi-LSTM Training (Masked Language Modeling)").pack(anchor="w")
        bar = ttk.Frame(left)
        bar.pack(anchor="w", pady=6)
        ttk.Button(bar, text="Build vocab from data", command=self.build_vocab).pack(side="left")
        ttk.Button(bar, text="Init LSTM", command=self.init_lstm).pack(side="left", padx=6)
        bar2 = ttk.Frame(left)
        bar2.pack(anchor="w", pady=6)
        ttk.Button(bar2, text="Start training", command=self.start_lstm_train).pack(side="left")
        ttk.Button(bar2, text="Stop", command=self.lstm_stop.set).pack(side="left", padx=6)
        bar3 = ttk.Frame(left)
        bar3.pack(anchor="w", pady=6)
        ttk.Button(bar3, text="Save LSTM", command=self.save_lstm).pack(side="left")
        ttk.Button(bar3, text="Load LSTM", command=self.load_lstm).pack(side="left", padx=6)
        train_frame = ttk.LabelFrame(left, text="Training Settings", padding=6)
        train_frame.pack(anchor="w", pady=6, fill="x")
        train_fields = [
            ("LR", self.lstm_lr_var),
            ("Steps", self.lstm_steps_var),
            ("Batch", self.lstm_batch_var),
            ("Mask ratio", self.lstm_mask_var),
            ("Log every", self.lstm_log_var),
        ]
        for r, (label, var) in enumerate(train_fields):
            ttk.Label(train_frame, text=label).grid(row=r, column=0, sticky="w", pady=2)
            ttk.Entry(train_frame, textvariable=var, width=10).grid(row=r, column=1, padx=4, sticky="w")
        self.vocab_info = ttk.Label(left, text="Vocab: not built")
        self.vocab_info.pack(anchor="w", pady=6)
        self.lstm_plot = LossPlot(right, "LSTM Loss (MLM)")
        self.lstm_log_box = tk.Text(f, height=8, width=90)
        self.lstm_log_box.pack(fill="x", pady=6)

    def build_vocab(self):
        if not self.data:
            self.log(self.lstm_log_box, "load a dataset first")
            return
        texts = []
        for d in self.data:
            texts.extend(d['labels'])
        mode = self.tok_mode_var.get()
        max_len = int(self.tok_max_len_var.get())
        self.tokenizer = TextTokenizer(mode=mode, max_len=max_len)
        self.tokenizer.build_vocab(texts)
        self.vocab_info.config(text=f"Vocab: {self.tokenizer.vocab_size()} tokens, mode={mode}, max_len={max_len}")
        self.log(self.lstm_log_box, f"built vocab with {self.tokenizer.vocab_size()} tokens from {len(texts)} labels")

    def init_lstm(self):
        if self.tokenizer.vocab_size() <= 6:
            self.log(self.lstm_log_box, "build vocab first")
            return
        try:
            cfg = self.read_lstm_settings()
        except ValueError as e:
            self.log(self.lstm_log_box, f"settings error: {e}")
            return
        if self.lstm_thread and self.lstm_thread.is_alive():
            self.log(self.lstm_log_box, "stop training before re-initializing")
            return
        self.lstm = BiLSTMTextEncoder(
            vocab_size=self.tokenizer.vocab_size(),
            embed_dim=cfg["embed_dim"],
            hidden_dim=cfg["hidden_dim"],
            num_layers=cfg["num_layers"]
        )
        self.lstm_loss_hist = []
        self.lstm_plot.draw([])
        self.log(self.lstm_log_box, f"LSTM initialized ({n_params(self.lstm):,} params, output_dim={self.lstm.output_dim})")

    def start_lstm_train(self):
        if not self.data:
            self.log(self.lstm_log_box, "load a dataset first")
            return
        if self.lstm is None:
            self.log(self.lstm_log_box, "initialize the LSTM first")
            return
        if self.lstm_thread and self.lstm_thread.is_alive():
            self.log(self.lstm_log_box, "already training")
            return
        try:
            cfg = self.read_lstm_settings()
        except ValueError as e:
            self.log(self.lstm_log_box, f"settings error: {e}")
            return
        texts = []
        for d in self.data:
            texts.extend(d['labels'])
        self.lstm_stop.clear()
        self.lstm_loss_hist = []
        self.lstm_plot.draw([])
        self.lstm_thread = threading.Thread(target=lstm_worker,
                                           args=(cfg, self.lstm, self.tokenizer, texts, self.q, self.lstm_stop),
                                           daemon=True)
        self.lstm_thread.start()

    def save_lstm(self):
        if self.lstm is None:
            self.log(self.lstm_log_box, "initialize the LSTM first")
            return
        path = filedialog.asksaveasfilename(defaultextension=".pth", filetypes=[("PyTorch", "*.pth *.pt")])
        if not path: return
        try:
            torch.save({
                'lstm_state_dict': self.lstm.state_dict(),
                'tokenizer_vocab': self.tokenizer.vocab,
                'tokenizer_mode': self.tokenizer.mode,
                'tokenizer_max_len': self.tokenizer.max_len,
                'tokenizer_bpe_merges': self.tokenizer.bpe_merges,
                'lstm_config': self.read_lstm_settings(),
            }, path)
            self.log(self.lstm_log_box, f"LSTM saved to {path}")
        except Exception as e:
            self.log(self.lstm_log_box, f"save error: {e}")

    def load_lstm(self):
        path = filedialog.askopenfilename(filetypes=[("PyTorch", "*.pth *.pt")])
        if not path: return
        try:
            checkpoint = torch.load(path, map_location='cpu')
            self.tokenizer = TextTokenizer(
                mode=checkpoint['tokenizer_mode'],
                max_len=checkpoint['tokenizer_max_len']
            )
            self.tokenizer.vocab = checkpoint['tokenizer_vocab']
            self.tokenizer.inv_vocab = {v: k for k, v in self.tokenizer.vocab.items()}
            self.tokenizer.next_id = max(self.tokenizer.vocab.values()) + 1
            self.tokenizer.bpe_merges = checkpoint.get('tokenizer_bpe_merges', [])
            cfg = checkpoint['lstm_config']
            self.lstm = BiLSTMTextEncoder(
                vocab_size=self.tokenizer.vocab_size(),
                embed_dim=cfg["embed_dim"],
                hidden_dim=cfg["hidden_dim"],
                num_layers=cfg["num_layers"]
            )
            self.lstm.load_state_dict(checkpoint['lstm_state_dict'])
            self.lstm.eval()
            self.tok_mode_var.set(self.tokenizer.mode)
            self.tok_max_len_var.set(str(self.tokenizer.max_len))
            self.lstm_embed_var.set(str(cfg["embed_dim"]))
            self.lstm_hidden_var.set(str(cfg["hidden_dim"]))
            self.lstm_layers_var.set(str(cfg["num_layers"]))
            self.vocab_info.config(text=f"Vocab: {self.tokenizer.vocab_size()} tokens, mode={self.tokenizer.mode}")
            self.log(self.lstm_log_box, f"LSTM loaded from {path}")
        except Exception as e:
            self.log(self.lstm_log_box, f"load error: {e}")

    def on_lstm_loss(self, batch):
        self.lstm_loss_hist.extend(batch)
        self.lstm_plot.draw(self.lstm_loss_hist)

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
        ttk.Combobox(prev_frame, textvariable=self.preview_solver_var, values=["Euler", "Heun", "Midpoint", "RK4"],
                    state="readonly", width=8).grid(row=0, column=3, padx=4)
        ttk.Checkbutton(prev_frame, text="Pass aug cond", variable=self.preview_aug_cond_var).grid(row=1, column=0, columnspan=2, sticky="w")
        self.plot = LossPlot(right, "Loss per step (Velocity MSE/L1)")
        self.preview_label = ttk.Label(right)
        self.preview_label.pack(anchor="w")
        self.log_box = tk.Text(f, height=8, width=90)
        self.log_box.pack(fill="x", pady=6)

    def init_model(self):
        try: cfg = self.read_settings()
        except ValueError as e: return self.log(self.log_box, f"settings error: {e}")
        if self.thread and self.thread.is_alive():
            return self.log(self.log_box, "stop training before re-initializing")
        if self.use_text_cond_var.get() and self.lstm is None:
            return self.log(self.log_box, "text cond enabled but LSTM not initialized. Init LSTM in Text Encoder tab first.")
        torch.manual_seed(cfg["seed"])
        text_dim = self.lstm.output_dim if (self.use_text_cond_var.get() and self.lstm) else 128
        self.model = SmallUNet(
            cfg["img_ch"], cfg["channels_list"],
            cfg["coordconv_per_layer"], cfg["attn_per_layer"],
            cfg["heads_per_layer"], cfg["embed_t"],
            num_classes=1, use_aug_cond=cfg["use_aug"],
            use_text_cond=cfg["use_text_cond"], text_dim=text_dim,
            pad_per_layer=cfg["pad_per_layer"], up_method=cfg["up_method"]
        )
        self.ema_model = copy.deepcopy(self.model)
        self.ema_model.requires_grad_(False)
        self.ema_model.eval()
        self.loss_hist = []
        self.plot.draw([])
        self.log(self.log_box, f"model initialized ({n_params(self.model):,} params, text_cond={cfg['use_text_cond']}, {len(cfg['channels_list'])} layers)")

    def start_train(self):
        if not self.data: return self.log(self.log_box, "load a dataset first")
        if self.model is None: return self.log(self.log_box, "initialize the model first")
        if self.thread and self.thread.is_alive(): return self.log(self.log_box, "already training")
        try: cfg = self.read_settings()
        except ValueError as e: return self.log(self.log_box, f"settings error: {e}")
        if cfg["use_text_cond"] and self.lstm is None:
            return self.log(self.log_box, "text cond enabled but LSTM not initialized")
        self.stop.clear()
        self.loss_hist = []
        self.plot.draw([])
        self.thread = threading.Thread(target=train_worker,
                                      args=(cfg, self.model, self.ema_model, self.lstm, self.tokenizer,
                                           self.data, self.q, self.stop),
                                      daemon=True)
        self.thread.start()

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
            }, path)
            self.log(self.log_box, f"model saved to {path}")
        except Exception as e:
            self.log(self.log_box, f"save error: {e}")

    def load_model(self):
        path = filedialog.askopenfilename(filetypes=[("PyTorch", "*.pth *.pt")])
        if not path: return
        try:
            checkpoint = torch.load(path, map_location='cpu')
            if 'hyperparams' in checkpoint:
                hp = checkpoint['hyperparams']
                # 1. Restore basic vars (except channels)
                for k, v in hp.items():
                    if k in self.vars and k not in ("channels",):
                        self.vars[k].set(str(v))
                # 2. Restore channels and force rebuild
                if 'channels_list' in hp:
                    self.vars["channels"].set(",".join(map(str, hp['channels_list'])))
                    self.rebuild_layer_controls()
                # 3. Restore per-layer settings
                self._restore_layer_settings(hp)
                # 4. Restore other architecture-affecting settings
                if 'embed_t' in hp: self.embed_t_var.set(hp['embed_t'])
                if 'use_aug' in hp: self.use_aug_var.set(hp['use_aug'])
                if 'use_text_cond' in hp: self.use_text_cond_var.set(hp['use_text_cond'])
                if 'train_lstm_with_flow' in hp: self.train_lstm_with_flow_var.set(hp['train_lstm_with_flow'])
                if 'up_method' in hp: self.up_method_var.set(hp['up_method'])
                if 'default_prompt' in hp: self.default_prompt_var.set(hp['default_prompt'])
                # 5. Restore preview & augmentation UI states
                if 'preview_steps' in hp: self.preview_steps_var.set(str(hp['preview_steps']))
                if 'preview_solver' in hp: self.preview_solver_var.set(hp['preview_solver'])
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
            # 6. NOW init the model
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
                       ("n_images", "Images to generate", "4"), ("text_cfg_scale", "Text CFG scale", "3.0")]
        next_row = self.form(left, infer_fields)
        ttk.Button(left, text="Generate", command=self.run_sample).grid(row=next_row, column=0, columnspan=2, sticky="w", pady=10)
        ttk.Label(right, text="Text prompt (empty = null token):").pack(anchor="w", pady=(0, 2))
        self.prompt_var = tk.StringVar(value="leather pickaxe")
        prompt_entry = ttk.Entry(right, textvariable=self.prompt_var, width=30)
        prompt_entry.pack(anchor="w")
        btn_frame = ttk.Frame(right)
        btn_frame.pack(anchor="w", pady=4)
        ttk.Button(btn_frame, text="Validate tokens", command=self.validate_prompt).pack(side="left")
        ttk.Button(btn_frame, text="Random (Markov)", command=self.random_prompt).pack(side="left", padx=6)
        self.validation_label = ttk.Label(right, text="", foreground="gray")
        self.validation_label.pack(anchor="w", pady=4)
        ttk.Label(right, text="ODE/SDE Solver:").pack(anchor="w", pady=(8, 4))
        self.solver_var = tk.StringVar(value="Euler")
        ttk.Combobox(right, textvariable=self.solver_var, values=["Euler", "Heun", "Midpoint", "RK4"],
                    state="readonly", width=10).pack(anchor="w")
        ttk.Checkbutton(right, text="Show generation process", variable=self.show_process_var).pack(anchor="w", pady=(10, 0))
        ttk.Separator(right, orient="horizontal").pack(fill="x", pady=8)
        ttk.Checkbutton(right, text="Use augmentation input", variable=self.use_aug_inf_var).pack(anchor="w")
        ttk.Button(right, text="Extras...", command=self.open_extras).pack(anchor="w", pady=4)
        self.inf_status = ttk.Label(f, text="")
        self.inf_status.pack(anchor="w", pady=4)
        ttk.Label(f, text="Step-by-step process (if enabled):").pack(anchor="w")
        self.strip_label = ttk.Label(f)
        self.strip_label.pack(anchor="w")
        ttk.Label(f, text="Final generated images:").pack(anchor="w", pady=(8, 0))
        self.final_label = ttk.Label(f)
        self.final_label.pack(anchor="w")

    def validate_prompt(self):
        if self.tokenizer.vocab_size() <= 6:
            self.validation_label.config(text="Build vocab first", foreground="red")
            return
        prompt = self.prompt_var.get()
        if not prompt.strip():
            self.validation_label.config(text="Empty prompt → will use <null> token for CFG", foreground="blue")
            return
        fixed, invalid = self.tokenizer.validate_and_fix(prompt)
        if not invalid:
            self.validation_label.config(text=f"✓ All tokens valid", foreground="green")
        else:
            inv_str = ", ".join([f"'{o}'→'{n}'" for o, n in invalid[:5]])
            if len(invalid) > 5:
                inv_str += f" ... (+{len(invalid) - 5} more)"
            self.validation_label.config(text=f"Fixed: '{fixed}' (replaced: {inv_str})", foreground="orange")
            self.prompt_var.set(fixed)

    def random_prompt(self):
        if not self.data:
            self.validation_label.config(text="Load dataset first for Markov chain", foreground="red")
            return
        if self.tokenizer.vocab_size() <= 6:
            self.validation_label.config(text="Build vocab first", foreground="red")
            return
        texts = []
        for d in self.data:
            texts.extend(d['labels'])
        rand_text = self.tokenizer.markov_generate(texts, length=8, order=2)
        self.prompt_var.set(rand_text)
        self.validation_label.config(text=f"Random: '{rand_text}'", foreground="gray")

    def run_sample(self):
        if self.ema_model is None:
            return self.inf_status.config(text="initialize and train the model first")
        if self.use_text_cond_var.get() and self.lstm is None:
            return self.inf_status.config(text="text cond enabled but LSTM not initialized")
        try:
            cfg = self.read_inference()
        except ValueError as e:
            return self.inf_status.config(text=f"settings error: {e}")
        self.inf_status.config(text=f"sampling with {cfg['solver']} solver ({cfg['inf_steps']} steps)...")
        threading.Thread(target=sample_worker, args=(self.ema_model, self.lstm, self.tokenizer, cfg, self.q),
                        daemon=True).start()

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

    def on_step(self, i, arr): self.show(self.strip_label, grid(arr, ncols=len(arr), scale=2))
    def on_final(self, arr):
        self.show(self.final_label, grid(arr, ncols=int(math.sqrt(len(arr))) + 1, scale=2))
        self.inf_status.config(text="generation complete")
    def on_status(self, text): self.inf_status.config(text=text)

if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()