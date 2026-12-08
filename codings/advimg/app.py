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

# --- GUI Helpers ---
def grid(imgs_u8, ncols=4, scale=2):
    n, h, w, _ = imgs_u8.shape
    nrows = math.ceil(n / ncols)
    canvas = np.zeros((nrows * h, ncols * w, 3), np.uint8)
    for i in range(n):
        r, c = divmod(i, ncols)
        canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = imgs_u8[i]
    im = Image.fromarray(canvas)
    return im.resize((im.width * scale, im.height * scale), Image.NEAREST)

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

def load_images(paths, q, width, height, class_idx, crop=True):
    out = []
    for p in paths:
        try:
            im = Image.open(p).convert("RGB")
        except Exception as e:
            q.put(("data_status", f"skipped {os.path.basename(p)}: {e}"))
            continue
        
        if crop:
            # 1:1 center crop then resize
            w, h = im.size
            s = min(w, h)
            left, top = (w - s) // 2, (h - s) // 2
            im = im.crop((left, top, left + s, top + s))
            im = im.resize((width, height), Image.LANCZOS)
        else:
            # Stretch to fit using NEAREST
            im = im.resize((width, height), Image.NEAREST)
        
        out.append((np.asarray(im, dtype=np.uint8), class_idx))
    
    if not out:
        q.put(("data", None))
        q.put(("data_status", "no readable images were loaded"))
        return
    q.put(("data", out))

def folder_paths(folder):
    return [os.path.join(folder, f) for f in sorted(os.listdir(folder))
            if os.path.splitext(f)[1].lower() in IMAGE_EXTS]

# --- Background Workers ---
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
        if not cfg["embed_t"]:
            q.put(("log", "WARNING: Rectified Flow requires timestep embeddings!"))
        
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
            
            # Sample batch
            indices = rng.integers(0, len(data), cfg["batch"])
            batch_data = [data[i] for i in indices]
            x0_list = [d[0] for d in batch_data]
            class_list = [d[1] for d in batch_data]
            
            # Resize images to match current settings if needed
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
            
            # CFG dropout: randomly set to unconditional token
            if cfg["num_classes"] > 1 and cfg["cfg_dropout"] > 0:
                dropout_mask = torch.rand(cfg["batch"], device=x0.device) < cfg["cfg_dropout"]
                class_idx = torch.where(dropout_mask, 
                                       torch.full_like(class_idx, cfg["num_classes"]), 
                                       class_idx)
            
            # Apply augmentations
            aug = None
            if augmenter is not None:
                x0, aug = augmenter(x0)
                # If not telling model about augmentation, set aug to None
                if not cfg.get("tell_aug", False):
                    aug = None
            
            # Rectified Flow Forward Process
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
            
            # Update EMA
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
                    init = torch.randn(4, cfg["img_ch"], cfg["height"], cfg["width"])
                    # Use first class for preview
                    preview_class = torch.zeros(4, device=init.device, dtype=torch.long)
                    imgs = solve_ode(ema_model, init, steps=20, solver="Euler",
                                    class_idx=preview_class)
                q.put(("preview", to_uint8(imgs)))
                q.put(("log", f"step {step}  loss {loss.item():.5f}"))
        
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
        
        # Prepare class_idx
        class_idx = torch.full((cfg["n_images"],), cfg["class_idx"], 
                              device=init.device, dtype=torch.long)
        
        # Prepare aug input
        aug = None
        if cfg.get("use_aug_inference", False):
            aug_vals = cfg.get("aug_inference", [0.0] * 7)
            aug = torch.tensor([aug_vals] * cfg["n_images"], 
                              device=init.device, dtype=torch.float32)
        
        final = solve_ode(model, init, steps=cfg["inf_steps"], solver=cfg["solver"],
                         stoch=cfg["stoch"], callback=cb,
                         class_idx=class_idx, cfg_scale=cfg["cfg_scale"],
                         uncond_class_idx=model.num_classes, aug=aug)
        q.put(("final", to_uint8(final)))
    except Exception as e:
        q.put(("status", f"error: {e}"))

# --- Main Application ---
class App:
    def __init__(self, root):
        self.root = root
        root.title("Tiny Rectified Flow U-Net")
        self.q = queue.Queue()
        self.stop = threading.Event()
        self.vars = {}
        
        self.data = []  # List of (image_array, class_idx)
        self.classes = ["default"]  # Class names
        self.model = None
        self.ema_model = None
        self.thread = None
        self.loss_hist = []
        
        self.coordconv_var = tk.BooleanVar(value=True)
        self.embed_t_var = tk.BooleanVar(value=True)
        self.show_process_var = tk.BooleanVar(value=False)
        self.crop_mode_var = tk.BooleanVar(value=True)  # True = 1:1 crop, False = stretch
        
        # Settings fields
        settings_fields = [
            ("base_ch", "Base channels", "32"),
            ("width", "Image width", "32"),
            ("height", "Image height", "32"),
            ("img_ch", "Image channels (1 or 3)", "1"),
            ("w_l1", "Loss weight L1", "0.0"),
            ("w_l2", "Loss weight L2", "1.0"),
            ("lr", "Learning rate", "0.001"),
            ("batch", "Batch size", "64"),
            ("steps", "Training steps", "3000"),
            ("preview", "Preview every N steps", "250"),
            ("ema_decay", "EMA decay (0 to disable)", "0.99"),
            ("cfg_dropout", "CFG dropout (0 to disable)", "0.1"),
            ("seed", "Seed", "0"),
        ]
        for key, _, default in settings_fields:
            self.vars[key] = tk.StringVar(value=default)
        
        # Inference fields
        infer_fields = [
            ("inf_steps", "Inference steps", "20"),
            ("stoch", "Stochasticity (SDE)", "0.0"),
            ("n_images", "Images to generate", "4"),
            ("cfg_scale", "CFG scale", "3.0"),
        ]
        for key, _, default in infer_fields:
            self.vars[key] = tk.StringVar(value=default)
        
        # Augmentation variables
        self.aug_vars = {}
        aug_fields = [
            ("zoom_prob", "Zoom prob", "0.0"),
            ("zoom_max", "Max zoom %", "0.2"),
            ("rot_prob", "Rotation prob", "0.0"),
            ("rot_max", "Max rotation (deg)", "15.0"),
            ("offset_prob", "Offset prob", "0.0"),
            ("offset_max", "Max offset", "0.2"),
            ("color_prob", "Color prob", "0.0"),
            ("color_max", "Max color shift", "0.3"),
            ("hflip_prob", "H-flip prob", "0.0"),
            ("vflip_prob", "V-flip prob", "0.0"),
        ]
        for key, _, default in aug_fields:
            self.aug_vars[key] = tk.StringVar(value=default)
        
        self.offset_wrap_var = tk.BooleanVar(value=False)
        self.tell_aug_var = tk.BooleanVar(value=False)
        self.use_aug_var = tk.BooleanVar(value=False)
        
        # Inference augmentation
        self.inf_aug_vars = {}
        inf_aug_fields = [
            ("zoom", "Zoom", 0.0, 2.0),
            ("rot", "Rotation", -180.0, 180.0),
            ("off_x", "Offset X", -1.0, 1.0),
            ("off_y", "Offset Y", -1.0, 1.0),
            ("color", "Color", -1.0, 1.0),
            ("hflip", "H-flip", 0.0, 1.0),
            ("vflip", "V-flip", 0.0, 1.0),
        ]
        for key, _, from_, to in inf_aug_fields:
            self.inf_aug_vars[key] = tk.DoubleVar(value=0.0)
        
        self.use_aug_inf_var = tk.BooleanVar(value=False)
        
        nb = ttk.Notebook(root)
        nb.pack(fill="both", expand=True)
        
        for name, build in [("Dataset", self.build_dataset),
                           ("Settings", self.build_settings),
                           ("Training", self.build_training),
                           ("Inference", self.build_inference)]:
            f = ttk.Frame(nb, padding=8)
            nb.add(f, text=name)
            build(f)
        
        self.poll()
    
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
            ttk.Entry(parent, textvariable=self.vars[key], width=12).grid(row=r, column=1, padx=6, sticky="w")
        return row0 + len(fields)
    
    def read_settings(self):
        v = self.vars
        av = self.aug_vars
        d = dict(
            base_ch=int(v["base_ch"].get()), width=int(v["width"].get()),
            height=int(v["height"].get()),
            img_ch=int(v["img_ch"].get()), w_l1=float(v["w_l1"].get()),
            w_l2=float(v["w_l2"].get()), lr=float(v["lr"].get()),
            batch=int(v["batch"].get()), steps=int(v["steps"].get()),
            preview=int(v["preview"].get()), ema_decay=float(v["ema_decay"].get()),
            cfg_dropout=float(v["cfg_dropout"].get()),
            seed=int(v["seed"].get()),
            use_coordconv=self.coordconv_var.get(),
            embed_t=self.embed_t_var.get(),
            num_classes=len(self.classes),
            use_aug=self.use_aug_var.get(),
            tell_aug=self.tell_aug_var.get(),
            # Augmentation params
            zoom_prob=float(av["zoom_prob"].get()),
            zoom_max=float(av["zoom_max"].get()),
            rot_prob=float(av["rot_prob"].get()),
            rot_max=float(av["rot_max"].get()),
            offset_prob=float(av["offset_prob"].get()),
            offset_max=float(av["offset_max"].get()),
            offset_wrap=self.offset_wrap_var.get(),
            color_prob=float(av["color_prob"].get()),
            color_max=float(av["color_max"].get()),
            hflip_prob=float(av["hflip_prob"].get()),
            vflip_prob=float(av["vflip_prob"].get()),
        )
        if d["img_ch"] not in (1, 3): raise ValueError("img_ch must be 1 or 3")
        if not (0.0 <= d["ema_decay"] <= 1.0): raise ValueError("ema_decay must be between 0 and 1")
        return d
    
    def read_inference(self):
        v = self.vars
        d = dict(
            inf_steps=int(v["inf_steps"].get()),
            stoch=float(v["stoch"].get()),
            n_images=int(v["n_images"].get()),
            cfg_scale=float(v["cfg_scale"].get()),
            show_process=self.show_process_var.get(),
            solver=self.solver_var.get(),
            img_ch=int(v["img_ch"].get()),
            width=int(v["width"].get()),
            height=int(v["height"].get()),
            class_idx=self.class_var.get(),
            use_aug_inference=self.use_aug_inf_var.get(),
            aug_inference=[self.inf_aug_vars[k].get() for k in 
                          ["zoom", "rot", "off_x", "off_y", "color", "hflip", "vflip"]]
        )
        if d["inf_steps"] < 1: raise ValueError("inference steps must be at least 1")
        if d["n_images"] < 1: raise ValueError("must generate at least 1 image")
        if d["img_ch"] not in (1, 3): raise ValueError("img_ch must be 1 or 3")
        return d
    
    # ----- Dataset tab -----
    def build_dataset(self, f):
        ttk.Label(f, text="Manage classes and load images for each class.").pack(anchor="w")
    
        # Class management
        class_frame = ttk.Frame(f)
        class_frame.pack(anchor="w", pady=6)
    
        ttk.Label(class_frame, text="Class:").pack(side="left")
        self.class_var = tk.StringVar(value=self.classes[0])
        self.class_dropdown = ttk.Combobox(class_frame, textvariable=self.class_var, 
                                      values=self.classes, state="readonly", width=15)
        self.class_dropdown.pack(side="left", padx=4)
    
        ttk.Button(class_frame, text="+", width=3, command=self.add_class).pack(side="left", padx=2)
        ttk.Button(class_frame, text="-", width=3, command=self.remove_class).pack(side="left", padx=2)
        ttk.Button(class_frame, text="Rename", command=self.rename_class).pack(side="left", padx=2)
    
        # Resize mode option
        mode_frame = ttk.Frame(f)
        mode_frame.pack(anchor="w", pady=4)
        ttk.Radiobutton(mode_frame, text="1:1 center-crop + resize (preserves aspect ratio)", 
                   variable=self.crop_mode_var, value=True).pack(anchor="w")
        ttk.Radiobutton(mode_frame, text="Stretch to fit (NEAREST, no cropping)", 
                   variable=self.crop_mode_var, value=False).pack(anchor="w")
    
        # Image loading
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
        if name and name not in self.classes:
            self.classes.append(name)
            self.class_dropdown['values'] = self.classes
            self.class_var.set(name)
    
    def remove_class(self):
        if len(self.classes) <= 1:
            messagebox.showwarning("Warning", "Cannot remove the last class")
            return
        current = self.class_var.get()
        if messagebox.askyesno("Confirm", f"Remove class '{current}'?"):
            self.classes.remove(current)
            # Remove data for this class
            class_idx = self.classes.index(current) if current in self.classes else -1
            self.data = [d for d in self.data if d[1] != class_idx]
            self.class_dropdown['values'] = self.classes
            self.class_var.set(self.classes[0])
    
    def rename_class(self):
        current = self.class_var.get()
        new_name = simpledialog.askstring("Rename Class", f"New name for '{current}':", 
                                         initialvalue=current, parent=self.root)
        if new_name and new_name != current and new_name not in self.classes:
            idx = self.classes.index(current)
            self.classes[idx] = new_name
            self.class_dropdown['values'] = self.classes
            self.class_var.set(new_name)
    
    def choose_folder(self):
        folder = filedialog.askdirectory()
        if not folder: return
        paths = folder_paths(folder)
        self.load_paths(paths)
    
    def choose_images(self):
        files = filedialog.askopenfilenames(
            title="Select images",
            filetypes=[("Images", " ".join("*" + e for e in sorted(IMAGE_EXTS))),
                      ("All files", "*.*")])
        if not files: return
        self.load_paths(list(files))
    
    def load_paths(self, paths):
        if not paths:
            return self.data_status.config(text="No image files found")
    
        current_class = self.class_var.get()
        class_idx = self.classes.index(current_class)
    
        self.data_status.config(text=f"Loading {len(paths)} files for class '{current_class}'...")
        width = int(self.vars["width"].get())
        height = int(self.vars["height"].get())
        crop = self.crop_mode_var.get()
        threading.Thread(target=load_images, args=(paths, self.q, width, height, class_idx, crop), 
                    daemon=True).start()
    
    def on_data(self, new_data):
        if new_data is None: 
            return self.data_status.config(text="No images loaded")
    
        # Get the class index of the new data
        new_class_idx = new_data[0][1]
    
        # Remove existing data for this class (overwrite behavior)
        self.data = [d for d in self.data if d[1] != new_class_idx]
    
        # Add the new data
        self.data.extend(new_data)
    
        # Show preview
        if len(self.data) > 0:
            idx = np.random.default_rng(0).choice(len(self.data), min(16, len(self.data)), replace=False)
            preview = [self.data[i][0] for i in idx]
        
            # Ensure all preview images have the same shape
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
    
        # Count per class
        class_counts = {}
        for _, c in self.data:
            name = self.classes[c] if c < len(self.classes) else f"class_{c}"
            class_counts[name] = class_counts.get(name, 0) + 1
    
        count_str = ", ".join([f"{k}: {v}" for k, v in class_counts.items()])
        self.data_status.config(text=f"Total: {len(self.data)} images ({count_str})")
    
    def on_data_status(self, text):
        self.data_status.config(text=text)
    
    # ----- Settings tab -----
    def build_settings(self, f):
        left = ttk.Frame(f)
        left.pack(side="left", anchor="n")
        right = ttk.Frame(f)
        right.pack(side="left", anchor="n", padx=16)
        
        settings_fields = [
            ("base_ch", "Base channels", "32"),
            ("width", "Image width", "32"),
            ("height", "Image height", "32"),
            ("img_ch", "Image channels (1 or 3)", "1"),
            ("w_l1", "Loss weight L1", "0.0"),
            ("w_l2", "Loss weight L2", "1.0"),
            ("lr", "Learning rate", "0.001"),
            ("batch", "Batch size", "64"),
            ("steps", "Training steps", "3000"),
            ("preview", "Preview every N steps", "250"),
            ("ema_decay", "EMA decay (0 to disable)", "0.99"),
            ("cfg_dropout", "CFG dropout", "0.1"),
            ("seed", "Seed", "0"),
        ]
        n = self.form(left, settings_fields)
        
        self.model_params = ttk.Label(left, text="")
        self.model_params.grid(row=n, column=0, columnspan=2, sticky="w", pady=6)
        
        ttk.Checkbutton(right, text="Use CoordConv (+2 channels)", 
                       variable=self.coordconv_var).pack(anchor="w", pady=4)
        ttk.Checkbutton(right, text="Embed Timesteps (Required for RF)", 
                       variable=self.embed_t_var).pack(anchor="w", pady=4)
        
        # Augmentations section
        ttk.Separator(right, orient="horizontal").pack(fill="x", pady=8)
        ttk.Label(right, text="Augmentations:").pack(anchor="w")
        ttk.Checkbutton(right, text="Enable augmentations", 
                       variable=self.use_aug_var).pack(anchor="w", pady=2)
        ttk.Checkbutton(right, text="Tell model about augmentation (EDM-style)", 
                       variable=self.tell_aug_var).pack(anchor="w", pady=2)
        
        aug_frame = ttk.Frame(right)
        aug_frame.pack(anchor="w", pady=4)
        
        aug_fields = [
            ("zoom_prob", "Zoom prob", "0.0"),
            ("zoom_max", "Max zoom %", "0.2"),
            ("rot_prob", "Rotation prob", "0.0"),
            ("rot_max", "Max rotation (deg)", "15.0"),
            ("offset_prob", "Offset prob", "0.0"),
            ("offset_max", "Max offset", "0.2"),
            ("color_prob", "Color prob", "0.0"),
            ("color_max", "Max color shift", "0.3"),
            ("hflip_prob", "H-flip prob", "0.0"),
            ("vflip_prob", "V-flip prob", "0.0"),
        ]
        
        for r, (key, label, default) in enumerate(aug_fields):
            ttk.Label(aug_frame, text=label).grid(row=r, column=0, sticky="w", pady=2)
            ttk.Entry(aug_frame, textvariable=self.aug_vars[key], width=8).grid(row=r, column=1, padx=4, sticky="w")
        
        ttk.Checkbutton(right, text="Offset: wraparound (vs. zero-pad)", 
                       variable=self.offset_wrap_var).pack(anchor="w", pady=4)
        
        for k in ("base_ch", "width", "height", "img_ch"):
            self.vars[k].trace_add("write", self.update_model_params)
        self.coordconv_var.trace_add("write", self.update_model_params)
        self.embed_t_var.trace_add("write", self.update_model_params)
        self.update_model_params()
    
    def update_model_params(self, *_):
        try:
            ch = int(self.vars["base_ch"].get())
            width = int(self.vars["width"].get())
            height = int(self.vars["height"].get())
            img_ch = int(self.vars["img_ch"].get())
            if ch < 1 or width < 1 or height < 1 or img_ch not in (1, 3): raise ValueError
            m = SmallUNet(img_ch, ch, self.coordconv_var.get(), self.embed_t_var.get(),
                         num_classes=len(self.classes), 
                         use_aug_cond=self.tell_aug_var.get())
            n = n_params(m)
            warn = "   (over 10M)" if n > 10_000_000 else ""
            self.model_params.config(text=f"Model params: {n:,}{warn}")
        except ValueError:
            self.model_params.config(text="Enter valid numbers for channels/resolution")
    
    # ----- Training tab -----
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
        
        self.plot = LossPlot(right, "Loss per step (Velocity MSE/L1)")
        self.preview_label = ttk.Label(right)
        self.preview_label.pack(anchor="w")
        
        self.log_box = tk.Text(f, height=8, width=90)
        self.log_box.pack(fill="x", pady=6)
    
    def init_model(self):
        try:
            cfg = self.read_settings()
        except ValueError as e:
            return self.log(self.log_box, f"settings error: {e}")
        
        if self.thread and self.thread.is_alive():
            return self.log(self.log_box, "stop training before re-initializing")
        
        torch.manual_seed(cfg["seed"])
        self.model = SmallUNet(cfg["img_ch"], cfg["base_ch"], cfg["use_coordconv"], 
                              cfg["embed_t"], num_classes=cfg["num_classes"],
                              use_aug_cond=cfg["tell_aug"])
        self.ema_model = copy.deepcopy(self.model)
        self.ema_model.requires_grad_(False)
        self.ema_model.eval()
        
        self.loss_hist = []
        self.plot.draw([])
        self.log(self.log_box, f"model initialized ({n_params(self.model):,} params, {cfg['num_classes']} classes)")
    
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
        self.thread = threading.Thread(target=train_worker, 
                                      args=(cfg, self.model, self.ema_model, self.data, self.q, self.stop), 
                                      daemon=True)
        self.thread.start()
    
    def on_log(self, text): self.log(self.log_box, text)
    def on_loss(self, batch):
        self.loss_hist.extend(batch)
        self.plot.draw(self.loss_hist)
    def on_preview(self, arr): self.show(self.preview_label, grid(arr, ncols=4, scale=2))
    
    # ----- Inference tab -----
    def build_inference(self, f):
        top = ttk.Frame(f)
        top.pack(anchor="w", fill="x")
        left = ttk.Frame(top)
        left.pack(side="left", anchor="n")
        right = ttk.Frame(top)
        right.pack(side="left", anchor="n", padx=16)
        
        infer_fields = [
            ("inf_steps", "Inference steps", "20"),
            ("stoch", "Stochasticity (SDE)", "0.0"),
            ("n_images", "Images to generate", "4"),
            ("cfg_scale", "CFG scale", "3.0"),
        ]
        self.form(left, infer_fields)
        
        # Class selection
        ttk.Label(right, text="Generate class:").pack(anchor="w", pady=(0, 2))
        self.inf_class_var = tk.StringVar(value=self.classes[0] if self.classes else "default")
        self.inf_class_dropdown = ttk.Combobox(right, textvariable=self.inf_class_var,
                                              values=self.classes, state="readonly", width=15)
        self.inf_class_dropdown.pack(anchor="w")
        
        ttk.Label(right, text="ODE/SDE Solver:").pack(anchor="w", pady=(8, 4))
        self.solver_var = tk.StringVar(value="Euler")
        ttk.Combobox(right, textvariable=self.solver_var, values=["Euler", "Midpoint", "RK4"], 
                    state="readonly", width=10).pack(anchor="w")
        
        ttk.Checkbutton(right, text="Show generation process", 
                       variable=self.show_process_var).pack(anchor="w", pady=(10, 0))
        
        # Augmentation for inference
        ttk.Separator(right, orient="horizontal").pack(fill="x", pady=8)
        ttk.Checkbutton(right, text="Use augmentation input", 
                       variable=self.use_aug_inf_var).pack(anchor="w")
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
    
        fields = [
            ("zoom", "Zoom amount", 0.0, 2.0),
            ("rot", "Rotation (deg)", -180.0, 180.0),
            ("off_x", "Offset X", -1.0, 1.0),
            ("off_y", "Offset Y", -1.0, 1.0),
            ("color", "Color shift", -1.0, 1.0),
            ("hflip", "H-flip", 0.0, 1.0),
            ("vflip", "V-flip", 0.0, 1.0),
        ]
    
        # Store StringVars for display
        self.inf_aug_display_vars = {}
    
        for r, (key, label, from_, to) in enumerate(fields):
            ttk.Label(frame, text=label).grid(row=r, column=0, sticky="w", pady=4)
        
            # Create StringVar for formatted display
            display_var = tk.StringVar(value=f"{self.inf_aug_vars[key].get():.2f}")
            self.inf_aug_display_vars[key] = display_var
        
            # Create slider
            scale = ttk.Scale(frame, from_=from_, to=to, 
                            variable=self.inf_aug_vars[key], orient="horizontal",
                            command=lambda val, k=key: self.update_aug_display(k, float(val)))
            scale.grid(row=r, column=1, padx=4, sticky="ew")
        
            # Display label with formatted value
            val_label = ttk.Label(frame, textvariable=display_var, width=8)
            val_label.grid(row=r, column=2, padx=4)
    
        frame.columnconfigure(1, weight=1)
    
        def reset_all():
            for key in self.inf_aug_vars:
                self.inf_aug_vars[key].set(0.0)
                if key in self.inf_aug_display_vars:
                    self.inf_aug_display_vars[key].set("0.00")
    
        ttk.Button(frame, text="Reset all to 0", command=reset_all).grid(
            row=len(fields), column=0, columnspan=3, pady=10)

    def update_aug_display(self, key, value):
        """Update the display label with formatted value"""
        if hasattr(self, 'inf_aug_display_vars') and key in self.inf_aug_display_vars:
            self.inf_aug_display_vars[key].set(f"{value:.2f}")
    
    def run_sample(self):
        if self.ema_model is None:
            self.inf_status.config(text="initialize and train the model first")
            return
        
        try:
            cfg = self.read_inference()
            # Convert class name to index
            class_name = self.inf_class_var.get()
            if class_name in self.classes:
                cfg["class_idx"] = self.classes.index(class_name)
            else:
                cfg["class_idx"] = 0
        except ValueError as e:
            return self.inf_status.config(text=f"settings error: {e}")
        
        self.inf_status.config(text=f"sampling with {cfg['solver']} solver ({cfg['inf_steps']} steps)...")
        threading.Thread(target=sample_worker, args=(self.ema_model, cfg, self.q), daemon=True).start()
    
    def on_step(self, i, arr):
        self.show(self.strip_label, grid(arr, ncols=len(arr), scale=2))
    
    def on_final(self, arr):
        self.show(self.final_label, grid(arr, ncols=int(math.sqrt(len(arr))) + 1, scale=2))
        self.inf_status.config(text="generation complete")
    
    def on_status(self, text):
        self.inf_status.config(text=text)

if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()