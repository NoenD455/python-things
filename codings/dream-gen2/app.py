import math
import os
import queue
import threading

import numpy as np
import torch
import torch.nn.functional as F
import tkinter as tk
from tkinter import ttk, filedialog
from PIL import Image, ImageTk

from models import (RES, AutoEncoder, Denoiser, sample, render_path,
                    to_tensor, to_uint8, n_params)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff"}

AE_FIELDS = [
    ("ae_ch", "Base channels (32 = default)", "32"),
    ("ae_latent_ch", "Latent channels", "4"),
    ("ae_latent_hw", "Latent spatial size (must divide 64)", "8"),
    ("ae_lr", "Learning rate", "0.001"),
    ("ae_batch", "Batch size", "64"),
    ("ae_steps", "Steps", "2000"),
    ("ae_input_noise", "Input noise (std, added to image)", "0.05"),
    ("ae_latent_noise", "Latent noise (std, added to latent)", "0.0"),
    ("ae_preview", "Preview / log every N steps", "250"),
]

DEN_FIELDS = [
    ("den_latent_ch", "Latent channels (must match AE)", "4"),
    ("den_width", "Conv width", "128"),
    ("den_depth", "Depth (residual blocks)", "4"),
    ("den_lr", "Learning rate", "0.001"),
    ("den_batch", "Batch size", "64"),
    ("den_steps", "Steps", "3000"),
    ("den_smin", "Min noise level (0 to 1)", "0.0"),
    ("den_smax", "Max noise level (0 to 1)", "1.0"),
    ("den_preview", "Preview / log every N steps", "250"),
]

SHARED_FIELDS = [
    ("levels", "Noise levels (step schedule)", "1.0,0.9,0.7,0.4,0.1,0.0"),
    ("stoch", "Stochasticity (0 = deterministic)", "0.0"),
    ("seed", "Seed", "0"),
]

INFER_FIELDS = [
    ("n_points", "Random points (loop)", "10"),
    ("seg_frames", "Interpolation frames per segment", "48"),
    ("fps", "Video FPS", "10"),
]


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
        if len(pts) > 800:
            pts = pts[::len(pts) // 800 + 1]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        if y1 == y0:
            y1 = y0 + 1e-8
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


def load_images(paths, q):
    """Loads a list of image file paths as RGB, center-cropped and resized to 64x64."""
    out = []
    for p in paths:
        try:
            im = Image.open(p).convert("RGB")
        except Exception as e:
            q.put(("data_status", f"skipped {os.path.basename(p)}: {e}"))
            continue
        w, h = im.size
        s = min(w, h)
        left, top = (w - s) // 2, (h - s) // 2
        im = im.crop((left, top, left + s, top + s))
        out.append(np.asarray(im.resize((RES, RES), Image.LANCZOS), dtype=np.uint8))
    if not out:
        q.put(("data", None))
        q.put(("data_status", "no readable images were loaded"))
        return
    q.put(("data", np.stack(out)))


def folder_paths(folder):
    """Returns full paths of every supported image file in a folder, sorted by name."""
    return [os.path.join(folder, f) for f in sorted(os.listdir(folder))
            if os.path.splitext(f)[1].lower() in IMAGE_EXTS]


# ---------- background work (no Tk calls in here) ----------

def ae_recon_preview(ae, data, rng, n_rows=3, s=0.5):
    """
    Random training images, 3 rows. Each row is 6 images:
    2 clean | 2 reconstructed from 50% image noise | 2 reconstructed from 50% latent noise.
    """
    idx = rng.choice(len(data), size=n_rows * 2, replace=len(data) < n_rows * 2)
    x = to_tensor(data[idx])
    with torch.no_grad():
        xin = math.sqrt(1 - s) * x + math.sqrt(s) * torch.randn_like(x)
        rec_img = ae.decode(ae.encode(xin))
        z = ae.encode(x)
        zn = math.sqrt(1 - s) * z + math.sqrt(s) * z.std() * torch.randn_like(z)
        rec_lat = ae.decode(zn)
    groups = [to_uint8(x), to_uint8(rec_img), to_uint8(rec_lat)]
    rows = []
    for r in range(n_rows):
        for g in groups:
            rows.append(g[2 * r:2 * r + 2])
    return np.concatenate(rows)


def ae_worker(cfg, ae, data, q, stop):
    try:
        torch.manual_seed(cfg["seed"])
        rng = np.random.default_rng(cfg["seed"])
        preview_rng = np.random.default_rng(cfg["seed"] + 7)
        ae.requires_grad_(True)
        opt = torch.optim.AdamW(ae.parameters(), lr=cfg["lr"])
        q.put(("log_ae", f"training autoencoder for {cfg['steps']} steps"))
        buf = []
        for step in range(1, cfg["steps"] + 1):
            if stop.is_set():
                q.put(("log_ae", f"stopped at step {step - 1}"))
                break
            x = to_tensor(data[rng.integers(0, len(data), cfg["batch"])])
            xin = x + cfg["input_noise"] * torch.randn_like(x)
            z = ae.encode(xin)
            z = z + cfg["latent_noise"] * torch.randn_like(z)
            loss = F.mse_loss(ae.decode(z), x)
            opt.zero_grad()
            loss.backward()
            opt.step()

            buf.append((step, loss.item()))
            if len(buf) >= 10:
                q.put(("ae_loss", buf))
                buf = []
            if step % cfg["preview"] == 0 or step == cfg["steps"]:
                ae.eval()
                q.put(("ae_preview", ae_recon_preview(ae, data, preview_rng)))
                ae.train()
                q.put(("log_ae", f"AE step {step}  loss {loss.item():.5f}"))
        if buf:
            q.put(("ae_loss", buf))
        ae.eval()
        q.put(("log_ae", "autoencoder training finished"))
    except Exception as e:
        q.put(("log_ae", f"error: {e}"))


def den_worker(cfg, ae, den, data, q, stop):
    try:
        torch.manual_seed(cfg["seed"] + 1)
        rng = np.random.default_rng(cfg["seed"] + 1)
        ae.requires_grad_(False)
        ae.eval()
        with torch.no_grad():
            z_all = ae.encode(to_tensor(data[:512]))
            # per-channel scale: shape (1, C, 1, 1) broadcasts over (B, C, H, W)
            scale = z_all.std(dim=[0, 2, 3]).clamp_min(1e-6).view(1, -1, 1, 1)
        q.put(("scale", scale))
        opt = torch.optim.AdamW(den.parameters(), lr=cfg["lr"])
        q.put(("log_den",
               f"training denoiser for {cfg['steps']} steps   latent scale mean: "
               f"{scale.mean().item():.3f}"))
        buf = []
        for step in range(1, cfg["steps"] + 1):
            if stop.is_set():
                q.put(("log_den", f"stopped at step {step - 1}"))
                break
            x = to_tensor(data[rng.integers(0, len(data), cfg["batch"])])
            with torch.no_grad():
                z = ae.encode(x) / scale
            s = cfg["smin"] + (cfg["smax"] - cfg["smin"]) * torch.rand(z.size(0), 1, 1, 1)
            zn = torch.sqrt(1 - s) * z + torch.sqrt(s) * torch.randn_like(z)
            loss = F.mse_loss(den(zn), z)
            opt.zero_grad()
            loss.backward()
            opt.step()

            buf.append((step, loss.item()))
            if len(buf) >= 10:
                q.put(("den_loss", buf))
                buf = []
            if step % cfg["preview"] == 0 or step == cfg["steps"]:
                with torch.no_grad():
                    init = torch.randn(4, *ae.latent_shape)
                    z0 = sample(den, init, cfg["levels"], stoch=cfg["stoch"])
                    imgs = ae.decode(z0 * scale)
                q.put(("samples", to_uint8(imgs)))
                q.put(("log_den", f"denoiser step {step}  loss {loss.item():.5f}"))
        if buf:
            q.put(("den_loss", buf))
        q.put(("log_den", "denoiser training finished"))
    except Exception as e:
        q.put(("log_den", f"error: {e}"))


def sample_worker(models, cfg, q):
    try:
        ae, den, scale = models

        def cb(i, x0):
            with torch.no_grad():
                img = to_uint8(ae.decode(x0[:1] * scale))[0]
            q.put(("step", i, img))

        with torch.no_grad():
            init = torch.randn(1, *ae.latent_shape,
                               generator=torch.Generator().manual_seed(cfg["seed"]))
            sample(den, init, cfg["levels"], stoch=cfg["stoch"], callback=cb)
        q.put(("steps_done", len(cfg["levels"])))
    except Exception as e:
        q.put(("status", f"error: {e}"))


def video_worker(models, cfg, q):
    try:
        ae, den, scale = models
        frames = render_path(den, ae, scale, cfg["n_points"], cfg["seg_frames"],
                             cfg["levels"], stoch=cfg["stoch"], seed=cfg["seed"])
        q.put(("frames", frames, cfg["fps"]))
    except Exception as e:
        q.put(("status", f"error: {e}"))


# ---------- GUI ----------

class App:
    def __init__(self, root):
        self.root = root
        root.title("DreamNet demo (spatial latent + conv denoiser)")
        self.q = queue.Queue()
        self.stop_ae = threading.Event()
        self.stop_den = threading.Event()
        self.vars = {}
        for key, _, default in AE_FIELDS + DEN_FIELDS + SHARED_FIELDS + INFER_FIELDS:
            self.vars[key] = tk.StringVar(value=default)

        self.data = None
        self.ae = None
        self.den = None
        self.scale = None
        self.ae_thread = None
        self.den_thread = None
        self.ae_loss_hist = []
        self.den_loss_hist = []
        self.step_imgs = []
        self.num_steps = 1
        self.frames = None
        self.frame_i = 0
        self.anim_delay = 100
        self.anim_job = None

        nb = ttk.Notebook(root)
        nb.pack(fill="both", expand=True)
        for name, build in [("Dataset", self.build_dataset),
                            ("AE Training", self.build_ae),
                            ("Denoiser Training", self.build_den),
                            ("Settings", self.build_settings),
                            ("Inference", self.build_inference)]:
            f = ttk.Frame(nb, padding=8)
            nb.add(f, text=name)
            build(f)

        self.poll()

    # ----- helpers -----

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
            ttk.Entry(parent, textvariable=self.vars[key], width=12).grid(
                row=r, column=1, padx=6, sticky="w")
        return row0 + len(fields)

    def read_shared(self):
        v = self.vars
        levels = [float(x) for x in v["levels"].get().split(",")]
        if levels[-1] != 0.0 or any(a <= b for a, b in zip(levels, levels[1:])):
            raise ValueError("levels must be descending and end with 0.0")
        return dict(levels=levels, stoch=float(v["stoch"].get()), seed=int(v["seed"].get()))

    def read_ae(self):
        v = self.vars
        d = dict(ch=int(v["ae_ch"].get()),
                 latent_ch=int(v["ae_latent_ch"].get()),
                 latent_hw=int(v["ae_latent_hw"].get()),
                 lr=float(v["ae_lr"].get()),
                 batch=int(v["ae_batch"].get()), steps=int(v["ae_steps"].get()),
                 input_noise=float(v["ae_input_noise"].get()),
                 latent_noise=float(v["ae_latent_noise"].get()),
                 preview=int(v["ae_preview"].get()))
        if min(d["ch"], d["latent_ch"], d["latent_hw"], d["batch"], d["steps"],
               d["preview"]) < 1:
            raise ValueError("channels, latent size, batch, steps and preview must be at least 1")
        if RES % d["latent_hw"] != 0 or d["latent_hw"] > RES:
            raise ValueError(f"latent spatial size must divide {RES}")
        return d

    def read_den(self):
        v = self.vars
        d = dict(latent_ch=int(v["den_latent_ch"].get()),
                 width=int(v["den_width"].get()), depth=int(v["den_depth"].get()),
                 lr=float(v["den_lr"].get()), batch=int(v["den_batch"].get()),
                 steps=int(v["den_steps"].get()),
                 smin=float(v["den_smin"].get()), smax=float(v["den_smax"].get()),
                 preview=int(v["den_preview"].get()))
        if min(d["latent_ch"], d["width"], d["depth"], d["batch"], d["steps"],
               d["preview"]) < 1:
            raise ValueError("latent channels, width, depth, batch, steps and preview "
                             "must be at least 1")
        if not (0 <= d["smin"] < d["smax"] <= 1):
            raise ValueError("noise levels must satisfy 0 <= min < max <= 1")
        return d

    def read_infer(self):
        v = self.vars
        d = dict(n_points=int(v["n_points"].get()), seg_frames=int(v["seg_frames"].get()),
                 fps=int(v["fps"].get()))
        if min(d.values()) < 1:
            raise ValueError("points, frames and fps must be at least 1")
        return d

    def models(self):
        if self.ae is None or self.den is None or self.scale is None:
            return None
        return (self.ae, self.den, self.scale)

    def poll(self):
        try:
            while True:
                tag, *payload = self.q.get_nowait()
                getattr(self, f"on_{tag}")(*payload)
        except queue.Empty:
            pass
        self.root.after(60, self.poll)

    # ----- Dataset tab -----

    def build_dataset(self, f):
        ttk.Label(f, text="Pick a folder of images (png, jpg, bmp, gif, webp, tiff). "
                          "Each one is center-cropped and resized to 64x64.").pack(anchor="w")
        bar = ttk.Frame(f)
        bar.pack(anchor="w", pady=6)
        ttk.Button(bar, text="Choose folder...", command=self.choose_folder).pack(side="left")
        ttk.Button(bar, text="Choose images...", command=self.choose_images).pack(side="left", padx=6)
        self.data_status = ttk.Label(f, text="No dataset loaded")
        self.data_status.pack(anchor="w")
        self.data_label = ttk.Label(f)
        self.data_label.pack(pady=6)

    def choose_folder(self):
        folder = filedialog.askdirectory()
        if not folder:
            return
        paths = folder_paths(folder)
        self.load_paths(paths)

    def choose_images(self):
        files = filedialog.askopenfilenames(
            title="Select images",
            filetypes=[("Images", " ".join("*" + e for e in sorted(IMAGE_EXTS))),
                       ("All files", "*.*")])
        if not files:
            return
        self.load_paths(list(files))

    def load_paths(self, paths):
        if not paths:
            return self.data_status.config(text="No image files found")
        self.data_status.config(text=f"Loading {len(paths)} files...")
        threading.Thread(target=load_images, args=(paths, self.q), daemon=True).start()

    def on_data(self, arr):
        if arr is None:
            return self.data_status.config(text="No images loaded")
        self.data = arr
        idx = np.random.default_rng(0).choice(len(arr), min(16, len(arr)), replace=False)
        self.show(self.data_label, grid(arr[idx], ncols=4, scale=2))
        self.data_status.config(text=f"{len(arr)} images loaded")

    def on_data_status(self, text):
        self.data_status.config(text=text)

    # ----- AE Training tab -----

    def build_ae(self, f):
        top = ttk.Frame(f)
        top.pack(anchor="w", fill="x")
        left = ttk.Frame(top)
        left.pack(side="left", anchor="n")
        right = ttk.Frame(top)
        right.pack(side="left", anchor="n", padx=16)

        n = self.form(left, AE_FIELDS)
        self.ae_params = ttk.Label(left, text="")
        self.ae_params.grid(row=n, column=0, columnspan=2, sticky="w", pady=6)
        bar = ttk.Frame(left)
        bar.grid(row=n + 1, column=0, columnspan=2, sticky="w")
        ttk.Button(bar, text="Initialize autoencoder", command=self.init_ae).pack(side="left")
        ttk.Button(bar, text="Start training", command=self.start_ae).pack(side="left", padx=6)
        ttk.Button(bar, text="Stop", command=self.stop_ae.set).pack(side="left")

        self.ae_plot = LossPlot(right, "Loss per step (reconstruction MSE)")
        ttk.Label(right, text="Each row: 2 clean | 2 from 50% image noise | 2 from 50% latent noise").pack(anchor="w")
        self.ae_preview_label = ttk.Label(right)
        self.ae_preview_label.pack(anchor="w")

        self.log_ae = tk.Text(f, height=8, width=90)
        self.log_ae.pack(fill="x", pady=6)

        for k in ("ae_ch", "ae_latent_ch", "ae_latent_hw"):
            self.vars[k].trace_add("write", self.update_ae_params)
        self.update_ae_params()

    def update_ae_params(self, *_):
        try:
            ch = int(self.vars["ae_ch"].get())
            lc = int(self.vars["ae_latent_ch"].get())
            lh = int(self.vars["ae_latent_hw"].get())
            if ch < 1 or lc < 1 or lh < 1 or RES % lh != 0:
                raise ValueError
            n = n_params(AutoEncoder(lc, lh, ch))
            warn = "   (over 10M)" if n > 10_000_000 else ""
            self.ae_params.config(text=f"Autoencoder params: {n:,}{warn}   "
                                       f"latent shape: ({lc}, {lh}, {lh})")
        except (ValueError, AssertionError):
            self.ae_params.config(text="Check channels / latent size (latent size must divide 64)")

    def init_ae(self):
        try:
            cfg = self.read_ae()
        except ValueError as e:
            return self.log(self.log_ae, f"settings error: {e}")
        if self.ae_thread and self.ae_thread.is_alive():
            return self.log(self.log_ae, "stop training before re-initializing")
        torch.manual_seed(cfg["ch"])
        self.ae = AutoEncoder(cfg["latent_ch"], cfg["latent_hw"], cfg["ch"])
        self.scale = None
        self.ae_loss_hist = []
        self.ae_plot.draw([])
        self.log(self.log_ae, f"autoencoder initialized ({n_params(self.ae):,} params, "
                              f"latent shape {tuple(self.ae.latent_shape)})")
        if self.den is not None:
            self.log(self.log_ae, "note: the denoiser was built for the old autoencoder; re-initialize and retrain it")

    def start_ae(self):
        if self.data is None:
            return self.log(self.log_ae, "load a dataset folder first (Dataset tab)")
        if self.ae is None:
            return self.log(self.log_ae, "initialize the autoencoder first")
        if self.ae_thread and self.ae_thread.is_alive():
            return self.log(self.log_ae, "already training")
        try:
            cfg = {**self.read_shared(), **self.read_ae()}
        except ValueError as e:
            return self.log(self.log_ae, f"settings error: {e}")
        self.stop_ae.clear()
        self.ae_loss_hist = []
        self.ae_plot.draw([])
        self.ae_thread = threading.Thread(
            target=ae_worker, args=(cfg, self.ae, self.data, self.q, self.stop_ae), daemon=True)
        self.ae_thread.start()

    def on_log_ae(self, text):
        self.log(self.log_ae, text)

    def on_ae_loss(self, batch):
        self.ae_loss_hist.extend(batch)
        self.ae_plot.draw(self.ae_loss_hist)

    def on_ae_preview(self, arr):
        self.show(self.ae_preview_label, grid(arr, ncols=6, scale=2))

    # ----- Denoiser Training tab -----

    def build_den(self, f):
        top = ttk.Frame(f)
        top.pack(anchor="w", fill="x")
        left = ttk.Frame(top)
        left.pack(side="left", anchor="n")
        right = ttk.Frame(top)
        right.pack(side="left", anchor="n", padx=16)

        n = self.form(left, DEN_FIELDS)
        self.den_params = ttk.Label(left, text="")
        self.den_params.grid(row=n, column=0, columnspan=2, sticky="w", pady=6)
        bar = ttk.Frame(left)
        bar.grid(row=n + 1, column=0, columnspan=2, sticky="w")
        ttk.Button(bar, text="Initialize denoiser", command=self.init_den).pack(side="left")
        ttk.Button(bar, text="Start training", command=self.start_den).pack(side="left", padx=6)
        ttk.Button(bar, text="Stop", command=self.stop_den.set).pack(side="left")

        self.den_plot = LossPlot(right, "Loss per step (latent MSE)")
        ttk.Label(right, text="Live samples (4 random starts, multi-step)").pack(anchor="w")
        self.den_preview_label = ttk.Label(right)
        self.den_preview_label.pack(anchor="w")

        self.log_den = tk.Text(f, height=8, width=90)
        self.log_den.pack(fill="x", pady=6)

        for k in ("den_latent_ch", "den_width", "den_depth"):
            self.vars[k].trace_add("write", self.update_den_params)
        self.update_den_params()

    def update_den_params(self, *_):
        try:
            w = int(self.vars["den_width"].get())
            d = int(self.vars["den_depth"].get())
            lc = int(self.vars["den_latent_ch"].get())
            if w < 1 or d < 1 or lc < 1:
                raise ValueError
            p = n_params(Denoiser(lc, w, d))
            warn = "   (over 10M)" if p > 10_000_000 else ""
            self.den_params.config(text=f"Denoiser params: {p:,}{warn}")
        except (ValueError, AssertionError):
            self.den_params.config(text="Enter whole numbers of 1 or more")

    def init_den(self):
        try:
            cfg = self.read_den()
        except ValueError as e:
            return self.log(self.log_den, f"settings error: {e}")
        if self.den_thread and self.den_thread.is_alive():
            return self.log(self.log_den, "stop training before re-initializing")
        torch.manual_seed(cfg["width"])
        self.den = Denoiser(cfg["latent_ch"], cfg["width"], cfg["depth"])
        self.den_loss_hist = []
        self.den_plot.draw([])
        self.log(self.log_den, f"denoiser initialized ({n_params(self.den):,} params)")

    def start_den(self):
        if self.data is None:
            return self.log(self.log_den, "load a dataset folder first (Dataset tab)")
        if self.ae is None:
            return self.log(self.log_den, "initialize and train the autoencoder first")
        if self.den is None:
            return self.log(self.log_den, "initialize the denoiser first")
        if self.ae.latent_shape[0] != self.den.latent_ch:
            return self.log(self.log_den,
                            f"latent channels mismatch: AE has {self.ae.latent_shape[0]}, "
                            f"denoiser was built for {self.den.latent_ch}")
        if self.den_thread and self.den_thread.is_alive():
            return self.log(self.log_den, "already training")
        try:
            cfg = {**self.read_shared(), **self.read_den()}
        except ValueError as e:
            return self.log(self.log_den, f"settings error: {e}")
        self.stop_den.clear()
        self.den_loss_hist = []
        self.den_plot.draw([])
        self.den_thread = threading.Thread(
            target=den_worker,
            args=(cfg, self.ae, self.den, self.data, self.q, self.stop_den), daemon=True)
        self.den_thread.start()

    def on_log_den(self, text):
        self.log(self.log_den, text)

    def on_den_loss(self, batch):
        self.den_loss_hist.extend(batch)
        self.den_plot.draw(self.den_loss_hist)

    def on_samples(self, arr):
        self.show(self.den_preview_label, grid(arr, ncols=4, scale=2))

    def on_scale(self, value):
        self.scale = value

    # ----- Settings tab -----

    def build_settings(self, f):
        ttk.Label(f, text="Shared settings used by training and inference.").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
        self.form(f, SHARED_FIELDS, row0=1)

    # ----- Inference tab -----

    def build_inference(self, f):
        controls = ttk.Frame(f)
        controls.pack(anchor="w", fill="x")
        left = ttk.Frame(controls)
        left.pack(side="left", anchor="n")
        self.form(left, INFER_FIELDS)
        self.video_info = ttk.Label(left, text="")
        self.video_info.grid(row=len(INFER_FIELDS), column=0, columnspan=2, sticky="w", pady=4)

        bar = ttk.Frame(controls)
        bar.pack(side="left", anchor="n", padx=16)
        ttk.Button(bar, text="Sample (multi-step)", command=self.run_sample).pack(anchor="w", pady=2)
        ttk.Button(bar, text="Render video", command=self.run_video).pack(anchor="w", pady=2)
        ttk.Button(bar, text="Save GIF", command=self.save_gif).pack(anchor="w", pady=2)

        for k in ("n_points", "seg_frames", "fps"):
            self.vars[k].trace_add("write", self.update_video_info)
        self.update_video_info()

        self.inf_status = ttk.Label(f, text="")
        self.inf_status.pack(anchor="w", pady=4)
        ttk.Label(f, text="Each column is the clean estimate after one step (left = step 1, from pure noise)").pack(anchor="w", pady=(8, 0))
        self.strip_label = ttk.Label(f)
        self.strip_label.pack(anchor="w")
        ttk.Label(f, text="Video").pack(anchor="w", pady=(8, 0))
        self.video_label = ttk.Label(f)
        self.video_label.pack(anchor="w")

    def update_video_info(self, *_):
        try:
            p = int(self.vars["n_points"].get())
            k = int(self.vars["seg_frames"].get())
            fps = int(self.vars["fps"].get())
            self.video_info.config(text=f"{p * k} frames, {p * k / fps:.1f} s at {fps} fps")
        except ValueError:
            self.video_info.config(text="Enter whole numbers")

    def _need_models(self):
        m = self.models()
        if m is None:
            self.inf_status.config(text="train the autoencoder and denoiser first")
        return m

    def run_sample(self):
        m = self._need_models()
        if m is None:
            return
        try:
            cfg = self.read_shared()
        except ValueError as e:
            return self.inf_status.config(text=f"settings error: {e}")
        self.step_imgs = []
        self.num_steps = len(cfg["levels"])
        self.inf_status.config(text="sampling...")
        threading.Thread(target=sample_worker, args=(m, cfg, self.q), daemon=True).start()

    def on_step(self, i, img):
        self.step_imgs.append(img)
        arr = np.stack(self.step_imgs)
        self.show(self.strip_label, grid(arr, ncols=self.num_steps, scale=2))

    def on_steps_done(self, steps):
        self.inf_status.config(text=f"sampled in {steps} steps")

    def on_status(self, text):
        self.inf_status.config(text=text)

    def run_video(self):
        m = self._need_models()
        if m is None:
            return
        try:
            cfg = {**self.read_shared(), **self.read_infer()}
        except ValueError as e:
            return self.inf_status.config(text=f"settings error: {e}")
        total = cfg["n_points"] * cfg["seg_frames"]
        self.inf_status.config(text=f"rendering {total} frames...")
        threading.Thread(target=video_worker, args=(m, cfg, self.q), daemon=True).start()

    def on_frames(self, frames, fps):
        self.frames = frames
        self.frame_i = 0
        self.anim_delay = int(1000 / fps)
        if self.anim_job:
            self.root.after_cancel(self.anim_job)
        self.animate()
        self.inf_status.config(text=f"video ready: {len(frames)} frames at {fps} fps")

    def animate(self):
        im = Image.fromarray(self.frames[self.frame_i]).resize((256, 256), Image.NEAREST)
        self.show(self.video_label, im)
        self.frame_i = (self.frame_i + 1) % len(self.frames)
        self.anim_job = self.root.after(self.anim_delay, self.animate)

    def save_gif(self):
        if self.frames is None:
            return self.inf_status.config(text="render a video first")
        path = filedialog.asksaveasfilename(defaultextension=".gif", filetypes=[("GIF", "*.gif")])
        if not path:
            return
        ims = [Image.fromarray(fr).resize((256, 256), Image.NEAREST) for fr in self.frames]
        ims[0].save(path, save_all=True, append_images=ims[1:],
                    duration=self.anim_delay, loop=0)
        self.inf_status.config(text=f"saved {path}")


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()