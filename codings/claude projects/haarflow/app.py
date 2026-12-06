"""Tkinter GUI: Dataset, Settings, Training, Inference. The model lives in RAM; checkpoints are saved on request."""
import queue
import tkinter as tk
from tkinter import ttk, filedialog

from PIL import Image, ImageTk

from haar_flow import HaarFlow
from trainer import (Config, Memory, Worker, train_job, generate_job, load_dataset,
                     list_images, to_pil_grid, save_file, load_file)

PRESETS = {
    "32px broad (~1.9M)": dict(size=32, width=120, blocks=6),
    "64px specific (~4.8M)": dict(size=64, width=160, blocks=9),
    "Custom": None,
}

INT_KEYS = ("width", "blocks", "steps", "preview_every", "preview_steps", "threads", "batch")
FLOAT_KEYS = ("lr", "ema", "cfg_drop", "aug_flip_p", "aug_zoom_p", "aug_zoom_max",
              "aug_rot_p", "aug_rot_max_deg", "aug_color_p", "aug_color_max")
BOOL_KEYS = ("cond_flip", "cond_zoom", "cond_rot", "cond_color")


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Haar Flow")
        self.geometry("1050x880")
        self.v, self.b = {}, {}
        self.dataset_dir = ""
        self.mem = Memory()
        self.trainer, self.gen = Worker(), Worker()
        self._photos = {}

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True)
        self.tabs = {k: ttk.Frame(nb) for k in ("Dataset", "Settings", "Training", "Inference")}
        for k, f in self.tabs.items():
            nb.add(f, text=k)

        self._build_dataset()
        self._build_settings()
        self._build_training()
        self._build_inference()
        self.apply_preset()
        self.refresh_mem()
        self.after(60, self.poll)

    # ---------- helpers ----------
    def _reg(self, key):
        assert key not in self.v and key not in self.b, f"duplicate GUI key: {key}"

    def label(self, parent, row, col, text):
        ttk.Label(parent, text=text).grid(row=row, column=col, sticky="w", padx=6, pady=2)

    def entry(self, parent, row, col, key, default, width=8):
        self._reg(key)
        self.v[key] = tk.StringVar(value=str(default))
        ttk.Entry(parent, textvariable=self.v[key], width=width).grid(
            row=row, column=col, sticky="w", padx=6, pady=2)

    def check(self, parent, row, col, key, text, default):
        self._reg(key)
        self.b[key] = tk.BooleanVar(value=default)
        ttk.Checkbutton(parent, text=text, variable=self.b[key]).grid(
            row=row, column=col, sticky="w", padx=6, pady=2)

    def combo(self, parent, row, text, key, values, default, cmd=None):
        self._reg(key)
        self.label(parent, row, 0, text)
        self.v[key] = tk.StringVar(value=str(default))
        box = ttk.Combobox(parent, textvariable=self.v[key], values=values, state="readonly", width=24)
        box.grid(row=row, column=1, sticky="w", padx=6)
        if cmd:
            box.bind("<<ComboboxSelected>>", lambda e: cmd())

    def show(self, label, pil, target=512):
        k = max(1, target // max(pil.size))
        im = pil.resize((pil.width * k, pil.height * k), Image.Resampling.NEAREST)
        photo = ImageTk.PhotoImage(im)
        label.config(image=photo)
        self._photos[label] = photo  # keep a reference or Tk drops the image

    def log_line(self, text):
        self.train_log.insert("end", text + "\n")
        self.train_log.see("end")

    def set_io(self, text):
        self.io_lbl.config(text=text)

    def read_cfg(self):
        g = lambda k: self.v[k].get()
        fl, it = (lambda k: float(g(k))), (lambda k: int(g(k)))
        return Config(
            dataset_dir=self.dataset_dir, size=it("size"), channels=it("channels"),
            width=it("width"), blocks=it("blocks"), lr=fl("lr"), batch=it("batch"),
            steps=it("steps"), ema=fl("ema"), preview_every=it("preview_every"),
            preview_steps=it("preview_steps"), cfg_drop=fl("cfg_drop"), threads=it("threads"),
            aug_flip_p=fl("aug_flip_p"), aug_zoom_p=fl("aug_zoom_p"), aug_zoom_max=fl("aug_zoom_max"),
            aug_rot_p=fl("aug_rot_p"), aug_rot_max_deg=fl("aug_rot_max_deg"),
            aug_color_p=fl("aug_color_p"), aug_color_max=fl("aug_color_max"),
            cond_flip=self.b["cond_flip"].get(), cond_zoom=self.b["cond_zoom"].get(),
            cond_rot=self.b["cond_rot"].get(), cond_color=self.b["cond_color"].get(),
        )

    def push_cfg(self, cfg):
        """Copy a loaded Config into the Settings widgets."""
        for k in ("size", "channels") + INT_KEYS:
            self.v[k].set(str(getattr(cfg, k)))
        for k in FLOAT_KEYS:
            self.v[k].set(str(getattr(cfg, k)))
        for k in BOOL_KEYS:
            self.b[k].set(getattr(cfg, k))

    def refresh_mem(self):
        cfg, state, step = self.mem.get()
        if state is None:
            text = "memory: empty (train a model or load a checkpoint)"
        else:
            text = (f"memory: step {step} | {cfg.size}px | width {cfg.width} | {cfg.blocks} blocks "
                    f"| aug conditioning: {self._cond_summary(cfg)}")
        self.mem_lbl.config(text=text)
        self.gen_mem_lbl.config(text=text)

    @staticmethod
    def _cond_summary(cfg):
        names = [n for n, on in (("flip", cfg.cond_flip), ("zoom", cfg.cond_zoom),
                                 ("rot", cfg.cond_rot), ("color", cfg.cond_color)) if on]
        return ", ".join(names) if names else "none"

    # ---------- Dataset ----------
    def _build_dataset(self):
        f = self.tabs["Dataset"]
        ttk.Button(f, text="Choose image folder…", command=self.choose_folder).pack(anchor="w", padx=8, pady=8)
        self.ds_lbl = ttk.Label(f, text="No folder selected")
        self.ds_lbl.pack(anchor="w", padx=8)
        self.ds_img = ttk.Label(f)
        self.ds_img.pack(pady=8)

    def choose_folder(self):
        d = filedialog.askdirectory()
        if not d:
            return
        try:
            cfg = self.read_cfg()
            n_files = len(list_images(d))
            data = load_dataset(d, cfg.size, cfg.channels, limit=16)
        except (ValueError, OSError) as e:
            self.ds_lbl.config(text=str(e))
            return
        self.dataset_dir = d
        self.ds_lbl.config(text=f"{n_files} image files found | previewing first {data.shape[0]} at {cfg.size}px")
        self.show(self.ds_img, to_pil_grid(data.float() / 127.5 - 1, cols=4))

    # ---------- Settings ----------
    def _build_settings(self):
        f = self.tabs["Settings"]
        self.combo(f, 0, "Preset", "preset", list(PRESETS), "32px broad (~1.9M)", cmd=self.apply_preset)
        self.combo(f, 1, "Image size", "size", ["32", "64"], "32")
        self.combo(f, 2, "Channels", "channels", ["3", "1"], "3")

        rows = [("Width", "width", 120), ("Blocks", "blocks", 6), ("Learning rate", "lr", 2e-4),
                ("Batch size", "batch", 16), ("Training steps", "steps", 20000),
                ("EMA decay", "ema", 0.999), ("Preview every (training steps)", "preview_every", 1000),
                ("Preview sampler steps (training only)", "preview_steps", 8),
                ("CFG null-drop prob (0 = off)", "cfg_drop", 0.0), ("CPU threads (training)", "threads", 4)]
        for i, (text, key, default) in enumerate(rows, start=3):
            self.label(f, i, 0, text)
            self.entry(f, i, 1, key, default)
        r = 3 + len(rows)
        ttk.Button(f, text="Recompute parameter count", command=self.update_count).grid(
            row=r, column=0, sticky="w", padx=8, pady=6)
        self.count_lbl = ttk.Label(f, text="")
        self.count_lbl.grid(row=r, column=1, sticky="w", padx=6)

        aug = ttk.LabelFrame(f, text="Augmentations (EDM-style: 'Condition' tells the model the augmentation happened)")
        aug.grid(row=r + 1, column=0, columnspan=3, sticky="we", padx=8, pady=8)
        for c, h in enumerate(("Augmentation", "Probability", "Magnitude", "Condition model")):
            ttk.Label(aug, text=h).grid(row=0, column=c, sticky="w", padx=6)
        specs = [
            ("Horizontal flip", "aug_flip_p", 0.0, None, None, "cond_flip"),
            ("Zoom (± factor)", "aug_zoom_p", 0.0, "aug_zoom_max", 0.25, "cond_zoom"),
            ("Rotation (± degrees)", "aug_rot_p", 0.0, "aug_rot_max_deg", 30.0, "cond_rot"),
            ("Color shift (gain / offset)", "aug_color_p", 0.0, "aug_color_max", 0.2, "cond_color"),
        ]
        for i, (name, pkey, pdef, mkey, mdef, ckey) in enumerate(specs, start=1):
            self.label(aug, i, 0, name)
            self.entry(aug, i, 1, pkey, pdef)
            if mkey:
                self.entry(aug, i, 2, mkey, mdef)
            else:
                self.label(aug, i, 2, "—")
            self.check(aug, i, 3, ckey, "on", True)

        ck = ttk.LabelFrame(f, text="Checkpoints (manual)")
        ck.grid(row=r + 2, column=0, columnspan=3, sticky="we", padx=8, pady=8)
        ttk.Button(ck, text="Save memory to .pt…", command=self.save_ckpt).pack(side="left", padx=8, pady=8)
        ttk.Button(ck, text="Load .pt into memory…", command=self.load_ckpt).pack(side="left", padx=8)
        ttk.Button(ck, text="Clear memory", command=self.clear_mem).pack(side="left", padx=8)
        self.mem_lbl = ttk.Label(f, text="")
        self.mem_lbl.grid(row=r + 3, column=0, columnspan=3, sticky="w", padx=8)
        self.io_lbl = ttk.Label(f, text="", wraplength=800)
        self.io_lbl.grid(row=r + 4, column=0, columnspan=3, sticky="w", padx=8, pady=4)

    def apply_preset(self):
        p = PRESETS.get(self.v["preset"].get())
        if p:
            for k, val in p.items():
                self.v[k].set(str(val))
        self.update_count()

    def update_count(self):
        try:
            cfg = self.read_cfg()
            n = HaarFlow(cfg.size, cfg.channels, cfg.width, cfg.blocks).num_params()
            note = "  (above the 10M default; allowed)" if n > 10e6 else ""
            self.count_lbl.config(text=f"{n / 1e6:.2f}M parameters{note}")
        except ValueError as e:
            self.count_lbl.config(text=f"invalid setting: {e}")

    def save_ckpt(self):
        cfg, state, step = self.mem.get()
        if state is None:
            self.set_io("nothing in memory yet")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".pt", filetypes=[("PyTorch checkpoint", "*.pt")],
            initialfile=f"haar_flow_step{step}.pt")
        if not path:
            return
        try:
            save_file(path, cfg, state, step)
            self.set_io(f"saved {path}")
        except (OSError, RuntimeError) as e:
            self.set_io(f"could not save: {e}. Try another folder such as Documents, "
                        "and make sure no other program has the file open.")

    def load_ckpt(self):
        if self.trainer.is_busy():
            self.set_io("stop training before loading a checkpoint")
            return
        path = filedialog.askopenfilename(filetypes=[("PyTorch checkpoint", "*.pt")])
        if not path:
            return
        try:
            cfg, state, step = load_file(path)
        except (OSError, RuntimeError, KeyError) as e:
            self.set_io(f"could not load: {e}")
            return
        self.mem.set(cfg, state, step)
        self.v["preset"].set("Custom")
        self.push_cfg(cfg)
        self.update_count()
        self.refresh_mem()
        self.set_io(f"loaded {path} into memory")

    def clear_mem(self):
        if self.trainer.is_busy():
            self.set_io("stop training before clearing memory")
            return
        self.mem.clear()
        self.refresh_mem()
        self.set_io("memory cleared")

    # ---------- Training ----------
    def _build_training(self):
        f = self.tabs["Training"]
        bar = ttk.Frame(f)
        bar.pack(fill="x", padx=8, pady=6)
        ttk.Button(bar, text="Start", command=self.start_train).pack(side="left")
        ttk.Button(bar, text="Stop", command=self.trainer.stop).pack(side="left", padx=6)
        self.resume = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="Resume from memory", variable=self.resume).pack(side="left", padx=8)
        self.train_lbl = ttk.Label(bar, text="idle")
        self.train_lbl.pack(side="left", padx=12)
        self.mem_lbl_train = ttk.Label(f, text="")
        self.mem_lbl_train.pack(anchor="w", padx=8)
        self.train_img = ttk.Label(f)
        self.train_img.pack(pady=6)
        self.train_log = tk.Text(f, height=10)
        self.train_log.pack(fill="both", expand=True, padx=8, pady=6)

    def start_train(self):
        if not self.dataset_dir:
            self.log_line("choose a dataset folder first")
            return
        try:
            cfg = self.read_cfg()
        except ValueError as e:
            self.log_line(f"invalid setting: {e}")
            return
        self.trainer.run(train_job, cfg, self.mem, self.resume.get())

    # ---------- Inference ----------
    def _build_inference(self):
        f = self.tabs["Inference"]
        row = ttk.Frame(f)
        row.pack(fill="x", padx=8, pady=6)
        fields = (("Samples", "n", 4, 4), ("Steps", "gen_steps", 20, 4),
                  ("Guidance", "gen_guid", 1.0, 5), ("Temp", "temp", 1.0, 5),
                  ("Seed", "seed", 0, 6), ("Threads", "gen_threads", 4, 4))
        for text, key, default, w in fields:
            ttk.Label(row, text=text).pack(side="left", padx=(8, 2))
            self._reg(key)
            self.v[key] = tk.StringVar(value=str(default))
            ttk.Entry(row, textvariable=self.v[key], width=w).pack(side="left")
        ttk.Button(row, text="Generate", command=self.start_gen).pack(side="left", padx=8)
        ttk.Button(row, text="Stop", command=self.gen.stop).pack(side="left", padx=6)
        ttk.Label(f, text="Steps here are sampler steps for generation only. Guidance 1.0 = plain sampling; "
                          "above 1.0 needs CFG null-drop trained in.").pack(anchor="w", padx=8)
        self.gen_mem_lbl = ttk.Label(f, text="")
        self.gen_mem_lbl.pack(anchor="w", padx=8)
        self.gen_lbl = ttk.Label(f, text="")
        self.gen_lbl.pack(anchor="w", padx=8)
        self.gen_img = ttk.Label(f)
        self.gen_img.pack(pady=8, expand=True)

    def start_gen(self):
        g = lambda k: self.v[k].get()
        mcfg, state, _ = self.mem.get()
        if state is None:
            self.gen_lbl.config(text="no model in memory: train one or load a checkpoint in Settings")
            return
        try:
            args = (int(g("n")), int(g("gen_steps")), float(g("temp")), int(g("seed")),
                    int(g("gen_threads")), float(g("gen_guid")))
        except ValueError as e:
            self.gen_lbl.config(text=f"invalid setting: {e}")
            return
        self.gen.run(generate_job, mcfg, state, *args)

    # ---------- event pump (runs on the Tk thread) ----------
    def poll(self):
        for w, handler in ((self.trainer, self.on_train), (self.gen, self.on_gen)):
            while True:
                try:
                    kind, payload = w.q.get_nowait()
                except queue.Empty:
                    break
                handler(kind, payload)
        self.after(60, self.poll)

    def on_train(self, kind, p):
        if kind == "log":
            self.log_line(p)
        elif kind == "progress":
            step, total, loss = p
            self.train_lbl.config(text=f"step {step}/{total}   loss {loss:.4f}")
        elif kind == "preview":
            step, img = p
            self.show(self.train_img, img)
            self.log_line(f"preview at step {step}")
        elif kind == "mem":
            self.refresh_mem()
        elif kind == "done":
            self.log_line("training job finished")

    def on_gen(self, kind, p):
        if kind == "log":
            self.gen_lbl.config(text=p)
        elif kind == "gen_preview":
            info, img = p
            self.gen_lbl.config(text=info)
            self.show(self.gen_img, img)
        elif kind == "gen_done":
            self.show(self.gen_img, p)
            self.gen_lbl.config(text="done")


if __name__ == "__main__":
    App().mainloop()