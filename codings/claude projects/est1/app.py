"""Tkinter GUI: Dataset, Training, Settings, Inference tabs."""
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import torch

from maze import (encode, render_overlay, path_mask, random_map, generate_dataset,
                  MapDataset, endpoints, WALL, FREE, START, GOAL, _is)
from model import PathLSTM, count_params, rollout
from trainer import TrainConfig, train

DEFAULTS = {
    "base_channels": "32", "hidden": "128", "lr": "0.001", "batch_size": "32",
    "steps": "5000", "neg_weight": "0.1", "pos_weight": "0.9", "preview_every": "200",
    "max_params": "10000000", "device": "cpu", "ckpt_path": "path_model.pt",
}


def to_photo(arr, scale):
    arr = np.repeat(np.repeat(arr, scale, 0), scale, 1).astype(np.uint8)
    h, w = arr.shape[:2]
    data = b"P6 %d %d 255\n" % (w, h) + arr.tobytes()
    return tk.PhotoImage(data=data, format="PPM")


def show(canvas, arr, scale):
    photo = to_photo(arr, scale)
    canvas.config(width=photo.width(), height=photo.height())
    canvas.delete("all")
    canvas.create_image(0, 0, anchor="nw", image=photo)
    canvas.image = photo


SEP = np.full((64, 2, 3), 128, np.uint8)


class DatasetTab(ttk.Frame):
    def __init__(self, master, app):
        super().__init__(master, padding=12)
        self.app = app
        self.vars = {k: tk.StringVar(value=v) for k, v in
                     {"n": "5000", "braid": "0.05", "seed": "0"}.items()}
        row = ttk.Frame(self)
        row.pack(anchor="w")
        for label, key in [("Samples", "n"), ("Maze braid (loops)", "braid"), ("Seed", "seed")]:
            ttk.Label(row, text=label).pack(side="left", padx=(0, 4))
            ttk.Entry(row, textvariable=self.vars[key], width=8).pack(side="left", padx=(0, 12))
        ttk.Button(row, text="Generate", command=self.generate).pack(side="left", padx=4)
        ttk.Button(row, text="Save...", command=self.save).pack(side="left", padx=4)
        ttk.Button(row, text="Load...", command=self.load).pack(side="left", padx=4)

        self.status = ttk.Label(self, text="No dataset yet.")
        self.status.pack(anchor="w", pady=8)

        nav = ttk.Frame(self)
        nav.pack(anchor="w")
        self.idx = tk.IntVar(value=0)
        self.spin = ttk.Spinbox(nav, from_=0, to=0, textvariable=self.idx, width=8,
                                command=self.refresh)
        self.spin.pack(side="left")
        ttk.Label(nav, text="   left: bitmap   right: A* ground truth (blue)").pack(side="left")

        self.canvas = tk.Canvas(self, width=10, height=10, highlightthickness=0)
        self.canvas.pack(pady=8)

    def generate(self):
        n = int(self.vars["n"].get())
        braid = float(self.vars["braid"].get())
        seed = int(self.vars["seed"].get())
        self.status.config(text="Generating...")

        def work():
            imgs, masks, paths, lens = generate_dataset(n, 64, braid, seed)
            self.app.post(lambda: self._set_dataset(MapDataset(imgs, masks, paths, lens)))

        threading.Thread(target=work, daemon=True).start()

    def _set_dataset(self, ds):
        self.app.dataset = ds
        self.status.config(text=f"{len(ds.imgs)} samples "
                                f"({len(ds.train_idx)} train / {len(ds.val_idx)} val)")
        self.spin.config(to=len(ds.imgs) - 1)
        self.idx.set(0)
        self.refresh()

    def refresh(self):
        ds = self.app.dataset
        if ds is None:
            return
        i = int(self.idx.get())
        img = ds.imgs[i]
        gt = render_overlay(img, ds.masks[i])
        show(self.canvas, np.concatenate([img, SEP, gt], 1), 4)

    def save(self):
        ds = self.app.dataset
        if ds is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".npz")
        if path:
            np.savez_compressed(path, imgs=ds.imgs, masks=ds.masks, paths=ds.paths, lens=ds.lens)

    def load(self):
        path = filedialog.askopenfilename(filetypes=[("NumPy", "*.npz")])
        if not path:
            return
        d = np.load(path)
        if "paths" not in d.files:
            messagebox.showinfo("Old dataset", "This file predates path storage. Regenerate it.")
            return
        self._set_dataset(MapDataset(d["imgs"], d["masks"], d["paths"], d["lens"]))


class TrainingTab(ttk.Frame):
    def __init__(self, master, app):
        super().__init__(master, padding=12)
        self.app = app
        self.losses = []
        self.stop = threading.Event()

        bar = ttk.Frame(self)
        bar.pack(anchor="w")
        ttk.Button(bar, text="Start", command=self.start).pack(side="left", padx=4)
        ttk.Button(bar, text="Stop", command=lambda: self.stop.set()).pack(side="left", padx=4)
        self.params_lbl = ttk.Label(bar, text="")
        self.params_lbl.pack(side="left", padx=12)

        self.stats = ttk.Label(self, text="Idle.")
        self.stats.pack(anchor="w", pady=6)

        ttk.Label(self, text="Preview (val sample):   input | ground truth | greedy LSTM path").pack(anchor="w")
        self.preview = tk.Canvas(self, width=10, height=10, highlightthickness=0)
        self.preview.pack(anchor="w", pady=4)

        ttk.Label(self, text="Loss").pack(anchor="w")
        self.curve = tk.Canvas(self, width=600, height=150, bg="white", highlightthickness=1)
        self.curve.pack(anchor="w")

    def start(self):
        if self.app.dataset is None:
            messagebox.showinfo("No dataset", "Generate or load a dataset first.")
            return
        cfg = self.app.settings.config()
        self.stop = threading.Event()
        self.losses = []
        emit = lambda m: self.app.post(lambda: self.on_msg(m))
        threading.Thread(target=train, args=(cfg, self.app.dataset, emit, self.stop),
                         daemon=True).start()
        self.stats.config(text="Training...")

    def on_msg(self, msg):
        kind = msg[0]
        if kind == "params":
            _, n, over = msg
            self.params_lbl.config(text=f"{n:,} params" + ("  (above max_params)" if over else ""))
        elif kind == "loss":
            self.losses.append(msg[2])
            self._draw_curve()
        elif kind == "step":
            _, step, acc, succ, img, mask, pred_path = msg
            last = f"{self.losses[-1]:.4f}" if self.losses else "n/a"
            self.stats.config(text=f"step {step}   loss {last}   "
                                   f"val move acc {acc:.3f}   greedy success {succ:.2f}")
            pm = path_mask(pred_path, img.shape[:2])
            show(self.preview,
                 np.concatenate([img, SEP, render_overlay(img, mask), SEP,
                                 render_overlay(img, pm)], 1), 3)
        elif kind == "error":
            self.stats.config(text=self.stats.cget("text") + f"\n{msg[1]}")
        elif kind == "done":
            _, path, model = msg
            self.app.model = model
            status = f"Saved to {path}" if path else "Checkpoint not saved; model kept in memory."
            self.stats.config(text=self.stats.cget("text") + f"\nFinished. {status}")

    def _draw_curve(self):
        c = self.curve
        c.delete("all")
        ys = self.losses[-500:]
        if len(ys) < 2:
            return
        lo, hi = min(ys), max(ys)
        hi = hi if hi > lo else lo + 1e-6
        pts = []
        for i, y in enumerate(ys):
            pts += [i / (len(ys) - 1) * 596 + 2, 146 - (y - lo) / (hi - lo) * 140]
        c.create_line(*pts, fill="#2060c0")
        c.create_text(6, 6, anchor="nw", text=f"loss {ys[-1]:.4f}  (moves 0.9 / stop 0.1)")


class SettingsTab(ttk.Frame):
    def __init__(self, master, app):
        super().__init__(master, padding=12)
        self.app = app
        self.vars = {}
        for i, (k, v) in enumerate(DEFAULTS.items()):
            ttk.Label(self, text=k).grid(row=i, column=0, sticky="w", pady=2)
            self.vars[k] = tk.StringVar(value=v)
            ttk.Entry(self, textvariable=self.vars[k], width=18).grid(row=i, column=1, pady=2, padx=6)
        r = len(DEFAULTS)
        ttk.Button(self, text="Count parameters", command=self.count).grid(row=r, column=0, pady=10, sticky="w")
        self.info = ttk.Label(self, text="")
        self.info.grid(row=r, column=1, sticky="w")

    def config(self):
        v = {k: var.get() for k, var in self.vars.items()}
        return TrainConfig(
            base_channels=int(v["base_channels"]), hidden=int(v["hidden"]),
            lr=float(v["lr"]), batch_size=int(v["batch_size"]), steps=int(v["steps"]),
            neg_weight=float(v["neg_weight"]), pos_weight=float(v["pos_weight"]),
            preview_every=int(v["preview_every"]), max_params=int(v["max_params"]),
            device=v["device"], ckpt_path=v["ckpt_path"],
        )

    def count(self):
        cfg = self.config()
        n = count_params(PathLSTM(cfg.base_channels, hidden=cfg.hidden))
        note = "  (above max_params, allowed)" if n > cfg.max_params else ""
        self.info.config(text=f"{n:,} params{note}")


class InferenceTab(ttk.Frame):
    SCALE = 4          # map canvases are 256 px, small enough to fit on screen
    STATE_ROWS = 128   # hidden-state rows visible at once (newest at bottom)

    def __init__(self, master, app):
        super().__init__(master, padding=12)
        self.app = app
        self.img = np.full((64, 64, 3), 255, np.uint8)
        self.tool = tk.StringVar(value="wall")
        self.speed = tk.IntVar(value=15)

        left = ttk.Frame(self)
        left.pack(side="left", anchor="n")
        ttk.Label(left, text="Paint tool (drag on map):").pack(anchor="w")
        for t in ("wall", "open", "start", "goal"):
            ttk.Radiobutton(left, text=t, value=t, variable=self.tool).pack(anchor="w")
        ttk.Button(left, text="Random map", command=self.random).pack(anchor="w", pady=(10, 2))
        ttk.Button(left, text="Clear", command=self.clear).pack(anchor="w", pady=2)
        ttk.Button(left, text="Load checkpoint...", command=self.load_ckpt).pack(anchor="w", pady=2)
        ttk.Label(left, text="Animation delay (ms/cell)").pack(anchor="w", pady=(10, 0))
        ttk.Scale(left, from_=1, to=60, variable=self.speed, length=140).pack(anchor="w")
        ttk.Button(left, text="Run", command=self.run).pack(anchor="w", pady=10)
        self.result = ttk.Label(left, text="", wraplength=140)
        self.result.pack(anchor="w")

        mid = ttk.Frame(self)
        mid.pack(side="left", anchor="n", padx=12)
        self.editor = tk.Canvas(mid, width=64 * self.SCALE, height=64 * self.SCALE, highlightthickness=0)
        self.editor.pack()
        self.editor.bind("<Button-1>", self.paint)
        self.editor.bind("<B1-Motion>", self.paint)
        ttk.Label(mid, text="LSTM path (drawn cell by cell)").pack(anchor="w", pady=(8, 0))
        self.out = tk.Canvas(mid, width=64 * self.SCALE, height=64 * self.SCALE, highlightthickness=0)
        self.out.pack()

        right = ttk.Frame(self)
        right.pack(side="left", anchor="n")
        ttk.Label(right, text="Hidden state, one row per step").pack(anchor="w")
        ttk.Label(right, text="white = -1, black = +1, 128 units").pack(anchor="w")
        self.state_cv = tk.Canvas(right, width=256, height=256, bg="white", highlightthickness=0)
        self.state_cv.pack(pady=(4, 0))
        self.redraw()
        self.draw_state([])

    def redraw(self):
        show(self.editor, self.img, self.SCALE)

    def paint(self, e):
        r = min(max(e.y // self.SCALE, 0), 63)
        c = min(max(e.x // self.SCALE, 0), 63)
        t = self.tool.get()
        if t in ("start", "goal"):
            color = START if t == "start" else GOAL
            self.img[_is(self.img, color)] = FREE
            self.img[r, c] = color
        else:
            self.img[r, c] = WALL if t == "wall" else FREE
        self.redraw()

    def clear(self):
        self.img[:] = FREE
        self.redraw()

    def random(self):
        img, _, _ = random_map(np.random.default_rng())
        self.img = img.copy()
        self.redraw()

    def load_ckpt(self):
        path = filedialog.askopenfilename(filetypes=[("PyTorch", "*.pt")])
        if not path:
            return
        ck = torch.load(path, map_location="cpu")
        m = PathLSTM(ck["base_channels"], hidden=ck["hidden"])
        m.load_state_dict(ck["state"])
        m.eval()
        self.app.model = m
        self.result.config(text=f"Loaded {path}")

    def run(self):
        if self.app.model is None:
            messagebox.showinfo("No model", "Train a model or load a checkpoint first.")
            return
        if not (_is(self.img, START).any() and _is(self.img, GOAL).any()):
            self.result.config(text="Place a start (green) and a goal (red).")
            return
        start, goal = endpoints(self.img)
        img = self.img.copy()
        self.result.config(text="Decoding...")

        def work():
            path, hs = rollout(self.app.model, img, start, goal)
            self.app.post(lambda: self.animate(img, path, hs, goal, 1))

        threading.Thread(target=work, daemon=True).start()

    def animate(self, img, path, hs, goal, i):
        if i > len(path):
            self.result.config(text=f"Moves: {len(path) - 1}\n"
                                    f"Reached goal: {'yes' if path[-1] == goal else 'no'}")
            return
        show(self.out, render_overlay(img, path_mask(path[:i], img.shape[:2])), self.SCALE)
        self.draw_state(hs[:i])
        self.after(max(1, self.speed.get()), lambda: self.animate(img, path, hs, goal, i + 1))

    def draw_state(self, hs):
        """Each row is one step's hidden vector, white for -1 through black for +1."""
        n = self.STATE_ROWS
        if hs:
            rows = np.stack(hs[-n:]).astype(np.float32)          # (r,128)
        else:
            rows = np.zeros((0, 128), np.float32)
        gray = np.clip((1.0 - rows) / 2.0 * 255.0, 0, 255).astype(np.uint8)
        if gray.shape[0] < n:
            pad = np.full((n - gray.shape[0], gray.shape[1]), 255, np.uint8)
            gray = np.concatenate([pad, gray], 0)                 # newest rows stay at the bottom
        rgb = np.repeat(gray[..., None], 3, axis=2)               # (128,128,3)
        rgb = np.repeat(np.repeat(rgb, 2, axis=0), 2, axis=1)     # (256,256,3)
        show(self.state_cv, rgb, 1)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Path Learner")
        self.ui_queue = queue.Queue()
        self.dataset = None
        self.model = None

        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True)
        self.dataset_tab = DatasetTab(self.nb, self)
        self.training_tab = TrainingTab(self.nb, self)
        self.settings = SettingsTab(self.nb, self)
        self.inference_tab = InferenceTab(self.nb, self)
        self.nb.add(self.dataset_tab, text="Dataset")
        self.nb.add(self.training_tab, text="Training")
        self.nb.add(self.settings, text="Settings")
        self.nb.add(self.inference_tab, text="Inference")

        self.after(50, self._poll)

    def post(self, fn):
        """Thread-safe: schedule fn to run on the Tk main thread."""
        self.ui_queue.put(fn)

    def _poll(self):
        try:
            while True:
                self.ui_queue.get_nowait()()
        except queue.Empty:
            pass
        self.after(50, self._poll)


if __name__ == "__main__":
    App().mainloop()