"""Dataset loading, training loop with augmentation conditioning, in-RAM model store, checkpoint I/O, workers."""
import copy
import math
import os
import queue
import random
import threading
from dataclasses import dataclass, asdict, fields

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from augment import augment
from haar_flow import HaarFlow, gt_stages, sample

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@dataclass
class Config:
    dataset_dir: str = ""
    size: int = 64
    channels: int = 3
    width: int = 160
    blocks: int = 9
    lr: float = 2e-4
    batch: int = 16
    steps: int = 20000
    ema: float = 0.999
    preview_every: int = 1000
    preview_steps: int = 8
    cfg_drop: float = 0.0
    threads: int = 4
    aug_flip_p: float = 0.0
    aug_zoom_p: float = 0.0
    aug_zoom_max: float = 0.25
    aug_rot_p: float = 0.0
    aug_rot_max_deg: float = 30.0
    aug_color_p: float = 0.0
    aug_color_max: float = 0.2
    cond_flip: bool = True
    cond_zoom: bool = True
    cond_rot: bool = True
    cond_color: bool = True


class Memory:
    """The current model, held in RAM only. Nothing reaches disk except through save_file()."""

    def __init__(self):
        self._lock = threading.Lock()
        self._cfg, self._state, self._step = None, None, 0

    def set(self, cfg, state, step):
        with self._lock:
            self._cfg, self._state, self._step = cfg, state, step

    def get(self):
        with self._lock:
            return self._cfg, self._state, self._step

    def empty(self):
        with self._lock:
            return self._state is None

    def clear(self):
        self.set(None, None, 0)


def snapshot(model):
    """Detached copy of the weights and buffers, safe to hand to other threads."""
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def save_file(path, cfg, state, step):
    torch.save({"cfg": asdict(cfg), "state": state, "step": step}, path)


def load_file(path):
    blob = torch.load(path, map_location="cpu")
    known = {f.name for f in fields(Config)}
    cfg = Config(**{k: v for k, v in blob["cfg"].items() if k in known})
    return cfg, blob["state"], int(blob.get("step", 0))


def _same_arch(a, b):
    return (a.size, a.channels, a.width, a.blocks) == (b.size, b.channels, b.width, b.blocks)


def list_images(folder):
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if os.path.splitext(f)[1].lower() in EXTS)


def load_dataset(folder, size, channels, limit=None):
    """Center-crop, resize, and return uint8 tensor (N, C, size, size)."""
    paths = list_images(folder)[:limit]
    if not paths:
        raise ValueError("no images found in folder")
    arrs = []
    for p in paths:
        im = Image.open(p).convert("RGB" if channels == 3 else "L")
        w, h = im.size
        m = min(w, h)
        x0, y0 = (w - m) // 2, (h - m) // 2
        im = im.crop((x0, y0, x0 + m, y0 + m)).resize((size, size), Image.Resampling.BICUBIC)
        a = np.asarray(im, dtype=np.uint8)
        arrs.append(a if channels == 3 else a[..., None])
    return torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).contiguous()


def to_pil_grid(x, cols=4):
    """Float tensor in [-1, 1], (N, C, H, W) -> PIL grid."""
    x = ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    if x.shape[-1] == 1:
        x = np.repeat(x, 3, axis=-1)
    n, h, w, _ = x.shape
    rows = math.ceil(n / cols)
    canvas = np.zeros((rows * h, cols * w, 3), np.uint8)
    for i in range(n):
        r, c = divmod(i, cols)
        canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = x[i]
    return Image.fromarray(canvas)


def _batch(data, n):
    idx = torch.randint(0, data.shape[0], (n,))
    return data[idx].float() / 127.5 - 1


class Worker:
    """Runs a job in a daemon thread and passes (kind, payload) events to the GUI via a queue."""

    def __init__(self):
        self.q = queue.Queue()
        self.stop_flag = threading.Event()
        self.thread = None

    def is_busy(self):
        return self.thread is not None and self.thread.is_alive()

    def run(self, fn, *args):
        if self.is_busy():
            self.put("log", "already running")
            return
        self.stop_flag.clear()
        self.thread = threading.Thread(target=self._wrap, args=(fn, args), daemon=True)
        self.thread.start()

    def _wrap(self, fn, args):
        try:
            fn(self, *args)
        except Exception as e:
            self.put("log", f"ERROR: {e!r}")
        self.put("done", None)

    def put(self, kind, payload):
        self.q.put((kind, payload))

    def stop(self):
        self.stop_flag.set()


def train_job(w, cfg, mem, resume):
    torch.set_num_threads(cfg.threads)
    data = load_dataset(cfg.dataset_dir, cfg.size, cfg.channels)
    model = HaarFlow(cfg.size, cfg.channels, cfg.width, cfg.blocks)
    n = model.n
    done = 0

    if resume:
        mcfg, state, step0 = mem.get()
        if state is None:
            w.put("log", "nothing in memory to resume from; starting fresh")
            resume = False
        elif not _same_arch(mcfg, cfg):
            w.put("log", "memory holds a different architecture; match Settings or untick resume")
            return
        else:
            model.load_state_dict(state)  # includes the per-stage scale buffers
            done = step0
            w.put("log", f"resumed from memory at step {step0}")

    if not resume:
        with torch.no_grad():  # per-stage, per-channel std from augmented data, so targets have ~unit scale
            xa, _ = augment(_batch(data, 256), cfg)
            for s, (_, tgt) in enumerate(gt_stages(xa, n)):
                std = tgt.transpose(0, 1).flatten(1).std(1).clamp_min(1e-3)
                getattr(model, f"scale{s}").copy_(std[:, None, None])

    w.put("log", f"{data.shape[0]} images | {model.num_params() / 1e6:.2f}M params | {n + 1} stages")

    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.0)
    run = 0.0
    model.train()
    total = done + cfg.steps
    for step in range(done + 1, total + 1):
        if w.stop_flag.is_set():
            w.put("log", "stopped")
            break
        x, aug = augment(_batch(data, cfg.batch), cfg)
        s = random.randint(0, n)  # one stage per step; all stages get trained
        cond, tgt = gt_stages(x, n)[s]
        tgt = tgt / model.scale(s)
        x0 = torch.randn_like(tgt)
        t = torch.rand(tgt.shape[0], 1, 1, 1)
        xt = (1 - t) * x0 + t * tgt
        loss = F.mse_loss(model(xt, cond, t.flatten(), s, aug), tgt - x0)  # flow matching, pure MSE
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), model.parameters()):
                pe.lerp_(p, 1 - cfg.ema)
        done = step
        run += loss.item()
        if step % 100 == 0:
            w.put("progress", (step, total, run / 100))
            run = 0.0
        if step % cfg.preview_every == 0:
            w.put("preview", (step, to_pil_grid(sample(ema, 4, steps=cfg.preview_steps))))
            mem.set(cfg, snapshot(ema), step)
            w.put("mem", None)

    mem.set(cfg, snapshot(ema), done)
    w.put("mem", None)
    w.put("log", f"paused at step {done}; model kept in memory (save from Settings to disk)")


def generate_job(w, mcfg, state, n, steps, temp, seed, threads, guidance):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    model = HaarFlow(mcfg.size, mcfg.channels, mcfg.width, mcfg.blocks)
    model.load_state_dict(state)
    model.eval()
    if guidance != 1.0 and mcfg.cfg_drop <= 0:
        w.put("log", "note: this model was trained without CFG dropout, so guidance != 1 may look wrong")
    cols = min(n, 4)

    def cb(prev, info):
        w.put("gen_preview", (info, to_pil_grid(prev, cols)))

    imgs = sample(model, n, steps=steps, temp=temp, callback=cb, stop=w.stop_flag, guidance=guidance)
    if imgs is None:
        w.put("log", "generation stopped")
    else:
        w.put("gen_done", to_pil_grid(imgs, cols))