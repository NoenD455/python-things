"""Teacher-forced training on A* move sequences. Runs in a worker thread, reports via emit()."""
import os
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F

from maze import encode, padded_onehot, endpoints, STOP, BOS, IGNORE
from model import PathLSTM, count_params, rollout, local_patches

# code = (dr+1)*3 + (dc+1); up=0, down=1, left=2, right=3
MOVE_OF = np.full(9, IGNORE, np.int64)
MOVE_OF[1], MOVE_OF[7], MOVE_OF[3], MOVE_OF[5] = 0, 1, 2, 3


@dataclass
class TrainConfig:
    base_channels: int = 32
    hidden: int = 128
    lr: float = 1e-3
    batch_size: int = 32
    steps: int = 5000
    neg_weight: float = 0.1     # class "stop" (no path)
    pos_weight: float = 0.9     # the four move classes (path)
    preview_every: int = 100
    max_params: int = 10_000_000
    device: str = "cpu"
    ckpt_path: str = "path_model.pt"


def teacher_batch(data, idx):
    """Builds teacher-forcing inputs for the given sample indices, cropped to the longest path."""
    imgs = data.imgs[idx]
    lens = data.lens[idx].astype(np.int64)
    pos = data.paths[idx].astype(np.int64)                  # (B,M,2)
    B, M, _ = pos.shape
    t = np.arange(M)[None, :]
    last = (lens - 1)[:, None]
    d = np.zeros((B, M, 2), np.int64)
    d[:, :-1] = pos[:, 1:] - pos[:, :-1]
    d = np.where((t < last)[..., None], d, 0)
    code = (d[..., 0] + 1) * 3 + (d[..., 1] + 1)
    tgt = np.where(t < last, MOVE_OF[code], np.where(t == last, STOP, IGNORE))
    prev = np.full((B, M), BOS, np.int64)
    prev[:, 1:] = tgt[:, :-1]
    prev = np.where(prev < 0, BOS, prev)
    T = int(lens.max())
    return imgs, pos[:, :T], prev[:, :T], tgt[:, :T]


def to_tensors(imgs, pos, prev, tgt, device):
    x = torch.from_numpy(encode(imgs)).to(device)
    padded = torch.from_numpy(padded_onehot(imgs)).to(device)
    patches = local_patches(padded, torch.from_numpy(pos).to(device))
    return x, patches, torch.from_numpy(prev).to(device), torch.from_numpy(tgt).to(device)


@torch.no_grad()
def teacher_accuracy(model, data, device, n=128):
    model.eval()
    idx = data.val_idx[:n]
    correct = total = 0
    for i in range(0, len(idx), 64):
        x, p, pv, tg = to_tensors(*teacher_batch(data, idx[i:i + 64]), device)
        pred = model.forward_seq(x, pv, p).argmax(-1)
        m = tg != IGNORE
        correct += int((pred[m] == tg[m]).sum())
        total += int(m.sum())
    return correct / max(total, 1)


def greedy_success(model, data, n=8):
    ok = 0
    idx = data.val_idx[:n]
    for i in idx:
        img = data.imgs[i]
        s, g = endpoints(img)
        path, _ = rollout(model, img, s, g)
        ok += path[-1] == g
    return ok / max(len(idx), 1)


def train(cfg, data, emit, stop_event):
    device = torch.device("cuda" if cfg.device == "cuda" and torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    model = PathLSTM(cfg.base_channels, hidden=cfg.hidden).to(device)
    n_params = count_params(model)
    emit(("params", n_params, n_params > cfg.max_params))

    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    w = torch.tensor([cfg.pos_weight] * 4 + [cfg.neg_weight], dtype=torch.float32, device=device)
    preview_i = int(data.val_idx[0])

    for step in range(1, cfg.steps + 1):
        if stop_event.is_set():
            break
        idx = rng.choice(data.train_idx, cfg.batch_size)
        x, p, pv, tg = to_tensors(*teacher_batch(data, idx), device)

        model.train()
        logits = model.forward_seq(x, pv, p)                     # (B,T,5)
        loss = F.cross_entropy(logits.reshape(-1, 5), tg.reshape(-1),
                               weight=w, ignore_index=IGNORE)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if step % 10 == 0:
            emit(("loss", step, loss.item()))

        if step % cfg.preview_every == 0 or step == 1 or step == cfg.steps:
            acc = teacher_accuracy(model, data, device)
            succ = greedy_success(model, data)
            img = data.imgs[preview_i].copy()
            s, g = endpoints(img)
            pred_path, _ = rollout(model, img, s, g)
            emit(("step", step, acc, succ, img, data.masks[preview_i].copy(), pred_path))

    ckpt = os.path.abspath(cfg.ckpt_path)
    model = model.cpu()
    try:
        torch.save({"state": model.state_dict(), "base_channels": cfg.base_channels,
                    "hidden": cfg.hidden}, ckpt)
        emit(("done", ckpt, model))
    except Exception as e:
        emit(("error", f"Could not save {ckpt}: {e}. Pick a folder you own and close any program "
                       f"holding that file."))
        emit(("done", None, model))