"""CNN map encoder -> 128d vector; LSTM writes the path one move at a time."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from maze import encode, padded_onehot, WALL, DIRS, STOP, BOS, MAX_LEN, PAD, _is

PATCH = 2 * PAD + 1   # 15


def conv_block(cin, cout, dilations=(1, 1)):
    layers, c = [], cin
    for d in dilations:
        layers += [nn.Conv2d(c, cout, 3, padding=d, dilation=d, bias=False),
                   nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
        c = cout
    return nn.Sequential(*layers)


def local_patches(padded, pos):
    """padded (B,H+2P,W+2P,4) float, pos (B,T,2) long in map coords -> (B,T,4,15,15)."""
    B = pos.shape[0]
    k = torch.arange(PATCH, device=pos.device)
    rows = pos[..., 0, None, None] + k[:, None]              # (B,T,15,1)
    cols = pos[..., 1, None, None] + k[None, :]              # (B,T,1,15)
    bi = torch.arange(B, device=pos.device)[:, None, None, None]
    out = padded[bi, rows, cols]                             # (B,T,15,15,4)
    return out.permute(0, 1, 4, 2, 3).contiguous()


class PathLSTM(nn.Module):
    def __init__(self, base=32, g_dim=128, hidden=128):
        super().__init__()
        c1, c2, c3 = base, base * 2, base * 4
        self.enc = nn.Sequential(
            conv_block(4 + 2, c1, (1, 2)),                  # 64x64, +2 coord channels
            nn.MaxPool2d(2), conv_block(c1, c2, (1, 2)),    # 32x32
            nn.MaxPool2d(2), conv_block(c2, c3, (1, 2, 4)), # 16x16
            nn.MaxPool2d(2), conv_block(c3, c3, (1, 2, 4)), # 8x8
        )
        self.proj = nn.Linear(2 * c3, g_dim)                # avg + max pooled -> 128d map vector
        self.patch_fc = nn.Linear(4 * PATCH * PATCH, 128)
        self.move_emb = nn.Embedding(6, 16)                 # 5 moves + BOS
        self.lstm = nn.LSTM(16 + 128 + g_dim, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 5)                    # up, down, left, right, stop

    def embed_map(self, x):
        """(B,4,64,64) one-hot -> (B,128)."""
        B, _, H, W = x.shape
        ys = torch.linspace(-1, 1, H, device=x.device).view(1, 1, H, 1).expand(B, 1, H, W)
        xs = torch.linspace(-1, 1, W, device=x.device).view(1, 1, 1, W).expand(B, 1, H, W)
        h = self.enc(torch.cat([x, ys, xs], 1))
        h = torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)
        return F.relu(self.proj(h))

    def _inputs(self, g, prev, patches):
        B, T = prev.shape
        p = self.patch_fc(patches.flatten(2))                # (B,T,128)
        e = self.move_emb(prev)                              # (B,T,16)
        gg = g[:, None, :].expand(B, T, g.shape[1])          # (B,T,128)
        return torch.cat([e, p, gg], -1)

    def forward_seq(self, x, prev, patches):
        """Teacher forcing. x (B,4,64,64), prev (B,T), patches (B,T,4,15,15) -> logits (B,T,5)."""
        g = self.embed_map(x)
        out, _ = self.lstm(self._inputs(g, prev, patches))
        return self.head(out)

    def step(self, g, prev, patch, state):
        """One decoding step. prev (1,1), patch (1,1,4,15,15) -> logits (1,1,5), new state."""
        out, state = self.lstm(self._inputs(g, prev, patch), state)
        return self.head(out), state


@torch.no_grad()
def rollout(model, img, start, goal, allow_revisit=False):
    """
    Greedy decode. Masks moves into walls, the map edge, and visited cells.
    Returns (path, hs): path is a list of (r,c); hs is a list of per-step LSTM hidden vectors,
    each a float32 numpy array of shape (hidden,).
    """
    model.eval()
    dev = next(model.parameters()).device
    H, W = img.shape[:2]
    wall = _is(img, WALL)
    x = torch.from_numpy(encode(img[None])).to(dev)
    padded = torch.from_numpy(padded_onehot(img[None])).to(dev)
    g = model.embed_map(x)
    state, prev, pos = None, torch.tensor([[BOS]], device=dev), tuple(start)
    visited, path, hs = {pos}, [pos], []
    for _ in range(MAX_LEN):
        patch = local_patches(padded, torch.tensor([[pos]], device=dev))
        logits, state = model.step(g, prev, patch, state)
        hs.append(state[0][0, 0].cpu().numpy().copy())       # hidden state after this step
        logits = logits[0, 0].clone()
        for k, (dr, dc) in enumerate(DIRS):
            r, c = pos[0] + dr, pos[1] + dc
            if not (0 <= r < H and 0 <= c < W) or wall[r, c] or (not allow_revisit and (r, c) in visited):
                logits[k] = float("-inf")
        a = int(logits.argmax())
        if a == STOP:
            break
        pos = (pos[0] + DIRS[a][0], pos[1] + DIRS[a][1])
        visited.add(pos)
        path.append(pos)
        prev = torch.tensor([[a]], device=dev)
    return path, hs


def count_params(model):
    return sum(p.numel() for p in model.parameters())