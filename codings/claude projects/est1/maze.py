"""Map generation (strokes and procedural mazes), A* ground truth, input encoding, dataset container."""
import heapq
from collections import deque
import numpy as np

WALL, FREE, START, GOAL, PATH = (0, 0, 0), (255, 255, 255), (0, 255, 0), (255, 0, 0), (0, 0, 255)
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]    # up, down, left, right
STOP, BOS, IGNORE = 4, 5, -100               # BOS = start-of-sequence token
MAX_LEN = 384                                # longest allowed path, in cells
PAD = 7                                      # patch radius; patch is 2*PAD+1 = 15


def _is(imgs, color):
    return (imgs == np.array(color, np.uint8)).all(-1)


def encode(imgs):
    """(B,H,W,3) or (H,W,3) uint8 -> (B,4,H,W) float32 one-hot [wall, free, start, goal]."""
    wall, start, goal = _is(imgs, WALL), _is(imgs, START), _is(imgs, GOAL)
    free = ~(wall | start | goal)
    return np.stack([wall, free, start, goal], axis=-3).astype(np.float32)


def padded_onehot(imgs):
    """(B,H,W,3) -> (B,H+2P,W+2P,4) channel-last one-hot. Outside the map counts as wall."""
    enc = encode(imgs).transpose(0, 2, 3, 1)
    B, H, W, _ = enc.shape
    out = np.zeros((B, H + 2 * PAD, W + 2 * PAD, 4), np.float32)
    out[..., 0] = 1.0
    out[:, PAD:PAD + H, PAD:PAD + W] = enc
    return out


def endpoints(img):
    s = tuple(int(v) for v in np.argwhere(_is(img, START))[0])
    g = tuple(int(v) for v in np.argwhere(_is(img, GOAL))[0])
    return s, g


def astar(free, start, goal):
    """4-connected A* on a bool grid. Returns list of (r, c) from start to goal, or None."""
    H, W = free.shape
    heap = [(0, start)]
    g = {start: 0}
    parent = {}
    while heap:
        _, cur = heapq.heappop(heap)
        if cur == goal:
            break
        r, c = cur
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and free[nr, nc]:
                ng = g[cur] + 1
                nxt = (nr, nc)
                if ng < g.get(nxt, 1 << 30):
                    g[nxt] = ng
                    parent[nxt] = cur
                    h = abs(nr - goal[0]) + abs(nc - goal[1])
                    heapq.heappush(heap, (ng + h, nxt))
    if goal not in g:
        return None
    path = [goal]
    while path[-1] != start:
        path.append(parent[path[-1]])
    return path[::-1]


def connects(mask, start, goal):
    """True if start and goal are joined through mask pixels (4-connected)."""
    ok = mask.astype(bool).copy()
    ok[start] = True
    ok[goal] = True
    seen = {start}
    q = deque([start])
    while q:
        r, c = q.popleft()
        if (r, c) == goal:
            return True
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < ok.shape[0] and 0 <= nc < ok.shape[1] and ok[nr, nc] and (nr, nc) not in seen:
                seen.add((nr, nc))
                q.append((nr, nc))
    return False


def draw_strokes(rng, size, n_strokes):
    """Bool wall mask made of random straight lines and quadratic Bezier curves, 1-3 px thick."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    wall = np.zeros((size, size), bool)
    t = np.linspace(0.0, 1.0, 60, dtype=np.float32)[:, None]
    for _ in range(n_strokes):
        p0, p2 = rng.uniform(0, size, (2, 2)).astype(np.float32)
        if rng.random() < 0.4:
            p1 = (p0 + p2) / 2 + rng.normal(0, 0.5, 2).astype(np.float32)
        else:
            p1 = rng.uniform(0, size, 2).astype(np.float32)
        pts = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2        # (60,2)
        r = rng.uniform(0.7, 1.6)
        d2 = (pts[:, 0, None, None] - yy) ** 2 + (pts[:, 1, None, None] - xx) ** 2
        wall |= d2.min(0) <= r * r
    return wall


def draw_maze(rng, size=64, braid=0.05):
    """
    Procedural maze via randomized depth-first search on a grid of cells at odd coordinates.
    Returns a bool wall mask. braid in [0,1] is the chance each removable interior wall is
    opened, which adds loops (0 gives a perfect maze with a single route between any two cells).
    """
    n = (size - 1) // 2                                  # cells per side
    wall = np.ones((size, size), bool)
    visited = np.zeros((n, n), bool)
    visited[0, 0] = True
    wall[1, 1] = False
    stack = [(0, 0)]
    while stack:
        i, j = stack[-1]
        nbrs = [(i + di, j + dj) for di, dj in DIRS
                if 0 <= i + di < n and 0 <= j + dj < n and not visited[i + di, j + dj]]
        if not nbrs:
            stack.pop()
            continue
        ni, nj = nbrs[int(rng.integers(len(nbrs)))]
        visited[ni, nj] = True
        wall[2 * ni + 1, 2 * nj + 1] = False                    # the new cell
        wall[i + ni + 1, j + nj + 1] = False                    # the gap between the two cells
        stack.append((ni, nj))
    if braid > 0:
        inner = wall[1:-1, 1:-1]                                # view into wall
        cv = inner & ~wall[:-2, 1:-1] & ~wall[2:, 1:-1]         # walls between free cells, vertical
        ch = inner & ~wall[1:-1, :-2] & ~wall[1:-1, 2:]         # walls between free cells, horizontal
        opened = (cv | ch) & (rng.random(inner.shape) < braid)
        inner[opened] = False
    return wall


def random_map(rng, size=64, braid=0.05, min_dist=None, style=None):
    """Returns (bitmap uint8 (size,size,3), path mask uint8 (size,size), path list of (r,c))."""
    min_dist = min_dist or size // 2
    style = style or ("strokes" if rng.random() < 0.5 else "maze")
    while True:
        if style == "strokes":
            free = ~draw_strokes(rng, size, int(rng.integers(3, 8)))
        else:
            free = ~draw_maze(rng, size, braid)
        cells = np.argwhere(free)
        if len(cells) < 2:
            continue
        for _ in range(20):
            a, b = rng.choice(len(cells), 2, replace=False)
            s = tuple(int(v) for v in cells[a])
            g = tuple(int(v) for v in cells[b])
            if abs(s[0] - g[0]) + abs(s[1] - g[1]) < min_dist:
                continue
            path = astar(free, s, g)
            if path is None or len(path) > MAX_LEN:
                continue
            img = np.zeros((size, size, 3), np.uint8)
            img[free] = FREE
            img[s] = START
            img[g] = GOAL
            return img, path_mask(path, (size, size)), path


def path_mask(path, shape):
    m = np.zeros(shape, np.uint8)
    for r, c in path:
        m[r, c] = 1
    return m


def generate_dataset(n, size, braid, seed):
    rng = np.random.default_rng(seed)
    imgs = np.zeros((n, size, size, 3), np.uint8)
    masks = np.zeros((n, size, size), np.uint8)
    paths = np.zeros((n, MAX_LEN, 2), np.int16)
    lens = np.zeros(n, np.int32)
    for i in range(n):
        imgs[i], masks[i], p = random_map(rng, size, braid)
        paths[i, :len(p)] = p
        lens[i] = len(p)
    return imgs, masks, paths, lens


def render_overlay(img, mask):
    """Paints path pixels blue, leaving start and goal visible."""
    out = img.copy()
    paint = (mask > 0) & ~_is(img, START) & ~_is(img, GOAL)
    out[paint] = PATH
    return out


class MapDataset:
    def __init__(self, imgs, masks, paths, lens, val_frac=0.1, seed=0):
        self.imgs, self.masks, self.paths, self.lens = imgs, masks, paths, lens
        perm = np.random.default_rng(seed).permutation(len(imgs))
        n_val = max(1, int(len(imgs) * val_frac))
        self.val_idx, self.train_idx = perm[:n_val], perm[n_val:]