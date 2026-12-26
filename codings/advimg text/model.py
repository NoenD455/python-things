import math
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import Counter

# --- Helpers ---
def to_tensor(batch_u8):
    return torch.from_numpy(batch_u8).permute(0, 3, 1, 2).float() / 127.5 - 1.0

def to_uint8(imgs):
    x = ((imgs.clamp(-1, 1) + 1) * 127.5).round().byte()
    x = x.permute(0, 2, 3, 1).contiguous().numpy()
    if x.shape[-1] == 1:
        x = np.repeat(x, 3, axis=-1)
    return x

def n_params(m):
    return sum(p.numel() for p in m.parameters())

def get_coordconv_grid(batch_size, height, width, device):
    x = torch.linspace(-1, 1, width, device=device)
    y = torch.linspace(-1, 1, height, device=device)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    xx = xx.unsqueeze(0).repeat(batch_size, 1, 1, 1)
    yy = yy.unsqueeze(0).repeat(batch_size, 1, 1, 1)
    return torch.cat([xx, yy], dim=1)

# --- Text Tokenizer ---
class TextTokenizer:
    def __init__(self, mode='char', max_len=32):
        self.mode = mode
        self.max_len = max_len
        self.vocab = {'<pad>': 0, '<unk>': 1, '<bos>': 2, '<eos>': 3, '<mask>': 4, '<null>': 5}
        self.inv_vocab = {v: k for k, v in self.vocab.items()}
        self.next_id = 6
        self.bpe_merges = []

    def _tokenize_text(self, text):
        text = text.lower().strip()
        if self.mode == 'char':
            return list(text)
        elif self.mode == 'word':
            return re.findall(r'\w+', text)
        elif self.mode == 'bpe':
            tokens = list(text.replace(' ', '▁'))
            for a, b in self.bpe_merges:
                new_tokens, i = [], 0
                while i < len(tokens):
                    if i < len(tokens) - 1 and tokens[i] == a and tokens[i+1] == b:
                        new_tokens.append(a + b); i += 2
                    else:
                        new_tokens.append(tokens[i]); i += 1
                tokens = new_tokens
            return tokens
        return list(text)

    def build_vocab(self, texts):
        self.bpe_merges = []
        if self.mode == 'bpe':
            for _ in range(200):
                pairs = Counter()
                for text in texts:
                    tokens = list(text.lower().replace(' ', '▁'))
                    for a, b in self.bpe_merges:
                        new_tokens, i = [], 0
                        while i < len(tokens):
                            if i < len(tokens) - 1 and tokens[i] == a and tokens[i+1] == b:
                                new_tokens.append(a + b); i += 2
                            else:
                                new_tokens.append(tokens[i]); i += 1
                        tokens = new_tokens
                    for i in range(len(tokens) - 1):
                        pairs[(tokens[i], tokens[i+1])] += 1
                if not pairs: break
                self.bpe_merges.append(pairs.most_common(1)[0][0])
        all_tokens = set()
        for text in texts:
            all_tokens.update(self._tokenize_text(text))
        for tok in sorted(all_tokens):
            if tok not in self.vocab:
                self.vocab[tok] = self.next_id
                self.inv_vocab[self.next_id] = tok
                self.next_id += 1

    def encode(self, text):
        text = text.strip() if isinstance(text, str) else text
        if not text:
            ids = [self.vocab['<bos>'], self.vocab['<null>'], self.vocab['<eos>']]
        else:
            tokens = self._tokenize_text(text)
            ids = [self.vocab['<bos>']]
            for tok in tokens:
                ids.append(self.vocab.get(tok, self.vocab['<unk>']))
            ids.append(self.vocab['<eos>'])
        if len(ids) > self.max_len:
            ids = ids[:self.max_len]
        else:
            ids = ids + [self.vocab['<pad>']] * (self.max_len - len(ids))
        return ids

    def validate_and_fix(self, text):
        tokens = self._tokenize_text(text)
        fixed, invalid = [], []
        for tok in tokens:
            if tok in self.vocab:
                fixed.append(tok)
            else:
                nearest = self.nearest_token(tok)
                fixed.append(nearest)
                invalid.append((tok, nearest))
        sep = ' ' if self.mode == 'word' else ''
        return sep.join(fixed), invalid

    def nearest_token(self, unknown_tok):
        best, best_dist = '<unk>', float('inf')
        for v in self.vocab:
            if v.startswith('<'): continue
            d = self._edit_distance(unknown_tok, v)
            if d < best_dist:
                best_dist, best = d, v
        return best

    def decode(self, ids):
        chars = []
        for i in ids:
            if isinstance(i, torch.Tensor): i = i.item()
            c = self.inv_vocab.get(i, '')
            if c in ('<pad>', '<bos>'): continue
            if c == '<eos>': break
            chars.append(c)
        return ''.join(chars)

    def _edit_distance(self, s1, s2):
        if len(s1) < len(s2): return self._edit_distance(s2, s1)
        if len(s2) == 0: return len(s1)
        prev = list(range(len(s2) + 1))
        for i, c1 in enumerate(s1):
            curr = [i + 1]
            for j, c2 in enumerate(s2):
                curr.append(min(prev[j+1] + 1, curr[j] + 1, prev[j] + (c1 != c2)))
            prev = curr
        return prev[-1]

    def vocab_size(self):
        return len(self.vocab)

    def markov_generate(self, texts, length=10, order=2):
        chain = {}
        for text in texts:
            tokens = self._tokenize_text(text)
            for i in range(len(tokens) - order):
                key = tuple(tokens[i:i+order])
                if key not in chain: chain[key] = []
                chain[key].append(tokens[i+order])
        if not chain: return ""
        keys = list(chain.keys())
        current = list(keys[np.random.randint(len(keys))])
        result = list(current)
        for _ in range(length - order):
            key = tuple(current[-order:])
            if key not in chain: break
            next_tok = chain[key][np.random.randint(len(chain[key]))]
            result.append(next_tok)
            current.append(next_tok)
        sep = ' ' if self.mode == 'word' else ''
        return sep.join(result)

# --- Text Encoder ---
class BiLSTMTextEncoder(nn.Module):
    def __init__(self, vocab_size, embed_dim=32, hidden_dim=64, num_layers=1, dropout=0.0):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.output_dim = hidden_dim * 2
        self.pred_head = nn.Linear(self.output_dim, vocab_size)

    def forward(self, x, return_logits=False, return_pool=False):
        emb = self.embedding(x)
        out, _ = self.lstm(emb)
        if return_logits:
            return self.pred_head(out)
        pad_mask = (x == 0)
        if return_pool:
            mask_float = (~pad_mask).float().unsqueeze(-1)
            pooled = (out * mask_float).sum(dim=1) / mask_float.sum(dim=1).clamp(min=1)
            return out, pooled, pad_mask
        return out, pad_mask

    def compute_mlm_loss(self, x, mask_ratio=0.15):
        B, S = x.shape
        mask = torch.rand(B, S, device=x.device) < mask_ratio
        mask = mask & (x > 5)
        if not mask.any():
            return torch.tensor(0.0, device=x.device, requires_grad=True)
        x_masked = x.clone()
        x_masked[mask] = 4
        logits = self.forward(x_masked, return_logits=True)
        return F.cross_entropy(logits[mask], x[mask])

class TextCrossAttention(nn.Module):
    def __init__(self, feature_dim, text_dim, heads=4):
        super().__init__()
        self.norm_x = nn.LayerNorm(feature_dim)
        self.norm_text = nn.LayerNorm(text_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=heads,
            kdim=text_dim,
            vdim=text_dim,
            batch_first=True
        )

    def forward(self, x, text_ctx, key_padding_mask=None):
        x_norm = self.norm_x(x)
        text_norm = self.norm_text(text_ctx)
        attn_out, _ = self.attn(x_norm, text_norm, text_norm, key_padding_mask=key_padding_mask)
        return x + attn_out

# --- Building Blocks ---
class adaGN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gn = nn.GroupNorm(min(8, channels), channels, affine=False)

    def forward(self, x, scale, shift):
        return self.gn(x) * (1 + scale) + shift

class ResBlock(nn.Module):
    def __init__(self, channels, in_channels=None, use_adagn=False, padding_mode='zeros'):
        super().__init__()
        in_ch = in_channels if in_channels is not None else channels
        self.conv1 = nn.Conv2d(in_ch, channels, 3, padding=1, padding_mode=padding_mode)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, padding_mode=padding_mode)
        self.use_adagn = use_adagn
        groups = min(8, channels)
        if use_adagn:
            self.norm1 = adaGN(channels)
            self.norm2 = adaGN(channels)
        else:
            self.norm1 = nn.GroupNorm(groups, channels)
            self.norm2 = nn.GroupNorm(groups, channels)

    def forward(self, x, adagn_params=None):
        h = self.conv1(x)
        if self.use_adagn and adagn_params is not None:
            s1, sh1 = adagn_params[0], adagn_params[1]
            h = F.silu(self.norm1(h, s1, sh1))
        else:
            h = F.silu(self.norm1(h))
        h = self.conv2(h)
        if self.use_adagn and adagn_params is not None:
            s2, sh2 = adagn_params[2], adagn_params[3]
            h = self.norm2(h, s2, sh2)
        else:
            h = self.norm2(h)
        if x.shape[1] != h.shape[1]:
            return h
        return F.silu(x + h)

class SelfAttention(nn.Module):
    def __init__(self, channels, num_heads=4):
        super().__init__()
        num_heads = max(1, num_heads)
        while channels % num_heads != 0 and num_heads > 1:
            num_heads -= 1
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        groups = min(8, channels)
        self.norm = nn.GroupNorm(groups, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        self.scale = self.head_dim ** -0.5

    def forward(self, x):
        b, c, h, w = x.shape
        h_ = self.norm(x)
        qkv = self.qkv(h_).reshape(b, 3, self.num_heads, self.head_dim, h * w)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        q = q.permute(0, 1, 3, 2)
        k = k.permute(0, 1, 3, 2)
        v = v.permute(0, 1, 3, 2)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).permute(0, 1, 3, 2).reshape(b, c, h, w)
        return x + self.proj(out)

class TimeEmbedding(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(1, channels), nn.SiLU(),
            nn.Linear(channels, channels)
        )

    def forward(self, t):
        t = t.unsqueeze(1).float()
        return self.mlp(t).unsqueeze(-1).unsqueeze(-1)

# --- Main Model ---
class SmallUNet(nn.Module):
    def __init__(self, img_channels, channels_list, coordconv_per_layer,
                 attn_per_layer, heads_per_layer, embed_timesteps,
                 num_classes=1, use_aug_cond=False, use_text_cond=False,
                 text_dim=128, pad_per_layer=None, up_method='transpose'):
        super().__init__()
        self.embed_timesteps = embed_timesteps
        self.num_classes = num_classes
        self.use_text_cond = use_text_cond
        self.use_adagn = (num_classes > 1) or use_text_cond
        self.use_aug_cond = use_aug_cond
        self.up_method = up_method
        self.channels_list = list(channels_list)
        self.coordconv_per_layer = list(coordconv_per_layer)
        self.attn_per_layer = list(attn_per_layer)
        self.heads_per_layer = list(heads_per_layer)
        n_layers = len(channels_list)
        self.pad_per_layer = pad_per_layer if pad_per_layer else ['zeros'] * n_layers

        # Initial conv
        in_ch = img_channels + (2 if coordconv_per_layer[0] else 0)
        self.init_conv = nn.Conv2d(in_ch, channels_list[0], 3, padding=1, padding_mode=self.pad_per_layer[0])

        # Encoder
        self.enc_resblocks = nn.ModuleList()
        self.enc_attns = nn.ModuleList()
        self.down_convs = nn.ModuleList()
        for i in range(n_layers):
            first_in = channels_list[i] + (2 if coordconv_per_layer[i] and i > 0 else 0)
            pad_mode_i = self.pad_per_layer[i]
            self.enc_resblocks.append(ResBlock(channels_list[i], in_channels=first_in, use_adagn=self.use_adagn, padding_mode=pad_mode_i))
            self.enc_resblocks.append(ResBlock(channels_list[i], use_adagn=self.use_adagn, padding_mode=pad_mode_i))
            if attn_per_layer[i]:
                self.enc_attns.append(SelfAttention(channels_list[i], heads_per_layer[i]))
            else:
                self.enc_attns.append(None)
            if i < n_layers - 1:
                self.down_convs.append(nn.Conv2d(channels_list[i], channels_list[i+1], 3, stride=2, padding=1, padding_mode=pad_mode_i))

        # Bottleneck
        self.bneck_res1 = ResBlock(channels_list[-1], use_adagn=self.use_adagn, padding_mode=self.pad_per_layer[-1])
        self.bneck_res2 = ResBlock(channels_list[-1], use_adagn=self.use_adagn, padding_mode=self.pad_per_layer[-1])

        # Text cross-attention at bottleneck
        if use_text_cond:
            self.text_attn = TextCrossAttention(channels_list[-1], text_dim, heads=4)
            self.text_time_mlp = nn.Linear(text_dim, channels_list[0])

        # Decoder
        self.up_convs = nn.ModuleList()
        self.dec_resblocks = nn.ModuleList()
        self.dec_attns = nn.ModuleList()
        for idx, i in enumerate(range(n_layers - 1, 0, -1)):
            in_ch_up = channels_list[i] if idx == 0 else channels_list[i] * 2
            pad_mode_up = self.pad_per_layer[i-1]
            if up_method == 'bilinear':
                self.up_convs.append(nn.Sequential(
                    nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                    nn.Conv2d(in_ch_up, channels_list[i-1], 3, padding=1, padding_mode=pad_mode_up)
                ))
            else:
                self.up_convs.append(nn.ConvTranspose2d(in_ch_up, channels_list[i-1], 4, stride=2, padding=1, padding_mode='zeros'))
            self.dec_resblocks.append(ResBlock(channels_list[i-1] * 2, use_adagn=self.use_adagn, padding_mode=pad_mode_up))
            self.dec_resblocks.append(ResBlock(channels_list[i-1] * 2, use_adagn=self.use_adagn, padding_mode=pad_mode_up))
            if attn_per_layer[i-1]:
                self.dec_attns.append(SelfAttention(channels_list[i-1] * 2, heads_per_layer[i-1]))
            else:
                self.dec_attns.append(None)

        self.final_proj = nn.Conv2d(channels_list[0] * 2, channels_list[0], 1, padding_mode=self.pad_per_layer[0])
        self.final_conv = nn.Conv2d(channels_list[0], img_channels, 3, padding=1, padding_mode=self.pad_per_layer[0])

        if embed_timesteps:
            self.time_emb = TimeEmbedding(channels_list[0])

        if self.use_adagn:
            self.resblock_channels = []
            for i in range(n_layers):
                self.resblock_channels.extend([channels_list[i], channels_list[i]])
            self.resblock_channels.extend([channels_list[-1], channels_list[-1]])
            for i in range(n_layers - 1, 0, -1):
                self.resblock_channels.extend([channels_list[i-1] * 2, channels_list[i-1] * 2])
            total_params = sum(4 * ch for ch in self.resblock_channels)
            if use_text_cond:
                self.text_mlp = nn.Sequential(
                    nn.Linear(text_dim, channels_list[0] * 4),
                    nn.SiLU(),
                    nn.Linear(channels_list[0] * 4, total_params)
                )
            elif num_classes > 1:
                self.class_emb = nn.Embedding(num_classes + 1, channels_list[0])
                self.class_mlp = nn.Sequential(
                    nn.Linear(channels_list[0], channels_list[0] * 4),
                    nn.SiLU(),
                    nn.Linear(channels_list[0] * 4, total_params)
                )

        if use_aug_cond:
            self.aug_mlp = nn.Sequential(
                nn.Linear(7, channels_list[0]),
                nn.SiLU(),
                nn.Linear(channels_list[0], channels_list[0])
            )

    def forward(self, x, t=None, class_idx=None, aug=None, text_ctx=None):
        b, c, h, w = x.shape
        n_layers = len(self.channels_list)

        if self.coordconv_per_layer[0]:
            grid = get_coordconv_grid(b, h, w, x.device)
            x_in = torch.cat([x, grid], dim=1)
        else:
            x_in = x

        h_feat = self.init_conv(x_in)

        if self.embed_timesteps and t is not None:
            t_emb = self.time_emb(t)
            if self.use_text_cond and text_ctx is not None:
                _, text_pool, _ = text_ctx
                t_emb = t_emb + self.text_time_mlp(text_pool).unsqueeze(-1).unsqueeze(-1)
            h_feat = h_feat + t_emb

        if self.use_aug_cond and aug is not None:
            aug_emb = self.aug_mlp(aug).unsqueeze(-1).unsqueeze(-1)
            h_feat = h_feat + aug_emb

        # Compute adaGN params
        adagn_params_list = None
        if self.use_adagn:
            adagn_flat = None
            if self.use_text_cond and text_ctx is not None:
                _, text_pool, _ = text_ctx
                adagn_flat = self.text_mlp(text_pool)
            elif self.num_classes > 1:
                if class_idx is None:
                    class_idx = torch.zeros(x.size(0), device=x.device, dtype=torch.long)
                class_emb = self.class_emb(class_idx)
                adagn_flat = self.class_mlp(class_emb)
            if adagn_flat is not None:
                adagn_params_list = []
                offset = 0
                for ch in self.resblock_channels:
                    block_params = adagn_flat[:, offset:offset + 4 * ch]
                    block_params = block_params.view(-1, 4, ch)
                    params = (
                        block_params[:, 0, :].unsqueeze(-1).unsqueeze(-1),
                        block_params[:, 1, :].unsqueeze(-1).unsqueeze(-1),
                        block_params[:, 2, :].unsqueeze(-1).unsqueeze(-1),
                        block_params[:, 3, :].unsqueeze(-1).unsqueeze(-1)
                    )
                    adagn_params_list.append(params)
                    offset += 4 * ch

        # Encoder
        skips = []
        adagn_idx = 0
        cur_h, cur_w = h, w
        for i in range(n_layers):
            if i > 0 and self.coordconv_per_layer[i]:
                grid = get_coordconv_grid(b, cur_h, cur_w, h_feat.device)
                h_feat = torch.cat([h_feat, grid], dim=1)
            h_feat = self.enc_resblocks[i*2](h_feat, adagn_params_list[adagn_idx] if adagn_params_list else None)
            adagn_idx += 1
            h_feat = self.enc_resblocks[i*2+1](h_feat, adagn_params_list[adagn_idx] if adagn_params_list else None)
            adagn_idx += 1
            if self.enc_attns[i] is not None:
                h_feat = self.enc_attns[i](h_feat)
            if i < n_layers - 1:
                skips.append(h_feat)
                h_feat = self.down_convs[i](h_feat)
                cur_h, cur_w = cur_h // 2, cur_w // 2

        # Bottleneck
        h_feat = self.bneck_res1(h_feat, adagn_params_list[adagn_idx] if adagn_params_list else None)
        adagn_idx += 1
        h_feat = self.bneck_res2(h_feat, adagn_params_list[adagn_idx] if adagn_params_list else None)
        adagn_idx += 1

        # Text cross-attention at bottleneck
        if self.use_text_cond and text_ctx is not None:
            text_seq, _, text_mask = text_ctx
            B, C, H, W = h_feat.shape
            h_flat = h_feat.permute(0, 2, 3, 1).reshape(B, H * W, C)
            h_flat = self.text_attn(h_flat, text_seq, key_padding_mask=text_mask)
            h_feat = h_flat.reshape(B, H, W, C).permute(0, 3, 1, 2)

        # Decoder
        for i in range(n_layers - 1):
            h_feat = self.up_convs[i](h_feat)
            skip = skips[-(i+1)]
            if h_feat.shape[2:] != skip.shape[2:]:
                h_feat = F.interpolate(h_feat, size=skip.shape[2:], mode='nearest')
            h_feat = torch.cat([h_feat, skip], dim=1)
            h_feat = self.dec_resblocks[i*2](h_feat, adagn_params_list[adagn_idx] if adagn_params_list else None)
            adagn_idx += 1
            h_feat = self.dec_resblocks[i*2+1](h_feat, adagn_params_list[adagn_idx] if adagn_params_list else None)
            adagn_idx += 1
            if self.dec_attns[i] is not None:
                h_feat = self.dec_attns[i](h_feat)

        h_feat = self.final_proj(h_feat)
        return self.final_conv(h_feat)

# --- Batch Augmentation ---
class BatchAugmenter:
    def __init__(self, cfg):
        self.cfg = cfg

    def _apply_affine(self, x, theta, pad_mode):
        B, C, H, W = x.shape
        P = max(H, W)
        if pad_mode == 'zeros':
            x_pad = F.pad(x, (P, P, P, P), mode='constant', value=0)
        else:
            x_pad = F.pad(x, (P, P, P, P), mode=pad_mode)
        H_pad, W_pad = H + 2*P, W + 2*P
        grid = F.affine_grid(theta, (B, C, H_pad, W_pad), align_corners=False)
        x_trans = F.grid_sample(x_pad, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
        return x_trans[:, :, P:P+H, P:P+W]

    def __call__(self, x):
        B, C, H, W = x.shape
        aug = torch.zeros(B, 7, device=x.device)
        enabled_augs = []
        if self.cfg.get('zoom_prob', 0) > 0: enabled_augs.append('zoom')
        if self.cfg.get('rot_prob', 0) > 0: enabled_augs.append('rot')
        if self.cfg.get('offset_prob', 0) > 0: enabled_augs.append('offset')
        if self.cfg.get('color_prob', 0) > 0 and C == 3: enabled_augs.append('color')
        if self.cfg.get('hflip_prob', 0) > 0: enabled_augs.append('hflip')
        if self.cfg.get('vflip_prob', 0) > 0: enabled_augs.append('vflip')

        if not enabled_augs:
            return x, aug

        zoom_pad = self.cfg.get('zoom_pad', 'zeros')
        rot_pad = self.cfg.get('rot_pad', 'zeros')
        offset_pad = self.cfg.get('offset_pad', 'zeros')

        max_prob = max(self.cfg.get(f'{aug_name}_prob', 0) for aug_name in enabled_augs)
        shared_mask = torch.rand(B, device=x.device) < max_prob

        if 'zoom' in enabled_augs:
            zoom = 1.0 - torch.rand(B, device=x.device) * self.cfg.get('zoom_max', 0.2)
            zoom = torch.where(shared_mask, zoom, torch.ones_like(zoom))
            aug[:, 0] = zoom - 1.0
            for i in range(B):
                if shared_mask[i] and zoom[i] < 1.0:
                    theta = torch.tensor([[zoom[i], 0, 0], [0, zoom[i], 0]], device=x.device, dtype=torch.float32).unsqueeze(0)
                    x[i:i+1] = self._apply_affine(x[i:i+1], theta, zoom_pad)

        if 'rot' in enabled_augs:
            max_rot = self.cfg.get('rot_max', 15.0)
            rot = (torch.rand(B, device=x.device) * 2 - 1) * max_rot
            rot = torch.where(shared_mask, rot, torch.zeros_like(rot))
            aug[:, 1] = rot / 180.0
            for i in range(B):
                if shared_mask[i] and abs(rot[i]) > 0.1:
                    angle = rot[i].item() * math.pi / 180
                    cos_a, sin_a = math.cos(angle), math.sin(angle)
                    theta = torch.tensor([[cos_a, -sin_a, 0], [sin_a, cos_a, 0]], device=x.device, dtype=torch.float32).unsqueeze(0)
                    x[i:i+1] = self._apply_affine(x[i:i+1], theta, rot_pad)

        if 'offset' in enabled_augs:
            max_off = self.cfg.get('offset_max', 0.2)
            off_x = (torch.rand(B, device=x.device) * 2 - 1) * max_off
            off_y = (torch.rand(B, device=x.device) * 2 - 1) * max_off
            off_x = torch.where(shared_mask, off_x, torch.zeros_like(off_x))
            off_y = torch.where(shared_mask, off_y, torch.zeros_like(off_y))
            aug[:, 2] = off_x
            aug[:, 3] = off_y
            for i in range(B):
                if shared_mask[i] and (abs(off_x[i]) > 0.01 or abs(off_y[i]) > 0.01):
                    if self.cfg.get('offset_wrap', False) and offset_pad == 'circular':
                        shift_x = int(off_x[i].item() * W)
                        shift_y = int(off_y[i].item() * H)
                        x[i] = torch.roll(x[i], shifts=(shift_y, shift_x), dims=(1, 2))
                    else:
                        theta = torch.tensor([[1, 0, off_x[i]], [0, 1, off_y[i]]], device=x.device, dtype=torch.float32).unsqueeze(0)
                        x[i:i+1] = self._apply_affine(x[i:i+1], theta, offset_pad)

        if 'color' in enabled_augs:
            max_color = self.cfg.get('color_max', 0.3)
            color = (torch.rand(B, device=x.device) * 2 - 1) * max_color
            color = torch.where(shared_mask, color, torch.zeros_like(color))
            aug[:, 4] = color
            for i in range(B):
                if shared_mask[i] and abs(color[i]) > 0.01:
                    x[i] = x[i] + color[i]

        if 'hflip' in enabled_augs:
            aug[:, 5] = shared_mask.float()
            for i in range(B):
                if shared_mask[i]: x[i] = torch.flip(x[i], dims=[2])

        if 'vflip' in enabled_augs:
            aug[:, 6] = shared_mask.float()
            for i in range(B):
                if shared_mask[i]: x[i] = torch.flip(x[i], dims=[1])

        return x, aug

# --- Solvers ---
@torch.no_grad()
def solve_ode(model, x1, steps, solver="Euler", stoch=0.0, callback=None,
              class_idx=None, cfg_scale=1.0, uncond_class_idx=None, aug=None,
              text_ctx=None, text_cfg_scale=1.0, uncond_text_ctx=None):
    use_none = class_idx is not None and (class_idx == 0).all()
    use_cfg = cfg_scale > 1.0 and uncond_class_idx is not None and model.num_classes > 1 and not use_none
    use_text = text_ctx is not None and model.use_text_cond
    use_text_cfg = use_text and text_cfg_scale > 1.0 and uncond_text_ctx is not None
    dt = -1.0 / steps
    t = 1.0
    x = x1

    for i in range(steps):
        t_tensor = torch.full((x.size(0),), t, device=x.device)
        if use_cfg and not use_text:
            v_cond = model(x, t_tensor, class_idx=class_idx, aug=aug)
            uncond_idx = torch.full((x.size(0),), uncond_class_idx, device=x.device, dtype=torch.long)
            v_uncond = model(x, t_tensor, class_idx=uncond_idx, aug=aug)
            v = v_uncond + cfg_scale * (v_cond - v_uncond)
        elif use_text_cfg:
            v_cond = model(x, t_tensor, text_ctx=text_ctx, aug=aug)
            v_uncond = model(x, t_tensor, text_ctx=uncond_text_ctx, aug=aug)
            v = v_uncond + text_cfg_scale * (v_cond - v_uncond)
        else:
            v = model(x, t_tensor, class_idx=class_idx, aug=aug, text_ctx=text_ctx)

        if solver == "Euler":
            x = x + v * dt
        elif solver == "Heun":
            x_pred = x + v * dt
            t_next = torch.full((x.size(0),), t + dt, device=x.device)
            if use_cfg and not use_text:
                v_cond_next = model(x_pred, t_next, class_idx=class_idx, aug=aug)
                v_uncond_next = model(x_pred, t_next, class_idx=uncond_idx, aug=aug)
                v_next = v_uncond_next + cfg_scale * (v_cond_next - v_uncond_next)
            elif use_text_cfg:
                v_cond_next = model(x_pred, t_next, text_ctx=text_ctx, aug=aug)
                v_uncond_next = model(x_pred, t_next, text_ctx=uncond_text_ctx, aug=aug)
                v_next = v_uncond_next + text_cfg_scale * (v_cond_next - v_uncond_next)
            else:
                v_next = model(x_pred, t_next, class_idx=class_idx, aug=aug, text_ctx=text_ctx)
            x = x + (dt / 2) * (v + v_next)
        elif solver == "Midpoint":
            x_mid = x + v * (dt / 2)
            t_mid = torch.full((x.size(0),), t + dt / 2, device=x.device)
            if use_cfg and not use_text:
                v_cond_mid = model(x_mid, t_mid, class_idx=class_idx, aug=aug)
                v_uncond_mid = model(x_mid, t_mid, class_idx=uncond_idx, aug=aug)
                v2 = v_uncond_mid + cfg_scale * (v_cond_mid - v_uncond_mid)
            elif use_text_cfg:
                v_cond_mid = model(x_mid, t_mid, text_ctx=text_ctx, aug=aug)
                v_uncond_mid = model(x_mid, t_mid, text_ctx=uncond_text_ctx, aug=aug)
                v2 = v_uncond_mid + text_cfg_scale * (v_cond_mid - v_uncond_mid)
            else:
                v2 = model(x_mid, t_mid, class_idx=class_idx, aug=aug, text_ctx=text_ctx)
            x = x + v2 * dt
        elif solver == "RK4":
            k1 = v
            t_mid = torch.full((x.size(0),), t + dt / 2, device=x.device)
            x2 = x + k1 * (dt / 2)
            if use_cfg and not use_text:
                v_cond2 = model(x2, t_mid, class_idx=class_idx, aug=aug)
                v_uncond2 = model(x2, t_mid, class_idx=uncond_idx, aug=aug)
                k2 = v_uncond2 + cfg_scale * (v_cond2 - v_uncond2)
            elif use_text_cfg:
                v_cond2 = model(x2, t_mid, text_ctx=text_ctx, aug=aug)
                v_uncond2 = model(x2, t_mid, text_ctx=uncond_text_ctx, aug=aug)
                k2 = v_uncond2 + text_cfg_scale * (v_cond2 - v_uncond2)
            else:
                k2 = model(x2, t_mid, class_idx=class_idx, aug=aug, text_ctx=text_ctx)
            x3 = x + k2 * (dt / 2)
            if use_cfg and not use_text:
                v_cond3 = model(x3, t_mid, class_idx=class_idx, aug=aug)
                v_uncond3 = model(x3, t_mid, class_idx=uncond_idx, aug=aug)
                k3 = v_uncond3 + cfg_scale * (v_cond3 - v_uncond3)
            elif use_text_cfg:
                v_cond3 = model(x3, t_mid, text_ctx=text_ctx, aug=aug)
                v_uncond3 = model(x3, t_mid, text_ctx=uncond_text_ctx, aug=aug)
                k3 = v_uncond3 + text_cfg_scale * (v_cond3 - v_uncond3)
            else:
                k3 = model(x3, t_mid, class_idx=class_idx, aug=aug, text_ctx=text_ctx)
            t_next = torch.full((x.size(0),), t + dt, device=x.device)
            x4 = x + k3 * dt
            if use_cfg and not use_text:
                v_cond4 = model(x4, t_next, class_idx=class_idx, aug=aug)
                v_uncond4 = model(x4, t_next, class_idx=uncond_idx, aug=aug)
                k4 = v_uncond4 + cfg_scale * (v_cond4 - v_uncond4)
            elif use_text_cfg:
                v_cond4 = model(x4, t_next, text_ctx=text_ctx, aug=aug)
                v_uncond4 = model(x4, t_next, text_ctx=uncond_text_ctx, aug=aug)
                k4 = v_uncond4 + text_cfg_scale * (v_cond4 - v_uncond4)
            else:
                k4 = model(x4, t_next, class_idx=class_idx, aug=aug, text_ctx=text_ctx)
            x = x + (dt / 6) * (k1 + 2*k2 + 2*k3 + k4)

        if stoch > 0.0 and i < steps - 1:
            noise = torch.randn_like(x)
            x = x + stoch * math.sqrt(abs(dt)) * noise

        t += dt
        if callback:
            callback(i, x.clamp(-1, 1))

    return x.clamp(-1, 1)