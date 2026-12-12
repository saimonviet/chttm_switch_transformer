"""Mục tiêu tiền huấn luyện "span corruption" của T5 (Mục 2.3 của bài báo):
xoá 15% token theo các đoạn (độ dài trung bình 3), mỗi đoạn được thay bằng một
sentinel token; mô hình phải sinh lại các đoạn bị xoá.
"""
import numpy as np
import torch

EOS, PAD = 1, 0
SENTINEL0 = 32099  # <extra_id_0>, các sentinel tiếp theo giảm dần


def _lengths(raw_len, noise, mean_span):
    n_noise = min(max(int(round(raw_len * noise)), 1), raw_len - 1)
    n_spans = max(1, int(round(n_noise / mean_span)))
    return n_noise, n_spans, raw_len - n_noise + n_spans + 1, n_noise + n_spans + 1


def raw_length_for(inputs_len, noise=0.15, mean_span=3.0):
    L = inputs_len
    while _lengths(L + 1, noise, mean_span)[2] <= inputs_len:
        L += 1
    return L


class SpanCorruption:
    def __init__(self, path, inputs_len=128, noise=0.15, mean_span=3.0, seed=0):
        self.tok = np.memmap(path, dtype=np.uint16, mode="r")
        self.noise, self.mean_span = noise, mean_span
        self.raw_len = raw_length_for(inputs_len, noise, mean_span)
        self.n_noise, self.n_spans, self.in_len, self.tgt_len = _lengths(self.raw_len, noise, mean_span)
        self.rng = np.random.default_rng(seed)

    def _segment(self, n_items, n_segs):
        first = np.zeros(n_items, dtype=np.int64)
        first[1 + self.rng.permutation(n_items - 1)[: n_segs - 1]] = 1
        return np.bincount(np.cumsum(first), minlength=n_segs)

    def _example(self, raw):
        noise_l = self._segment(self.n_noise, self.n_spans)
        keep_l = self._segment(self.raw_len - self.n_noise, self.n_spans)
        inp, tgt, p = [], [], 0
        for s in range(self.n_spans):
            inp.extend(raw[p:p + keep_l[s]]); p += keep_l[s]
            inp.append(SENTINEL0 - s); tgt.append(SENTINEL0 - s)
            tgt.extend(raw[p:p + noise_l[s]]); p += noise_l[s]
        inp.append(EOS); tgt.append(EOS)
        return inp, tgt

    def batch(self, bs, device):
        starts = self.rng.integers(0, len(self.tok) - self.raw_len, size=bs)
        I = np.empty((bs, self.in_len), dtype=np.int64)
        Tg = np.empty((bs, self.tgt_len), dtype=np.int64)
        for b, s in enumerate(starts):
            i, t = self._example(self.tok[s:s + self.raw_len].astype(np.int64).tolist())
            I[b], Tg[b] = i, t
        D = np.concatenate([np.full((bs, 1), PAD), Tg[:, :-1]], 1)  # teacher forcing
        f = lambda a: torch.from_numpy(a).to(device, non_blocking=True)
        return f(I), f(D), f(Tg)


class CausalLM:
    """Mục tiêu language modeling: dự đoán token kế tiếp — mọi token đều có giám sát."""

    def __init__(self, path, seq_len=128, seed=0):
        self.tok = np.memmap(path, dtype=np.uint16, mode="r")
        self.seq_len = self.in_len = seq_len
        self.rng = np.random.default_rng(seed)

    def batch(self, bs, device):
        starts = self.rng.integers(0, len(self.tok) - self.seq_len - 1, size=bs)
        X = np.stack([self.tok[s:s + self.seq_len + 1].astype(np.int64) for s in starts])
        f = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device, non_blocking=True)
        return None, f(X[:, :-1]), f(X[:, 1:])
