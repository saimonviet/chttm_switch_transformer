"""Switch Transformer (Fedus, Zoph, Shazeer, JMLR 2022) — cài đặt PyTorch thu nhỏ.

Mô hình nền: T5 encoder-decoder (pre-norm RMSNorm, relative position bias,
FFN ReLU, embedding dùng chung cho đầu ra). Lớp FFN ở *mỗi lớp thứ hai* được
thay bằng lớp chuyên gia thưa (Switch: top-1, MoE: top-2) như trong bài báo.

Các thành phần bám theo bài báo:
  * Router: logits h(x)=W_r x, softmax -> p_i(x)          (Eq. 1)
  * Top-1 (Switch) / top-2 (MoE) routing, y = sum p_i E_i(x) (Eq. 2)
  * Expert capacity = tokens/experts * capacity_factor      (Eq. 3)
    -> token tràn (overflow) bị "drop": đi thẳng qua residual
  * Load-balancing loss  alpha * N * sum_i f_i P_i         (Eq. 4-6)
  * Selective precision: chỉ router tính bằng float32       (Mục 2.4, Bảng 2)
  * Khởi tạo truncated normal sigma = sqrt(s / fan_in)      (Mục 2.4, Bảng 3)
  * Expert dropout, router jitter / sampling / input-dropout (Bảng 4, 11)
"""
import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 32128
    d_model: int = 256
    n_heads: int = 4
    d_ff: int = 1024
    n_enc_layers: int = 4
    n_dec_layers: int = 4
    dropout: float = 0.0
    # --- sparse ---
    num_experts: int = 0          # 0 = mô hình dày (dense, "T5")
    top_k: int = 1                # 1 = Switch, 2 = MoE
    capacity_factor: float = 1.25
    eval_capacity_factor: float = 2.0
    moe_every: int = 2            # chuyên gia ở mỗi lớp FFN thứ hai
    router_mode: str = "jitter"   # argmax | sample | input_dropout | jitter
    jitter_eps: float = 1e-2
    router_dtype: str = "float32" # float32 (selective) | bfloat16
    expert_dropout: float = 0.0
    aux_loss_coef: float = 1e-2   # alpha
    init_scale: float = 0.1       # s (bài báo khuyến nghị 0.1)
    arch: str = "encdec"         # encdec (T5, span corruption) | lm (decoder-only, causal LM)
    emb_std: float = 0.0          # 0 = sqrt(init_scale) (cùng thang với các ma trận khác)


def trunc_normal_(w, scale, fan_in):
    std = math.sqrt(scale / fan_in)
    with torch.no_grad():
        nn.init.trunc_normal_(w, 0.0, std, -2 * std, 2 * std)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return xf.to(x.dtype) * self.weight.to(x.dtype)


def relative_bucket(rel, bidirectional, num_buckets=32, max_distance=128):
    """Relative position bucket của T5 (rel = key_pos - query_pos)."""
    buckets = torch.zeros_like(rel)
    if bidirectional:
        num_buckets //= 2
        buckets = buckets + (rel > 0).long() * num_buckets
        rel = rel.abs()
    else:
        rel = -torch.clamp(rel, max=0)
    max_exact = num_buckets // 2
    is_small = rel < max_exact
    large = max_exact + (
        torch.log(rel.float().clamp(min=1) / max_exact)
        / math.log(max_distance / max_exact) * (num_buckets - max_exact)
    ).long()
    large = torch.clamp(large, max=num_buckets - 1)
    return buckets + torch.where(is_small, rel, large)


class RelativeBias(nn.Module):
    def __init__(self, n_heads, bidirectional, num_buckets=32):
        super().__init__()
        self.bidirectional = bidirectional
        self.num_buckets = num_buckets
        self.emb = nn.Embedding(num_buckets, n_heads)

    def forward(self, q_len, k_len, device):
        q = torch.arange(q_len, device=device)[:, None]
        k = torch.arange(k_len, device=device)[None, :]
        b = relative_bucket(k - q, self.bidirectional, self.num_buckets)
        bias = self.emb(b).permute(2, 0, 1).unsqueeze(0)  # [1,H,q,k]
        if not self.bidirectional:  # decoder: mặt nạ nhân quả
            causal = torch.ones(q_len, k_len, device=device, dtype=torch.bool).triu(1)
            bias = bias.masked_fill(causal, float("-inf"))
        return bias


class Attention(nn.Module):
    def __init__(self, d, h, dropout):
        super().__init__()
        self.h, self.dk, self.p = h, d // h, dropout
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x, kv=None, bias=None):
        B, T, _ = x.shape
        kv = x if kv is None else kv
        S = kv.shape[1]
        q = self.q(x).view(B, T, self.h, self.dk).transpose(1, 2)
        k = self.k(kv).view(B, S, self.h, self.dk).transpose(1, 2)
        v = self.v(kv).view(B, S, self.h, self.dk).transpose(1, 2)
        if bias is not None:
            bias = bias.to(q.dtype)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias,
                                           dropout_p=self.p if self.training else 0.0)
        return self.o(y.transpose(1, 2).reshape(B, T, -1))


class DenseFFN(nn.Module):
    def __init__(self, d, d_ff, dropout):
        super().__init__()
        self.wi = nn.Linear(d, d_ff, bias=False)
        self.wo = nn.Linear(d_ff, d, bias=False)
        self.p = dropout

    def forward(self, x):
        return self.wo(F.dropout(F.relu(self.wi(x)), self.p, self.training))


class SparseFFN(nn.Module):
    """Lớp Switch (top_k=1) hoặc MoE (top_k=2) với expert capacity cố định."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        E, d, f = cfg.num_experts, cfg.d_model, cfg.d_ff
        self.E = E
        self.router = nn.Linear(d, E, bias=False)
        self.wi = nn.Parameter(torch.empty(E, d, f))
        self.wo = nn.Parameter(torch.empty(E, f, d))
        # thống kê để theo dõi
        self.aux_loss = torch.zeros(())
        self.drop_frac = torch.zeros(())
        self.load = torch.zeros(E)

    def _router_probs(self, x):
        c = self.cfg
        if self.training and c.router_mode == "jitter" and c.jitter_eps > 0:
            x = x * torch.empty_like(x).uniform_(1 - c.jitter_eps, 1 + c.jitter_eps)
        elif self.training and c.router_mode == "input_dropout":
            x = F.dropout(x, 0.1, True)
        dt = torch.float32 if c.router_dtype == "float32" else torch.bfloat16
        # Tắt autocast để kiểm soát chính xác độ chính xác số của router.
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = F.linear(x.to(dt), self.router.weight.to(dt))
            probs = torch.softmax(logits, dim=-1)  # float32 hoặc bfloat16 thật sự
        return probs

    def forward(self, x):
        c = self.cfg
        B, T, D = x.shape
        xt = x.reshape(-1, D)
        N, E = xt.shape[0], self.E

        probs = self._router_probs(xt)                      # [N,E]
        if self.training and c.router_mode == "sample":
            idx1 = torch.multinomial(probs.float(), 1).squeeze(-1)
        else:
            idx1 = probs.argmax(-1)
        choices = [idx1]
        if c.top_k == 2:
            masked = probs.masked_fill(F.one_hot(idx1, E).bool(), -1.0)
            choices.append(masked.argmax(-1))
        gates = [probs.gather(1, i[:, None]).squeeze(1) for i in choices]
        if c.top_k == 2:  # chuẩn hoá cổng top-2 như GShard
            denom = gates[0] + gates[1] + 1e-9
            gates = [g / denom for g in gates]

        # --- load-balancing loss (Eq. 4-6), dùng lựa chọn top-1 ---
        mask1 = F.one_hot(idx1, E).float()
        f_i = mask1.mean(0)                    # tỉ lệ token gửi tới chuyên gia i
        P_i = probs.float().mean(0)            # tỉ lệ xác suất router dành cho i
        self.aux_loss = c.aux_loss_coef * E * torch.sum(f_i * P_i)
        self.load = f_i.detach()

        # --- expert capacity (Eq. 3) ---
        cf = c.capacity_factor if self.training else c.eval_capacity_factor
        C = max(1, int(math.ceil(c.top_k * N / E * cf)))

        counts = torch.zeros(E, dtype=torch.long, device=x.device)
        tok_ids, slots, gvals = [], [], []
        ar = torch.arange(N, device=x.device)
        kept_first = None
        for j, (idx, g) in enumerate(zip(choices, gates)):
            oh = F.one_hot(idx, E)                                   # [N,E]
            pos = ((torch.cumsum(oh, 0) - 1) * oh).sum(1) + counts[idx]
            counts = counts + oh.sum(0)
            keep = pos < C                                           # token tràn bị drop
            if j == 0:
                kept_first = keep
            tok_ids.append(ar[keep]); slots.append((idx * C + pos)[keep]); gvals.append(g[keep])
        tok_ids = torch.cat(tok_ids); slots = torch.cat(slots); gvals = torch.cat(gvals)
        self.drop_frac = (1.0 - kept_first.float().mean()).detach()

        # dispatch -> [E, C, D]
        buf = xt.new_zeros(E * C, D)
        buf[slots] = xt[tok_ids]
        h = buf.view(E, C, D)
        h = torch.bmm(h, self.wi)
        h = F.dropout(F.relu(h), c.expert_dropout, self.training)
        h = torch.bmm(h, self.wo)
        out = h.reshape(E * C, D)

        # combine: nhân với giá trị cổng p_i(x); token bị drop nhận 0 (chỉ còn residual)
        y = out.new_zeros(N, D)
        y.index_add_(0, tok_ids, out[slots] * gvals.to(out.dtype)[:, None])
        return y.view(B, T, D).to(x.dtype)


class Block(nn.Module):
    def __init__(self, cfg, is_decoder, sparse):
        super().__init__()
        self.is_decoder = is_decoder
        self.ln1 = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg.d_model, cfg.n_heads, cfg.dropout)
        if is_decoder:
            self.ln_x = RMSNorm(cfg.d_model)
            self.xattn = Attention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.ln2 = RMSNorm(cfg.d_model)
        self.ffn = SparseFFN(cfg) if sparse else DenseFFN(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, bias, enc=None):
        x = x + self.drop(self.attn(self.ln1(x), bias=bias))
        if self.is_decoder:
            x = x + self.drop(self.xattn(self.ln_x(x), kv=enc))
        return x + self.drop(self.ffn(self.ln2(x)))


class SwitchT5(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        sp = lambda i: cfg.num_experts > 0 and (i % cfg.moe_every == cfg.moe_every - 1)
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.enc_bias = RelativeBias(cfg.n_heads, True)
        self.dec_bias = RelativeBias(cfg.n_heads, False)
        if cfg.arch == "lm":  # decoder-only: cùng tổng số lớp, không có cross-attention
            self.enc = nn.ModuleList()
            self.dec = nn.ModuleList([Block(cfg, False, sp(i))
                                      for i in range(cfg.n_enc_layers + cfg.n_dec_layers)])
        else:
            self.enc = nn.ModuleList([Block(cfg, False, sp(i)) for i in range(cfg.n_enc_layers)])
            self.dec = nn.ModuleList([Block(cfg, True, sp(i)) for i in range(cfg.n_dec_layers)])
        self.enc_ln = RMSNorm(cfg.d_model)
        self.dec_ln = RMSNorm(cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.sparse_layers = [m for m in self.modules() if isinstance(m, SparseFFN)]
        self._init(cfg.init_scale)

    def _init(self, s):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, s, m.weight.shape[1])
            elif isinstance(m, SparseFFN):
                trunc_normal_(m.wi, s, m.wi.shape[1])
                trunc_normal_(m.wo, s, m.wo.shape[1])
        es = self.cfg.emb_std or math.sqrt(s)
        nn.init.trunc_normal_(self.emb.weight, 0.0, es, -2 * es, 2 * es)
        for rb in (self.enc_bias, self.dec_bias):
            trunc_normal_(rb.emb.weight, s, 1)

    def forward(self, inputs, dec_inputs, labels):
        enc = None
        if self.cfg.arch == "encdec":
            enc = self._encode(inputs)
        y = self.drop(self.emb(dec_inputs))
        db = self.dec_bias(dec_inputs.shape[1], dec_inputs.shape[1], dec_inputs.device)
        for b in self.dec:
            y = b(y, db, enc)
        y = self.drop(self.dec_ln(y))
        logits = F.linear(y, self.emb.weight) * (self.cfg.d_model ** -0.5)
        loss = F.cross_entropy(logits.float().view(-1, logits.shape[-1]), labels.reshape(-1))
        aux = sum((m.aux_loss for m in self.sparse_layers), torch.zeros((), device=loss.device))
        return loss, aux

    def _encode(self, inputs):
        x = self.drop(self.emb(inputs))
        eb = self.enc_bias(inputs.shape[1], inputs.shape[1], inputs.device)
        for b in self.enc:
            x = b(x, eb)
        return self.drop(self.enc_ln(x))

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        expert = sum(m.wi.numel() + m.wo.numel() for m in self.sparse_layers)
        per_expert = expert // max(1, self.cfg.num_experts)
        active = total - expert + per_expert * self.cfg.top_k if self.sparse_layers else total
        return {"total": total, "active_per_token": active}

    def stats(self):
        if not self.sparse_layers:
            return {}
        return {"drop_frac": float(torch.stack([m.drop_frac for m in self.sparse_layers]).mean()),
                "load_max_over_mean": float(torch.stack(
                    [m.load.max() * m.load.numel() for m in self.sparse_layers]).mean())}

