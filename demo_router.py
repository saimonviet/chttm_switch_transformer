"""Demo: nạp checkpoint Switch Transformer và xem mỗi token được router gửi tới chuyên gia nào.

Cách dùng:
    # 1. Huấn luyện và lưu trọng số (một lần, ~10 phút trên RTX 3050 Ti)
    python train.py --name demo_switch8 --experts 8 --steps 4000 --save_ckpt --out_dir results_demo

    # 2. Xem định tuyến của một câu bất kỳ (encoder)
    python demo_router.py "The stock market fell sharply after the bank raised interest rates."

    # 3. Không truyền câu -> nhập câu liên tục; thêm --stats để thống kê trên tập validation C4
    python demo_router.py --stats

Router của Switch chọn chuyên gia có xác suất cao nhất (top-1): i = argmax_i p_i(x).
Token vượt quá expert capacity bị "drop" (chỉ đi qua kết nối residual), đánh dấu bằng ✗.
"""
import argparse, glob, math, os, sys
from collections import Counter, defaultdict

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F

from model import Config, SwitchT5, SparseFFN


class _SPTokenizer:
    """Wrapper nhẹ quanh SentencePiece cho T5, tránh import transformers gây crash trong Streamlit."""

    def __init__(self, model_file):
        self.sp = spm.SentencePieceProcessor(model_file=model_file)
        self.n = self.sp.get_piece_size()

    def __call__(self, text, return_tensors=None):
        ids = self.sp.encode(text) + [self.sp.eos_id()]
        t = torch.tensor([ids], dtype=torch.long) if return_tensors == "pt" else ids
        return type("Enc", (), {"input_ids": t})()

    def convert_ids_to_tokens(self, ids):
        def one(i):
            i = int(i)
            return self.sp.id_to_piece(i) if i < self.n else f"<extra_id_{32099 - i}>"
        return one(ids) if isinstance(ids, (int, np.integer)) else [one(i) for i in ids]


def load_t5_tokenizer():
    hf_home = os.environ.get("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
    hits = glob.glob(os.path.join(hf_home, "hub", "models--google-t5--t5-small", "snapshots", "*", "spiece.model"))
    if hits:
        return _SPTokenizer(hits[0])
    from transformers.models.auto.tokenization_auto import AutoTokenizer
    return AutoTokenizer.from_pretrained("google-t5/t5-small")

HERE = os.path.dirname(os.path.abspath(__file__))
COLORS = [196, 33, 40, 214, 129, 45, 202, 99, 160, 27, 34, 220, 93, 51, 208, 63]


def load_model(path, device):
    ck = torch.load(path, map_location="cpu")
    cfg = Config(**ck["config"])
    if cfg.num_experts == 0:
        sys.exit("Checkpoint này là mô hình dày (dense), không có router để demo.")
    model = SwitchT5(cfg)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    print(f"Nạp {path}: {cfg.num_experts} chuyên gia, top-{cfg.top_k}, "
          f"{ck['step']} bước, negLogPerp={ck['final_neg_log_perp']:.4f}")
    return model


class RouteRecorder:
    """Gắn hook vào các lớp SparseFFN của encoder và ghi lại quyết định của router."""

    def __init__(self, model):
        self.records = {}   # tên lớp -> (idx [N], gate [N], kept [N], probs [N,E])
        self.layers = []
        for i, block in enumerate(model.enc):
            if isinstance(block.ffn, SparseFFN):
                name = f"enc{i + 1}"
                self.layers.append(name)
                block.ffn.register_forward_hook(self._hook(name))

    def _hook(self, name):
        def fn(mod, inp, out):
            x = inp[0].reshape(-1, inp[0].shape[-1])
            probs = mod._router_probs(x).float()          # ở chế độ eval: không có jitter
            idx = probs.argmax(-1)
            gate = probs.gather(1, idx[:, None]).squeeze(1)
            # tính lại vị trí trong hàng đợi của mỗi chuyên gia như trong model.py (Eq. 3)
            E, N = mod.E, x.shape[0]
            C = max(1, int(math.ceil(mod.cfg.top_k * N / E * mod.cfg.eval_capacity_factor)))
            oh = F.one_hot(idx, E)
            pos = ((torch.cumsum(oh, 0) - 1) * oh).sum(1)
            self.records[name] = (idx.cpu(), gate.cpu(), (pos < C).cpu(), probs.cpu())
        return fn


def color(text, e, on):
    return f"\033[38;5;{COLORS[e % len(COLORS)]}m{text}\033[0m" if on else text


@torch.no_grad()
def route(text, model, tok, rec, device, context=63):
    """Chạy encoder trên câu và trả về (các token, kích thước batch); rec.records chỉ còn phần của câu.

    Router quyết định riêng cho từng token, nhưng expert capacity phụ thuộc số token trong batch
    (C = ceil(k·N/E·CF)). Một câu đứng một mình làm C rất nhỏ và nhiều token bị drop giả tạo, nên
    mặc định câu được ghép vào cuối một batch 64 chuỗi (như lúc huấn luyện) với 63 đoạn C4 cùng độ dài."""
    ids = tok(text, return_tensors="pt").input_ids.to(device)
    L = ids.shape[1]
    if context > 0:
        data = np.memmap(os.path.join(HERE, "data", "val.bin"), dtype=np.uint16, mode="r")
        starts = np.random.default_rng(1).integers(0, len(data) - L, size=context)
        ctx = torch.from_numpy(np.stack([data[s:s + L] for s in starts]).astype(np.int64)).to(device)
        batch = torch.cat([ids, ctx], 0)   # đặt câu demo ở đầu batch để không bị drop do các câu khác chiếm chỗ
    else:
        batch = ids
    model._encode(batch)
    for name in rec.layers:                # chỉ giữ phần ứng với câu demo
        rec.records[name] = tuple(v[:L] for v in rec.records[name])
    return tok.convert_ids_to_tokens(ids[0]), batch.shape[0]


def show_sentence(text, model, tok, rec, device, use_color, context=63):
    pieces, B = route(text, model, tok, rec, device, context)
    print(f"\n  (batch {B} chuỗi × {len(pieces)} token; ✗ = bị drop do vượt expert capacity)")
    # 1) câu được tô màu theo chuyên gia, mỗi lớp một dòng
    for name in rec.layers:
        idx, _, kept = rec.records[name][:3]
        line = " ".join(color(p.replace("▁", ""), int(e), use_color) + ("" if k else "✗")
                        for p, e, k in zip(pieces, idx, kept))
        print(f"  {name:>5}: {line}")
    # 2) bảng chi tiết
    head = f"\n  {'token':<16}" + "".join(f"{n:>16}" for n in rec.layers)
    print(head + "\n  " + "-" * (len(head) - 3))
    for t, p in enumerate(pieces):
        row = f"  {p:<16}"
        for name in rec.layers:
            idx, gate, kept = rec.records[name][:3]
            cell = f"E{int(idx[t])} ({gate[t]:.2f}){'' if kept[t] else ' ✗'}"
            row += " " * (16 - len(cell)) + color(cell, int(idx[t]), use_color)
        print(row)
    # 3) số token mỗi chuyên gia nhận
    E = model.cfg.num_experts
    for name in rec.layers:
        cnt = np.bincount(rec.records[name][0].numpy(), minlength=E)
        print(f"  {name}: tải mỗi chuyên gia = " +
              " ".join(color(f"E{e}:{c}", e, use_color) for e, c in enumerate(cnt)))


@torch.no_grad()
def corpus_counts(model, rec, device, n_seq=256, seq_len=128):
    """Chạy encoder trên văn bản C4 validation (không che). Trả về (total, per):
    total[token] = số lần xuất hiện, per[lớp][chuyên gia][token] = số lần token được gửi tới chuyên gia đó."""
    path = os.path.join(HERE, "data", "val.bin")
    data = np.memmap(path, dtype=np.uint16, mode="r")
    rng = np.random.default_rng(0)
    E = model.cfg.num_experts
    total = Counter()
    per = {n: defaultdict(Counter) for n in rec.layers}
    for _ in range(math.ceil(n_seq / 32)):
        starts = rng.integers(0, len(data) - seq_len, size=32)
        x = torch.from_numpy(np.stack([data[s:s + seq_len] for s in starts]).astype(np.int64)).to(device)
        model._encode(x)
        flat = x.reshape(-1).cpu().tolist()
        total.update(flat)
        for n in rec.layers:
            for t, e in zip(flat, rec.records[n][0].tolist()):
                per[n][e][t] += 1
    return total, per


def top_tokens(total, per_layer, e, top=8, min_count=20):
    """Token đặc trưng của chuyên gia e: xuất hiện ≥min_count lần, xếp theo số lần × tỉ lệ tới e."""
    score = {t: c * c / total[t] for t, c in per_layer[e].items() if total[t] >= min_count}
    return sorted(score, key=score.get, reverse=True)[:top]


def corpus_stats(model, tok, rec, device, n_seq, seq_len, use_color, top=8, min_count=20):
    E = model.cfg.num_experts
    total, per = corpus_counts(model, rec, device, n_seq, seq_len)
    print(f"\nThống kê trên {n_seq} đoạn × {seq_len} token của C4 validation")
    print(f"(token đặc trưng = token xuất hiện ≥{min_count} lần, xếp theo số lần × tỉ lệ được gửi tới chuyên gia đó;"
          " ▁ = token bắt đầu một từ)")
    for n in rec.layers:
        load = np.array([sum(per[n][e].values()) for e in range(E)], dtype=float)
        print(f"\n[{n}] tải: " + " ".join(f"E{e}={v / load.sum():.0%}" for e, v in enumerate(load)))
        for e in range(E):
            best = top_tokens(total, per[n], e, top, min_count)
            toks = ", ".join(tok.convert_ids_to_tokens(t) for t in best)  # ▁ = đầu từ
            print("  " + color(f"E{e}", e, use_color) + f" ({load[e] / load.sum():4.0%}): {toks}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="*", help="câu cần xem định tuyến; bỏ trống để nhập liên tục")
    ap.add_argument("--ckpt", default=os.path.join(HERE, "checkpoints", "demo_switch8_24k.pt"))
    ap.add_argument("--stats", action="store_true", help="thống kê chuyên gia trên tập validation C4")
    ap.add_argument("--n_seq", type=int, default=256)
    ap.add_argument("--seq_len", type=int, default=128)
    ap.add_argument("--context", type=int, default=63,
                    help="số đoạn C4 ghép cùng câu demo cho đủ batch (0 = để câu đứng một mình)")
    ap.add_argument("--no_color", action="store_true")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if os.name == "nt":
        os.system("")  # bật mã màu ANSI trên Windows console

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(a.ckpt, device)
    tok = load_t5_tokenizer()
    rec = RouteRecorder(model)
    use_color = not a.no_color

    if a.stats:
        corpus_stats(model, tok, rec, device, a.n_seq, a.seq_len, use_color)
    if a.text:
        show_sentence(" ".join(a.text), model, tok, rec, device, use_color, a.context)
    elif not a.stats:
        print("Nhập một câu tiếng Anh (Enter trống để thoát).")
        while True:
            try:
                s = input("\n> ").strip()
            except EOFError:
                break
            if not s:
                break
            show_sentence(s, model, tok, rec, device, use_color, a.context)


if __name__ == "__main__":
    main()
