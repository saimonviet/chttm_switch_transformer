"""Chuẩn bị dữ liệu: tokenize một shard C4 bằng tokenizer của T5 (SentencePiece 32k).

Bài báo gốc: tiền huấn luyện trên toàn bộ C4 (~180B target tokens).
Bản tái lập: 1/1024 shard train của C4 (~356k văn bản) + 1/8 shard validation.

Đầu ra: data/train.bin, data/val.bin (mảng uint16 các token id nối liền,
mỗi văn bản kết thúc bằng </s>=1, giống cách "packing" của T5).
"""
import argparse, gzip, json, os, time
import numpy as np
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)              # thư mục gốc repo, dữ liệu nằm ở <gốc>/data
RAW = os.path.join(ROOT, "data", "raw")


def read_docs(path, max_docs):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_docs and i >= max_docs:
                break
            yield json.loads(line)["text"]


def tokenize_file(tok, src, dst, max_docs, bs=2000):
    t0 = time.time()
    chunks, buf, n_docs = [], [], 0
    for text in read_docs(src, max_docs):
        buf.append(text)
        if len(buf) == bs:
            ids = tok(buf, add_special_tokens=True)["input_ids"]  # tự thêm </s>
            chunks.append(np.concatenate([np.asarray(x, dtype=np.uint16) for x in ids]))
            n_docs += len(buf); buf = []
    if buf:
        ids = tok(buf, add_special_tokens=True)["input_ids"]
        chunks.append(np.concatenate([np.asarray(x, dtype=np.uint16) for x in ids]))
        n_docs += len(buf)
    arr = np.concatenate(chunks)
    arr.tofile(dst)
    print(f"{os.path.basename(dst)}: {n_docs:,} docs, {len(arr):,} tokens, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_docs", type=int, default=0, help="0 = toàn bộ shard")
    ap.add_argument("--val_docs", type=int, default=20000)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained("google-t5/t5-small")
    assert tok.vocab_size < 65535
    tokenize_file(tok, os.path.join(RAW, "c4-validation.00000-of-00008.json.gz"),
                  os.path.join(ROOT, "data", "val.bin"), a.val_docs)
    tokenize_file(tok, os.path.join(RAW, "c4-train.00000-of-01024.json.gz"),
                  os.path.join(ROOT, "data", "train.bin"), a.train_docs)
