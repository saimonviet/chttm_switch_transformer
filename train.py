"""Huấn luyện một cấu hình (dense / Switch / MoE) và ghi log ra 2_huan_luyen/results/<name>.json.

Chất lượng được đo bằng negative log perplexity (nats, càng cao càng tốt) trên
một tập validation C4 cố định, như các bảng trong bài báo.

Thêm --save_ckpt để lưu trọng số cuối vào <gốc repo>/checkpoints/<name>.pt (dùng cho demo).
"""
import argparse, json, math, os, sys, time
from dataclasses import asdict

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "1_mo_hinh_du_lieu"))   # model.py, data.py

from model import Config, SwitchT5
from data import SpanCorruption, CausalLM


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--group", default="misc")
    # kiến trúc
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--arch", default="encdec", choices=["encdec", "lm"])
    ap.add_argument("--experts", type=int, default=0)
    ap.add_argument("--top_k", type=int, default=1)
    ap.add_argument("--capacity", type=float, default=1.25)
    ap.add_argument("--router_mode", default="jitter")
    ap.add_argument("--aux_coef", type=float, default=1e-2)
    ap.add_argument("--init_scale", type=float, default=0.1)
    ap.add_argument("--emb_std", type=float, default=0.0)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--expert_dropout", type=float, default=0.0)
    # huấn luyện
    ap.add_argument("--precision", default="selective", choices=["fp32", "bf16", "selective"])
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--inputs_len", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=400)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--eval_batches", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default=os.path.join(HERE, "results"))
    ap.add_argument("--save_ckpt", action="store_true",
                    help="lưu trọng số cuối vào --ckpt_dir/<name>.pt")
    ap.add_argument("--ckpt_dir", default=os.path.join(ROOT, "checkpoints"))
    return ap.parse_args(argv)


@torch.no_grad()
def evaluate(model, eval_set, autocast):
    model.eval()
    tot = 0.0
    for I, D, T in eval_set:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            loss, _ = model(I, D, T)
        tot += loss.item()
    model.train()
    return -tot / len(eval_set)  # neg log perplexity


def main(argv=None):
    a = get_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    dev = "cuda"
    torch.manual_seed(a.seed)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    autocast = a.precision != "fp32"
    # fp32 "thật": tắt TF32 để so sánh công bằng với bf16
    torch.backends.cuda.matmul.allow_tf32 = autocast
    torch.backends.cudnn.allow_tf32 = autocast

    cfg = Config(d_model=a.d_model, n_heads=a.n_heads, d_ff=a.d_ff, n_enc_layers=a.layers,
                 n_dec_layers=a.layers, dropout=a.dropout, num_experts=a.experts, top_k=a.top_k,
                 capacity_factor=a.capacity, router_mode=a.router_mode,
                 router_dtype="bfloat16" if a.precision == "bf16" else "float32",
                 expert_dropout=a.expert_dropout, aux_loss_coef=a.aux_coef, init_scale=a.init_scale,
                 emb_std=a.emb_std, arch=a.arch)
    model = SwitchT5(cfg).to(dev)
    pc = model.param_counts()

    DS = CausalLM if a.arch == "lm" else SpanCorruption
    train = DS(os.path.join(ROOT, "data", "train.bin"), a.inputs_len, seed=1000 + a.seed)
    val = DS(os.path.join(ROOT, "data", "val.bin"), a.inputs_len, seed=12345)
    eval_set = [val.batch(a.batch, dev) for _ in range(a.eval_batches)]

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.0)
    # inverse-square-root schedule như T5 (có warmup tuyến tính)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / a.warmup, math.sqrt(a.warmup / (s + 1))))

    log = {"name": a.name, "group": a.group, "args": vars(a), "params": pc,
           "tokens_per_batch_inputs": a.batch * train.in_len, "curve": []}
    print(f"[{a.name}] params total={pc['total']/1e6:.1f}M active/token={pc['active_per_token']/1e6:.1f}M")

    train_time, diverged, run_loss, run_n = 0.0, False, 0.0, 0
    nxt = train.batch(a.batch, dev)
    torch.cuda.synchronize(); t0 = time.time()
    for step in range(1, a.steps + 1):
        I, D, T = nxt
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            loss, aux = model(I, D, T)
        opt.zero_grad(set_to_none=True)
        (loss + aux).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        nxt = train.batch(a.batch, dev)  # CPU chuẩn bị batch kế tiếp trong khi GPU chạy
        lv = loss.item() if step % 25 == 0 or step == a.steps else None
        if lv is not None:
            run_loss += lv; run_n += 1
            if not math.isfinite(lv) or lv > 20:
                diverged = True
        if step % a.eval_every == 0 or step == a.steps or diverged:
            torch.cuda.synchronize(); train_time += time.time() - t0
            q = evaluate(model, eval_set, autocast) if not diverged else float("nan")
            st = model.stats()
            rec = {"step": step, "time_s": train_time, "neg_log_perp": q,
                   "train_loss": run_loss / max(run_n, 1), "aux": aux.item(), **st}
            log["curve"].append(rec); run_loss, run_n = 0.0, 0
            print(f"[{a.name}] step {step:5d} t={train_time:6.0f}s  negLogPerp={q:.4f}  "
                  + " ".join(f"{k}={v:.3f}" for k, v in st.items()), flush=True)
            if diverged:
                print(f"[{a.name}] DIVERGED at step {step}")
                break
            torch.cuda.synchronize(); t0 = time.time()

    log["diverged"] = diverged
    log["final_neg_log_perp"] = log["curve"][-1]["neg_log_perp"]
    log["train_time_s"] = train_time
    log["examples_per_s"] = log["curve"][-1]["step"] * a.batch / train_time
    log["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    with open(os.path.join(a.out_dir, f"{a.name}.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=1)
    if a.save_ckpt:
        os.makedirs(a.ckpt_dir, exist_ok=True)
        ckpt_path = os.path.join(a.ckpt_dir, f"{a.name}.pt")
        torch.save({"config": asdict(cfg), "args": vars(a), "step": log["curve"][-1]["step"],
                    "final_neg_log_perp": log["final_neg_log_perp"], "diverged": diverged,
                    "model": model.state_dict()}, ckpt_path)
        print(f"[{a.name}] saved checkpoint -> {ckpt_path}")
    print(f"[{a.name}] done: negLogPerp={log['final_neg_log_perp']:.4f}  "
          f"{log['examples_per_s']:.0f} ex/s  mem={log['peak_mem_gb']:.2f}GB")
    return log


if __name__ == "__main__":
    main()
