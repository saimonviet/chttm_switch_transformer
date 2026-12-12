"""Chạy các nhóm thí nghiệm tái lập (thu nhỏ) của bài báo Switch Transformers.

  scaling   ~ Hình 1/4/5/12 : dense vs Switch 2..32 chuyên gia (FLOP-matched)
  moe       ~ Bảng 1        : Switch (top-1) vs MoE (top-2) ở capacity 2.0/1.25/1.0
                              + dense lớn hơn ("T5-Large") + "Switch-Base+"
  precision ~ Bảng 2        : float32 / bfloat16 / selective precision
  init      ~ Bảng 3        : init scale 0.1 vs 1.0, 3 seeds
  router    ~ Bảng 11       : argmax / sample softmax / input dropout / input jitter
  long      ~ Hình 4 phải   : dense vs Switch-8 với số bước gấp 3

Ví dụ:  python run_experiments.py --groups all
        python run_experiments.py --groups scaling --steps 2000
Các run đã có file kết quả sẽ được bỏ qua (có thể chạy tiếp khi bị ngắt).
"""
import argparse, os, sys
import train

HERE = os.path.dirname(os.path.abspath(__file__))
E = 16  # số chuyên gia mặc định cho các thí nghiệm phụ (bài báo: 32-128)


def experiments(S):
    half, early = S // 2, max(500, int(S * 0.375))
    L = []
    # 1) scaling theo số chuyên gia
    L.append(("scaling", "dense_base", []))
    for e in (2, 4, 8, 16, 32):
        L.append(("scaling", f"switch_e{e}", ["--experts", str(e)]))
    # 2) Switch vs MoE (cùng E chuyên gia)
    for cf in (2.0, 1.25, 1.0):
        L.append(("moe", f"moe_e{E}_cf{cf}", ["--experts", str(E), "--top_k", "2", "--capacity", str(cf)]))
        if cf != 1.25:  # switch_e16 (cf 1.25) đã có ở nhóm scaling
            L.append(("moe", f"switch_e{E}_cf{cf}", ["--experts", str(E), "--capacity", str(cf)]))
    L.append(("moe", "dense_large", ["--d_model", "384", "--n_heads", "6", "--d_ff", "1536", "--layers", "6"]))
    L.append(("moe", f"switch_plus_e{E}_cf1.0", ["--experts", str(E), "--capacity", "1.0",
                                                 "--d_model", "320", "--n_heads", "5", "--d_ff", "1280"]))
    # 3) độ chính xác số
    for p in ("fp32", "bf16", "selective"):
        L.append(("precision", f"prec_{p}", ["--experts", str(E), "--precision", p, "--steps", str(half)]))
    # 4) init scale
    for s in (0.1, 1.0):
        for seed in (0, 1, 2):
            L.append(("init", f"init{s}_seed{seed}", ["--experts", str(E), "--init_scale", str(s),
                                                      "--seed", str(seed), "--steps", str(early)]))
    # 5) chiến lược khám phá của router
    for r in ("argmax", "sample", "input_dropout", "jitter"):
        L.append(("router", f"router_{r}", ["--experts", str(E), "--router_mode", r, "--steps", str(half)]))
    # 6) huấn luyện lâu hơn gấp 3: khoảng cách Switch–dense có tăng theo thời gian?
    for n, extra in (("dense_long", []), ("switch_e8_long", ["--experts", "8"])):
        L.append(("long", n, extra + ["--steps", str(3 * S), "--eval_every", "500"]))
    return L


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="all")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--only", default="", help="chỉ chạy các run có tên chứa chuỗi này")
    a = ap.parse_args()
    groups = None if a.groups == "all" else set(a.groups.split(","))
    out = os.path.join(HERE, "results")
    for g, name, extra in experiments(a.steps):
        if groups and g not in groups or a.only not in name:
            continue
        if os.path.exists(os.path.join(out, f"{name}.json")):
            print(f"skip {name} (đã có kết quả)"); continue
        argv = ["--name", name, "--group", g, "--steps", str(a.steps)] + extra
        train.main(argv)  # --steps trong extra (nếu có) ghi đè giá trị mặc định
        sys.stdout.flush()
