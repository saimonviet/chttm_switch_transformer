"""Tổng hợp kết quả: đọc 2_huan_luyen/results/*.json, vẽ biểu đồ (figures/) và sinh bảng so sánh với bài báo (summary.md)."""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "2_huan_luyen", "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

R = {}
for p in glob.glob(os.path.join(RES, "*.json")):
    d = json.load(open(p, encoding="utf-8")); R[d["name"]] = d

# ---- style: nền trắng, lưới mờ, nét 2px; ramp xanh tuần tự cho số chuyên gia ----
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = {2: "#84b9f3", 4: "#519ced", 8: "#257de0", 16: "#1b64be", 32: "#0e3d7e"}
GRAY, ORANGE, AQUA, VIOLET = "#8a8a8a", "#f47230", "#00b894", "#6a4ce2"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 2, "legend.frameon": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def curve(name, key="step"):
    c = R[name]["curve"]
    return np.array([r[key] for r in c]), np.array([r["neg_log_perp"] for r in c])


def cross(name, thr, key="step"):
    """Thời điểm (step hoặc giây) đầu tiên đạt chất lượng thr (nội suy tuyến tính)."""
    x, y = curve(name, key)
    for i in range(len(y)):
        if y[i] >= thr:
            if i == 0:
                return x[0]
            return x[i-1] + (thr - y[i-1]) / (y[i] - y[i-1]) * (x[i] - x[i-1])
    return None


def fmt(v, nd=3):
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


md = ["# Kết quả tái lập (tự động sinh bởi analyze.py)\n"]

# =============== 1. Scaling theo số chuyên gia ===============
sc = [n for n in ["dense_base"] + [f"switch_e{e}" for e in (2, 4, 8, 16, 32)] if n in R]
if sc:
    lab = lambda n: "Dense (T5-Base thu nhỏ)" if n == "dense_base" else f"Switch {n.split('_e')[1]} chuyên gia"
    col = lambda n: GRAY if n == "dense_base" else BLUES[int(n.split("_e")[1])]
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.4))
    # (a) Hình 4 trái: test loss vs số tham số
    P = [R[n]["params"]["total"] for n in sc]; L = [-R[n]["final_neg_log_perp"] for n in sc]
    ax[0].plot(P, L, color=BLUES[16], marker="o", ms=7, mec="white", mew=2)
    for n, p, l in zip(sc, P, L):
        ax[0].annotate("dense" if n == "dense_base" else n.split("_")[1], (p, l),
                       textcoords="offset points", xytext=(6, 4), color=INK2, fontsize=9)
    ax[0].set_xscale("log"); ax[0].set_xlabel("Tổng số tham số (log)"); ax[0].set_ylabel("Validation loss (nats)")
    ax[0].set_title("(a) Loss theo số tham số (FLOPs/token cố định)", color=INK, loc="left")
    # (b) Hình 4 phải / 12: theo step ; (c) Hình 5: theo thời gian
    for k, (key, xl) in enumerate([("step", "Bước huấn luyện"), ("time_s", "Thời gian huấn luyện (giây, RTX 3050 Ti)")]):
        a = ax[k + 1]
        for n in sc:
            x, y = curve(n, key)
            a.plot(x, y, color=col(n), label=lab(n), ls="--" if n == "dense_base" else "-")
        a.set_xlabel(xl); a.set_ylabel("Neg. log perplexity (↑)")
        lo = min(curve(n)[1][len(curve(n)[1]) // 4] for n in sc)
        a.set_ylim(lo, max(curve(n)[1].max() for n in sc) + 0.05)
    ax[1].set_title("(b) Hiệu quả mẫu (theo bước)", color=INK, loc="left")
    ax[2].set_title("(c) Hiệu quả theo thời gian thực", color=INK, loc="left")
    ax[2].legend(loc="lower right", fontsize=8.5)
    fig.savefig(os.path.join(FIG, "fig1_scaling_experts.png")); plt.close(fig)

    if "dense_base" in R:
        dq = R["dense_base"]["final_neg_log_perp"]; ds = R["dense_base"]["curve"][-1]["step"]
        dt = R["dense_base"]["train_time_s"]
        md += ["## 1. Scaling theo số chuyên gia (≈ Hình 1, 4, 5, 12)\n",
               f"Chất lượng mục tiêu = chất lượng cuối của Dense: **{dq:.3f}** (sau {ds} bước, {dt:.0f}s).\n",
               "| Mô hình | Tổng tham số | Tham số kích hoạt/token | Neg.LogPerp cuối (↑) | Bước để đạt Dense | Tăng tốc theo bước | Thời gian để đạt Dense (s) | Tăng tốc theo thời gian | Tốc độ (ex/s) | Drop khi đánh giá (CF=2.0) |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for n in sc:
            d = R[n]; s = cross(n, dq); t = cross(n, dq, "time_s")
            md.append(f"| {lab(n)} | {d['params']['total']/1e6:.1f}M | {d['params']['active_per_token']/1e6:.1f}M | "
                      f"{d['final_neg_log_perp']:.3f} | {fmt(s,0)} | {fmt(ds/s if s else None,2)}x | {fmt(t,0)} | "
                      f"{fmt(dt/t if t else None,2)}x | {d['examples_per_s']:.0f} | "
                      f"{fmt(100*d['curve'][-1].get('drop_frac', float('nan')),2)}% |")
        md += ["", "Bài báo: Switch-Base 64e đạt chất lượng T5-Base sau 60k bước thay vì 450k bước (**7.5x** theo bước), "
               "**7x** theo thời gian (Hình 5); ngay cả 2 chuyên gia vẫn vượt T5-Base (Hình 12).\n"]

# =============== 2. Switch vs MoE (Bảng 1) ===============
E = 16
rows = [("Dense (T5-Base)", "dense_base", "—", (-1.731, None, 1600)),
        ("Dense lớn (T5-Large)", "dense_large", "—", (-1.550, 131.1, 470)),
        ("MoE (top-2)", f"moe_e{E}_cf2.0", "2.0", (-1.547, 68.7, 840)),
        ("Switch (top-1)", f"switch_e{E}_cf2.0", "2.0", (-1.554, 72.8, 860)),
        ("MoE (top-2)", f"moe_e{E}_cf1.25", "1.25", (-1.559, 80.7, 790)),
        ("Switch (top-1)", f"switch_e{E}", "1.25", (-1.553, 65.0, 910)),
        ("MoE (top-2)", f"moe_e{E}_cf1.0", "1.0", (-1.572, 80.1, 860)),
        ("Switch (top-1)", f"switch_e{E}_cf1.0", "1.0", (-1.561, 62.8, 1000)),
        ("Switch+ (lớn hơn)", f"switch_plus_e{E}_cf1.0", "1.0", (-1.534, 67.6, 780))]
rows = [r for r in rows if r[1] in R]
if len(rows) >= 3:
    # như bài báo: ngưỡng mà Dense-Base KHÔNG đạt được trong số bước đã huấn luyện
    thr = np.ceil(R["dense_base"]["final_neg_log_perp"] * 100) / 100
    md += ["## 2. Switch vs MoE (≈ Bảng 1)\n",
           f"Ngưỡng chất lượng cho \"thời gian đạt ngưỡng\": **{thr:.2f}** (bài báo dùng -1.50). "
           f"{E} chuyên gia ở mỗi lớp FFN thứ hai (bài báo: 128).\n",
           "| Mô hình | Capacity | Neg.LogPerp cuối (↑) | Thời gian đạt ngưỡng (s) (↓) | Tốc độ ex/s (↑) | Drop khi đánh giá (CF=2.0) | Bài báo: Quality | Bài báo: Time (h) | Bài báo: ex/s |",
           "|---|---|---|---|---|---|---|---|---|"]
    for lab_, n, cf, (pq, pt, ps) in rows:
        d = R[n]; t = cross(n, thr, "time_s")
        md.append(f"| {lab_} | {cf} | {d['final_neg_log_perp']:.3f} | {fmt(t,0) if t else 'Không đạt'} | "
                  f"{d['examples_per_s']:.0f} | {fmt(100*d['curve'][-1].get('drop_frac', float('nan')),2)}% | "
                  f"{pq} | {pt if pt else 'Không đạt'} | {ps} |")
    md.append("")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for cf, c in (("2.0", AQUA), ("1.25", BLUES[8]), ("1.0", ORANGE)):
        for kind, ls in (("moe", "--"), ("switch", "-")):
            n = f"{kind}_e{E}_cf{cf}" if not (kind == "switch" and cf == "1.25") else f"switch_e{E}"
            if n in R:
                for k, key in enumerate(("step", "time_s")):
                    x, y = curve(n, key)
                    ax[k].plot(x, y, color=c, ls=ls, label=f"{'MoE top-2' if kind=='moe' else 'Switch top-1'}, CF={cf}")
    for k, xl in enumerate(("Bước huấn luyện", "Thời gian (giây)")):
        ax[k].set_xlabel(xl); ax[k].set_ylabel("Neg. log perplexity (↑)")
        ax[k].set_ylim(thr - 0.6, None)
    ax[0].set_title("(a) Theo bước", loc="left"); ax[1].set_title("(b) Theo thời gian", loc="left")
    ax[1].legend(fontsize=8, loc="lower right")
    fig.savefig(os.path.join(FIG, "fig2_switch_vs_moe.png")); plt.close(fig)

# =============== 3. Precision (Bảng 2) ===============
pr = [("float32", "prec_fp32", "-1.718", "1160"), ("bfloat16", "prec_bf16", "-3.780 [diverged]", "1390"),
      ("Selective precision", "prec_selective", "-1.716", "1390")]
pr = [p for p in pr if p[1] in R]
if pr:
    md += ["## 3. Selective precision (≈ Bảng 2)\n",
           "| Switch (độ chính xác) | Neg.LogPerp (↑) | Tốc độ ex/s (↑) | Phân kỳ? | Bài báo: Quality | Bài báo: ex/s |", "|---|---|---|---|---|---|"]
    for lab_, n, pq, ps in pr:
        d = R[n]
        md.append(f"| {lab_} | {fmt(d['final_neg_log_perp'])} | {d['examples_per_s']:.0f} | "
                  f"{'Có' if d['diverged'] else 'Không'} | {pq} | {ps} |")
    md.append("")

# =============== 4. Init scale (Bảng 3) ===============
ini = {s: [R[f"init{s}_seed{k}"] for k in range(3) if f"init{s}_seed{k}" in R] for s in ("0.1", "1.0")}
if any(ini.values()):
    st = ini["0.1"][0]["curve"][-1]["step"] if ini["0.1"] else "?"
    md += ["## 4. Khởi tạo nhỏ hơn (≈ Bảng 3)\n",
           f"Đo sau {st} bước, 3 seed mỗi cấu hình (bài báo: sau 3.5k bước, 3 seed).\n",
           "| Init scale | Trung bình Neg.LogPerp (↑) | Độ lệch chuẩn | Từng seed | Bài báo: TB | Bài báo: SD |", "|---|---|---|---|---|---|"]
    paper = {"0.1": ("-2.72", "0.01"), "1.0": ("-3.60", "0.68")}
    for s, lst in ini.items():
        if not lst:
            continue
        q = np.array([d["final_neg_log_perp"] for d in lst])
        md.append(f"| {s}x | {np.nanmean(q):.3f} | {np.nanstd(q):.3f} | {', '.join(f'{v:.3f}' for v in q)} | {paper[s][0]} | {paper[s][1]} |")
    md.append("")
    fig, ax = plt.subplots(figsize=(6, 4))
    for s, c in (("0.1", BLUES[16]), ("1.0", ORANGE)):
        for i, d in enumerate(ini[s]):
            x, y = curve(d["name"]); ax.plot(x, y, color=c, alpha=0.9, label=f"init scale {s}x" if i == 0 else None)
    ax.set_xlabel("Bước huấn luyện"); ax.set_ylabel("Neg. log perplexity (↑)"); ax.legend(loc="lower right")
    ax.set_title("Init scale 0.1x vs 1.0x (3 seed mỗi cấu hình)", loc="left")
    fig.savefig(os.path.join(FIG, "fig3_init_scale.png")); plt.close(fig)

# =============== 5. Router exploration (Bảng 11) ===============
rt = [("Argmax", "router_argmax", -1.471), ("Sample softmax", "router_sample", -1.570),
      ("Input dropout", "router_input_dropout", -1.480), ("Input jitter", "router_jitter", -1.468)]
rt = [r for r in rt if r[1] in R]
if rt:
    md += ["## 5. Chiến lược khám phá của router (≈ Bảng 11)\n",
           "| Chiến lược | Neg.LogPerp (↑) | Bài báo |", "|---|---|---|"]
    for lab_, n, p in rt:
        md.append(f"| {lab_} | {fmt(R[n]['final_neg_log_perp'])} | {p} |")
    md.append("")

# =============== 6. Huấn luyện lâu hơn ===============
if "dense_long" in R and "switch_e8_long" in R:
    xd, yd = curve("dense_long"); xs, ys = curve("switch_e8_long")
    md += ["## 6. Huấn luyện lâu hơn (3x số bước): khoảng cách Switch-8 so với Dense\n",
           "| Bước | Dense | Switch-8 | Chênh lệch (nats) |", "|---|---|---|---|"]
    for i in range(1, len(xd), 2):
        md.append(f"| {xd[i]} | {yd[i]:.3f} | {ys[i]:.3f} | {ys[i]-yd[i]:+.3f} |")
    dq = yd[-1]; s = cross("switch_e8_long", dq); t = cross("switch_e8_long", dq, "time_s")
    md += ["", f"Switch-8 đạt chất lượng cuối của Dense ({dq:.3f}) tại bước {fmt(s,0)} "
           f"(tăng tốc theo bước {fmt(xd[-1]/s if s else None,2)}x; theo thời gian "
           f"{fmt(R['dense_long']['train_time_s']/t if t else None,2)}x).\n"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(xd, yd, color=GRAY, ls="--", label="Dense"); ax[0].plot(xs, ys, color=BLUES[8], label="Switch 8 chuyên gia")
    ax[0].set_ylim(yd[2], None); ax[0].set_xlabel("Bước huấn luyện"); ax[0].set_ylabel("Neg. log perplexity (↑)")
    ax[0].legend(loc="lower right"); ax[0].set_title("(a) Đường cong học (12k bước)", loc="left")
    ax[1].plot(xd, ys - yd, color=BLUES[8]); ax[1].axhline(0, color=INK2, lw=1)
    ax[1].set_xlabel("Bước huấn luyện"); ax[1].set_ylabel("Switch − Dense (nats, >0: Switch tốt hơn)")
    ax[1].set_title("(b) Khoảng cách theo thời gian huấn luyện", loc="left")
    fig.savefig(os.path.join(FIG, "fig4_long_training.png")); plt.close(fig)

# =============== Phụ: tài nguyên ===============
md += ["## Phụ lục: tài nguyên từng run\n", "| Run | Bước | Thời gian (s) | ex/s | Bộ nhớ đỉnh (GB) |", "|---|---|---|---|---|"]
for n in sorted(R):
    d = R[n]
    md.append(f"| {n} | {d['curve'][-1]['step']} | {d['train_time_s']:.0f} | {d['examples_per_s']:.0f} | {d['peak_mem_gb']:.2f} |")

open(os.path.join(HERE, "summary.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))
