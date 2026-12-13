"""Giao diện web trực quan cho demo định tuyến của Switch Transformer.

    streamlit run 3_phan_tich_demo/demo_app.py

Cần checkpoint tạo bởi:  python 2_huan_luyen/train.py --name demo_switch8 --experts 8 --steps 4000 --save_ckpt --out_dir 3_phan_tich_demo/results_demo
"""
import html, os, sys

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch
from transformers import AutoTokenizer

from demo_router import ROOT, RouteRecorder, corpus_counts, load_model, route, top_tokens

if hasattr(sys.stdout, "reconfigure"):  # console Windows không phải UTF-8
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PALETTE = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#9a6324",
           "#469990", "#808000", "#000075", "#a9a9a9", "#ffe119", "#bfef45", "#fabed4", "#dcbeff"]
EXAMPLES = {
    "Gia đình": "I love my house and my family.",
    "Tài chính": "The bank raised interest rates by 0.5% in March 2023.",
    "Thể thao": "Manchester United won the match 3-1 on Saturday night.",
    "Khoa học": "Photosynthesis converts sunlight, water and carbon dioxide into glucose.",
    "Mã nguồn": "def train(model): return model.fit(x, y)",
}

st.set_page_config(page_title="Switch Transformer – Router demo", layout="wide")


@st.cache_resource
def setup(ckpt):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(ckpt, map_location="cpu")
    model = load_model(ckpt, device)
    tok = AutoTokenizer.from_pretrained("google-t5/t5-small")
    return model, tok, RouteRecorder(model), device, {k: ck[k] for k in ("step", "final_neg_log_perp")}


@st.cache_data(show_spinner="Đang chạy encoder trên tập validation C4…")
def corpus(_model, _rec, device, n_seq, ckpt):
    total, per = corpus_counts(_model, _rec, device, n_seq, 128)
    return total, {n: {e: dict(c) for e, c in d.items()} for n, d in per.items()}


def expert_color(e):
    return PALETTE[e % len(PALETTE)]


def show(piece):
    return piece.replace("▁", " ").strip() or "▁"


# ---------------------------------------------------------------- sidebar
st.sidebar.header("Cấu hình")
ckpt = st.sidebar.text_input("Checkpoint", os.path.join(ROOT, "checkpoints", "demo_switch8.pt"))
if not os.path.exists(ckpt):
    st.error(f"Không tìm thấy {ckpt}. Chạy trước:\n\n"
             "`python 2_huan_luyen/train.py --name demo_switch8 --experts 8 --steps 4000 --save_ckpt --out_dir 3_phan_tich_demo/results_demo`")
    st.stop()
model, tok, rec, device, meta = setup(ckpt)
cfg = model.cfg
E = cfg.num_experts
pc = model.param_counts()
use_ctx = st.sidebar.checkbox("Ghép câu vào batch 64 chuỗi như lúc huấn luyện", value=True,
                              help="Expert capacity C = ⌈N/E·CF⌉ phụ thuộc số token N trong batch. "
                                   "Bỏ chọn để thấy một câu đứng riêng thì C rất nhỏ và nhiều token bị drop.")
st.sidebar.markdown("**Chú thích chuyên gia**")
st.sidebar.markdown(" ".join(
    f"<span style='background:{expert_color(e)};color:white;padding:2px 8px;border-radius:4px;"
    f"margin:2px;display:inline-block'>E{e}</span>" for e in range(E)), unsafe_allow_html=True)

# ---------------------------------------------------------------- header
st.title("Switch Transformer: mỗi token đi tới chuyên gia nào?")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Số chuyên gia", E)
c2.metric("Tham số tổng", f"{pc['total'] / 1e6:.1f}M")
c3.metric("Tham số dùng / token", f"{pc['active_per_token'] / 1e6:.1f}M")
c4.metric("Số bước huấn luyện", f"{meta['step']:,}")
c5.metric("Chất lượng (neg log perp)", f"{meta['final_neg_log_perp']:.3f}")

tab1, tab2, tab3 = st.tabs(["🔤 Định tuyến một câu", "📊 Thống kê trên C4", "📐 Cơ chế"])

# ---------------------------------------------------------------- tab 1
with tab1:
    pick = st.radio("Câu mẫu", list(EXAMPLES), horizontal=True)
    text = st.text_input("Câu tiếng Anh", EXAMPLES[pick])
    if text.strip():
        pieces, B = route(text, model, tok, rec, device, 63 if use_ctx else 0)
        L = len(pieces)
        st.caption(f"Encoder chạy trên batch {B} chuỗi × {L} token. Router chọn chuyên gia có xác suất "
                   f"cao nhất (top-1). Độ đậm của ô = xác suất router; ô gạch ngang = token bị drop "
                   f"(vượt expert capacity, chỉ đi qua kết nối residual).")

        # 1) chip tô màu theo chuyên gia
        for name in rec.layers:
            idx, gate, kept, probs = rec.records[name]
            chips = []
            for p, e, g, k in zip(pieces, idx.tolist(), gate.tolist(), kept.tolist()):
                alpha = 0.55 + 0.45 * min(1.0, max(0.0, (g - 1 / E) / 0.25))  # đậm hơn khi router tự tin
                style = (f"background:{expert_color(e)};opacity:{alpha:.2f};color:white;padding:6px 9px;"
                         f"border-radius:6px;margin:3px;display:inline-block;font-size:17px;"
                         f"{'text-decoration:line-through;border:2px dashed black;' if not k else ''}")
                chips.append(f"<span style='{style}' title='E{e}, p={g:.2f}'>{html.escape(show(p))}"
                             f"<sub style='font-size:11px'> E{e}</sub></span>")
            st.markdown(f"<div style='margin:6px 0'><b style='display:inline-block;width:60px'>{name}</b>"
                        + "".join(chips) + "</div>", unsafe_allow_html=True)

        layer = st.selectbox("Lớp Switch để xem chi tiết", rec.layers, index=len(rec.layers) - 1)
        idx, gate, kept, probs = rec.records[layer]
        labels = [f"{i}:{show(p)}" for i, p in enumerate(pieces)]
        colL, colR = st.columns([3, 2])

        # 2) sankey token -> chuyên gia
        with colL:
            st.subheader("Luồng token → chuyên gia")
            src = list(range(L))
            tgt = [L + int(e) for e in idx]
            fig = go.Figure(go.Sankey(
                arrangement="snap",
                node=dict(label=labels + [f"E{e}" for e in range(E)], pad=8, thickness=14,
                          color=["#bbbbbb"] * L + [expert_color(e) for e in range(E)]),
                link=dict(source=src, target=tgt, value=[1] * L,
                          color=[expert_color(int(e)) + ("80" if k else "25") for e, k in zip(idx, kept)],
                          customdata=[f"p={g:.2f}{'' if k else ' (drop)'}" for g, k in zip(gate.tolist(), kept.tolist())],
                          hovertemplate="%{source.label} → %{target.label}<br>%{customdata}<extra></extra>")))
            fig.update_layout(height=max(360, 26 * L), margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, width="stretch")

        # 3) tải của câu
        with colR:
            st.subheader("Số token mỗi chuyên gia nhận")
            cnt = np.bincount(idx.numpy(), minlength=E)
            fig = go.Figure(go.Bar(x=[f"E{e}" for e in range(E)], y=cnt,
                                   marker_color=[expert_color(e) for e in range(E)]))
            fig.add_hline(y=L / E, line_dash="dot", annotation_text="chia đều")
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="số token")
            st.plotly_chart(fig, width="stretch")

        # 4) heatmap xác suất router
        st.subheader("Xác suất router p(chuyên gia | token)")
        z = probs.numpy().T
        fig = go.Figure(go.Heatmap(z=z, x=labels, y=[f"E{e}" for e in range(E)], colorscale="Viridis",
                                   zmin=0, zmax=max(0.3, float(z.max())),
                                   hovertemplate="%{x} → %{y}: %{z:.3f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=labels, y=[f"E{int(e)}" for e in idx], mode="markers",
                                 marker=dict(symbol="x", color="white", size=10), name="argmax",
                                 hoverinfo="skip"))
        fig.update_layout(height=330, margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Dấu × = chuyên gia được chọn. Nếu router chọn ngẫu nhiên thì mỗi ô ≈ 1/{E} = {1 / E:.3f}; "
                   f"xác suất được chọn trung bình của câu này: {gate.mean():.3f}.")

# ---------------------------------------------------------------- tab 2
with tab2:
    n_seq = st.select_slider("Số đoạn C4 validation (mỗi đoạn 128 token)", [64, 128, 256, 512], value=256)
    total, per = corpus(model, rec, device, n_seq, ckpt)
    cols = st.columns(len(rec.layers))
    for col, name in zip(cols, rec.layers):
        with col:
            st.subheader(f"Lớp {name}")
            load = np.array([sum(per[name].get(e, {}).values()) for e in range(E)], dtype=float)
            load /= load.sum()
            fig = go.Figure(go.Bar(x=[f"E{e}" for e in range(E)], y=load * 100,
                                   marker_color=[expert_color(e) for e in range(E)]))
            fig.add_hline(y=100 / E, line_dash="dot", annotation_text=f"chia đều {100 / E:.1f}%")
            fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="% token")
            st.plotly_chart(fig, width="stretch")
            rows = []
            for e in range(E):
                best = top_tokens(total, {e: per[name].get(e, {})}, e, top=8)
                rows.append(f"<tr><td><span style='background:{expert_color(e)};color:white;padding:2px 8px;"
                            f"border-radius:4px'>E{e}</span></td><td>{load[e]:.0%}</td><td>"
                            + " ".join(f"<code>{html.escape(tok.convert_ids_to_tokens(t))}</code>" for t in best)
                            + "</td></tr>")
            st.markdown("<table><tr><th>Chuyên gia</th><th>Tải</th><th>Token đặc trưng</th></tr>"
                        + "".join(rows) + "</table>", unsafe_allow_html=True)
    st.caption("Token đặc trưng: token xuất hiện ≥ 20 lần, xếp theo (số lần tới chuyên gia)² / (tổng số lần). "
               "▁ đánh dấu token bắt đầu một từ. Tải gần mức chia đều cho thấy load-balancing loss có tác dụng.")

# ---------------------------------------------------------------- tab 3
with tab3:
    st.markdown(f"""
**Router** (Switch, top-1): với biểu diễn token $x$, router tính phân phối trên {E} chuyên gia và gửi token tới
đúng một chuyên gia có xác suất cao nhất; đầu ra được nhân với xác suất đó.
""")
    st.latex(r"p_i(x)=\frac{e^{h(x)_i}}{\sum_j e^{h(x)_j}},\quad h(x)=W_r\,x,\qquad y=p_{i^*}(x)\,E_{i^*}(x),\ \ i^*=\arg\max_i p_i(x)")
    st.markdown("**Expert capacity**: mỗi chuyên gia chỉ nhận tối đa $C$ token; token tràn bị drop.")
    st.latex(r"C=\left\lceil \frac{N}{E}\times \text{CF}\right\rceil")
    st.markdown(f"CF = {cfg.capacity_factor} khi huấn luyện, {cfg.eval_capacity_factor} khi đánh giá (như bài báo).  "
                f"**Load-balancing loss** đẩy tải về mức đều:")
    st.latex(r"\mathcal{L}_{aux}=\alpha\,E\sum_{i=1}^{E} f_i\,P_i")
    st.markdown(f"$f_i$: tỉ lệ token gửi tới chuyên gia $i$, $P_i$: xác suất router trung bình cho $i$, "
                f"α = {cfg.aux_loss_coef}. Lớp Switch đặt ở mỗi lớp FFN thứ {cfg.moe_every} "
                f"(encoder: {', '.join(rec.layers)}).")
