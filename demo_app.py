"""Giao diện web trực quan cho demo định tuyến của Switch Transformer (chạy thuần Python, không cần Streamlit).

    python demo_app.py

Mở trình duyệt tại http://localhost:8501
"""
import glob
import html
import json
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import numpy as np
import torch
from plotly.offline import get_plotlyjs

from demo_router import HERE, RouteRecorder, corpus_counts, load_model, load_t5_tokenizer, route, top_tokens

if hasattr(sys.stdout, "reconfigure"):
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
PRESETS = {
    "Huấn luyện dài 12k bước (Dense vs Switch-8)": ["dense_long", "switch_e8_long"],
    "Scaling số chuyên gia (Dense vs Switch 2..32)": [
        "dense_base", "switch_e2", "switch_e4", "switch_e8", "switch_e16", "switch_e32"
    ],
    "Switch (top-1) vs MoE (top-2) vs Dense lớn": [
        "dense_base", "dense_large", "switch_e16_cf2.0", "moe_e16_cf2.0",
        "switch_e16", "moe_e16_cf1.25", "switch_plus_e16_cf1.0"
    ],
}

_LOCK = threading.Lock()
_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_TOK = None
_MODELS = {}
_CORPUS_CACHE = {}
_RESULTS_CACHE = None
_PLOTLY_JS = None


def _show(piece):
    return piece.replace("▁", " ").strip() or "▁"


def _list_ckpts():
    files = sorted(glob.glob(os.path.join(HERE, "checkpoints", "*.pt")))
    pref = os.path.join(HERE, "checkpoints", "demo_switch8_24k.pt")
    if pref in files:
        files.remove(pref)
        files.insert(0, pref)
    return files


def _get_state(ckpt_path):
    global _TOK
    with _LOCK:
        if _TOK is None:
            _TOK = load_t5_tokenizer()
        if ckpt_path not in _MODELS:
            ck = torch.load(ckpt_path, map_location="cpu")
            model = load_model(ckpt_path, _DEVICE)
            _MODELS[ckpt_path] = {
                "model": model,
                "rec": RouteRecorder(model),
                "step": int(ck["step"]),
                "final_neg_log_perp": float(ck["final_neg_log_perp"]),
            }
        return _MODELS[ckpt_path]


def _load_results():
    global _RESULTS_CACHE
    if _RESULTS_CACHE is None:
        res = {}
        for p in sorted(glob.glob(os.path.join(HERE, "results", "*.json"))):
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            res[d["name"]] = d
        _RESULTS_CACHE = res
    return _RESULTS_CACHE


def _handle_init(ckpt_path):
    ckpts = _list_ckpts()
    if not ckpts:
        return {"error": "Không tìm thấy checkpoint .pt nào trong thư mục checkpoints/"}
    if not ckpt_path or not os.path.exists(ckpt_path):
        ckpt_path = ckpts[0]
    st = _get_state(ckpt_path)
    m = st["model"]
    cfg = m.cfg
    pc = m.param_counts()
    return {
        "ckpts": [{"path": p, "name": os.path.basename(p)} for p in ckpts],
        "ckpt": ckpt_path,
        "E": cfg.num_experts,
        "total_m": round(pc["total"] / 1e6, 1),
        "active_m": round(pc["active_per_token"] / 1e6, 1),
        "step": st["step"],
        "neg_log_perp": round(st["final_neg_log_perp"], 4),
        "capacity_factor": cfg.capacity_factor,
        "eval_capacity_factor": cfg.eval_capacity_factor,
        "aux_loss_coef": cfg.aux_loss_coef,
        "moe_every": cfg.moe_every,
        "layers": st["rec"].layers,
        "palette": PALETTE,
        "examples": EXAMPLES,
    }


def _handle_route(body):
    ckpt_path = body.get("ckpt") or _list_ckpts()[0]
    text = (body.get("text") or "").strip()
    use_ctx = bool(body.get("use_ctx", True))
    st = _get_state(ckpt_path)
    if not text:
        return {"layers": {}, "pieces": [], "B": 0}
    with _LOCK:
        pieces, B = route(text, st["model"], _TOK, st["rec"], _DEVICE, 63 if use_ctx else 0)
        layers = {}
        for name in st["rec"].layers:
            idx, gate, kept, probs = st["rec"].records[name]
            layers[name] = {
                "idx": idx.tolist(),
                "gate": [round(float(x), 4) for x in gate.tolist()],
                "kept": [bool(x) for x in kept.tolist()],
                "probs": [[round(float(v), 4) for v in row] for row in probs.tolist()],
            }
    return {
        "pieces": [_show(p) for p in pieces],
        "raw_pieces": pieces,
        "B": int(B),
        "layers": layers,
    }


def _handle_corpus(body):
    ckpt_path = body.get("ckpt") or _list_ckpts()[0]
    n_seq = int(body.get("n_seq", 256))
    key = (ckpt_path, n_seq)
    if key in _CORPUS_CACHE:
        return _CORPUS_CACHE[key]
    st = _get_state(ckpt_path)
    E = st["model"].cfg.num_experts
    with _LOCK:
        total, per = corpus_counts(st["model"], st["rec"], _DEVICE, n_seq, 128)
    out = {}
    for name in st["rec"].layers:
        counts = [sum(per[name].get(e, {}).values()) for e in range(E)]
        s = max(1, sum(counts))
        pct = [round(c * 100.0 / s, 2) for c in counts]
        top_list = []
        for e in range(E):
            best = top_tokens(total, {e: per[name].get(e, {})}, e, top=8)
            top_list.append([_TOK.convert_ids_to_tokens(t) for t in best])
        out[name] = {"pct": pct, "top": top_list}
    _CORPUS_CACHE[key] = {"layers": out}
    return _CORPUS_CACHE[key]


def _handle_results():
    res = _load_results()
    return {"presets": PRESETS, "results": res}


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<title>Switch Transformer – Router Demo</title>
<script src="/plotly.js"></script>
<style>
  :root { --bg:#f8f9fb; --card:#ffffff; --border:#e5e7eb; --text:#111827; --muted:#6b7280; --accent:#2563eb; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); display:flex; min-height:100vh; }
  aside { width:290px; background:#f1f3f6; border-right:1px solid var(--border); padding:20px 16px; flex-shrink:0; }
  main { flex:1; padding:22px 28px; max-width:1360px; overflow-x:hidden; }
  h1 { margin:0 0 14px; font-size:26px; }
  h2 { margin:14px 0 8px; font-size:18px; }
  h3 { margin:10px 0 6px; font-size:15px; }
  .metrics { display:grid; grid-template-columns:repeat(5,1fr); gap:12px; margin-bottom:16px; }
  .metric { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px 14px; }
  .metric .lbl { font-size:12px; color:var(--muted); }
  .metric .val { font-size:22px; font-weight:700; margin-top:4px; }
  .tabs { display:flex; gap:8px; border-bottom:2px solid var(--border); margin-bottom:16px; }
  .tab { padding:9px 14px; cursor:pointer; border:none; background:none; font-size:14px; font-weight:600; color:var(--muted); border-bottom:2px solid transparent; margin-bottom:-2px; }
  .tab.active { color:var(--accent); border-bottom-color:var(--accent); }
  .panel { display:none; }
  .panel.active { display:block; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; margin-bottom:14px; }
  select, input[type=text] { width:100%; padding:8px 10px; border:1px solid #d1d5db; border-radius:7px; font-size:14px; background:#fff; }
  .row { display:flex; gap:14px; flex-wrap:wrap; align-items:center; }
  .grid2 { display:grid; grid-template-columns:3fr 2fr; gap:14px; }
  .grid2eq { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
  .gridcols { display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:14px; }
  .badge { color:#fff; padding:3px 9px; border-radius:5px; font-size:12px; font-weight:600; display:inline-block; margin:2px; }
  .chip { color:#fff; padding:6px 9px; border-radius:6px; margin:3px; display:inline-block; font-size:16px; }
  .chip.drop { text-decoration:line-through; border:2px dashed #111; }
  .caption { font-size:12.5px; color:var(--muted); margin:6px 0 10px; }
  .pill { padding:5px 11px; border:1px solid #d1d5db; border-radius:16px; background:#fff; cursor:pointer; font-size:13px; }
  .pill.active { background:var(--accent); color:#fff; border-color:var(--accent); }
  table { width:100%; border-collapse:collapse; font-size:13px; margin-top:8px; }
  th, td { border-bottom:1px solid var(--border); padding:6px 8px; text-align:left; }
  th { background:#f9fafb; font-weight:600; }
  code { background:#f3f4f6; padding:1px 5px; border-radius:4px; font-size:12px; }
  .formula { background:#f9fafb; border-left:3px solid var(--accent); padding:10px 14px; margin:8px 0; font-family:Consolas,monospace; font-size:14px; }
</style>
</head>
<body>
<aside>
  <h2>Cấu hình</h2>
  <label style="font-size:13px;font-weight:600">Checkpoint</label>
  <select id="ckptSel" style="margin:6px 0 12px"></select>
  <label style="display:flex;gap:8px;align-items:flex-start;font-size:13px;cursor:pointer;margin-bottom:14px">
    <input type="checkbox" id="useCtx" checked style="margin-top:3px">
    <span>Ghép câu vào batch 64 chuỗi như lúc huấn luyện</span>
  </label>
  <div style="font-size:13px;font-weight:600;margin-bottom:6px">Chú thích chuyên gia</div>
  <div id="legend"></div>
</aside>

<main>
  <h1>Switch Transformer: mỗi token đi tới chuyên gia nào?</h1>
  <div class="metrics">
    <div class="metric"><div class="lbl">Số chuyên gia</div><div class="val" id="mE">-</div></div>
    <div class="metric"><div class="lbl">Tham số tổng</div><div class="val" id="mTotal">-</div></div>
    <div class="metric"><div class="lbl">Tham số dùng / token</div><div class="val" id="mActive">-</div></div>
    <div class="metric"><div class="lbl">Số bước huấn luyện</div><div class="val" id="mStep">-</div></div>
    <div class="metric"><div class="lbl">Chất lượng (neg log perp)</div><div class="val" id="mQuality">-</div></div>
  </div>

  <div class="tabs">
    <button class="tab active" data-tab="t1">🔤 Định tuyến một câu</button>
    <button class="tab" data-tab="t2">📊 Thống kê trên C4</button>
    <button class="tab" data-tab="t3">📐 Cơ chế</button>
    <button class="tab" data-tab="t4">📈 Hiệu quả &amp; So sánh</button>
  </div>

  <div id="t1" class="panel active">
    <div class="card">
      <div class="row" id="exPills" style="margin-bottom:10px"></div>
      <input type="text" id="textInp" placeholder="Nhập câu tiếng Anh...">
      <div class="caption" id="routeCap"></div>
      <div id="chipsBox"></div>
      <div style="margin-top:12px;max-width:260px">
        <label style="font-size:13px;font-weight:600">Lớp Switch để xem chi tiết</label>
        <select id="layerSel" style="margin-top:4px"></select>
      </div>
    </div>
    <div class="grid2">
      <div class="card"><h3>Luồng token → chuyên gia</h3><div id="sankeyPlot"></div></div>
      <div class="card"><h3>Số token mỗi chuyên gia nhận</h3><div id="barPlot"></div></div>
    </div>
    <div class="card">
      <h3>Xác suất router p(chuyên gia | token)</h3>
      <div id="heatPlot"></div>
      <div class="caption" id="heatCap"></div>
    </div>
  </div>

  <div id="t2" class="panel">
    <div class="card">
      <div class="row">
        <label style="font-size:13px;font-weight:600">Số đoạn C4 validation (mỗi đoạn 128 token):</label>
        <select id="nSeqSel" style="width:120px">
          <option value="64">64</option>
          <option value="128">128</option>
          <option value="256" selected>256</option>
          <option value="512">512</option>
        </select>
        <span id="corpusStatus" class="caption" style="margin:0"></span>
      </div>
    </div>
    <div class="gridcols" id="corpusCols"></div>
    <div class="caption">Token đặc trưng: token xuất hiện ≥ 20 lần, xếp theo (số lần tới chuyên gia)² / (tổng số lần). ▁ đánh dấu đầu từ. Tải gần mức chia đều cho thấy load-balancing loss có tác dụng.</div>
  </div>

  <div id="t3" class="panel">
    <div class="card" id="mechBox"></div>
  </div>

  <div id="t4" class="panel">
    <div class="card"><div class="row" id="presetPills"></div></div>
    <div class="grid2eq">
      <div class="card"><div id="curveStep"></div></div>
      <div class="card"><div id="curveTime"></div></div>
    </div>
    <div class="grid2eq">
      <div class="card"><div id="paramBar"></div></div>
      <div class="card"><div id="speedBar"></div></div>
    </div>
    <div class="card"><h3>Bảng so sánh chi tiết</h3><div id="resTable"></div></div>
  </div>
</main>

<script>
let STATE = null, ROUTE = null, RES = null, CORPUS_LOADED = false;
const $ = id => document.getElementById(id);
const post = (url, data) => fetch(url, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(data)}).then(r=>r.json());
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const color = e => STATE.palette[e % STATE.palette.length];

document.querySelectorAll(".tab").forEach(b => b.onclick = () => {
  document.querySelectorAll(".tab,.panel").forEach(x => x.classList.remove("active"));
  b.classList.add("active"); $(b.dataset.tab).classList.add("active");
  if (b.dataset.tab === "t2" && !CORPUS_LOADED) loadCorpus();
  if (b.dataset.tab === "t4" && !RES) loadResults();
  setTimeout(() => window.dispatchEvent(new Event("resize")), 60);
});

async function init(ckpt) {
  STATE = await post("/api/init", {ckpt});
  const sel = $("ckptSel");
  sel.innerHTML = STATE.ckpts.map(c => `<option value="${esc(c.path)}" ${c.path===STATE.ckpt?"selected":""}>${esc(c.name)}</option>`).join("");
  $("mE").textContent = STATE.E;
  $("mTotal").textContent = STATE.total_m + "M";
  $("mActive").textContent = STATE.active_m + "M";
  $("mStep").textContent = STATE.step.toLocaleString();
  $("mQuality").textContent = STATE.neg_log_perp.toFixed(3);
  $("legend").innerHTML = Array.from({length:STATE.E}, (_,e) =>
    `<span class="badge" style="background:${color(e)}">E${e}</span>`).join(" ");

  const exKeys = Object.keys(STATE.examples);
  $("exPills").innerHTML = exKeys.map((k,i) => `<button class="pill ${i===0?"active":""}" data-k="${esc(k)}">${esc(k)}</button>`).join("");
  if (!$("textInp").value) $("textInp").value = STATE.examples[exKeys[0]];
  document.querySelectorAll("#exPills .pill").forEach(p => p.onclick = () => {
    document.querySelectorAll("#exPills .pill").forEach(x => x.classList.remove("active"));
    p.classList.add("active"); $("textInp").value = STATE.examples[p.dataset.k]; runRoute();
  });

  $("layerSel").innerHTML = STATE.layers.map((l,i) => `<option value="${l}" ${i===STATE.layers.length-1?"selected":""}>${l}</option>`).join("");
  $("mechBox").innerHTML = `
    <p><b>Router (Switch, top-1)</b>: với biểu diễn token <code>x</code>, router tính phân phối softmax trên ${STATE.E} chuyên gia và gửi token tới đúng 1 chuyên gia có xác suất cao nhất.</p>
    <div class="formula">p_i(x) = exp(h(x)_i) / sum_j exp(h(x)_j), &nbsp; h(x) = W_r · x, &nbsp; y = p_{i*}(x) · E_{i*}(x), &nbsp; i* = argmax_i p_i(x)</div>
    <p><b>Expert capacity</b>: mỗi chuyên gia chỉ nhận tối đa <code>C</code> token; token tràn bị drop (đi thẳng qua kết nối residual).</p>
    <div class="formula">C = ceil( (N / E) × CF ) &nbsp;&nbsp; (CF = ${STATE.capacity_factor} khi huấn luyện, ${STATE.eval_capacity_factor} khi đánh giá)</div>
    <p><b>Load-balancing loss</b> đẩy tải về mức đều giữa các chuyên gia (α = ${STATE.aux_loss_coef}, đặt ở mỗi lớp FFN thứ ${STATE.moe_every}: ${STATE.layers.join(", ")}):</p>
    <div class="formula">L_aux = α · E · sum_{i=1..E} (f_i · P_i)</div>`;

  CORPUS_LOADED = false;
  await runRoute();
  if ($("t2").classList.contains("active")) loadCorpus();
}

async function runRoute() {
  const text = $("textInp").value.trim();
  if (!text) return;
  ROUTE = await post("/api/route", {ckpt: STATE.ckpt, text, use_ctx: $("useCtx").checked});
  const L = ROUTE.pieces.length, E = STATE.E;
  $("routeCap").textContent = `Encoder chạy trên batch ${ROUTE.B} chuỗi × ${L} token. Router chọn top-1. Độ đậm ô = xác suất router; ô gạch ngang = bị drop.`;
  $("chipsBox").innerHTML = STATE.layers.map(name => {
    const d = ROUTE.layers[name];
    const chips = ROUTE.pieces.map((p,i) => {
      const e = d.idx[i], g = d.gate[i], k = d.kept[i];
      const alpha = (0.55 + 0.45 * Math.min(1, Math.max(0, (g - 1/E) / 0.25))).toFixed(2);
      return `<span class="chip ${k?"":"drop"}" style="background:${color(e)};opacity:${alpha}" title="E${e}, p=${g.toFixed(2)}">${esc(p)}<sub style="font-size:11px"> E${e}</sub></span>`;
    }).join("");
    return `<div style="margin:6px 0"><b style="display:inline-block;width:54px">${name}</b>${chips}</div>`;
  }).join("");
  drawLayer();
}

function drawLayer() {
  if (!ROUTE || !ROUTE.pieces.length) return;
  const layer = $("layerSel").value, d = ROUTE.layers[layer], E = STATE.E, L = ROUTE.pieces.length;
  const labels = ROUTE.pieces.map((p,i) => `${i}:${p}`);

  Plotly.newPlot("sankeyPlot", [{
    type:"sankey", arrangement:"snap",
    node:{label:labels.concat(Array.from({length:E},(_,e)=>`E${e}`)), pad:8, thickness:14,
          color:Array(L).fill("#bbbbbb").concat(Array.from({length:E},(_,e)=>color(e)))},
    link:{source:Array.from({length:L},(_,i)=>i), target:d.idx.map(e=>L+e), value:Array(L).fill(1),
          color:d.idx.map((e,i)=>color(e)+(d.kept[i]?"80":"25")),
          customdata:d.gate.map((g,i)=>`p=${g.toFixed(2)}${d.kept[i]?"":" (drop)"}`),
          hovertemplate:"%{source.label} → %{target.label}<br>%{customdata}<extra></extra>"}
  }], {height:Math.max(340, 26*L), margin:{l:10,r:10,t:10,b:10}}, {responsive:true});

  const cnt = Array(E).fill(0); d.idx.forEach(e => cnt[e]++);
  Plotly.newPlot("barPlot", [{
    type:"bar", x:Array.from({length:E},(_,e)=>`E${e}`), y:cnt,
    marker:{color:Array.from({length:E},(_,e)=>color(e))}
  }], {height:320, margin:{l:40,r:10,t:10,b:30}, yaxis:{title:"số token"},
       shapes:[{type:"line", x0:-0.5, x1:E-0.5, y0:L/E, y1:L/E, line:{dash:"dot", width:1.5}}]}, {responsive:true});

  const z = Array.from({length:E}, (_,e) => d.probs.map(row => row[e]));
  const zmax = Math.max(0.3, ...z.flat());
  Plotly.newPlot("heatPlot", [
    {type:"heatmap", z, x:labels, y:Array.from({length:E},(_,e)=>`E${e}`), colorscale:"Viridis", zmin:0, zmax,
     hovertemplate:"%{x} → %{y}: %{z:.3f}<extra></extra>"},
    {type:"scatter", x:labels, y:d.idx.map(e=>`E${e}`), mode:"markers",
     marker:{symbol:"x", color:"white", size:10}, hoverinfo:"skip"}
  ], {height:330, margin:{l:45,r:10,t:10,b:45}, showlegend:false}, {responsive:true});

  const meanG = d.gate.reduce((a,b)=>a+b,0) / L;
  $("heatCap").textContent = `Dấu × = chuyên gia được chọn. Ngẫu nhiên ≈ 1/${E} = ${(1/E).toFixed(3)}; xác suất trung bình của câu này: ${meanG.toFixed(3)}.`;
}

async function loadCorpus() {
  $("corpusStatus").textContent = "Đang chạy encoder trên tập validation C4…";
  const data = await post("/api/corpus", {ckpt: STATE.ckpt, n_seq: parseInt($("nSeqSel").value)});
  $("corpusStatus").textContent = "Xong.";
  CORPUS_LOADED = true;
  const E = STATE.E;
  $("corpusCols").innerHTML = STATE.layers.map(name => {
    const ld = data.layers[name];
    const rows = ld.top.map((toks,e) =>
      `<tr><td><span class="badge" style="background:${color(e)}">E${e}</span></td><td>${ld.pct[e].toFixed(1)}%</td><td>`
      + toks.map(t=>`<code>${esc(t)}</code>`).join(" ") + `</td></tr>`).join("");
    return `<div class="card"><h3>Lớp ${name}</h3><div id="cplot_${name}"></div>
      <table><tr><th>Chuyên gia</th><th>Tải</th><th>Token đặc trưng</th></tr>${rows}</table></div>`;
  }).join("");
  STATE.layers.forEach(name => {
    const ld = data.layers[name];
    Plotly.newPlot("cplot_"+name, [{
      type:"bar", x:Array.from({length:E},(_,e)=>`E${e}`), y:ld.pct,
      marker:{color:Array.from({length:E},(_,e)=>color(e))}
    }], {height:260, margin:{l:40,r:10,t:10,b:30}, yaxis:{title:"% token"},
         shapes:[{type:"line", x0:-0.5, x1:E-0.5, y0:100/E, y1:100/E, line:{dash:"dot", width:1.5}}]}, {responsive:true});
  });
}

async function loadResults() {
  RES = await fetch("/api/results").then(r=>r.json());
  const keys = Object.keys(RES.presets);
  $("presetPills").innerHTML = keys.map((k,i) => `<button class="pill ${i===0?"active":""}" data-k="${esc(k)}">${esc(k)}</button>`).join("");
  document.querySelectorAll("#presetPills .pill").forEach(p => p.onclick = () => {
    document.querySelectorAll("#presetPills .pill").forEach(x => x.classList.remove("active"));
    p.classList.add("active"); drawResults(p.dataset.k);
  });
  drawResults(keys[0]);
}

function drawResults(preset) {
  const names = RES.presets[preset].filter(n => n in RES.results);
  const r = RES.results;
  [["curveStep","step","Bước huấn luyện"],["curveTime","time_s","Thời gian (giây)"]].forEach(([el,xk,xl]) => {
    Plotly.newPlot(el, names.map(n => ({
      type:"scatter", mode:"lines+markers", name:n,
      x:r[n].curve.map(pt=>pt[xk]), y:r[n].curve.map(pt=>pt.neg_log_perp)
    })), {height:340, margin:{l:50,r:10,t:36,b:40}, title:`Chất lượng (neg log perp ↑) theo ${xl.toLowerCase()}`,
          xaxis:{title:xl}, yaxis:{title:"neg log perp"}}, {responsive:true});
  });
  Plotly.newPlot("paramBar", [
    {type:"bar", name:"Tổng tham số (M)", x:names, y:names.map(n=>r[n].params.total/1e6)},
    {type:"bar", name:"Kích hoạt / token (M)", x:names, y:names.map(n=>r[n].params.active_per_token/1e6)}
  ], {barmode:"group", height:310, margin:{l:50,r:10,t:36,b:60}, title:"Dung lượng mô hình vs chi phí mỗi token", yaxis:{title:"Triệu tham số"}}, {responsive:true});

  Plotly.newPlot("speedBar", [{
    type:"bar", x:names, y:names.map(n=>r[n].examples_per_s),
    text:names.map(n=>r[n].examples_per_s.toFixed(0)), textposition:"auto"
  }], {height:310, margin:{l:50,r:10,t:36,b:60}, title:"Tốc độ huấn luyện (examples/s ↑)", yaxis:{title:"ex/s"}}, {responsive:true});

  const rows = names.map(n => `<tr>
    <td><b>${esc(n)}</b></td>
    <td>${(r[n].params.total/1e6).toFixed(1)}</td>
    <td>${(r[n].params.active_per_token/1e6).toFixed(1)}</td>
    <td>${r[n].final_neg_log_perp.toFixed(4)}</td>
    <td>${r[n].examples_per_s.toFixed(1)}</td>
    <td>${r[n].train_time_s.toFixed(1)}</td>
    <td>${r[n].peak_mem_gb.toFixed(2)}</td>
  </tr>`).join("");
  $("resTable").innerHTML = `<table><tr><th>Mô hình</th><th>Tổng (M)</th><th>Active/token (M)</th><th>NegLogPerp (↑)</th><th>Tốc độ (ex/s ↑)</th><th>Thời gian (s)</th><th>VRAM (GB)</th></tr>${rows}</table>`;
}

$("ckptSel").onchange = () => init($("ckptSel").value);
$("useCtx").onchange = runRoute;
$("layerSel").onchange = drawLayer;
$("textInp").addEventListener("input", () => { clearTimeout(window._tm); window._tm = setTimeout(runRoute, 220); });
$("nSeqSel").onchange = loadCorpus;

init("");
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code, ctype, data):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        global _PLOTLY_JS
        path = urlparse(self.path).path
        if path == "/":
            self._send(200, "text/html; charset=utf-8", HTML_PAGE.encode("utf-8"))
        elif path == "/plotly.js":
            if _PLOTLY_JS is None:
                _PLOTLY_JS = get_plotlyjs().encode("utf-8")
            self._send(200, "application/javascript; charset=utf-8", _PLOTLY_JS)
        elif path == "/api/results":
            self._send(200, "application/json; charset=utf-8", json.dumps(_handle_results()).encode("utf-8"))
        else:
            self._send(404, "text/plain", b"Not found")

    def do_POST(self):
        path = urlparse(self.path).path
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        if path == "/api/init":
            res = _handle_init(body.get("ckpt"))
        elif path == "/api/route":
            res = _handle_route(body)
        elif path == "/api/corpus":
            res = _handle_corpus(body)
        else:
            self._send(404, "text/plain", b"Not found"); return
        self._send(200, "application/json; charset=utf-8", json.dumps(res).encode("utf-8"))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8501))
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://localhost:{port}"
    print(f"Switch Transformer Demo đang chạy tại {url} (Ctrl+C để dừng)")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng server.")
