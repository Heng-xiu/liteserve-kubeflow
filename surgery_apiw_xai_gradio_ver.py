# app.py — 手術時間預測＋解釋（Gradio 版）
# 依賴：pip install gradio plotly pandas pyarrow requests numpy

import os, html, requests, numpy as np, pandas as pd
import gradio as gr
import plotly.graph_objects as go

# ============ 參數 ============
API_URL = os.getenv("SURGERY_API_URL", "http://localhost:8080/predict")
PARQUET_PATH = os.getenv("SURGERY_DATA_PARQUET", "../UVA_pytorch_lighting/data_processed_20250708_025601_v1_with_bert_base_chinese_embedding.parquet")

# ============ 資料：載入類別選單 ============
try:
    df_loaded = pd.read_parquet(PARQUET_PATH)
    category_dict = {
        "手術類別_clean": sorted([x for x in df_loaded["手術類別_clean"].dropna().unique().tolist()]),
        "麻醉方式_clean": sorted([x for x in df_loaded["麻醉方式_clean"].dropna().unique().tolist()]),
        "班別":           sorted([x for x in df_loaded["班別"].dropna().unique().tolist()]),
        "weekday":        sorted([x for x in df_loaded["weekday"].dropna().unique().tolist()]),
    }
except Exception as e:
    # 若檔案讀取失敗，給最小選單不阻塞 Demo
    print(f"[WARN] 無法讀取 parquet：{e}")
    category_dict = {
        "手術類別_clean": ["一般外科", "骨科", "婦產科"],
        "麻醉方式_clean": ["全身麻醉", "局部麻醉", "脊椎麻醉"],
        "班別": ["白班", "日班", "小夜", "大夜"],
        "weekday": ["星期一","星期二","星期三","星期四","星期五","星期六","星期天"],
    }

weekday_labels = ["星期天","星期一","星期二","星期三","星期四","星期五","星期六"]  # 與後端一致

# ============ 視覺化小工具 ============
def _token_color(score: float) -> str:
    s = np.tanh(score * 1.5)             # 平滑到 [-1,1]
    a = min(0.9, float(abs(s)))          # 透明度
    return f"rgba(255,0,0,{a:.2f})" if s >= 0 else f"rgba(0,0,255,{a:.2f})"

def render_heat_html(raw_text: str, token_heat: list[dict]) -> str:
    """
    將 raw_text 依 token_heat 的 start/end/score 上底色（紅=拉長，藍=縮短）
    token_heat: [{"token": "...", "start": int, "end": int, "score": float}, ...]
    """
    # 先把每個字元包成 <span>
    spans = [f"<span>{html.escape(ch)}</span>" for ch in raw_text]
    # 依 token 範圍上色
    for th in sorted(token_heat, key=lambda x: x["start"]):
        s, e = int(th["start"]), int(th["end"])
        if e <= s or s < 0 or e > len(spans): 
            continue
        color = _token_color(float(th["score"]))
        for i in range(s, e):
            spans[i] = spans[i].replace("<span", f"<span style='background:{color}'", 1)
    return f"<div style='font-size:16px;line-height:2'>{''.join(spans)}</div>"

def draw_strength_bar(strength_pct: list[dict]) -> go.Figure:
    """
    strength_pct: [{"field": str, "pct": float}, ...] 已排序（大→小）更好看
    """
    if not strength_pct:
        return go.Figure()
    fields = [d["field"] for d in strength_pct]
    values = [float(d["pct"]) for d in strength_pct]
    fig = go.Figure(go.Bar(x=values, y=fields, orientation="h"))
    fig.update_layout(height=260, margin=dict(l=100, r=30, t=30, b=30),
                      xaxis_title="模型著力（%）", yaxis_title="")
    fig.update_xaxes(range=[0, max(100, max(values)+5)])
    return fig

def draw_waterfall(waterfall_data: list[dict]) -> go.Figure:
    """
    waterfall_data: [{"field": str, "delta_min": float, "direction": "up|down|flat"}, ...]
    以 0 為基準；右正（拉長），左負（縮短）
    """
    if not waterfall_data:
        return go.Figure()
    fields = [d["field"] for d in waterfall_data]
    deltas = [float(d["delta_min"]) for d in waterfall_data]
    colors = ["#d62728" if v>0 else "#1f77b4" if v<0 else "#7f7f7f" for v in deltas]
    labels = [f"{v:+.1f}m" for v in deltas]
    fig = go.Figure(go.Bar(
        x=deltas, y=fields, orientation="h",
        marker_color=colors,
        text=labels, textposition=["outside" if v>=0 else "outside" for v in deltas]
    ))
    fig.add_vline(x=0, line_dash="dash", opacity=0.5)
    fig.update_layout(height=300, margin=dict(l=110, r=30, t=30, b=40),
                      xaxis_title="只換該欄到基線的變化（分鐘；右=拉長、左=縮短）", yaxis_title="")
    return fig

def ensure_strength_pct(resp: dict) -> list[dict]:
    if "field_strength_pct" in resp and resp["field_strength_pct"]:
        return resp["field_strength_pct"]
    strength = resp.get("field_contrib_strength_IG", {})
    tot = float(sum(strength.values())) or 1.0
    arr = [{"field": k, "pct": float(v/tot*100.0)} for k, v in strength.items()]
    # 由大到小排序
    arr.sort(key=lambda d: d["pct"], reverse=True)
    # 取到小數一位
    for d in arr: d["pct"] = round(d["pct"], 1)
    return arr

def ensure_waterfall(resp: dict) -> list[dict]:
    if "waterfall_data" in resp and resp["waterfall_data"]:
        return resp["waterfall_data"]
    deltas = resp.get("field_contrib_delta_replace_with_baseline", {})
    arr = [{"field": k, "delta_min": float(v),
            "direction": "up" if v>0 else "down" if v<0 else "flat"}
           for k, v in deltas.items()]
    # 依影響絕對值排序，易讀
    arr.sort(key=lambda d: abs(d["delta_min"]), reverse=True)
    return arr

# ============ 後端呼叫 ============
def call_api(anesthesia: str, shift: str, weekday: str, surgery_type: str, operation_text: str) -> dict:
    body = {
        "anesthesia": anesthesia,
        "shift": shift,
        "weekday_str": weekday,     # 後端已支援 "星期X" 文字
        "surgery_type": surgery_type,
        "operation_text": operation_text,
        "explain": True
    }
    r = requests.post(API_URL, json=body, timeout=60)
    r.raise_for_status()
    return r.json()

# ============ Gradio 業務函式 ============
def explain(anesthesia, shift, weekday, surgery_type, operation_text):
    try:
        resp = call_api(anesthesia, shift, weekday, surgery_type, operation_text)
    except Exception as e:
        return (f"❌ 呼叫 API 失敗：{e}", None, None, "<div style='color:#c00'>無法取得結果</div>", None, None)

    # 組 header
    pred = resp.get("predicted_time_min", None)
    latency = resp.get("latency_ms", None)
    header = "—"
    if pred is not None:
        header = f"**預測時間：{float(pred):.1f} 分鐘**"
    if latency is not None:
        header += f"　|　運算時間：{float(latency):.1f} ms"

    # 著力圖（%）
    strength_pct = ensure_strength_pct(resp)
    fig_strength = draw_strength_bar(strength_pct)

    # 瀑布圖（分鐘）
    waterfall = ensure_waterfall(resp)
    fig_waterfall = draw_waterfall(waterfall)

    # 文字熱度
    raw_text = resp.get("raw_text", "")
    token_heat = resp.get("token_heat", [])
    heat_html = render_heat_html(raw_text, token_heat)

    # 明細表（可選）：列出瀑布數值與 IG 強度%
    df_wf = pd.DataFrame(waterfall)
    df_strength = pd.DataFrame(strength_pct)

    return header, fig_strength, fig_waterfall, heat_html, df_wf, df_strength

# ============ Gradio 介面 ============
examples = [
    ["EPI", "小夜", "星期一", "急診刀_Urgent", "有妊娠併發症之剖腹產術"],
    ["Local(不照會麻醉科)", "白班", "星期三", "常規刀", "玻璃體內注射"],
    ["ETGA with oral endo", "大夜", "星期五", "急診刀_Emergency", "股骨幹骨折開放性復位術,鼻骨骨折閉鎖復位術"],
]

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("## 「醫院排程小幫手」：即時手術時間預測＋可解釋性（BERT 回歸）")

    with gr.Row():
        anesthesia = gr.Dropdown(choices=category_dict["麻醉方式_clean"], label="麻醉方式", value=category_dict["麻醉方式_clean"][0] if category_dict["麻醉方式_clean"] else None)
        shift = gr.Dropdown(choices=category_dict["班別"], label="班別", value=category_dict["班別"][0] if category_dict["班別"] else None)
        weekday = gr.Dropdown(choices=weekday_labels, label="星期幾", value="星期二")
    with gr.Row():
        surgery_type = gr.Dropdown(choices=category_dict["手術類別_clean"], label="手術類別", value=category_dict["手術類別_clean"][0] if category_dict["手術類別_clean"] else None)
        operation_text = gr.Textbox(lines=1, placeholder="以逗號分隔術式名稱，例如：腹腔鏡膽囊切除術", label="預定術式合併", value="腹腔鏡膽囊切除術")

    btn = gr.Button("送出並解釋", variant="primary")
    out_header = gr.Markdown()
    with gr.Row():
        out_strength = gr.Plot(label="模型著力（%）")
        out_waterfall = gr.Plot(label="只換該欄到基線的變化（分鐘）")
    out_heat = gr.HTML(label="術式文字熱度")
    with gr.Row():
        out_wf_tbl = gr.Dataframe(label="反事實（瀑布資料）", interactive=False)
        out_strength_tbl = gr.Dataframe(label="著力（%）表", interactive=False)

    btn.click(explain, [anesthesia, shift, weekday, surgery_type, operation_text],
              [out_header, out_strength, out_waterfall, out_heat, out_wf_tbl, out_strength_tbl])

    gr.Examples(
        examples=examples,
        inputs=[anesthesia, shift, weekday, surgery_type, operation_text],
        label="範例"
    )

if __name__ == "__main__":
    demo.launch(share=True)
