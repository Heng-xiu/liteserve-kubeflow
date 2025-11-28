# api_explainable.py
import lightning as L
import time
import torch
import numpy as np
from transformers import AutoModel, AutoTokenizer
import torch.nn.functional as F
import litserve as ls
from litserve import LitAPI, LitServer
from huggingface_hub import hf_hub_download

# NEW: captum for attributions
from captum.attr import LayerIntegratedGradients

# ----------------------------
# BertRegression definition
# ----------------------------
class BertRegression(L.LightningModule):
    def __init__(self, pretrained_model="bert-base-chinese", lr=1e-4, freeze_layers=10, scaler_y=None):
        super().__init__()
        self.save_hyperparameters(ignore=['scaler_y'])
        self.learning_rate = lr

        self.bert = AutoModel.from_pretrained(pretrained_model)

        for layer in self.bert.encoder.layer[:freeze_layers]:
            for param in layer.parameters():
                param.requires_grad = False

        self.regressor = torch.nn.Sequential(
            torch.nn.Linear(self.bert.config.hidden_size, 256),
            torch.nn.GELU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(256, 128),
            torch.nn.GELU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(128, 1)
        )

        if scaler_y is not None:
            self.register_buffer("scaler_y_mean", torch.tensor(scaler_y.mean_))
            self.register_buffer("scaler_y_scale", torch.tensor(scaler_y.scale_))
        else:
            self.register_buffer("scaler_y_mean", torch.tensor(0.))
            self.register_buffer("scaler_y_scale", torch.tensor(1.))

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = outputs.last_hidden_state  # [B, T, H]
        pooled = (last_hidden * attention_mask.unsqueeze(-1)).sum(1) / attention_mask.sum(1, keepdim=True)
        return self.regressor(pooled).squeeze(1)  # standardized z

    # 方便轉回分鐘
    def z_to_minutes(self, z_tensor):
        return z_tensor * self.scaler_y_scale + self.scaler_y_mean


# ----------------------------
# LitServe API
# ----------------------------
class SurgeryTimeAPI(LitAPI):
    FIELD_NAMES = ["麻醉方式", "班別", "weekday", "手術類別", "實際術式合併"]

    # 預設欄位基線（先給合理預設；之後請改成院內統計的眾數/中性值）
    BASELINES = {
        "麻醉方式": "全身麻醉",
        "班別": "白班",
        "weekday": "2",          # 以數字週二（和你的 encode 一致：Sun=0）
        "手術類別": "一般外科",
        "實際術式合併": "[MASK]"  # 術式冗長，用 [MASK] 當中性替代
    }

    def setup(self, device):
        ckpt = hf_hub_download("Heng666/bert-regression", "model.ckpt")
        self.model = BertRegression.load_from_checkpoint(ckpt)
        self.model.to(device).eval()

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-chinese", use_fast=True)

        weekday_labels = ["星期天","星期一","星期二","星期三","星期四","星期五","星期六"]
        self.weekday_str2num = {w:i for i,w in enumerate(weekday_labels)}

        # Captum: 對 embedding 取 Layer Integrated Gradients
        # forward 函式需回傳「標準化空間」的純數值輸出
        def _forward_ids(input_ids, attention_mask):
            return self.model(input_ids=input_ids, attention_mask=attention_mask)

        self._forward_ids = _forward_ids
        self.lig = LayerIntegratedGradients(self._forward_ids, self.model.bert.embeddings)

    # ---- Helpers -------------------------------------------------
    def _build_text(self, body: dict) -> str:
        # 與你原本 encode 一致：weekday 轉數字後拼逗號
        wk = self.weekday_str2num.get(body.get("weekday_str", ""), -1)
        return ",".join([
            body["anesthesia"],
            body["shift"],
            str(wk),
            body["surgery_type"],
            body["operation_text"]
        ])

    def _tokenize_for_model(self, text: str):
        return self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=256,
            return_tensors="pt"
        )

    def _tokenize_with_offsets(self, text: str):
        # 用來做 IG 與 token→欄位聚合
        return self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=256,
            return_tensors="pt",
            return_offsets_mapping=True
        )

    def _predict_minutes(self, text: str) -> float:
        enc = self._tokenize_for_model(text)
        enc = {k: v.to(self.device) for k, v in enc.items() if k != "token_type_ids"}
        with torch.no_grad():
            z = self._forward_ids(enc["input_ids"], enc["attention_mask"])
            mins = self.model.z_to_minutes(z)
        return float(mins.squeeze().item())

    def _weekday_to_text(self, wk_str_or_num: str):
        # 保留數字字串以吻合 encode（"2"）
        return wk_str_or_num

    def _field_spans(self, text: str):
        # 回傳各欄位在原始 text 中的 char span，供 token 聚合
        parts = text.split(',')
        spans, start = [], 0
        for p in parts:
            end = start + len(p)
            spans.append((start, end))
            start = end + 1  # 跳過逗號
        return parts, spans

    def _ig_token_scores(self, text: str):
        enc = self._tokenize_with_offsets(text)
        input_ids = enc["input_ids"].to(self.device)
        attention = enc["attention_mask"].to(self.device)
        offsets = enc["offset_mapping"][0].tolist()

        # baseline：同長度 PAD
        baseline_ids = torch.full_like(input_ids, self.tokenizer.pad_token_id).to(self.device)

        attributions = self.lig.attribute(
            inputs=input_ids,
            baselines=baseline_ids,
            additional_forward_args=(attention,),
            n_steps=32,
            return_convergence_delta=False
        )
        # sum hidden 維度 → token 分數（有號）
        token_scores = attributions.sum(dim=-1)[0].detach().cpu().numpy().tolist()  # (seq_len,)
        return token_scores, offsets, attention[0].detach().cpu().numpy().tolist()

    def _aggregate_to_fields(self, text: str, token_scores, offsets, attention_mask):
        parts, spans = self._field_spans(text)
        signed = [0.0]*len(parts)
        strength = [0.0]*len(parts)
        seq_len = len(token_scores)
        text_len = len(text)

        for i in range(seq_len):
            if i >= len(offsets):
                break
            if attention_mask[i] == 0:
                continue
            s, e = offsets[i]
            if s == 0 and e == 0:
                # special token like [CLS]/[SEP]
                continue
            if s >= text_len or e > text_len:
                continue
            score = float(token_scores[i])
            # 找到 token 落在哪個欄位
            for fi, (fs, fe) in enumerate(spans):
                if s >= fs and e <= fe:
                    signed[fi] += score
                    strength[fi] += abs(score)
                    break

        field_contrib_signed = {self.FIELD_NAMES[i]: signed[i] for i in range(len(parts))}
        field_contrib_strength = {self.FIELD_NAMES[i]: strength[i] for i in range(len(parts))}
        return field_contrib_signed, field_contrib_strength

    def _delta_if_replace_one_field(self, text: str):
        # 只改一個欄位到基線，量測預測差（原 - 替換）
        parts, _ = self._field_spans(text)
        base_pred = self._predict_minutes(text)
        deltas = {}
        for i, fname in enumerate(self.FIELD_NAMES):
            replaced = parts.copy()
            if fname == "weekday":
                replaced[i] = self._weekday_to_text(self.BASELINES[fname])
            else:
                replaced[i] = self.BASELINES[fname]
            new_text = ",".join(replaced)
            new_pred = self._predict_minutes(new_text)
            deltas[fname] = base_pred - new_pred  # >0 表示原值使時間變長
        return base_pred, deltas

    def _mc_dropout_pi90(self, text: str, mc_samples: int):
        # 只開頭部 dropout，BERT 保持 eval 穩定
        self.model.regressor.train()
        preds = []
        with torch.no_grad():
            for _ in range(mc_samples):
                preds.append(self._predict_minutes(text))
        self.model.regressor.eval()
        mu = float(np.mean(preds))
        lo = float(np.percentile(preds, 5))
        hi = float(np.percentile(preds, 95))
        return mu, [lo, hi], preds

    # ---- LitServe required ---------------------------------------
    def decode_request(self, request):
        """
        request 格式：
        {
          "anesthesia": "...",
          "shift": "...",
          "weekday_str": "星期二",
          "surgery_type": "...",
          "operation_text": "...",
          "explain": true,        # optional
          "mc_samples": 50        # optional
        }
        """
        body = request
        text = self._build_text(body)
        enc = self._tokenize_for_model(text)

        # 保留原 encode 給 predict；同時把 text 與控制旗標帶進去
        payload = {k: v.to(self.device) for k, v in enc.items() if k != "token_type_ids"}
        payload["_raw_text"]   = text
        payload["_explain"]    = bool(body.get("explain", False))
        payload["_mc_samples"] = int(body.get("mc_samples", 0))
        self.log("input_body", body)
        return payload

    def predict(self, inputs):
        import time
        t0 = time.perf_counter()
    
        # 取出控制旗標
        text        = inputs.pop("_raw_text")
        explain     = inputs.pop("_explain")
        mc_samples  = inputs.pop("_mc_samples")
    
        # ---- 主預測 ----
        t_fwd0 = time.perf_counter()
        with torch.no_grad():
            z = self.model(**inputs)
            mins = self.model.z_to_minutes(z)
        pred_minutes = float(mins.squeeze().item())
        t_fwd1 = time.perf_counter()
    
        # 僅預測：也回傳 latency
        if not explain:
            total_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "predicted_time_min": round(pred_minutes, 1),
                "latency_ms": round(total_ms, 1)
            }
    
        # ---- 解釋：IG & 欄位聚合 ----
        t_ig0 = time.perf_counter()
        token_scores, offsets, attn = self._ig_token_scores(text)
        field_contrib_signed, field_contrib_strength = self._aggregate_to_fields(
            text, token_scores, offsets, attn
        )
        t_ig1 = time.perf_counter()
    
        # ---- 由強度計算百分比（著力圖資料）----
        strength = field_contrib_strength
        strength_total = sum(strength.values()) or 1.0
        field_strength_pct = [
            {"field": k, "pct": float(v / strength_total * 100.0)}
            for k, v in sorted(strength.items(), key=lambda kv: kv[1], reverse=True)
        ]
        # 取到小數一位
        for d in field_strength_pct:
            d["pct"] = round(d["pct"], 1)
    
        # ---- 只改一欄基線的反事實差值 ----
        t_delta0 = time.perf_counter()
        base_pred, deltas = self._delta_if_replace_one_field(text)
        t_delta1 = time.perf_counter()
    
        # ----（選配）MC Dropout 置信區間 ----
        t_mc0 = time.perf_counter()
        pi90 = None
        if mc_samples and mc_samples > 0:
            mu, pi90, _ = self._mc_dropout_pi90(text, mc_samples)
            pred_minutes = mu  # 用 MC 平均作為主預測
        t_mc1 = time.perf_counter()
    
        # ---- Token 熱度（給前端上色）----
        tokens = self.tokenizer.convert_ids_to_tokens(
            self._tokenize_with_offsets(text)["input_ids"][0].tolist()
        )
        token_heat = []
        for i, (tok, (s, e)) in enumerate(zip(tokens, offsets)):
            if attn[i] == 0 or (s == 0 and e == 0):
                continue
            token_heat.append({
                "token": tok,
                "start": int(s), "end": int(e),
                "score": float(token_scores[i])
            })
    
        # ---- 時間統計 ----
        total_ms   = (time.perf_counter() - t0) * 1000.0
        forward_ms = (t_fwd1  - t_fwd0) * 1000.0
        ig_ms      = (t_ig1   - t_ig0) * 1000.0
        delta_ms   = (t_delta1- t_delta0) * 1000.0
        mc_ms      = (t_mc1   - t_mc0) * 1000.0 if (mc_samples and mc_samples>0) else 0.0
    
        return {
            "predicted_time_min": round(pred_minutes, 1),
            "uncertainty_pi90": pi90,  # 或 None
            "field_contrib_signed_IG": field_contrib_signed,
            "field_contrib_strength_IG": field_contrib_strength,
            "field_strength_pct": field_strength_pct,   # ✅ 著力圖（%）
            "field_contrib_delta_replace_with_baseline": deltas,
            "token_heat": token_heat[:256],
            "raw_text": text,
            "latency_ms": round(total_ms, 1),           # ✅ 總執行時間
            "latency_breakdown_ms": {                   # （Explain 路徑才有）
                "forward": round(forward_ms, 1),
                "integrated_gradients": round(ig_ms, 1),
                "delta_replace_baseline": round(delta_ms, 1),
                "mc_dropout": round(mc_ms, 1)
            }
        }


    def encode_response(self, outputs):
        # outputs 已是 dict
        self.log("output_body", outputs)
        return outputs


# ----------------------------
# Logging
# ----------------------------
class IOLogger(ls.Logger):
    def process(self, key, value):
        print(f"[IOLogger] {key} → {value}", flush=True)

class PredictionTimeLogger(ls.Callback):
    def on_before_predict(self, lit_api):
        self._start_time = time.perf_counter()

    def on_after_predict(self, lit_api):
        elapsed = time.perf_counter() - self._start_time
        lit_api.log("prediction_time", elapsed)


# ----------------------------
# Entrypoint
# ----------------------------
if __name__ == "__main__":
    api = SurgeryTimeAPI()
    io_logger = IOLogger()
    server = LitServer(
        api,
        accelerator='auto',
        devices=1,
        callbacks=[PredictionTimeLogger()],
        loggers=[io_logger],
        model_metadata={"name": "Heng666/bert-regression", "version": "v0.0.2-explain"}
    )
    server.run(port=8080)
