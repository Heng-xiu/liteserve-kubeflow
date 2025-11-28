# 📘 BERT Regression Surgery Time API

一個使用 **BERT 中文模型（bert-base-chinese）** + **PyTorch Lightning** + **LitServe** 建立的「手術耗時預測 API 服務」。
此模型會根據麻醉方式、班別、星期、手術種類、手術描述等文字特徵，輸出預估手術時間（分鐘）。

---

## 🧠 專案簡介

本專案提供：

* ✔️ **BERT Regression 模型**（凍結部分 encoder layers）
* ✔️ **LitServe API Server**（支援高效 inference）
* ✔️ **Hugging Face Hub 自動下載 checkpoint**
* ✔️ **標準化反轉（scaler_y）支援**
* ✔️ **Docker 部署**（提供 Dockerfile）

模型會將輸入欄位組合成一句文字，送進 BERT，再透過 Regression Head 預測標準化後的數值，最後反轉為原始單位（分鐘）。

---

## 📂 專案架構

```bash
.
├─ surgery_api.py        # 主 API server 程式碼
├─ model.py              # BertRegression 類別定義（如分離）
├─ requirements.txt
├─ Dockerfile
└─ README.md
```

---

## 🚀 功能特色

### 🔍 1. BERT Regression（凍結前 N 層）

* 使用 `bert-base-chinese`
* 預設凍結前 10 層 encoder，加速訓練與推論
* Regression head：Linear → GELU → Dropout → Linear → GELU → Dropout → Linear(1)

### 🔧 2. 自動標準化還原

模型內建：

```python
pred_orig = pred_std * scaler_y_scale + scaler_y_mean
```

可直接取得原始預估值。

### 🖥 3. LitServe API Server

支援：

* 低 latency 推論
* callback + logger
* 自動記錄 input/output
* 自動記錄推論耗時

### ☁️ 4. Hugging Face Hub Checkpoint 自動下載

```python
ckpt = hf_hub_download("Heng666/bert-regression", "model.ckpt")
```

---

## 📦 安裝與執行

### 1️⃣ 安裝依賴

```bash
pip install -r requirements.txt
```

LitServe:

```bash
pip install litserve==0.2.7
```

---

### 2️⃣ 啟動 API Server

```bash
python surgery_api.py --port 8080
```

啟動後 server 會監聽：

```
http://localhost:8080
```

---

## 🧪 API 使用方式

### 🔹 Request Format（JSON）

```json
{
  "anesthesia": "全身麻醉",
  "shift": "上午",
  "weekday_str": "星期三",
  "surgery_type": "腹腔鏡",
  "operation_text": "膽囊切除手術"
}
```

### 🔹 Response Format

```json
{
  "predicted_time_min": 85.3
}
```

---

## 🧰 使用範例（curl）

```bash
curl -X POST "http://localhost:8080/predict" \
  -H "Content-Type: application/json" \
  -d '{
        "anesthesia":"全身麻醉",
        "shift":"上午",
        "weekday_str":"星期三",
        "surgery_type":"腹腔鏡",
        "operation_text":"膽囊切除手術"
      }'
```

---

## 🐳 Docker 部署

### 建置 Image

```bash
docker build -t surgery-time-api .
```

### 執行 Container

```bash
docker run -p 8080:8080 surgery-time-api
```

---

## 🏗 技術細節（Technical Details）

### 🔸 Pooled Output 計算方式（避免 CLS token 偏差）

```python
pooled_output = (last_hidden * attention_mask.unsqueeze(-1)).sum(1) / attention_mask.sum(1, keepdim=True)
```

使用 Attention Mask 做 weighted mean pooling，較適合 regression 任務。

---

### 🔸 API Workflow

1. **decode_request**：將欄位組合成一句文字並 tokenizer
2. **predict**：模型推論並將標準化值還原
3. **encode_response**：輸出 JSON
4. **logger/callback**：記錄 request、response、推論時間

---

## 🗂 Model Metadata

```json
{
  "name": "Heng666/bert-regression",
  "version": "v0.0.1",
  "description": "A BERT-based regression model for predicting surgery time.",
  "uploadDate": "2025-07-06"
}
```

---

## 🙋 FAQ

### ❓ Q：我想換模型，例如 RoBERTa，可以嗎？

可以，只要改：

```python
pretrained_model="hfl/chinese-roberta-wwm-ext"
```

### ❓ Q：想讓 API 支援 GPU？

只要把：

```python
accelerator="cpu"
```

改成：

```python
accelerator="cuda"
```

即可。

### ❓ Q：可不可以把 regression head 改成更深？

可以自由調整：

```python
self.regressor = torch.nn.Sequential(...)
```
