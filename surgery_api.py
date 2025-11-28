import lightning as L
import time
import torch
from transformers import AutoModel, AutoTokenizer
import torch.nn.functional as F
import litserve as ls
from litserve import LitAPI, LitServer
from huggingface_hub import hf_hub_download

# BertRegression definition
class BertRegression(L.LightningModule):
    def __init__(self, pretrained_model="bert-base-chinese", lr=1e-4, freeze_layers=10, scaler_y=None):
        super().__init__()
        self.save_hyperparameters(ignore=['scaler_y'])
        self.learning_rate = lr
        
        self.bert = AutoModel.from_pretrained(pretrained_model)

        # 凍結前 N 層
        for layer in self.bert.encoder.layer[:freeze_layers]:
            for param in layer.parameters():
                param.requires_grad = False
        
        # Regression head
        self.regressor = torch.nn.Sequential(
            torch.nn.Linear(self.bert.config.hidden_size, 256),
            torch.nn.GELU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(256, 128),
            torch.nn.GELU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(128, 1)
        )

        # 保存 scaler_y 參數 (mean, scale)
        if scaler_y is not None:
            self.register_buffer("scaler_y_mean", torch.tensor(scaler_y.mean_))
            self.register_buffer("scaler_y_scale", torch.tensor(scaler_y.scale_))
        else:
            self.register_buffer("scaler_y_mean", torch.tensor(0.))
            self.register_buffer("scaler_y_scale", torch.tensor(1.))

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = outputs.last_hidden_state
        pooled_output = (last_hidden * attention_mask.unsqueeze(-1)).sum(1) / attention_mask.sum(1, keepdim=True)
        return self.regressor(pooled_output).squeeze(1)

# LitServe API
class SurgeryTimeAPI(LitAPI):
    def setup(self, device):
        ckpt = hf_hub_download("Heng666/bert-regression", "model.ckpt")
        
        self.model = BertRegression.load_from_checkpoint(ckpt)
        
        self.model.to(device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-chinese")
        weekday_labels = ["星期天","星期一","星期二","星期三","星期四","星期五","星期六"]
        self.weekday_str2num = {w:i for i,w in enumerate(weekday_labels)}

    def decode_request(self, request):
        # request is already parsed as a dict
        body = request
        wk = self.weekday_str2num.get(body["weekday_str"], -1)
        text = ",".join([
            body["anesthesia"], body["shift"], str(wk),
            body["surgery_type"], body["operation_text"]
        ])
        enc = self.tokenizer(
            text, truncation=True, padding="max_length",
            max_length=256, return_tensors="pt"
        )
        self.log("input_body", body)
        return {k: v.to(self.device) for k,v in enc.items() if k!="token_type_ids"}

    def predict(self, inputs):
        with torch.no_grad():
            pred_std = self.model(**inputs)
            pred_orig = pred_std * self.model.scaler_y_scale + self.model.scaler_y_mean
        return pred_orig

    def encode_response(self, outputs):
        val = outputs.squeeze().item()
        response = {"predicted_time_min": round(val, 1)}
        # 记录最终的 HTTP 响应体
        self.log("output_body", response)
        return response

#
class IOLogger(ls.Logger):
    def process(self, key, value):
        # 简单地打印到控制台
        print(f"[IOLogger] {key} → {value}", flush=True)

class PredictionTimeLogger(ls.Callback):
    def on_before_predict(self, lit_api):
        t0 = time.perf_counter()
        self._start_time = t0

    def on_after_predict(self, lit_api):
        t1 = time.perf_counter()
        elapsed = t1 - self._start_time
        lit_api.log("prediction_time", elapsed)

# Entrypoint
if __name__ == "__main__":
    api = SurgeryTimeAPI()
    io_logger = IOLogger()
    server = LitServer(
        api, 
        accelerator='cpu', 
        devices=1,
        callbacks=[PredictionTimeLogger()],
        loggers=[io_logger],
        model_metadata={
            "name": "Heng666/bert-regression", 
            "version": "v0.0.1",
            "description": "A BERT-based regression model for predicting surgery time.",
            "uploadDate": "2025-07-06",
        }
    )
    server.run(port=8080)