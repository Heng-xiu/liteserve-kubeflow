from kfp import dsl
from kfp.dsl import component, Output, Artifact, Dataset, Model
from kfp import compiler
from kfp import kubernetes

@component(
    base_image="pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime",
    packages_to_install=[
        "lightning==2.5.2",
        "torchmetrics==1.7.4",
        "transformers==4.53.1",
        "tensorboard==2.19.0",
        "pandas",
        "scikit-learn",
        "pyarrow",      # parquet support
        "mlflow==2.13.0",           # ← 新增
        "boto3","tenacity"
    ],
)
def bert_train_component(
    parquet_path: str,
    pretrained_model: str,
    output_model: Output[Model],
    train_split: float = 0.7,
    val_split: float = 0.2,
    batch_size: int = 64,
    lr: float = 1e-5,
    freeze_layers: int = 10,
    max_epochs: int = 20,
):
    """
    在指定 parquet 檔上訓練 Bert 回歸模型，並將最佳 checkpoint 輸出到 output_model。

    Args:
      parquet_path (str): 訓練資料的 parquet 檔路徑。
      train_split (float): 訓練集比例。
      val_split (float): 驗證集比例。
      batch_size (int): 批次大小。
      lr (float): 學習率。
      freeze_layers (int): 冻结前幾層 BERT。
      max_epochs (int): 最大訓練輪次。
      output_model (Model): 執行結束後輸出的模型 artifact。
    """
    import torch
    import lightning as L
    from torch.utils.data import DataLoader, random_split
    from sklearn.preprocessing import StandardScaler
    import pandas as pd
    from transformers import AutoTokenizer, AutoModel
    import torch.nn.functional as F
    from torchmetrics.regression import (
        MeanSquaredError,
        MeanAbsoluteError,
        R2Score,
    )
    from lightning.pytorch.loggers import CSVLogger
    from pytorch_lightning.loggers import MLFlowLogger
    from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor, Callback
    from datetime import datetime

    # ---------- 檢查檔案機制 ----------
    import os
    import logging
    logging.info(f"Starting bert_train_component")
    logging.info(f"Working dir: {os.getcwd()}")
    # 列出當前目錄內容
    for root, dirs, files in os.walk('.'):
        logging.info(f"{root}/ -> dirs: {dirs}, files: {files}")

    # 列出 PVC 掛載的路徑內容 (假設掛到 /home/jovyan)
    mount_point = '/home/jovyan'
    if os.path.exists(mount_point):
        logging.info(f"Contents of {mount_point}: {os.listdir(mount_point)}")
    else:
        logging.warning(f"Mount point {mount_point} does not exist")

    # 檔案檢查
    if not os.path.exists(parquet_path):
        logging.error(f"Parquet file not found at {parquet_path}")
        raise FileNotFoundError(f"Cannot locate parquet: {parquet_path}")

    # ---------- MLflow 設定 ----------
    import mlflow
    
    # ✅ MinIO S3 憑證（視環境調整）
    os.environ["AWS_ACCESS_KEY_ID"] = "minio"
    os.environ["AWS_SECRET_ACCESS_KEY"] = "K6ILKX8I29EDXFQK9NDSNFUYWY5141"
    os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://mlflow-minio.kubeflow:9000"

    # --- Dataset & DataModule ---
    class BertOperationDataset(Dataset):
        def __init__(self, parquet_path, pretrained_model=pretrained_model):
            df = pd.read_parquet(parquet_path)
    
            self.tokenizer = AutoTokenizer.from_pretrained(pretrained_model)
    
            self.sentences = (
                df['麻醉方式_clean'].astype(str) + ',' +
                df['班別'].astype(str) + ',' +
                df['weekday'].astype(str) + ',' +
                df['手術類別_clean'].astype(str) + ',' +
                df['實際術式合併'].astype(str)
            ).tolist()
    
            self.encodings = self.tokenizer(
                self.sentences,
                truncation=True,
                padding=True,
                max_length=256,
                return_tensors='pt'
            )
    
            y = df['佔用手術室時長'].values.reshape(-1, 1)
            self.scaler_y = StandardScaler().fit(y)
            self.y = torch.tensor(self.scaler_y.transform(y), dtype=torch.float32).squeeze(1)
    
        def __getitem__(self, idx):
            inputs = {key: val[idx] for key, val in self.encodings.items()if key != "token_type_ids"}
            label = self.y[idx]
            return inputs, label
    
        def __len__(self):
            return len(self.y)

    class TransformerOperationETADataModule(L.LightningDataModule):
        def __init__(self,
                     parquet_path: str,
                     batch_size: int = 32,
                     train_split: float = 0.7,
                     val_split: float = 0.2,
                     num_workers: int = 4):
            super().__init__()
            self.parquet_path = parquet_path
            self.batch_size = batch_size
            self.train_split = train_split
            self.val_split = val_split
            self.test_split = 1 - train_split - val_split
            self.num_workers = num_workers
    
            # 這裡先預留位置，等 setup 後再填
            self.num_classes = None
            self.scaler_y    = None
    
        def setup(self, stage: str=None):
            # full_dataset = OperationETADataset(self.parquet_path)
            # full_dataset = TransformerOperationETADataset(self.parquet_path)
            full_dataset = BertOperationDataset(self.parquet_path)
    
            # 2) 保存label scaler，以便外部初始化 model 或反標準化
            self.scaler_y    = full_dataset.scaler_y
            
            # 計算分割大小
            total_size = len(full_dataset)
            train_size = int(self.train_split * total_size)
            val_size = int(self.val_split * total_size)
            test_size = total_size - train_size - val_size
    
            # 隨機分割
            self.train_dataset, self.val_dataset, self.test_dataset = random_split(
                full_dataset, 
                [train_size, val_size, test_size],
                torch.Generator().manual_seed(42)
            )
    
        def train_dataloader(self):
            return DataLoader(
                self.train_dataset,
                batch_size = self.batch_size,
                shuffle=True,
                drop_last=True,
                num_workers=self.num_workers,
                persistent_workers=True,
                pin_memory=True,
                prefetch_factor=4
            )
    
        def val_dataloader(self):
            return DataLoader(
                self.val_dataset,
                batch_size = self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                persistent_workers=True,
                pin_memory=True,
                prefetch_factor=4
            )
    
        def test_dataloader(self):
            return DataLoader(
                self.test_dataset,
                batch_size = self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                persistent_workers=True,
                pin_memory=True,
                prefetch_factor=4
            )
    # --- LightningModule ---
    class BertRegression(L.LightningModule):
        def __init__(self, pretrained_model=pretrained_model, lr=1e-4, freeze_layers=10, scaler_y=None):
            super().__init__()
            self.save_hyperparameters(ignore=['scaler_y'])
            self.learning_rate = lr
            
            self.bert = AutoModel.from_pretrained(pretrained_model)
    
            # 凍結前 N 層
            for layer in self.bert.encoder.layer[:freeze_layers]:
                for param in layer.parameters():
                    param.requires_grad = False
            
            self.regressor = torch.nn.Sequential(
                # 1-st layer
                torch.nn.Linear(self.bert.config.hidden_size, 256),
                torch.nn.GELU(),
                torch.nn.Dropout(0.2),
                # 2-nd layer
                torch.nn.Linear(256, 128), # Input 256, Output 128
                torch.nn.GELU(),
                torch.nn.Dropout(0.2),
                
                torch.nn.Linear(128, 1)
            )
    
            self.train_mse = MeanSquaredError(num_outputs=1)
            self.val_mse = MeanSquaredError(num_outputs=1)
            self.test_mse = MeanSquaredError(num_outputs=1)
    
            self.train_mae = MeanAbsoluteError(num_outputs=1)
            self.val_mae = MeanAbsoluteError(num_outputs=1)
            self.test_mae = MeanAbsoluteError(num_outputs=1)
    
            self.train_r2 = R2Score()
            self.val_r2 = R2Score()
            self.test_r2 = R2Score()
    
            # 保存 scaler_y 參數 (mean, scale)
            if scaler_y is not None:
                self.register_buffer("scaler_y_mean", torch.tensor(scaler_y.mean_))
                self.register_buffer("scaler_y_scale", torch.tensor(scaler_y.scale_))
            else:
                #避免報錯，所以存放
                self.register_buffer("scaler_y_mean", torch.tensor(0.))
                self.register_buffer("scaler_y_scale", torch.tensor(1.))
    
        def forward(self, input_ids, attention_mask):
            # pooled_output = self.bert(input_ids=input_ids, attention_mask=attention_mask).pooler_output
            # return self.regressor(pooled_output).squeeze(1)
            outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            last_hidden = outputs.last_hidden_state  # [batch, seq, hidden]
            pooled_output = (last_hidden * attention_mask.unsqueeze(-1)).sum(1) / attention_mask.sum(1, keepdim=True)
            return self.regressor(pooled_output).squeeze(1)
    
        def _shared_step(self, batch):
            features, ground_truth = batch
            logits = self(**features)
    
            loss = F.smooth_l1_loss(logits, ground_truth)
    
            return loss, ground_truth, logits
    
        def training_step(self, batch, batch_idx):
            loss, true_labels, predicted_labels = self._shared_step(batch)
    
            self.log("train_loss", loss, prog_bar=True)  
            
            self.train_mse(predicted_labels, true_labels)
            self.log(
                "train_mse",
                self.train_mse,
                prog_bar=True,
                on_epoch=True,
                on_step=False
            )# 記錄 MSE 損失
    
            self.train_mae(predicted_labels, true_labels)
            self.log("train_mae", self.train_mae, prog_bar=True, on_epoch=True, on_step=False)
    
            self.train_r2(predicted_labels, true_labels)
            self.log("train_r2", self.train_r2, prog_bar=True, on_epoch=True, on_step=False)
            return loss
            
    
        def validation_step(self, batch, batch_idx):
            loss, true_labels, predicted_labels = self._shared_step(batch)
    
            self.log("val_loss", loss, prog_bar=True)
            
            self.val_mse(predicted_labels, true_labels)
            self.log("val_mse", self.val_mse, prog_bar=True, on_epoch=True, on_step=False)
    
            self.val_mae(predicted_labels, true_labels)
            self.log("val_mae", self.val_mae, prog_bar=True, on_epoch=True, on_step=False)
    
            self.val_r2(predicted_labels, true_labels)
            self.log("val_r2", self.val_r2, prog_bar=True, on_epoch=True, on_step=False)
    
        def test_step(self, batch, batch_idx):
            _, true_labels, predicted_labels = self._shared_step(batch)
            self.test_mse(predicted_labels, true_labels)
            self.log("test_mse", self.test_mse)
    
            self.test_mae(predicted_labels, true_labels)
            self.log("test_mae", self.test_mae)
    
            self.test_r2(predicted_labels, true_labels)
            self.log("test_r2", self.test_r2)
    
        def configure_optimizers(self):
            optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)
            # scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)
    
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val_loss",
                    "interval": "epoch", # default
                    "frequency": 1, # default
                },
            }
    # --- 執行訓練 ---
    dm = TransformerOperationETADataModule(
        parquet_path=parquet_path,
        batch_size=batch_size,
        train_split=train_split,
        val_split=val_split,
    )
    dm.setup()
    model = BertRegression(
        pretrained_model=pretrained_model,
        lr=lr,
        freeze_layers=freeze_layers,
        scaler_y=dm.scaler_y,
    )

    # logger & checkpoint
    ckpt_cb = ModelCheckpoint(
        dirpath="checkpoints",
        filename="best-{epoch:02d}-{val_mae:.4f}",
        save_top_k=1,
        mode="min",
        monitor="val_mae",
        save_last=True
    )
    es_cb = EarlyStopping(monitor="val_mae", patience=10, mode="min")
    lr_cb = LearningRateMonitor(logging_interval="epoch")
    csvlogger = CSVLogger("logs", name="pipeline")

    # 2. 建立 Lightning 的 MLflowLogger
    mlf_logger = MLFlowLogger(
        experiment_name="bert-based-regression",
        tracking_uri="http://mlflow-server.kubeflow.svc.cluster.local:5000",
        run_name=datetime.now().isoformat(),
        log_model=True,               # 自動將 ModelCheckpoint 的 ckpt 當 artifact 上傳
    )


    trainer = L.Trainer(
        max_epochs=max_epochs,
        accelerator="gpu",
        devices="auto",
        precision="16-mixed",
        logger=[mlf_logger, csvlogger],
        callbacks=[ckpt_cb, es_cb, lr_cb],
        deterministic=True,
    )

    trainer.fit(model, datamodule=dm)

    # 複製最佳模型到 output
    # best = os.path.join(ckpt_cb.dirpath, ckpt_cb.best_model_score_filename)
    # # 如果 filename 非預測，改用 .last.ckpt
    # # best = ckpt_cb.last_model_path
    # shutil.copy(best, output_model.path)

# ------------- 定義 Pipeline -------------
@dsl.pipeline(
    name="bert-regression-pipeline",
    description="TrainBert-based model"
)
def demo(
        parquet_path: str="/home/jovyan/UVA_pytorch_lighting/data_processed_20250708_025601_v1_with_bert_base_chinese_embedding.parquet",
        pretrained_model: str = "bert-base-chinese",   # 新增預設值
        batch_size: int= 64,
        max_epochs: int= 1,
    ):
    
    task = bert_train_component(
        parquet_path=parquet_path,
        pretrained_model=pretrained_model,
        batch_size= batch_size,
        max_epochs= max_epochs,
    )
    kubernetes.mount_pvc(
        task,
        pvc_name='hospital-regression-volume',
        mount_path='/home/jovyan',
    )


# ------------- 編譯 -------------
if __name__ == "__main__":
    filename = "bert-regression-pipeline_v22.yaml"
    compiler.Compiler().compile(
        pipeline_func=demo,
        package_path=filename
    )
    print(f"✅ 已輸出 {filename}，可上傳至 Kubeflow UI 或用 KFP Client 執行。")
