# train_diffusion.sh 可調整參數快速指南

這份腳本用於啟動台灣 diffusion 模型訓練，在此假設前一步 regression 模型已完成並輸出 checkpoint。請依下列順序檢查設定後再執行 `bash train_diffusion.sh`。

## 1. 必填路徑
- `training_output_dir`：Hydra `hydra.run.dir` 以及 diffusion 訓練的 checkpoint/metrics 儲存位置，請改成可寫入且空間充足的路徑。
- `regression_checkpoint_path`：指向既有 regression 模型的 `.mdlus` 檔，diffusion 會載入該網路結果作為條件；不可留空。
- `zarr_dataset_path`：Zarr 資料集主檔路徑，需對應 `img_shape_x/img_shape_y` 與 channel 設定。

## 2. Torchrun 設定
- `number_of_nodes`：連動 `torchrun --nnodes`，單機訓練維持 1 最簡單。
- `gpus_per_node`：連動 `torchrun --nproc_per_node`，填入每台機器要啟用的 GPU 數。

## 3. 計算資源
- `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`：建議保留以減少顯存碎片。
- 腳本開頭會自動執行 `nvidia-smi`，輸出可用 GPU 狀態供你調整 `CUDA_VISIBLE_DEVICES` 或 Torchrun 設定。

## 4. 訓練超參數
- `batch_size` 對應 `training.hp.total_batch_size`。
- 請確保 `batch_size` 為 `number_of_nodes * gpus_per_node` 的倍數，以便每張 GPU 分配到等量批次。
- `training_duration_number_of_samples` 控制總訓練樣本數。
- `print_progress_freq`、`save_checkpoint_freq`、`validation_freq` 調整紀錄與評估頻率。
- `batch_size_per_gpu`：覆寫 `training.hp.batch_size_per_gpu`（預設 `auto`，可填實際數值）。
- `learning_rate`：對應 `hp.lr`，控制全局學習率（預設 2e-4，可依資料大小調整）。
- `lr_decay`：對應 `hp.lr_decay`，代表每次 LR 衰減時的乘數（1 表示不衰減）。
- `lr_rampup`：對應 `hp.lr_rampup`，以 processed samples 為單位設定 LR 緩增時間。
- `lr_decay_rate`：對應 `hp.lr_decay_rate`，定義每多少 samples 觸發一次 LR 衰減。
- `grad_clip_threshold`：對應 `hp.grad_clip_threshold`，預設 `null` 表示關閉 gradient clipping。

## 5. 資料集形狀與通道
- `img_shape_x`、`img_shape_y`：需與資料集實際尺寸一致。
- `in_channels`、`out_channels`：採用固定索引順序，可依需求增刪。

| in_channels 索引 | 變數  | in_channels 索引 | 變數  |
| --- | --- | --- | --- |
| 0 | q250 | 13 | v500 |
| 1 | q500 | 14 | v850 |
| 2 | q850 | 15 | v1000 |
| 3 | q1000 | 16 | z250 |
| 4 | t250 | 17 | z500 |
| 5 | t500 | 18 | z850 |
| 6 | t850 | 19 | z1000 |
| 7 | t1000 | 20 | u10 |
| 8 | u250 | 21 | v10 |
| 9 | u500 | 22 | mslp |
| 10 | u850 | 23 | tcwv |
| 11 | u1000 | 24 | sp |
| 12 | v250 | 25 | t2m |

| out_channels 索引 | 變數 |
| --- | --- |
| 0 | T2 |
| 1 | umet10 |
| 2 | vmet10 |
| 3 | qpepre |

## 6. 訓練/驗證切分
- `cutoff_date`：依日期/時間切分訓練與驗證資料。支援 `YYYY-MM-DD` 及 `YYYY-MM-DD HH:MM:SS`；留空則使用內建的 2021 年切分邏輯。

## 7. 模型尺寸
- `unetblock`：定義每層 block 數並推導 `self_att`、`channel_mult`。
- `model_channels`：UNet 基礎通道寬度，需考量 GPU 記憶體。

## 8. 執行
確認以上參數後即可執行腳本，指令內已改用 `torchrun --standalone` 以支援多 GPU。若只想檢查參數，可暫時將 `torchrun ...` 改成 `echo torchrun ...` 進行 dry-run。

## 9. 效能與 DataLoader
- `dataloader_workers`：對應 `training.perf.dataloader_workers`，可依 I/O 情況調整。
- `songunet_checkpoint_level`：對應 `training.perf.songunet_checkpoint_level`，可啟用 gradient checkpointing 以節省記憶體。
