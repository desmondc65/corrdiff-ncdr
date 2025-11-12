# train_regression.sh 可調整參數快速指南

這份腳本專門啟動台灣回歸模型訓練。依序檢查下列區塊，確認是否符合理想設定後再執行 `bash train_regression.sh`。

## 1. 必填路徑
- `training_output_dir`：決定 Hydra `hydra.run.dir` 及所有輸出（checkpoint、metrics）。請改成有足夠磁碟空間且具有寫入權限的資料夾。
- `zarr_dataset_path`：指向您的 Zarr 資料集主檔。若資料切成多個檔案，請提供合併後的主路徑。

## 2. Torchrun 設定
- `number_of_nodes`：連接 `torchrun --nnodes`，若是單機訓練維持 1 即可。
- `gpus_per_node`：連接 `torchrun --nproc_per_node`，請填入每台機器要啟用的 GPU 數。

## 3. 計算資源
- `export CUDA_VISIBLE_DEVICES=2,3`：列出要使用的 GPU id；如需單卡 / 多卡訓練請自行調整。
- 腳本開頭會自動呼叫 `nvidia-smi`，方便你確認 GPU 使用狀態與可用 ID。

## 4. 訓練超參數
- `batch_size` -> 傳給 `training.hp.total_batch_size`。
- 注意 `batch_size` 應為 `number_of_nodes * gpus_per_node` 的倍數，確保每張 GPU 分得相同樣本數。
- `training_duration_number_of_samples` -> 控制總訓練樣本數。
- `print_progress_freq`、`save_checkpoint_freq`、`validation_freq` -> 控制 log 及評估頻率；請視資料量調整。
- `batch_size_per_gpu`：對應 `training.hp.batch_size_per_gpu`（預設 `auto`，可改成整數）。
- `learning_rate`：對應 `hp.lr`，設定全局學習率（預設 2e-4）。
- `lr_decay`：對應 `hp.lr_decay`，控制每次衰減時乘上的比例（預設 1 代表不衰減）。
- `lr_rampup`：對應 `hp.lr_rampup`，以樣本數為單位設定 LR 緩慢上升期間。
- `lr_decay_rate`：對應 `hp.lr_decay_rate`，決定每經過多少樣本觸發一次 LR 衰減。
- `grad_clip_threshold`：對應 `hp.grad_clip_threshold`，預設 `null` 代表關閉 gradient clipping。

## 5. 資料集形狀與通道
- `img_shape_x`、`img_shape_y`：輸入資料在 `x`, `y` 方向的像素大小，需與資料集一致。
- `in_channels`：索引 0~25 依序代表 `q250, q500, q850, q1000, t250, t500, t850, t1000, u250, u500, u850, u1000, v250, v500, v850, v1000, z250, z500, z850, z1000, u10, v10, mslp, tcwv, sp, t2m`。
- `out_channels`：索引 0~3 依序輸出 `T2, umet10, vmet10, qpepre`；如需更多變數請自行擴充清單。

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
- `cutoff_date`：指定分界時間，格式可為 `YYYY-MM-DD` 或 `YYYY-MM-DD HH:MM:SS`。當日以前做訓練，當日含之後做驗證；留空則使用預設 2021 年切分。

## 7. 模型尺寸
- `unetblock`：每層 downsampling block 個數，會同時計算 `self_att`、`channel_mult` 等參數。
- `model_channels`：UNet 基礎通道數；視 GPU 記憶體調整。

## 8. 執行
確認以上區塊後即可執行腳本。若要先 dry-run，可將 `torchrun ...` 改成 `echo torchrun ...` 以檢查參數是否正確。

## 9. 效能與 DataLoader
- `dataloader_workers`：連動 `training.perf.dataloader_workers`，決定 DataLoader worker 數量。
- `songunet_checkpoint_level`：對應 `training.perf.songunet_checkpoint_level`，可開啟 gradient checkpointing 以換取較低記憶體占用。
