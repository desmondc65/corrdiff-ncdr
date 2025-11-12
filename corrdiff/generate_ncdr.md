# generate_ncdr.sh 設定快速指南

這份腳本用於載入已訓練好的 regression/diffusion 權重，針對指定時間點產生 NCDR 需要的推論結果。執行前請依下述步驟確認參數。

## 1. GPU 與環境
- 腳本一開始會呼叫 `nvidia-smi`，請確認有足夠的 GPU 可用。
- 如需限制 GPU，可在腳本中加入 `export CUDA_VISIBLE_DEVICES=...`。

## 2. 路徑與輸出
- `output_dir`：Hydra `hydra.run.dir`，也是生成過程的 log/暫存輸出位置，請改為可寫入且空間充足的資料夾。
- `dataset_path`：Zarr 資料集主檔路徑，應與訓練階段使用的資料一致。
- `inference_nc_output_path`：最終 NetCDF 推論檔位置，需自行指定檔名與路徑。

## 3. 影像/通道設定
- `img_shape_x`、`img_shape_y`：資料的橫向、縱向像素，需與資料集一致。
- `in_channels`、`out_channels`：與訓練相同的索引順序，詳見下表，可依需求調整。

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

## 4. 生成參數
- `num_ensembles`：一次要生成的樣本數；請考量 GPU 記憶體。
- `times`：以 ISO 8601 字串提供推論時間，可用逗號分隔多個時間點（例如 `"2021-02-02T00:00:00,2021-03-02T00:00:00"`）。

## 5. 模型權重
- `regression_checkpoint_path`：回歸模型 `.mdlus` 檔，為 diffusion 推論提供 HR 均值條件。
- `diffusion_checkpoint_path`：diffusion 模型 `.mdlus` 檔，負責生成殘差；兩者都必須是訓練完成的 checkpoint。

## 6. 執行
確認上述參數後直接執行 `bash generate_ncdr.sh`。如僅想檢查參數，可將最後的 `python generate.py ...` 改為 `echo python ...` 以便檢視組合出的命令。
