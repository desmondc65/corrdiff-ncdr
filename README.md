# CorrDiff‑NCDR （RWRF / ERA5 / QPEPRE NCDR客製資料夾）

> **Adapted from NVIDIA [Physics‑NeMo / CorrDiff](https://github.com/NVIDIA/physicsnemo)** and modified for Taiwan meteorological data.

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](#環境設置--environment-setup) [![Conda](https://img.shields.io/badge/conda-env-green)](#環境設置--environment-setup) [![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)](https://pytorch.org/get-started/previous-versions/)  
[中文在上 / English below]

---

## 目錄 / Table of Contents
- [專案簡介](#專案簡介)
- [環境設置](#環境設置)
- [資料預處理](#資料預處理)
  - [ERA5 NC 月資料集轉換為小時資料集](#era5-nc-月資料集轉換為小時資料集)
  - [NC → Zarr 轉換](#nc轉換為zarr格式)
- [模型訓練](#模型訓練)
  - [Regression 模型訓練](#regression-模型訓練)
  - [Diffusion 模型訓練](#diffusion-模型訓練)
- [推論 / Generation](#推論--generation)
  - [NCDR 產生腳本](#ncdr-產生腳本)
  - [樣本評分（score_samples.py）](#樣本評分score_samplespy)

---

## 專案簡介
本專案引用自 NVIDIA **Physics‑NeMo** 專案中的 **CorrDiff** 模型，並針對台灣的氣象觀測與模式資料（RWRF、ERA5、QPEPRE）做客製調整與擴充。  
This repository adapts NVIDIA **CorrDiff** for Taiwan-specific datasets: **RWRF**, **ERA5**, and **QPEPRE**.

---

## 專案流程圖 
```mermaid
flowchart TD
  %% 原始資料
  A["ERA5 NetCDF (每月)"]
  B["RWRF NetCDF (每小時)"]
  C["QPEPRE 純文字 (每小時)"]

  %% ERA5 每月轉每小時 前處理
  A --> A1[將 ERA5 - 每月轉為每小時]
  A1 --> A2["ERA5 NetCDF (每小時)"]

  %% 轉換為 Zarr 儲存
  subgraph Zarr_Conversion [轉換為 Zarr 儲存]
    direction TB
    A2 --> Z1[ERA5 轉為 Zarr 輸入]
    B  --> Z2[RWRF 轉為 Zarr 目標]
    C  --> Z3[QPEPRE 轉為 Zarr 目標]
  end

  %% 資料集建置
  Z1 --> D1[建立資料集 輸入]
  Z2 --> D2[建立資料集 目標]
  Z3 --> D2
  D1 --> D3[對齊 輸入 與 目標]
  D2 --> D3

  %% 訓練流程
  subgraph Training [模型訓練]
    direction TB
    D3 --> R1[訓練 Regression 模型]
    R1 --> CKPT[Regression 檢查點]
    CKPT --> DFM[訓練 Diffusion 模型]
  end
```

---

## 環境設置
1. 使用conda 建立虛擬環境，並安裝所需套件：

    ```bash
    conda create -n corrdiff_env python=3.10 -y
    conda activate corrdiff_env
    ```

2. 查詢cuda版本，並安裝對應的pytorch版本與相關套件：

    ```bash
    # 查詢cuda版本
    nvidia-smi
    ```

3. 請到 [pytorch官網](https://pytorch.org/get-started/previous-versions/) 查詢適合的pytorch版本
    ```bash
    # 以cuda 11.8為例，安裝指令如下
    pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu118
    ```
4. 安裝其他所需套件：

    ```bash
    # 回到專案根目錄
    cd corrdiff-ncdr
    pip install -e .
    ```

---
    
## 資料預處理 
- ### ERA5 NC 月資料集轉換為小時資料集
  - 請先將 ERA5 NC 月資料集 檔案切分為每小時小檔，以利後續轉換為 Zarr 格式。

  - [ERA5 NC 月資料集轉換為小時資料集指引](data_preprocessing/split_month_to_daily_nc/split_month_to_daily_nc.md)  請參考該文件進行操作。

- ### NC轉換為Zarr格式

  - 請參考 [NC轉換為Zarr格式指引](data_preprocessing/nc_to_zarr/nc_to_zarr.md) 進行操作。

---

## 模型訓練

### Regression 模型訓練

訓練腳本：`corrdiff/train_regression.sh`

需修改以下參數：
```bash
corrdiff_train=#train.py的路徑#
training_output_dir=#訓練結果輸出路徑#
zarr_dataset_path=#zarr資料集路徑#
cutoff_date=#資料集切割日期#
```

其他參數可視需求調整。

執行腳本：
```bash
bash corrdiff/train_regression.sh
```
---

### Diffusion 模型訓練

訓練腳本：`corrdiff/train_diffusion.sh`

需修改以下參數：
```bash
corrdiff_train=#train.py的路徑#
training_output_dir=#訓練結果輸出路徑#
regression_checkpoint_path=#Regression模型檢查點路徑#
zarr_dataset_path=#zarr資料集路徑#
cutoff_date=#資料集切割日期#
```

其他參數可視需求調整。

執行腳本：
```bash
bash corrdiff/train_diffusion.sh
```
---

## 推論 / Generation

### NCDR 產生腳本

- 推論腳本：`corrdiff/generate_ncdr.sh`
- 詳細解說：`corrdiff/generate_ncdr.md`

執行順序建議：
1. **確認 GPU 狀態**  
   腳本開頭會自動執行 `nvidia-smi`。若要鎖定特定顯示卡，可自行在腳本加入 `export CUDA_VISIBLE_DEVICES=...`。
2. **編輯必填參數**  
   - `output_dir`：Hydra 輸出目錄。
   - `dataset_path`：Zarr 資料集來源。
   - `regression_checkpoint_path` / `diffusion_checkpoint_path`：回歸與擴散模型的 `.mdlus` 檔案的路徑。
   - `inference_nc_output_path`：最終 NetCDF 推論檔儲存位置。
   - `num_ensembles`：生成的樣本數量。
   - `times`：ISO 8601 格式的推論時間，可用逗號分隔多個時間點。
3. **維持通道設定**  
   預設 `in_channels` 0–25 對應 `q250` ~ `t2m`，`out_channels` 0–3 對應 `T2 / umet10 / vmet10 / qpepre`。除非訓練時有修改，建議保持相同順序。
4. **執行**  
   ```bash
   bash corrdiff/generate_ncdr.sh
   ```
   若想先檢查參數，可將腳本最後一行的 `python generate.py ...` 改成 `echo python generate.py ...` 進行 dry-run。

推論完成後，會在 `inference_nc_output_path` 指定的位置產生 NetCDF 檔，可搭配 xarray、Panoply 或自訂視覺化工具進行分析。

---

### 樣本評分（score_samples.py）

推論完成後，可使用 `corrdiff/score_samples.py` 計算 RMSE、CRPS、標準差、MAE 等指標，快速評估模型品質。

1. **準備輸入**  
   使用 `generate.py` 或 `generate_ncdr.sh` 產生的 NetCDF，需同時包含 `prediction` 與 `truth` group。
2. **執行範例**  
   ```bash
   python corrdiff/score_samples.py \
     /path/to/generated.nc \
     /path/to/scores.nc \
     --n-ensemble 32
   ```
   - 第一個參數：推論輸出檔路徑  
   - 第二個參數：評分結果輸出檔  
   - `--n-ensemble`（選填）：限制使用前 N 個 ensemble 成員（預設 `-1` 代表全部）
3 **輸出內容**  
   會生成含 `metric` 維度的 NetCDF（`rmse`、`crps`、`std_dev`、`mae`），並保留 `time` / `lat` / `lon` 座標，方便後續視覺化或統計分析。

---
