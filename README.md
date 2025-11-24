# CorrDiff‑NCDR （RWRF / ERA5 / QPEPRE NCDR客製資料）

> **Adapted from NVIDIA [Physics‑NeMo / CorrDiff](https://github.com/NVIDIA/physicsnemo)** and modified for Taiwan meteorological data.

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](#環境設置--environment-setup) [![Conda](https://img.shields.io/badge/conda-env-green)](#環境設置--environment-setup) [![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)](https://pytorch.org/get-started/previous-versions/)  

---

## 目錄 / Table of Contents
- [專案簡介](#專案簡介)
- [專案檔案結構](#專案檔案結構)
- [訓練流程概述](#訓練流程概述)
- [專案流程圖](#專案流程圖)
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

## 專案檔案結構

```
corrdiff-ncdr/
├── README.md                          # 專案說明文件
├── LICENSE                            # 授權文件
├── pyproject.toml                     # Python 專案配置               
│
├── corrdiff/                          # CorrDiff 核心模組
│   ├── train.py                       # 訓練主程式
│   ├── generate.py                    # 推論主程式
│   ├── score_samples.py              # 評分工具
│   │
│   ├── train_regression.sh           # Regression 訓練腳本（一般環境）
│   ├── train_regression.md           # Regression 訓練說明
│   ├── train_regression_nano5_single_node.sh  # nano5 單節點 Regression
│   ├── train_regression_nano5_multi_node.sh   # nano5 多節點 Regression
│   │
│   ├── train_diffusion.sh            # Diffusion 訓練腳本（一般環境）
│   ├── train_diffusion.md            # Diffusion 訓練說明
│   ├── train_diffusion_nano5_single_node.sh   # nano5 單節點 Diffusion
│   ├── train_diffusion_nano5_multi_node.sh    # nano5 多節點 Diffusion
│   │
│   ├── generate_ncdr.sh              # 推論腳本（一般環境）
│   ├── generate_ncdr.md              # 推論說明
│   ├── generate_ncdr_nano5.sh        # nano5 推論腳本
│   │
│   ├── conf/                         # Hydra 配置檔案
│   │   ├── config_training_taiwan_regression.yaml
│   │   ├── config_training_taiwan_diffusion.yaml
│   │   ├── config_generate_taiwan.yaml
│   │   └── base/                     # 基礎配置
│   │
│   ├── datasets/                     # 資料集相關模組
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── cwb.py                    # CWB 資料處理
│   │   ├── dataset.py
│   │   ├── img_utils.py
│   │   ├── norm.py
│   │   └── test_cwb.py
│   │
│   ├── helpers/                      # 輔助工具
│   │   ├── generate_helpers.py
│   │   └── train_helpers.py
│   │
│   ├── inference/                    # 推論相關工具
│   │   ├── concat.py
│   │   ├── plot_multiple_samples.py
│   │   ├── plot_single_sample.py
│   │   ├── power_spectra.py
│   │   └── read_netcdf.py
│   │
│   ├── metrics/                      # 評估指標
│   ├── output/                       # 訓練輸出
│   ├── tensorboard/                  # TensorBoard 日誌
│   ├── wandb/                        # Weights & Biases 日誌
│   └── test/                         # 測試腳本
│
├── data_preprocessing/               # 資料預處理工具
│   ├── split_month_to_daily_nc/     # ERA5 月檔切分為小時檔
│   │   ├── split_month_to_daily_nc.py
│   │   ├── split_month_to_daily_nc.yaml
│   │   └── split_month_to_daily_nc.md
│   │
│   ├── nc_to_zarr/                  # NetCDF 轉 Zarr
│   │   ├── nc_to_zarr.py
│   │   ├── nc_to_zarr_config.yaml
│   │   └── nc_to_zarr.md
│   │
│   ├── inspect_era5_nc/             # ERA5 檔案檢查
│   ├── plot_zarr/                   # Zarr 視覺化
│   ├── print_zarr_info/             # Zarr 資訊輸出
│   └── zarr_nan_check/              # Zarr NaN 檢查
│
└── physicsnemo/                      # NVIDIA Physics-NeMo 模組

```

---

## 訓練流程概述
1. 資料預處理：將 ERA5 月尺度 NetCDF 切分為小時檔，並轉換為 Zarr 格式。
  - [ERA5 NC 月資料集轉換為小時資料集](#era5-nc-月資料集轉換為小時資料集)
  - [NC → Zarr 轉換](#nc轉換為zarr格式)
2. 模型訓練：
  - [Regression 模型訓練](#regression-模型訓練)
  - [Diffusion 模型訓練](#diffusion-模型訓練)
3. 推論：使用已訓練好的模型生成 NCDR 所需的氣象預測結果。
  - [推論 / Inference](#推論--generation)
  - [樣本評分（score_samples.py）](#樣本評分score_samplespy)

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

3. 下載pytorch
    ```bash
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
### ERA5 NC 月資料集轉換為小時資料集

> 將 ERA5 等「月尺度」NetCDF 分割為「每小時」小檔，降低記憶體使用量、提升轉檔穩定性與並行效率。

---

## 為什麼先切成小時檔？

- **避免記憶體暴衝**：直接把整月 `.nc` 平行轉成 Zarr，會同時載入「所有變數 × 全部時間步」，RAM 會隨處理程序數線性增加，容易耗盡記憶體。
- **細粒度批次處理**：先用 `split_month_to_daily_nc.py` 依 `dt_hours` 切出小時檔（建議 **1 小時**），再分批轉 Zarr。單批載入的檔案量更小，**平行更安全**。

---

## 快速開始（Quick Start）

1. **建立 YAML 設定**
   - 以 `data_preprocessing/split_month_to_daily_nc/split_month_to_daily_nc.yaml` 為模板。
   - 指定：
     - `root_dir`：ERA5 月資料所在目錄
     - `output_dir`：小時檔輸出目錄
     - `dt_hours: 6`：確保每 6 小時一檔
     - `time_variable`：原檔時間欄位名稱

2. **執行切分**
   a. 一般環境
   ```bash
   python data_preprocessing/split_month_to_daily_nc/split_month_to_daily_nc.py  \
     --config data_preprocessing/split_month_to_daily_nc/split_month_to_daily_nc.yaml     \
     --workers 20      --log-level INFO
   ```
    b. nano5 
    ```bash
    # 執行前請先修改 split_month_to_daily_nc.yaml 裡的路徑參數
    srun --partition=dev --account=MST111414 \
    --gpus-per-node=1 --cpus-per-task=12 --ntasks=1 \
    python data_preprocessing/split_month_to_daily_nc/split_month_to_daily_nc.py  \
      --config data_preprocessing/split_month_to_daily_nc/split_month_to_daily_nc.yaml     \
      --workers 20      --log-level INFO
    ```
   - `--workers`：依節點 CPU / RAM 決定（避免過量子程序）。
   - 日誌會顯示處理中的變數與時間步，用來核對覆蓋情況。

3. **檢查輸出結果**
   - 產物位於：`<output_dir>/<variable>/variable_YYYYMMDDTHH.nc`
   - 每個檔案包含單一時間步的 `latitude`、`longitude` 與對應變數欄位。
   - 時間座標統一為 `hours since 1970-01-01 00:00:00`，利於後續寫入 Zarr。

4. **餵入 Zarr Pipeline**
   - 以**小時檔**批次轉 Zarr（可按日期或變數分批）。
   - 每批僅載入數十個檔案，避免並行時 RAM 峰值。

---

## YAML 設定重點

| 欄位               | 說明                                                                                  | 範例/建議                          |
|--------------------|---------------------------------------------------------------------------------------|------------------------------------|
| `root_dir`         | 月資料所在目錄，支援遞迴搜尋 `variable*.nc`                                           | `/data/era5/monthly/2021-01`       |
| `output_dir`       | 小時檔輸出目錄；會自動建立                                                            | `/data/era5/hourly/2021-01`        |
| `time_variable`    | 原檔時間變數名稱                                                                      | `valid_time`                        |
| `dt_hours`         | 輸出解析度（小時）                                                                    | `6`（建議）                        |
| `variables`        | **全部**欲處理的變數（含定壓層，如 `q850`、`t500` 等）                                | `["mslp","q850","t500"]`           |
| `variable_mapping` | 檔名與 NetCDF 內欄位不一致時的對應關係                                                | `{"mslp": "msl"}`                  |

> [!TIP]
> 若來源檔案的時間座標單位不一致（例如 `hours since ...` 或 `seconds since ...`），程式會統一正規化為 `hours since 1970-01-01 00:00:00`，後續 Zarr 端更好對齊。


## 性能與資源建議

- **Workers**：從節點 CPU 實體核心數的 50–75% 起跑，逐步壓測（觀察系統 RAM 與 I/O）。

> [!WARNING]
> 如果來源月檔包含**缺漏時間步**或**混合時區/曆法定義**，請先以檢核腳本掃描與修正，避免在切分階段才爆出例外並中斷整批流程。


---

### NC轉換為Zarr格式

#### 概述

此工具用於將 ERA5 和 RWRF (CWB) NetCDF 資料檔案轉換為統一的 Zarr 格式資料集。

#### 設定檔案說明

#### 需要修改的參數

在執行前，請根據您的需求修改 `nc_to_zarr_config.yaml` 中以下標記為【需更換】的參數：

#### 1. 網域設定
```yaml
domain-size: [224, 128]  # [緯度(lat), 經度(long)]
lon-bounds: [119.75, 122.25]  # 經度的 [min, max]
lat-bounds: [21.6, 25.6]    # 緯度的 [min, max]
```
- `domain-size`: 設定目標網格的大小（緯度點數, 經度點數）
- `lon-bounds`: 設定經度範圍的最小值和最大值
- `lat-bounds`: 設定緯度範圍的最小值和最大值

#### 2. 平行處理設定
```yaml
num_worker: 30
```
- `num_worker`: 設定平行處理的工作執行緒數量，根據您的 CPU 核心數調整

#### 3. 時間範圍設定
```yaml
time_range:
  start: "2019080100"  # 第一個時間步（格式：YYYYMMDDHH）
  end: "2019083100"    # 最後一個時間步（格式：YYYYMMDDHH）
  dt_hours: 6          # 時間步之間的間隔（小時）
```
- `start`: 資料處理的起始時間（年月日時）
- `end`: 資料處理的結束時間（年月日時）
- `dt_hours`: 連續時間步之間的間隔小時數

#### 4. ERA5 資料路徑
```yaml
era5:
  root_dir: "/home/master/13/dczy/data/NC/ERA5_dt6_stable"
```
- `root_dir`: 設定包含 ERA5 NetCDF 檔案的根目錄路徑

#### 5. RWRF (CWB) 資料路徑
```yaml
cwb:
  root_dir: "/home/master/13/dczy/data/NC/RWRF/RWRF_2019-08"
  qpepre_path: "/home/master/13/dczy/data/qpepre/forai_1hrobs_2019"
```
- `root_dir`: 設定包含 RWRF NetCDF 檔案的根目錄路徑
- `qpepre_path`: 設定 QPEPRE 降水量資料檔案的路徑

#### 6. 輸出路徑設定
```yaml
output:
  path: "/home/master/13/dczy/data/corrdiff_201908_11_10_stable.zarr"
```
- `path`: 設定輸出的 Zarr 資料集檔案路徑

## 執行方式

### 基本執行指令

在設定完成後，使用以下指令執行資料轉換：

**一般環境：**
```bash
python3 nc_to_zarr.py --config nc_to_zarr_config.yaml
```

**nano5：**
```bash
# 執行前請先修改 split_month_to_daily_nc.yaml 裡的路徑參數
srun --partition=dev --account=MST111414 \
--gpus-per-node=1 --cpus-per-task=12 --ntasks=1 \
python3 nc_to_zarr.py --config nc_to_zarr_config.yaml
```
### 參數說明

- `--config`: 指定設定檔案的路徑（預設為 `config.yaml`）
- `--log-level`: 設定日誌輸出等級（可選：DEBUG, INFO, WARNING, ERROR, CRITICAL）

### 執行範例

1. 使用預設設定檔執行：
```bash
python3 nc_to_zarr.py --config nc_to_zarr_config.yaml
```

2. 使用 DEBUG 模式執行（輸出詳細日誌）：
```bash
python3 nc_to_zarr.py --config nc_to_zarr_config.yaml --log-level DEBUG
```

3. 使用便捷腳本執行：
```bash
bash run.sh
```

## 輸出說明

- 處理過程的日誌會儲存在 `zarrprocess.log` 檔案中
- 轉換完成後，資料會儲存在設定檔中指定的 Zarr 格式資料集路徑
- 最終資料集包含 ERA5 和 CWB 的所有變數，並已插值到統一的網格上

## 注意事項

1. 確保所有輸入路徑中的資料檔案存在且格式正確
2. 輸出路徑所在的目錄必須有足夠的儲存空間
3. 處理大量資料時建議使用較高的 `num_worker` 值以加速處理
4. 執行前請確認 Python 環境已安裝所有必要的套件（numpy, xarray, zarr, netCDF4 等）


---

## 模型訓練

### Regression 模型訓練

本節說明如何訓練 Regression 模型。Regression 模型是 Diffusion 模型訓練的前置步驟，必須先完成 Regression 模型訓練並產生 checkpoint，才能進行後續的 Diffusion 模型訓練。

#### 訓練腳本

提供三種訓練腳本：
- **一般環境**：`corrdiff/train_regression.sh`
- **nano5 單節點**：`corrdiff/train_regression_nano5_single_node.sh`
- **nano5 多節點**：`corrdiff/train_regression_nano5_multi_node.sh`

#### 必填參數

在執行訓練前，需修改以下參數：

| 參數 | 說明 | 範例 |
|------|------|------|
| `training_output_dir` | 訓練結果輸出路徑（checkpoint、metrics） | `/path/to/output/regression` |
| `zarr_dataset_path` | Zarr 資料集路徑 | `/path/to/dataset.zarr` |
| `cutoff_date` | 訓練/驗證資料切分日期 | `"2019-08-20"` 或 `"2019-08-20 12:00:00"` |

#### 訓練/驗證資料切分

透過 `cutoff_date` 參數切分訓練與驗證資料：

**格式**：
- `YYYY-MM-DD`：如 `"2019-08-20"`
- `YYYYMMDD`：如 `"20190820"`
- `YYYY-MM-DD HH:MM:SS`：如 `"2019-08-20 12:00:00"`

**範例**（假設資料為 2019-08-01 至 2019-08-31）：
- `cutoff_date="2019-08-20"` → 訓練：8/1-8/19，驗證：8/20-8/31
- `cutoff_date="2019-08-25"` → 訓練：8/1-8/24，驗證：8/25-8/31
- `cutoff_date="2019-08-20 12:00:00"` → 訓練：8/20 12:00 前，驗證：8/20 12:00 起

若留空或註解掉，將使用預設的 2021 年切分邏輯。

#### 訓練超參數

| 參數 | 說明 | 預設值 |
|------|------|--------|
| `batch_size` | 總批次大小（需為 GPU 總數的倍數） | 64 |
| `training_duration_number_of_samples` | 訓練總樣本數 | 20000000 |
| `learning_rate` | 學習率 | 0.0002 |
| `lr_decay` | 學習率衰減乘數（1 表示不衰減） | 1 |
| `lr_rampup` | 學習率預熱樣本數 | 0 |
| `lr_decay_rate` | 每多少樣本觸發一次學習率衰減 | 500000 |
| `grad_clip_threshold` | 梯度裁剪閾值（null 表示關閉） | null |

#### 資料集通道設定

**輸入通道（in_channels）**：

| 索引 | 變數 | 索引 | 變數 | 索引 | 變數 |
|------|------|------|------|------|------|
| 0 | q250 | 9 | u500 | 18 | z850 |
| 1 | q500 | 10 | u850 | 19 | z1000 |
| 2 | q850 | 11 | u1000 | 20 | u10 |
| 3 | q1000 | 12 | v250 | 21 | v10 |
| 4 | t250 | 13 | v500 | 22 | mslp |
| 5 | t500 | 14 | v850 | 23 | tcwv |
| 6 | t850 | 15 | v1000 | 24 | sp |
| 7 | t1000 | 16 | z250 | 25 | t2m |
| 8 | u250 | 17 | z500 | - | - |

**輸出通道（out_channels）**：

| 索引 | 變數 |
|------|------|
| 0 | T2 |
| 1 | umet10 |
| 2 | vmet10 |
| 3 | qpepre |

#### 模型參數

| 參數 | 說明 | 預設值 |
|------|------|--------|
| `unetblock` | UNet 每層 block 數 | `(1 2 2 2)` |
| `model_channels` | UNet 基礎通道寬度 | 64 |
| `dataloader_workers` | DataLoader 工作執行緒數 | 4 |
| `songunet_checkpoint_level` | Gradient checkpointing 等級（節省記憶體） | 0 |

#### 執行方式

##### 一般環境

```bash
bash corrdiff/train_regression.sh
```

**特點**：
- 腳本開頭會自動執行 `nvidia-smi` 檢查 GPU 狀態
- 可透過 `CUDA_VISIBLE_DEVICES` 指定使用的 GPU
- 使用 `torchrun --standalone` 啟動訓練

##### nano5 單節點

使用 SLURM 提交作業：

```bash
sbatch corrdiff/train_regression_nano5_single_node.sh
```

**nano5 單節點腳本特點**：
- 使用 `--nodes=1` 與 `--gpus-per-node=2`（可依 nano5 節點可用 GPU 數調整）
- 透過 `torchrun --standalone` 啟動訓練
- 自動設定 Conda 環境
- SLURM 輸出位於 `slurm_logs_corrdiff/%x/%j.out` 和 `.err`

##### nano5 多節點

使用 SLURM 提交作業：

```bash
sbatch corrdiff/train_regression_nano5_multi_node.sh
```

**nano5 多節點腳本特點**：
- 使用 `--nodes=2`（可調整）與 `--gpus-per-node=4`（可依 nano5 節點可用 GPU 數調整）
- 自動設定 `MASTER_ADDR` 和 `MASTER_PORT` 用於節點間通訊
- 透過 `torchrun` 的 `--rdzv_*` 參數協調多節點訓練
- 每個節點透過 `NODE_RANK=$SLURM_NODEID` 識別
- SLURM 輸出位於 `slurm_logs_corrdiff_multi_node/%x/%j.out` 和 `.err`

#### 檢查點儲存

| 參數 | 說明 | 預設值 |
|------|------|--------|
| `save_checkpoint_freq` | 每多少樣本儲存一次檢查點 | 25000 |
| `save_n_recent_checkpoints` | 保留最近 N 個檢查點 | 10 |
| `validation_freq` | 每多少樣本執行一次驗證 | 1000 |
| `validation_steps` | 每次驗證的步數 | 5 |

訓練完成後的 checkpoint 會儲存在 `${training_output_dir}/checkpoints/checkpoints_regression/` 目錄下，檔名格式為 `UNet.0.XXXXXX.mdlus`，其中 `XXXXXX` 為樣本數。

#### 監控訓練進度

訓練過程中會在以下位置產生日誌和檢查點：
- **Checkpoints**：`${training_output_dir}/checkpoints/`
- **Metrics**：`${training_output_dir}/metrics/`
- **SLURM 輸出**（nano5）：依腳本設定的路徑產生 `.out` 和 `.err` 檔

#### 效能優化建議

1. **batch_size**：設定為 GPU 總數（`gpus_per_node × nodes`）的倍數
2. **dataloader_workers**：依 I/O 性能調整（通常 4-8）
3. **記憶體優化**：
   - 調整 `songunet_checkpoint_level` 以節省 GPU 記憶體
   - 一般環境可設定 `CUDA_VISIBLE_DEVICES` 限制使用的 GPU
4. **多節點訓練**：確保網路頻寬充足，避免通訊瓶頸

#### 詳細說明

完整參數說明請參考：[train_regression.md](corrdiff/train_regression.md)

---

### Diffusion 模型訓練

本節說明如何訓練 Diffusion 模型。Diffusion 模型需要預先訓練好的 Regression 模型作為條件輸入。

#### 訓練腳本

提供三種訓練腳本：
- **一般環境**：`corrdiff/train_diffusion.sh`
- **nano5 單節點**：`corrdiff/train_diffusion_nano5_single_node.sh`
- **nano5 多節點**：`corrdiff/train_diffusion_nano5_multi_node.sh`

#### 必填參數

在執行訓練前，需修改以下參數：

| 參數 | 說明 | 範例 |
|------|------|------|
| `training_output_dir` | 訓練結果輸出路徑（checkpoint、metrics） | `/path/to/output/diffusion` |
| `regression_checkpoint_path` | Regression 模型檢查點路徑（.mdlus 檔案） | `/path/to/regression/UNet.0.500000.mdlus` |
| `zarr_dataset_path` | Zarr 資料集路徑 | `/path/to/dataset.zarr` |
| `cutoff_date` | 訓練/驗證資料切分日期 | `"2019-08-20"` 或 `"2019-08-20 12:00:00"` |

#### 訓練/驗證資料切分

透過 `cutoff_date` 參數切分訓練與驗證資料：

**格式**：
- `YYYY-MM-DD`：如 `"2019-08-20"`
- `YYYYMMDD`：如 `"20190820"`
- `YYYY-MM-DD HH:MM:SS`：如 `"2019-08-20 12:00:00"`

**範例**（假設資料為 2019-08-01 至 2019-08-31）：
- `cutoff_date="2019-08-20"` → 訓練：8/1-8/19，驗證：8/20-8/31
- `cutoff_date="2019-08-25"` → 訓練：8/1-8/24，驗證：8/25-8/31
- `cutoff_date="2019-08-20 12:00:00"` → 訓練：8/20 12:00 前，驗證：8/20 12:00 起

#### 訓練超參數

| 參數 | 說明 | 預設值 |
|------|------|--------|
| `batch_size` | 總批次大小（需為 GPU 總數的倍數） | 64 |
| `training_duration_number_of_samples` | 訓練總樣本數 | 20000000 |
| `learning_rate` | 學習率 | 0.0002 |
| `lr_decay` | 學習率衰減乘數（1 表示不衰減） | 1 |
| `lr_rampup` | 學習率預熱樣本數 | 0 |
| `lr_decay_rate` | 每多少樣本觸發一次學習率衰減 | 500000 |
| `grad_clip_threshold` | 梯度裁剪閾值（null 表示關閉） | null |

#### 資料集通道設定

**輸入通道（in_channels）**：

| 索引 | 變數 | 索引 | 變數 | 索引 | 變數 |
|------|------|------|------|------|------|
| 0 | q250 | 9 | u500 | 18 | z850 |
| 1 | q500 | 10 | u850 | 19 | z1000 |
| 2 | q850 | 11 | u1000 | 20 | u10 |
| 3 | q1000 | 12 | v250 | 21 | v10 |
| 4 | t250 | 13 | v500 | 22 | mslp |
| 5 | t500 | 14 | v850 | 23 | tcwv |
| 6 | t850 | 15 | v1000 | 24 | sp |
| 7 | t1000 | 16 | z250 | 25 | t2m |
| 8 | u250 | 17 | z500 | - | - |

**輸出通道（out_channels）**：

| 索引 | 變數 |
|------|------|
| 0 | T2 |
| 1 | umet10 |
| 2 | vmet10 |
| 3 | qpepre |

#### 模型參數

| 參數 | 說明 | 預設值 |
|------|------|--------|
| `unetblock` | UNet 每層 block 數 | `(1 2 2 2)` |
| `model_channels` | UNet 基礎通道寬度 | 64 |
| `dataloader_workers` | DataLoader 工作執行緒數 | 4 |
| `songunet_checkpoint_level` | Gradient checkpointing 等級（節省記憶體） | 0 |

#### 執行方式

##### 一般環境

```bash
bash corrdiff/train_diffusion.sh
```

##### nano5 單節點

使用 SLURM 提交作業：

```bash
sbatch corrdiff/train_diffusion_nano5_single_node.sh
```

**nano5 單節點腳本特點**：
- 使用 `--nodes=1` 與 `--gpus-per-node=1`（可依 nano5 節點可用 GPU 數調整）
- 透過 `torchrun --standalone` 啟動訓練
- 自動設定 Conda 環境

##### nano5 多節點

使用 SLURM 提交作業：

```bash
sbatch corrdiff/train_diffusion_nano5_multi_node.sh
```

**nano5 多節點腳本特點**：
- 使用 `--nodes=2`（可調整）與 `--gpus-per-node=1`（可依 nano5 節點可用 GPU 數調整）
- 自動設定 `MASTER_ADDR` 和 `MASTER_PORT` 用於節點間通訊
- 透過 `torchrun` 的 `--rdzv_*` 參數協調多節1點訓練
- 每個節點透過 `NODE_RANK=$SLURM_NODEID` 識別




#### 檢查點儲存

| 參數 | 說明 | 預設值 |
|------|------|--------|
| `save_checkpoint_freq` | 每多少樣本儲存一次檢查點 | 250000 |
| `save_n_recent_checkpoints` | 保留最近 N 個檢查點 | 10 |
| `validation_freq` | 每多少樣本執行一次驗證 | 1000 |
| `validation_steps` | 每次驗證的步數 | 5 |

#### 監控訓練進度

訓練過程中會在以下位置產生日誌和檢查點：
- **Checkpoints**：`${training_output_dir}/checkpoints/`
- **Metrics**：`${training_output_dir}/metrics/`
- **SLURM 輸出**（nano5）：`${training_output_dir}/%x/%j.out` 和 `.err`

#### 效能優化建議

1. **batch_size**：設定為 GPU 總數（`gpus_per_node × nodes`）的倍數
2. **dataloader_workers**：依 I/O 性能調整（通常 4-8）
3. **記憶體優化**：
   - 啟用 `expandable_segments:True`（一般環境腳本已設定）
   - 調整 `songunet_checkpoint_level` 以節省 GPU 記憶體
4. **多節點訓練**：確保網路頻寬充足，避免通訊瓶頸

#### 詳細說明

完整參數說明請參考：[train_diffusion.md](corrdiff/train_diffusion.md)

---

## 推論 / Generation

### NCDR 產生腳本

本節說明如何使用已訓練好的 Regression 和 Diffusion 模型進行推論，生成 NCDR 所需的氣象預測結果。

#### 推論腳本

提供兩種推論腳本：
- **一般環境**：`corrdiff/generate_ncdr.sh`
- **nano5**：`corrdiff/generate_ncdr_nano5.sh`

#### 必填參數

在執行推論前，需修改以下參數：

| 參數 | 說明 | 範例 |
|------|------|------|
| `output_dir` | Hydra 輸出目錄（log/暫存輸出位置） | `/path/to/output/generate` |
| `dataset_path` | Zarr 資料集路徑（與訓練時使用的資料集一致） | `/path/to/dataset.zarr` |
| `regression_checkpoint_path` | Regression 模型檢查點路徑（.mdlus 檔案） | `/path/to/regression/UNet.0.500000.mdlus` |
| `diffusion_checkpoint_path` | Diffusion 模型檢查點路徑（.mdlus 檔案） | `/path/to/diffusion/EDMPrecondSuperResolution.0.250000.mdlus` |
| `inference_nc_output_path` | 最終 NetCDF 推論檔儲存位置 | `/path/to/output/ncdr_generation.nc` |

#### 推論參數

| 參數 | 說明 | 範例 |
|------|------|------|
| `num_ensembles` | 生成的樣本數量（ensemble 成員數） | 64 |
| `times` | ISO 8601 格式的推論時間，可用逗號分隔多個時間點 | `"2022-01-21T00:00:00"` 或 `"2021-02-02T00:00:00,2021-03-02T00:00:00"` |

#### 資料集參數

| 參數 | 說明 | 預設值 |
|------|------|--------|
| `img_shape_x` | 資料的橫向像素（需與資料集一致） | 128 |
| `img_shape_y` | 資料的縱向像素（需與資料集一致） | 224 |

#### 通道設定

**輸入通道（in_channels）**：

| 索引 | 變數 | 索引 | 變數 | 索引 | 變數 |
|------|------|------|------|------|------|
| 0 | q250 | 9 | u500 | 18 | z850 |
| 1 | q500 | 10 | u850 | 19 | z1000 |
| 2 | q850 | 11 | u1000 | 20 | u10 |
| 3 | q1000 | 12 | v250 | 21 | v10 |
| 4 | t250 | 13 | v500 | 22 | mslp |
| 5 | t500 | 14 | v850 | 23 | tcwv |
| 6 | t850 | 15 | v1000 | 24 | sp |
| 7 | t1000 | 16 | z250 | 25 | t2m |
| 8 | u250 | 17 | z500 | - | - |

**輸出通道（out_channels）**：

| 索引 | 變數 |
|------|------|
| 0 | T2 |
| 1 | umet10 |
| 2 | vmet10 |
| 3 | qpepre |

> **注意**：通道設定應與訓練時使用的順序保持一致。

#### 執行方式

##### 一般環境

1. **確認 GPU 狀態**  
   腳本開頭會自動執行 `nvidia-smi`。若要鎖定特定顯示卡，可在腳本中加入：
   ```bash
   export CUDA_VISIBLE_DEVICES=0,1
   ```

2. **執行推論**
   ```bash
   bash corrdiff/generate_ncdr.sh
   ```

3. **Dry-run 模式**（檢查參數）
   若想先檢查參數而不實際執行，可將腳本最後一行的 `python generate.py ...` 改成 `echo python generate.py ...`。

##### nano5

使用 SLURM 提交作業：

```bash
sbatch corrdiff/generate_ncdr_nano5.sh
```

**nano5 腳本特點**：
- 使用 `--nodes=1` 與 `--gpus-per-node=1`（可依 nano5 節點可用 GPU 數調整）
- 自動設定 Conda 環境
- SLURM 輸出位於 `${output_dir}/%x/%j.out` 和 `.err`
- 透過 `srun` 執行推論腳本

#### 推論時間設定

`times` 參數支援以下格式：

**單一時間點**：
```bash
times="2022-01-21T00:00:00"
```

**多個時間點**（逗號分隔）：
```bash
times="2021-02-02T00:00:00,2021-03-02T00:00:00,2021-04-02T00:00:00"
```

時間格式必須為 **ISO 8601** 標準：`YYYY-MM-DDTHH:MM:SS`

#### 輸出結果

推論完成後，會在 `inference_nc_output_path` 指定的位置產生 NetCDF 檔案，包含：
- **prediction** group：模型預測結果（包含所有 ensemble 成員）
- **truth** group：真實觀測值（用於後續評分）
- 時間、經緯度座標資訊

可搭配以下工具進行分析：
- **xarray**：Python 資料分析
- **Panoply**：視覺化檢視
- 自訂視覺化工具

#### 記憶體與效能考量

- `num_ensembles`：數量越大，GPU 記憶體需求越高，請依可用資源調整
- 推論時間點數量：多個時間點會循序處理，總時間與時間點數量成正比
- GPU 數量：nano5 腳本預設使用 1 個 GPU，可依需求調整 `--gpus-per-node`

#### 詳細說明

完整參數說明請參考：[generate_ncdr.md](corrdiff/generate_ncdr.md)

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
3. **輸出內容**  
   會生成含 `metric` 維度的 NetCDF（`rmse`、`crps`、`std_dev`、`mae`），並保留 `time` / `lat` / `lon` 座標，方便後續視覺化或統計分析。

---
