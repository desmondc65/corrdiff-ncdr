# NC to Zarr 資料前處理指南

## 概述

此工具用於將 ERA5 和 RWRF (CWB) NetCDF 資料檔案轉換為統一的 Zarr 格式資料集。

## 設定檔案說明

### 需要修改的參數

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

```bash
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
