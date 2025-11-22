## 使用方式

1. 進入 `nc_to_zarr` 目錄：

    ```bash
    cd data_preprocessing/nc_to_zarr
    ```

2. 轉換 NetCDF 檔案為 Zarr 格式： 

    a. 一般環境：
    ```bash
    python nc_to_zarr.py --config nc_to_zarr_config.yaml
    ```
    
    b. 在nano5上，使用SLURM提交工作：
    ```bash
    srun --partition=dev --account=MST111414 \
    --gpus-per-node=1 --cpus-per-task=12 --ntasks=1 \
    python3 nc_to_zarr.py --config nc_to_zarr_config_nano5.yaml
    ```

## 設定檔參數說明

### 網域設定

- **`domain-size`** (必填): 網域大小，格式為 `[緯度, 經度]`
  - 範例：`[224, 128]`
  - 說明：定義目標網格的大小（格點數）

- **`lon-bounds`** (必填): 經度邊界，格式為 `[最小值, 最大值]`
  - 範例：`[119.75, 122.25]`
  - 說明：定義目標區域的經度範圍

- **`lat-bounds`** (必填): 緯度邊界，格式為 `[最小值, 最大值]`
  - 範例：`[21.6, 25.6]`
  - 說明：定義目標區域的緯度範圍

### 效能設定

- **`num_worker`** (選填，預設值: 12): 平行處理的工作程序數量
  - 範例：`30`
  - 說明：根據可用的 CPU 核心數調整，數值越大處理速度越快但記憶體使用量也越高

### 時間設定

- **`time_format`** (選填，預設值: `"%Y%m%d%H"`): 時間戳記格式
  - 範例：`"%Y%m%d%H"`（代表 YYYYMMDDHH 格式，如 2019080100）
  - 說明：使用 Python strftime/strptime 語法

- **`time_range`** (必填): 處理時間範圍
  - **`start`**: 起始時間戳記（須符合 `time_format` 格式）
  - **`end`**: 結束時間戳記（須符合 `time_format` 格式）
  - **`dt_hours`**: 時間步間隔（小時）
  - 範例：
    ```yaml
    time_range:
      start: "2019080100"
      end: "2019083100"
      dt_hours: 6
    ```

### ERA5 資料設定

- **`era5.root_dir`** (必填): ERA5 資料檔案的根目錄
  - 範例：`"/home/master/13/dczy/data/NC/ERA5_dt6_stable"`
  - 說明：包含各變數資料夾的目錄

- **`era5.filename_time_format`** (選填，預設值: 與 `time_format` 相同): 檔名中的日期時間格式
  - 範例：`"%Y%m%dT%H"`
  - 說明：用於解析 NetCDF 檔案名稱中的時間資訊

- **`era5.time_variable`** (選填，預設值: `"time"`): NetCDF 檔案內的時間變數名稱
  - 範例：`"valid_time"`

- **`era5.single_level_variables`** (必填): 要處理的單層變數清單
  - 範例：
    ```yaml
    single_level_variables:
      - "q250"
      - "q500"
      - "t2m"
      - "u10"
      - "v10"
    ```
  - 說明：列出所有需要讀取的變數名稱（包含先前的氣壓層變數）

- **`era5.variable_mapping`** (選填): 變數名稱對應表
  - 範例：
    ```yaml
    variable_mapping:
      q250: "q250"
      t2m: "t2m"
    ```
  - 說明：用於將資料檔案中的變數名稱對應到輸出的易讀名稱

### CWB (RWRF) 資料設定

- **`cwb.root_dir`** (必填): RWRF NetCDF 輸出檔案的父目錄
  - 範例：`"/home/master/13/dczy/data/NC/RWRF/RWRF_2019-08"`

- **`cwb.qpepre_path`** (必填): QPEPRE 降水量文字檔案的目錄
  - 範例：`"/home/master/13/dczy/data/qpepre/forai_1hrobs_2019"`
  - 說明：包含 QPEPRE 觀測降水資料的文字檔路徑

- **`cwb.file_patterns`** (選填): 用於定位 WRF 檔案的遞迴 glob 模式
  - 範例：
    ```yaml
    file_patterns:
      - "**/wrfout_d01_*_interp"
    ```
  - 說明：支援萬用字元，用於搜尋符合模式的檔案

- **`cwb.filename_time_format`** (選填，預設值: `"%Y-%m-%d_%H"`): 檔名中的日期時間格式
  - 範例：`"%Y-%m-%d_%H"`
  - 說明：用於從 WRF 檔案名稱中提取時間資訊

- **`cwb.single_level_variables`** (必填): 要擷取的地面/單層 NetCDF 變數
  - 範例：
    ```yaml
    single_level_variables:
      - "T2"
      - "umet10"
      - "vmet10"
      - "qpepre"
    ```

- **`cwb.variable_mapping`** (選填): RWRF 變數的別名對應表
  - 範例：
    ```yaml
    variable_mapping:
      T2: "T2"
      umet10: "umet10"
    ```

### 輸出設定

- **`output.path`** (必填): 輸出 Zarr 資料集的目標路徑
  - 範例：`"/home/master/13/dczy/data/corrdiff_201908_11_10_stable.zarr"`
  - 說明：若路徑已存在，將會被刪除並重新建立

- **`output.zarr_format`** (選填，預設值: 2): Zarr 格式版本
  - 範例：`2`
  - 說明：建議使用 Zarr v2 格式以保持相容性

- **`output.consolidated`** (選填，預設值: null): 是否啟用合併後設資料
  - 範例：`true` 或 `false` 或 `null`
  - 說明：設為 `true` 可提升讀取效能，`false` 或 `null` 則不啟用

### 網格參考設定

- **`grid_reference_file`** (選填): 目標網格的參考 NetCDF 檔案
  - 範例：`"/path/to/reference/grid.nc"` 或 `"null"`
  - 說明：若提供檔案路徑，將從該檔案讀取 XLAT/XLONG 座標；若設為 `null` 或未設定，將根據 `domain-size`、`lon-bounds` 和 `lat-bounds` 自動生成均勻網格

## 命令列參數

- **`--config`** (選填，預設值: `config.yaml`): YAML 設定檔的路徑
  - 範例：`--config nc_to_zarr_config.yaml`

- **`--log-level`** (選填，預設值: `DEBUG`): 日誌輸出層級
  - 可選值：`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`
  - 範例：`--log-level INFO`

## 注意事項

1. **檔案路徑**：所有路徑建議使用絕對路徑以避免錯誤
2. **時間範圍**：確保設定的時間範圍內有對應的資料檔案存在
3. **記憶體使用**：`num_worker` 值越大，記憶體使用量越高，請根據系統資源調整
4. **資料完整性**：程式會自動記錄缺失或無效的資料，並在處理完成後輸出統計報告
5. **輸出覆蓋**：若輸出路徑已存在，程式會自動刪除舊資料並重新寫入