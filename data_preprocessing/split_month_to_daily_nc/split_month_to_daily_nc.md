# 月尺度 NetCDF → 小時檔案：實務指引

> 將 ERA5 等「月尺度」NetCDF 分割為「每小時」小檔，降低記憶體尖峰、提升轉檔穩定性與並行效率。

---

## 為什麼先切成小時檔？

- **避免記憶體暴衝**：直接把整月 `.nc` 平行轉成 Zarr，會同時載入「所有變數 × 全部時間步」，RAM 會隨處理程序數線性增加，容易耗盡記憶體。
- **細粒度批次處理**：先用 `split_month_to_daily_nc.py` 依 `dt_hours` 切出小時檔（建議 **1 小時**），再分批轉 Zarr。單批載入的檔案量更小，**平行更安全**。

---

## 快速開始（Quick Start）

1. **建立 YAML 設定**
   - 以 `data_preprocessing/split_month_to_daily_nc/split_month_to_daily_nc.yaml` 為模板。
   - 指定：
     - `root_dir`：月資料所在目錄
     - `output_dir`：小時檔輸出目錄
     - `dt_hours: 6`：確保每 6 小時一檔
     - `time_variable`：原檔時間欄位名稱
   - 將**所有變數**列入 `variables`；**不再使用** `pressure_variables`，只需在 `variable_mapping` 補齊實際欄位名稱。

2. **執行切分**
   ```bash
   python data_preprocessing/split_month_to_daily_nc/split_month_to_daily_nc.py      --config data_preprocessing/split_month_to_daily_nc/split_month_to_daily_nc.yaml      --workers 20      --log-level INFO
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

## 參考目錄結構

```
<root_dir>/
  ├─ mslp_202101.nc
  ├─ q850_202101.nc
  └─ t500_202101.nc

<output_dir>/
  ├─ mslp/
  │   ├─ mslp_20210101T00.nc
  │   ├─ mslp_20210101T01.nc
  │   └─ ...
  ├─ q850/
  │   └─ q850_20210101T00.nc
  └─ t500/
      └─ t500_20210101T00.nc
```

---

## YAML 設定重點

| 欄位               | 說明                                                                                  | 範例/建議                          |
|--------------------|---------------------------------------------------------------------------------------|------------------------------------|
| `root_dir`         | 月資料所在目錄，支援遞迴搜尋 `variable*.nc`                                           | `/data/era5/monthly/2021-01`       |
| `output_dir`       | 小時檔輸出目錄；會自動建立                                                            | `/data/era5/hourly/2021-01`        |
| `time_variable`    | 原檔時間變數名稱                                                                      | `valid_time`                        |
| `dt_hours`         | 輸出解析度（小時）                                                                    | `1`（建議）                        |
| `variables`        | **全部**欲處理的變數（含定壓層，如 `q850`、`t500` 等）                                | `["mslp","q850","t500"]`           |
| `variable_mapping` | 檔名與 NetCDF 內欄位不一致時的對應關係                                                | `{"mslp": "msl"}`                  |

> [!TIP]
> 若來源檔案的時間座標單位不一致（例如 `hours since ...` 或 `seconds since ...`），程式會統一正規化為 `hours since 1970-01-01 00:00:00`，後續 Zarr 端更好對齊。

---

## 範例：最小可行 YAML

```yaml
root_dir: /data/era5/monthly/2021-01
output_dir: /data/era5/hourly/2021-01
time_variable: valid_time
dt_hours: 1

variables:
  - mslp
  - q850
  - t500

variable_mapping:
  mslp: msl   # 當檔名與 NetCDF 欄位不同時使用
```

---

## 性能與資源建議

- **Workers**：從節點 CPU 實體核心數的 50–75% 起跑，逐步壓測（觀察系統 RAM 與 I/O）。

> [!WARNING]
> 如果來源月檔包含**缺漏時間步**或**混合時區/曆法定義**，請先以檢核腳本掃描與修正，避免在切分階段才爆出例外並中斷整批流程。

---

## 常見情境與對策

- **變數欄位名稱不一致**  
  使用 `variable_mapping` 統一對應，如 `mslp → msl`。
- **只需特定時段**  
  可先在 YAML 加入時間篩選（若工具支援）或先行以外部腳本預篩檔案。
- **後續 Zarr 合併**  
  以「變數 × 日期」為批次單位，並行合併時對每批設置合理的 chunk 與壓縮策略。

---

## 小結

- 先切成**每小時**小檔 → 再批次轉 Zarr  
- 極大幅降低記憶體峰值、提升平行穩定度  
- 統一時間座標，讓下游整合更容易

---
