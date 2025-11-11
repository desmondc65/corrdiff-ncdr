# Corrdiff-NCDR （Rwrf、Era5、Qpepre客製版本）

## 引用

本專案引用自Nvidia [Physicsnemo](https://github.com/NVIDIA/physicsnemo)裡的**Corrdiff**模型，並針對台灣氣象資料進行修改與擴充。

This work is adapted from Nvidia [Physicsnemo's](https://github.com/NVIDIA/physicsnemo) Corrdiff model and has been modified and extended for Taiwan's meteorological data.

## 資料預處理 
待補充

## 模型訓練

1. Regression模型訓練腳本：`corrdiff/train_regression.sh`
需修改以下參數：
```bash
corrdiff_train=#train.py的路徑#
training_output_dir=#訓練結果輸出路徑#
zarr_dataset_path=#zarr資料集路徑#
cutoff_date=#資料集切割日期#
```
  其他參數可視需求調整。

2. Diffusion模型訓練腳本：`corrdiff/train_diffusion.sh`
需修改以下參數：
```bash
corrdiff_train=#train.py的路徑#
training_output_dir=#訓練結果輸出路徑#
regression_checkpoint_path=#Regression模型檢查點路徑#
zarr_dataset_path=#zarr資料集路徑#
cutoff_date=#資料集切割日期#
```

## 其他
待補充