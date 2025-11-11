# Corrdiff-NCDR （Rwrf、Era5、Qpepre客製版本）

## 引用

本專案引用自Nvidia [Physicsnemo](https://github.com/NVIDIA/physicsnemo)裡的**Corrdiff**模型，並針對台灣氣象資料進行修改與擴充。

This work is adapted from Nvidia [Physicsnemo's](https://github.com/NVIDIA/physicsnemo) Corrdiff model and has been modified and extended for Taiwan's meteorological data.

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