#!/bin/bash
#SBATCH --job-name=corr_gen   # Changed for clarity
#SBATCH --partition=normal
#SBATCH --account=MST111414
#SBATCH --nodes=1                         # Already set to 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gpus-per-node=1                 # MODIFIED: Changed from 8 to 4
#SBATCH --time=48:00:00
#SBATCH --output=/work/jasjou71/code/corrdiff-ncdr/corrdiff/nano5_output/generate/%x/%j.out # Changed for clarity
#SBATCH --error=/work/jasjou71/code/corrdiff-ncdr/corrdiff/nano5_output/generate/%x/%j.err  # Changed for clarity
#SBATCH --export=ALL

# --- Environment setup ---
export NPROC=$SLURM_GPUS_ON_NODE

# Initialize Conda (Standard method for Slurm scripts)
source $(conda info --base)/etc/profile.d/conda.sh
conda activate corrdiff_env

# --- 輸出與路徑設定 ---
output_dir="/work/jasjou71/code/corrdiff-ncdr/corrdiff/nano5_output/generate"
# !!! 請修改 output_dir，決定本次推論的 Hydra 輸出資料夾

# --- 資料集與影像參數 ---
dataset_path="/work/jasjou71/data/test_1_month_data/corrdiff_zarr"
# !!! 請指向實際的 Zarr 資料集
img_shape_x=128
img_shape_y=224
# 輸入 channel 對照：0=q250, 1=q500, 2=q850, 3=q1000, 4=t250, 5=t500, 6=t850, 7=t1000,
# 8=u250, 9=u500, 10=u850, 11=u1000, 12=v250, 13=v500, 14=v850, 15=v1000,
# 16=z250, 17=z500, 18=z850, 19=z1000, 20=u10, 21=v10, 22=mslp, 23=tcwv, 24=sp, 25=t2m
in_channels=[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25]
# 輸出 channel 對照：0=T2, 1=umet10, 2=vmet10, 3=qpepre
out_channels=[0,1,2,3]

# --- 生成參數 ---
num_ensembles=64
times="2022-01-21T00:00:00" # times 以 ISO 8601 字串列表形式傳入
# !!! 自行替換為欲推論的時間點，若多個時間可使用逗點分隔，例如 times="2021-02-02T00:00:00,2021-03-02T00:00:00"

# --- 模型權重與輸出檔 ---
regression_checkpoint_path="/work/jasjou71/code/corrdiff-ncdr/corrdiff/nano5_output/valid/corrdiff_regression/checkpoints/checkpoints_regression/UNet.0.200000.mdlus"
# !!! 改為實際回歸模型 checkpoint (.mdlus)的路徑
diffusion_checkpoint_path="/work/jasjou71/code/corrdiff-ncdr/corrdiff/nano5_output/test_1_month_corr_diff/checkpoints/checkpoints_diffusion/EDMPrecondSuperResolution.0.250048.mdlus"
# !!! 改為實際 diffusion 模型 checkpoint (.mdlus)的路徑
inference_nc_output_path="/work/jasjou71/code/corrdiff-ncdr/corrdiff/nano5_output/generate/ncdr_generation.nc"
# !!! 指定 NetCDF 推論輸出檔路徑

srun --mpi=pmix bash -lc "
python generate.py --config-name="config_generate_taiwan.yaml" \
    hydra.run.dir=${output_dir} \
    ++dataset.data_path=${dataset_path} \
    ++generation.num_ensembles=${num_ensembles} \
    ++generation.times=[${times}] \
    ++generation.io.res_ckpt_filename=${diffusion_checkpoint_path} \
    ++generation.io.reg_ckpt_filename=${regression_checkpoint_path} \
    ++generation.io.output_filename=${inference_nc_output_path} \
    ++dataset.img_shape_x=${img_shape_x} \
    ++dataset.img_shape_y=${img_shape_y} \
    ++dataset.in_channels=${in_channels} \
    ++dataset.out_channels=${out_channels}
"