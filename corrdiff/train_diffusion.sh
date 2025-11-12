#!/bin/bash
echo "=== 使用 nvidia-smi 檢查可用 GPU（請依輸出調整 CUDA_VISIBLE_DEVICES 或 Torchrun 設定） ==="
nvidia-smi
echo "==========================================================================="
export CUDA_VISIBLE_DEVICES=2,3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # 避免顯存碎片化

# --- Torchrun 設定 ---
number_of_nodes=1
gpus_per_node=2

corrdiff_train="/home/master/13/dczy/code/corrdiff-ncdr/corrdiff/train.py"

config="--config-name config_training_taiwan_diffusion.yaml"

# --- 訓練參數 ---
# batch_size 請設定為 GPU 數量 (gpus_per_node * number_of_nodes) 的倍數，以確保每張卡獲得同等樣本
batch_size=16
training_output_dir="/project/n/desmond/corrdiff_output/diffusion"
# !!! 請修改 training_output_dir 為可寫入的輸出路徑（儲存 diffusion checkpoint 與紀錄）
regression_checkpoint_path="/project/n/desmond/corrdiff_output/regression/checkpoints/checkpoints_regression/UNet.0.500000.mdlus"
# !!! 請填入前一步 regression 訓練完成後的 checkpoint.mdlus 真實路徑
training_duration_number_of_samples=525000
print_progress_freq=1000
save_checkpoint_freq=25000
save_n_recent_checkpoints=10
validation_freq=1000
validation_steps=5

# --- Hyperparameters (base_all.yaml 指標) ---
batch_size_per_gpu="auto"
learning_rate=0.0002
grad_clip_threshold=null
lr_decay=1
lr_rampup=0
lr_decay_rate=500000

# --- 資料集參數 ---
zarr_dataset_path="/project/n/desmond/corrdiff_201908_11_10_test.zarr"
# !!! 請修改 zarr_dataset_path 以指向實際 Zarr 資料集路徑
img_shape_x=128
img_shape_y=224
# 輸入 channel 對照：0=q250, 1=q500, 2=q850, 3=q1000, 4=t250, 5=t500, 6=t850, 7=t1000,
# 8=u250, 9=u500, 10=u850, 11=u1000, 12=v250, 13=v500, 14=v850, 15=v1000,
# 16=z250, 17=z500, 18=z850, 19=z1000, 20=u10, 21=v10, 22=mslp, 23=tcwv, 24=sp, 25=t2m
in_channels=[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25]
# 輸出 channel 對照：0=T2, 1=umet10, 2=vmet10, 3=qpepre
out_channels=[0,1,2,3]

# --- 訓練/驗證切分 ---
# 根據 cutoff_date 切分訓練與驗證資料
# 格式：'YYYY-MM-DD' 或 'YYYYMMDD' 或 'YYYY-MM-DD HH:MM:SS'
# 此日期（含時間）之前為訓練資料，當日/之後為驗證資料
# 
# 依 2019-08-01 至 2019-08-31 的資料範例：
#   cutoff_date="2019-08-20"       -> 訓練：8/1-8/19，驗證：8/20-8/31
#   cutoff_date="2019-08-25"       -> 訓練：8/1-8/24，驗證：8/25-8/31
#   cutoff_date="2019-08-20 12:00:00" -> 訓練：8/20 12:00 前，驗證：8/20 12:00 起
# 
# 若留空 (cutoff_date="") 或註解掉，將使用預設的 2021 年切分
cutoff_date="2019-08-20"

# --- 模型參數 ---
unetblock=(1 2 2 2)
mult=1
pylist=""
for aa in ${unetblock[@]}
do
  mult=$[${mult}*${aa}]
  pylist=${pylist}"${aa},"
done

unetblock=[${pylist:0:-1}]
self_att=[$[${img_shape_y}/${mult}]]
model_channels=64
dataloader_workers=4
songunet_checkpoint_level=0

# 建立 cutoff_date 參數（如有設定）
cutoff_date_arg=""
if [ -n "${cutoff_date}" ]; then
    cutoff_date_arg="++dataset.cutoff_date=${cutoff_date}"
fi

# 執行訓練（使用 torchrun 啟動多 GPU）
torchrun --standalone --nnodes=${number_of_nodes} --nproc_per_node=${gpus_per_node} ${corrdiff_train} ${config} \
    hydra.run.dir=${training_output_dir} \
    ++dataset.data_path=${zarr_dataset_path} \
    ++dataset.img_shape_x=${img_shape_x} \
    ++dataset.img_shape_y=${img_shape_y} \
    ++dataset.in_channels=${in_channels} \
    ++dataset.out_channels=${out_channels} \
    ${cutoff_date_arg} \
    ++training.hp.total_batch_size=${batch_size} \
    ++training.hp.batch_size_per_gpu=${batch_size_per_gpu} \
    ++training.hp.training_duration=${training_duration_number_of_samples} \
    ++training.hp.lr=${learning_rate} \
    ++training.hp.grad_clip_threshold=${grad_clip_threshold} \
    ++training.hp.lr_decay=${lr_decay} \
    ++training.hp.lr_rampup=${lr_rampup} \
    ++training.hp.lr_decay_rate=${lr_decay_rate} \
    ++training.perf.use_apex_gn=False \
	  ++training.perf.torch_compile=False \
    ++training.perf.dataloader_workers=${dataloader_workers} \
    ++training.perf.songunet_checkpoint_level=${songunet_checkpoint_level} \
    ++training.hp.fp_optimizations=amp-bf16 \
    ++training.io.metrics_dir=${training_output_dir}/metrics \
    ++training.io.checkpoint_dir=${training_output_dir}/checkpoints \
    ++training.io.regression_checkpoint_path=${regression_checkpoint_path} \
    ++training.io.print_progress_freq=${print_progress_freq} \
    ++training.io.save_checkpoint_freq=${save_checkpoint_freq} \
    ++training.io.save_n_recent_checkpoints=${save_n_recent_checkpoints} \
    ++training.io.validation_freq=${validation_freq} \
    ++training.io.validation_steps=${validation_steps} \
    ++model.model_args.channel_mult=${unetblock} \
    ++model.model_args.attn_resolutions=${self_att} \
    ++model.model_args.model_channels=${model_channels} \
