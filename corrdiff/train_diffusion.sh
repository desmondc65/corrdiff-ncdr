#!/bin/bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

corrdiff_train="/home/master/13/dczy/code/corrdiff-ncdr/corrdiff/train.py"

config="--config-name config_training_taiwan_diffusion.yaml"

# --- Training parameters ---
batch_size=16
training_output_dir="/home/master/13/dczy/data/corrdiff_output/diffusion"
regression_checkpoint_path="/home/master/13/dczy/data/corrdiff_output/regression/checkpoints/checkpoints_regression/UNet.0.500000.mdlus"
training_duration_number_of_samples=525000
print_progress_freq=1000
save_checkpoint_freq=25000
save_n_recent_checkpoints=10
validation_freq=1000
validation_steps=5


# --- Dataset parameters ---
zarr_dataset_path="/home/master/13/dczy/data/corrdiff_201908_11_10_test.zarr"
img_shape_x=128
img_shape_y=224
# 
in_channels=[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25]
out_channels=[0,1,2,3,4]

# --- Train/Validation Split ---
# Cutoff date for splitting train and validation datasets
# Format: 'YYYY-MM-DD' or 'YYYYMMDD' or 'YYYY-MM-DD HH:MM:SS'
# Times before this date are used for training, times on or after for validation
# 
# Examples based on your dataset (2019-08-01 to 2019-08-31):
#   cutoff_date="2019-08-20"       -> Train: Aug 1-19, Valid: Aug 20-31
#   cutoff_date="2019-08-25"       -> Train: Aug 1-24, Valid: Aug 25-31
#   cutoff_date="2019-08-20 12:00:00" -> Train: before Aug 20 12:00, Valid: Aug 20 12:00 onwards
# 
# Leave empty (cutoff_date="") or comment out to use default year 2021 split
cutoff_date="2019-08-20"

# --- Model parameters ---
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

# Build cutoff_date argument if set
cutoff_date_arg=""
if [ -n "${cutoff_date}" ]; then
    cutoff_date_arg="++dataset.cutoff_date=${cutoff_date}"
fi

# execute training
python3 ${corrdiff_train} ${config} \
    hydra.run.dir=${training_output_dir} \
    ++dataset.data_path=${zarr_dataset_path} \
    ++dataset.img_shape_x=${img_shape_x} \
    ++dataset.img_shape_y=${img_shape_y} \
    ++dataset.in_channels=${in_channels} \
    ++dataset.out_channels=${out_channels} \
    ${cutoff_date_arg} \
    ++training.hp.total_batch_size=${batch_size} \
    ++training.hp.training_duration=${training_duration_number_of_samples} \
    ++training.perf.use_apex_gn=False \
	  ++training.perf.torch_compile=False \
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
