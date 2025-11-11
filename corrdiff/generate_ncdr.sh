#!/bin/bash

output_dir="/home/master/13/dczy/data/corrdiff_output/ncdr_generation"

# --- data generation parameters ---
# Fixed: Removed /code/corrdiff-ncdr from the path
dataset_path="/home/master/13/dczy/data/corrdiff_201908_11_10_test.zarr"
img_shape_x=128
img_shape_y=224
in_channels=[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25]
out_channels=[0,1,2,3,4]

# --- generation parameters ---
num_ensembles=64
times="2019-08-04T00:00:00" # times is List[str]
# Also fixed these paths - removed /code/corrdiff-ncdr
regression_checkpoint_path="/home/master/13/dczy/data/corrdiff_output/regression/checkpoints/checkpoints_regression/UNet.0.500000.mdlus"
diffusion_checkpoint_path="/home/master/13/dczy/data/corrdiff_output/diffusion/checkpoints/checkpoints_diffusion/EDMPrecondSuperResolution.0.500000.mdlus"
inference_nc_output_path="/home/master/13/dczy/data/corrdiff_output/ncdr_generation/ncdr_generation.nc"

python generate.py --config-name="config_generate_taiwan.yaml" \
    hydra.run.dir=$output_dir \
    ++dataset.data_path=$dataset_path \
    ++generation.num_ensembles=$num_ensembles \
    ++generation.times=[$times] \
    ++generation.io.res_ckpt_filename=$diffusion_checkpoint_path \
    ++generation.io.reg_ckpt_filename=$regression_checkpoint_path \
    ++generation.io.output_filename=$inference_nc_output_path \
    ++dataset.img_shape_x=${img_shape_x} \
    ++dataset.img_shape_y=${img_shape_y} \
    ++dataset.in_channels=${in_channels} \
    ++dataset.out_channels=${out_channels} 