#!/usr/bin/env python3
"""
Test script for cwb.py module functions using the test zarr dataset.
Tests all major functionality including:
- _ZarrDataset class methods
- FilterTime class methods  
- ZarrDataset class methods
- Normalization functions
- Data loading and validation
"""

import sys
import numpy as np
from pathlib import Path

# Add parent directory to path to import cwb module
sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets.cwb import (
    _ZarrDataset,
    FilterTime,
    ZarrDataset,
    get_zarr_dataset,
    get_target_normalizations_v1,
    get_target_normalizations_v2,
    is_2021,
    is_not_2021,
)


def print_section(title):
    """Print a formatted section header."""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80 + "\n")


def test_zarr_dataset_basic(zarr_path):
    """Test basic _ZarrDataset functionality."""
    print_section("Testing _ZarrDataset Basic Functionality")
    
    # Test with v1 normalization
    print("Loading dataset with v1 normalization...")
    dataset_v1 = _ZarrDataset(zarr_path, get_target_normalization=get_target_normalizations_v1)
    
    print(f"Dataset path: {dataset_v1.path}")
    print(f"Dataset length: {len(dataset_v1)}")
    print(f"Image shape: {dataset_v1.image_shape()}")
    
    # Test with v2 normalization
    print("\nLoading dataset with v2 normalization...")
    dataset_v2 = _ZarrDataset(zarr_path, get_target_normalization=get_target_normalizations_v2)
    print(f"Dataset length (v2): {len(dataset_v2)}")
    
    return dataset_v1


def test_valid_times(dataset):
    """Test valid times extraction."""
    print_section("Testing Valid Times")
    
    print(f"Total valid times: {len(dataset)}")
    print(f"Valid times array shape: {dataset.valid_times.shape}")
    print(f"Valid times dtype: {dataset.valid_times.dtype}")
    print(f"Number of True values: {np.sum(dataset.valid_times)}")
    print(f"Number of False values: {np.sum(~dataset.valid_times)}")
    
    # Show first 10 valid time indices
    valid_indices = np.where(dataset.valid_times)[0]
    print(f"\nFirst 10 valid time indices: {valid_indices[:10]}")
    
    return valid_indices


def test_time_methods(dataset):
    """Test time-related methods."""
    print_section("Testing Time Methods")
    
    # Get all times
    times = dataset.time()
    print(f"Number of times: {len(times)}")
    print(f"Type of time objects: {type(times[0])}")
    
    # Show first 10 times
    print("\nFirst 10 valid times:")
    for i, time in enumerate(times[:10]):
        print(f"  {i}: {time}")
    
    # Show last 5 times
    print("\nLast 5 valid times:")
    for i, time in enumerate(times[-5:], start=len(times)-5):
        print(f"  {i}: {time}")
    
    return times


def test_channel_metadata(dataset):
    """Test input and output channel metadata."""
    print_section("Testing Channel Metadata")
    
    input_channels = dataset.input_channels()
    output_channels = dataset.output_channels()
    
    print(f"Number of input channels: {len(input_channels)}")
    print("\nInput channels:")
    for i, ch in enumerate(input_channels):
        print(f"  {i}: {ch.name} (level: {ch.level})")
    
    print(f"\nNumber of output channels: {len(output_channels)}")
    print("\nOutput channels:")
    for i, ch in enumerate(output_channels):
        print(f"  {i}: {ch.name} (level: {ch.level})")
    
    return input_channels, output_channels


def test_coordinates(dataset):
    """Test latitude and longitude methods."""
    print_section("Testing Coordinate Methods")
    
    lat = dataset.latitude()
    lon = dataset.longitude()
    
    print(f"Latitude shape: {lat.shape}")
    print(f"Latitude dtype: {lat.dtype}")
    print(f"Latitude range: [{np.min(lat):.4f}, {np.max(lat):.4f}]")
    print(f"Latitude sample (first 3x3):\n{lat[:3, :3]}")
    
    print(f"\nLongitude shape: {lon.shape}")
    print(f"Longitude dtype: {lon.dtype}")
    print(f"Longitude range: [{np.min(lon):.4f}, {np.max(lon):.4f}]")
    print(f"Longitude sample (first 3x3):\n{lon[:3, :3]}")


def test_normalization_info(dataset):
    """Test normalization information."""
    print_section("Testing Normalization Information")
    
    info = dataset.info()
    
    print("Target normalization:")
    target_center, target_scale = info["target_normalization"]
    print(f"  Centers: {target_center}")
    print(f"  Scales: {target_scale}")
    
    print("\nInput normalization:")
    input_center, input_scale = info["input_normalization"]
    print(f"  Centers shape: {input_center.shape}")
    print(f"  Scales shape: {input_scale.shape}")
    print(f"  First 5 centers: {input_center[:5]}")
    print(f"  First 5 scales: {input_scale[:5]}")


def test_data_loading(dataset):
    """Test loading actual data samples."""
    print_section("Testing Data Loading")
    
    # Test loading first sample
    print("Loading first sample (index 0)...")
    target_0, input_0 = dataset[0]
    
    print(f"Target shape: {target_0.shape}")
    print(f"Target dtype: {target_0.dtype}")
    print(f"Target range: [{np.min(target_0):.4f}, {np.max(target_0):.4f}]")
    print(f"Target contains NaN: {np.any(np.isnan(target_0))}")
    
    print(f"\nInput shape: {input_0.shape}")
    print(f"Input dtype: {input_0.dtype}")
    print(f"Input range: [{np.min(input_0):.4f}, {np.max(input_0):.4f}]")
    print(f"Input contains NaN: {np.any(np.isnan(input_0))}")
    
    # Test loading middle sample
    mid_idx = len(dataset) // 2
    print(f"\nLoading middle sample (index {mid_idx})...")
    target_mid, input_mid = dataset[mid_idx]
    
    print(f"Target shape: {target_mid.shape}")
    print(f"Input shape: {input_mid.shape}")
    
    # Test loading last sample
    last_idx = len(dataset) - 1
    print(f"\nLoading last sample (index {last_idx})...")
    target_last, input_last = dataset[last_idx]
    
    print(f"Target shape: {target_last.shape}")
    print(f"Input shape: {input_last.shape}")
    
    return target_0, input_0


def test_normalization_denormalization(dataset, target, input_data):
    """Test normalization and denormalization methods."""
    print_section("Testing Normalization/Denormalization")
    
    # Test output normalization
    print("Testing output normalization/denormalization...")
    target_denorm = dataset.denormalize_output(target[None, ...])[0]
    target_renorm = dataset.normalize_output(target_denorm[None, ...])[0]
    
    print(f"Original target range: [{np.min(target):.4f}, {np.max(target):.4f}]")
    print(f"Denormalized target range: [{np.min(target_denorm):.4f}, {np.max(target_denorm):.4f}]")
    print(f"Renormalized target range: [{np.min(target_renorm):.4f}, {np.max(target_renorm):.4f}]")
    print(f"Roundtrip error: {np.max(np.abs(target - target_renorm)):.6e}")
    
    # Test input normalization
    print("\nTesting input normalization/denormalization...")
    input_denorm = dataset.denormalize_input(input_data[None, ...])[0]
    input_renorm = dataset.normalize_input(input_denorm[None, ...])[0]
    
    print(f"Original input range: [{np.min(input_data):.4f}, {np.max(input_data):.4f}]")
    print(f"Denormalized input range: [{np.min(input_denorm):.4f}, {np.max(input_denorm):.4f}]")
    print(f"Renormalized input range: [{np.min(input_renorm):.4f}, {np.max(input_renorm):.4f}]")
    print(f"Roundtrip error: {np.max(np.abs(input_data - input_renorm)):.6e}")


def test_filter_time(base_dataset):
    """Test FilterTime functionality."""
    print_section("Testing FilterTime Class")
    
    # Test with 2021 filter
    print("Testing is_2021 filter...")
    filtered_2021 = FilterTime(base_dataset, is_2021)
    print(f"Filtered dataset (is_2021) length: {len(filtered_2021)}")
    
    if len(filtered_2021) > 0:
        times_2021 = filtered_2021.time()
        print(f"First 2021 time: {times_2021[0]}")
        print(f"All 2021 years: {set(t.year for t in times_2021)}")
    else:
        print("No times from year 2021 found in dataset")
    
    # Test with not_2021 filter
    print("\nTesting is_not_2021 filter...")
    filtered_not_2021 = FilterTime(base_dataset, is_not_2021)
    print(f"Filtered dataset (is_not_2021) length: {len(filtered_not_2021)}")
    
    if len(filtered_not_2021) > 0:
        times_not_2021 = filtered_not_2021.time()
        print(f"First non-2021 time: {times_not_2021[0]}")
        print(f"All non-2021 years: {set(t.year for t in times_not_2021)}")
        
        # Test that filtered dataset maintains other methods
        print("\nTesting FilterTime preserves dataset methods...")
        print(f"  Image shape: {filtered_not_2021.image_shape()}")
        print(f"  Number of input channels: {len(filtered_not_2021.input_channels())}")
        print(f"  Number of output channels: {len(filtered_not_2021.output_channels())}")
        
        # Test data loading from filtered dataset
        if len(filtered_not_2021) > 0:
            target, input_data = filtered_not_2021[0]
            print(f"  First sample target shape: {target.shape}")
            print(f"  First sample input shape: {input_data.shape}")
    
    return filtered_not_2021


def test_zarr_dataset_wrapper(zarr_path):
    """Test ZarrDataset wrapper class."""
    print_section("Testing ZarrDataset Wrapper Class")
    
    # Test with parameters adjusted for this dataset
    # This dataset has 26 input channels (era5) and 5 output channels (cwb)
    print("Creating ZarrDataset with parameters for test dataset...")
    ds = get_zarr_dataset(
        data_path=zarr_path,
        normalization="v1",
        all_times=True,
        train=False,
        img_shape_x=128,
        img_shape_y=224,
        roll=False,
        add_grid=True,
        in_channels=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),  # First 12 ERA5 channels
        out_channels=(0, 1, 2, 3, 4),  # All 5 CWB channels
    )
    
    print(f"Dataset length: {len(ds)}")
    print(f"Image shape: {ds.image_shape()}")
    print(f"Number of input channels: {len(ds.input_channels())}")
    print(f"Number of output channels: {len(ds.output_channels())}")
    
    print("\nInput channels after selection:")
    for i, ch in enumerate(ds.input_channels()):
        print(f"  {i}: {ch.name} (level: {ch.level})")
    
    print("\nOutput channels after selection:")
    for i, ch in enumerate(ds.output_channels()):
        print(f"  {i}: {ch.name} (level: {ch.level})")
    
    # Test data loading
    print("\nLoading first sample from wrapped dataset...")
    target, input_data = ds[0]
    print(f"Target shape: {target.shape}")
    print(f"Input shape: {input_data.shape}")
    
    # Test time methods
    times = ds.time()
    print(f"\nNumber of times: {len(times)}")
    print(f"First time: {times[0]}")
    print(f"Last time: {times[-1]}")
    
    return ds


def test_zarr_raw_data(zarr_path):
    """Test raw zarr data structure."""
    print_section("Testing Raw Zarr Data Structure")
    
    import zarr
    group = zarr.open_consolidated(zarr_path)
    
    print("Zarr group keys:")
    for key in sorted(group.keys()):
        print(f"  {key}")
    
    print("\nCWB data:")
    print(f"  Shape: {group['cwb'].shape}")
    print(f"  Dtype: {group['cwb'].dtype}")
    
    print("\nERA5 data:")
    print(f"  Shape: {group['era5'].shape}")
    print(f"  Dtype: {group['era5'].dtype}")
    
    print("\nCWB valid array:")
    cwb_valid = group['cwb_valid'][:]
    print(f"  Shape: {cwb_valid.shape}")
    print(f"  Dtype: {cwb_valid.dtype}")
    print(f"  First 10 values: {cwb_valid[:10]}")
    
    print("\nERA5 valid array:")
    era5_valid = group['era5_valid'][:]
    print(f"  Shape: {era5_valid.shape}")
    print(f"  Dtype: {era5_valid.dtype}")
    print(f"  All channels valid for first 10 times: {np.all(era5_valid[:10], axis=-1)}")
    
    print("\nCWB variables:")
    cwb_vars = group['cwb_variable'][:]
    for i, var in enumerate(cwb_vars):
        print(f"  {i}: {var}")
    
    print("\nERA5 variables:")
    era5_vars = group['era5_variable'][:]
    for i, var in enumerate(era5_vars):
        print(f"  {i}: {var}")
    
    print("\nTime coordinate:")
    print(f"  Shape: {group['time'].shape}")
    print(f"  Units: {group['time'].attrs.get('units', 'N/A')}")
    print(f"  First 5 values: {group['time'][:5]}")


def main():
    """Main test runner."""
    zarr_path = "/home/master/13/dczy/data/corrdiff_201908_11_10_test.zarr"
    
    print("=" * 80)
    print("  CWB Dataset Testing Suite")
    print("  Dataset:", zarr_path)
    print("=" * 80)
    
    try:
        # Test raw zarr structure
        test_zarr_raw_data(zarr_path)
        
        # Test _ZarrDataset
        base_dataset = test_zarr_dataset_basic(zarr_path)
        
        # Test valid times
        valid_indices = test_valid_times(base_dataset)
        
        # Test time methods
        times = test_time_methods(base_dataset)
        
        # Test channel metadata
        input_channels, output_channels = test_channel_metadata(base_dataset)
        
        # Test coordinates
        test_coordinates(base_dataset)
        
        # Test normalization info
        test_normalization_info(base_dataset)
        
        # Test data loading
        target, input_data = test_data_loading(base_dataset)
        
        # Test normalization/denormalization
        test_normalization_denormalization(base_dataset, target, input_data)
        
        # Test FilterTime
        filtered_dataset = test_filter_time(base_dataset)
        
        # Test ZarrDataset wrapper
        wrapped_dataset = test_zarr_dataset_wrapper(zarr_path)
        
        print_section("All Tests Completed Successfully!")
        
    except Exception as e:
        print(f"\n{'='*80}")
        print(f"ERROR: Test failed with exception:")
        print(f"{'='*80}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
