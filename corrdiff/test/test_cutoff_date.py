#!/usr/bin/env python3
"""
Test script to verify cutoff_date filtering works correctly with the dataset.
"""

import sys
sys.path.insert(0, '/home/master/13/dczy/code/corrdiff-ncdr/corrdiff')

from datasets.cwb import get_zarr_dataset

def test_cutoff_date_split():
    """Test that cutoff_date correctly splits the dataset."""
    
    zarr_path = "/home/master/13/dczy/data/corrdiff_201908_11_10_test.zarr"
    cutoff_date = "2019-08-20"
    
    print("=" * 80)
    print("Testing Cutoff Date Split")
    print("=" * 80)
    print(f"Dataset path: {zarr_path}")
    print(f"Cutoff date: {cutoff_date}")
    print()
    
    # Create training dataset (before cutoff_date)
    print("Loading TRAINING dataset (times before cutoff_date)...")
    train_dataset = get_zarr_dataset(
        data_path=zarr_path,
        train=True,
        cutoff_date=cutoff_date,
        in_channels=[0, 1, 2, 3, 4],
        out_channels=[0, 1, 2, 3, 4],
        img_shape_x=128,
        img_shape_y=224,
    )
    
    # Create validation dataset (on or after cutoff_date)
    print("Loading VALIDATION dataset (times on or after cutoff_date)...")
    valid_dataset = get_zarr_dataset(
        data_path=zarr_path,
        train=False,
        cutoff_date=cutoff_date,
        in_channels=[0, 1, 2, 3, 4],
        out_channels=[0, 1, 2, 3, 4],
        img_shape_x=128,
        img_shape_y=224,
    )
    
    print()
    print("=" * 80)
    print("Results")
    print("=" * 80)
    
    # Get time information
    train_times = train_dataset.time()
    valid_times = valid_dataset.time()
    
    print(f"\nTraining dataset:")
    print(f"  Number of samples: {len(train_dataset)}")
    print(f"  First time: {train_times[0]}")
    print(f"  Last time: {train_times[-1]}")
    
    print(f"\nValidation dataset:")
    print(f"  Number of samples: {len(valid_dataset)}")
    print(f"  First time: {valid_times[0]}")
    print(f"  Last time: {valid_times[-1]}")
    
    print(f"\nTotal samples: {len(train_dataset) + len(valid_dataset)}")
    
    # Verify split
    print("\n" + "=" * 80)
    print("Verification")
    print("=" * 80)
    
    # Check that all training times are before cutoff
    cutoff_parts = cutoff_date.split('-')
    cutoff_tuple = (int(cutoff_parts[0]), int(cutoff_parts[1]), int(cutoff_parts[2]), 0, 0, 0)
    
    all_train_before = all(
        (t.year, t.month, t.day, getattr(t, 'hour', 0), getattr(t, 'minute', 0), getattr(t, 'second', 0)) < cutoff_tuple
        for t in train_times
    )
    
    all_valid_after = all(
        (t.year, t.month, t.day, getattr(t, 'hour', 0), getattr(t, 'minute', 0), getattr(t, 'second', 0)) >= cutoff_tuple
        for t in valid_times
    )
    
    print(f"✓ All training times are before {cutoff_date}: {all_train_before}")
    print(f"✓ All validation times are on or after {cutoff_date}: {all_valid_after}")
    
    if all_train_before and all_valid_after:
        print("\n✅ SUCCESS: Dataset split is working correctly!")
    else:
        print("\n❌ ERROR: Dataset split is not working as expected!")
        return False
    
    # Print sample times from each dataset
    print("\n" + "=" * 80)
    print("Sample Times")
    print("=" * 80)
    print("\nFirst 5 training times:")
    for i, t in enumerate(train_times[:5]):
        print(f"  {i}: {t}")
    
    print("\nLast 5 training times:")
    for i, t in enumerate(train_times[-5:], start=len(train_times)-5):
        print(f"  {i}: {t}")
    
    print("\nFirst 5 validation times:")
    for i, t in enumerate(valid_times[:5]):
        print(f"  {i}: {t}")
    
    print("\nLast 5 validation times:")
    for i, t in enumerate(valid_times[-5:], start=len(valid_times)-5):
        print(f"  {i}: {t}")
    
    return True


if __name__ == "__main__":
    try:
        success = test_cutoff_date_split()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
