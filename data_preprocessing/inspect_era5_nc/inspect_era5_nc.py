#!/usr/bin/env python3
"""
inspect_era5_nc.py

Usage:
    python inspect_era5_nc.py path/to/file.nc

Prints:
  - Global attributes
  - Dimensions
  - Variables (name, dtype, shape)
  - Detailed info about any "time-like" variables:
      * name, dimensions, dtype, size
      * all attributes (especially 'units' and 'calendar')
      * first few raw numeric time values
      * first few decoded datetimes using cftime.num2date
"""

import sys
from typing import Iterable

import netCDF4 as nc
import numpy as np
import cftime


def _is_time_variable(name: str, var) -> bool:
    """Heuristic to decide if a variable represents time."""
    lname = name.lower()
    if lname == "time" or lname.endswith("_time") or lname.startswith("time_"):
        return True

    units = getattr(var, "units", "")
    if isinstance(units, str) and "since" in units:
        # e.g. "hours since 1970-01-01 00:00:00"
        return True

    return False


def _print_global_attributes(ds: nc.Dataset) -> None:
    print("=== Global attributes ===")
    if not ds.__dict__:
        print("  (none)")
        return

    for k, v in ds.__dict__.items():
        print(f"  {k} = {v!r}")
    print()


def _print_dimensions(ds: nc.Dataset) -> None:
    print("=== Dimensions ===")
    if not ds.dimensions:
        print("  (none)")
        return

    for name, dim in ds.dimensions.items():
        print(f"  {name}: size={len(dim)}, is_unlimited={dim.isunlimited()}")
    print()


def _print_variables_summary(ds: nc.Dataset) -> None:
    print("=== Variables (summary) ===")
    if not ds.variables:
        print("  (none)")
        return

    for name, var in ds.variables.items():
        print(
            f"  {name}: dimensions={var.dimensions}, "
            f"dtype={var.dtype}, shape={var.shape}"
        )
    print()


def _print_time_variable_detail(name: str, var) -> None:
    print(f"=== Time variable: {name} ===")
    print(f"  name       : {name}")
    print(f"  dimensions : {var.dimensions}")
    print(f"  dtype      : {var.dtype}")
    print(f"  shape      : {var.shape}")
    print(f"  size       : {var.size}")

    # Attributes
    print("  attributes :")
    if var.__dict__:
        for k, v in var.__dict__.items():
            print(f"    {k} = {v!r}")
    else:
        print("    (none)")

    units = getattr(var, "units", None)
    calendar = getattr(var, "calendar", "standard")

    print("\n  Time encoding:")
    print(f"    units    : {units!r}")
    print(f"    calendar : {calendar!r}")

    # Read a small slice of the data
    try:
        data = var[:]
    except Exception as e:
        print(f"    Could not read data from time variable: {e}")
        print()
        return

    if hasattr(data, "mask"):
        data = np.array(data.filled())  # convert masked array to plain ndarray

    # Flatten and take first N values for display
    flat = data.ravel()
    n_show = min(10, flat.size)
    print(f"\n  First {n_show} raw numeric time values:")
    for i in range(n_show):
        print(f"    index {i}: raw = {flat[i]!r}")

    if units is None:
        print("\n  No 'units' attribute found; cannot decode with cftime.num2date.")
        print()
        return

    print("\n  Decoded time values using cftime.num2date:")
    try:
        subset = flat[:n_show]
        decoded: Iterable[cftime.datetime] = cftime.num2date(
            subset, units=units, calendar=calendar
        )
        for i, (raw, dt) in enumerate(zip(subset, decoded)):
            print(f"    index {i}: raw = {raw!r} -> decoded = {dt!r}")
    except Exception as e:
        print(f"    Failed to decode using cftime.num2date: {e!r}")
    print()


def inspect_file(path: str) -> None:
    print(f"Opening NetCDF file: {path}")
    with nc.Dataset(path, mode="r") as ds:
        print()
        _print_global_attributes(ds)
        _print_dimensions(ds)
        _print_variables_summary(ds)

        # Time-like variables
        time_vars = [
            (name, var)
            for name, var in ds.variables.items()
            if _is_time_variable(name, var)
        ]

        if not time_vars:
            print("=== Time variables ===")
            print("  (no obvious time-like variables found)")
            return

        for name, var in time_vars:
            _print_time_variable_detail(name, var)


def main(argv: list[str]) -> None:
    if len(argv) != 2:
        print("Usage: python inspect_era5_nc.py path/to/file.nc", file=sys.stderr)
        sys.exit(1)

    path = argv[1]
    inspect_file(path)


if __name__ == "__main__":
    main(sys.argv)
