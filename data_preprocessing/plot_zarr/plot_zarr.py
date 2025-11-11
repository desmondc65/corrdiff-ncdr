#!/usr/bin/env python3
"""
Script to plot ERA5 or RWRF variables from a Zarr dataset.

Usage:
    python plot_zarr.py <zarr_path>.zarr --source era5 --variable "u@500" --time 0
    python plot_zarr.py <zarr_path>.zarr --source cwb --variable "tk_p@850" --time 5
    python plot_zarr.py <zarr_path>.zarr --list-variables
    python plot_zarr.py <zarr_path>.zarr --list-times
"""

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# Set up logger
LOGGER = logging.getLogger(__name__)


def list_variables(zarr_path: Path) -> None:
    """List all available variables in the Zarr dataset."""
    LOGGER.info("Opening Zarr dataset: %s", zarr_path)
    print(f"\nOpening Zarr dataset: {zarr_path}")
    ds = xr.open_zarr(zarr_path, consolidated=True)
    LOGGER.info("Successfully opened Zarr dataset")
    
    print("\n" + "=" * 80)
    print("AVAILABLE VARIABLES")
    print("=" * 80)
    
    # ERA5 variables
    if 'era5_channel' in ds.coords:
        era5_channels = ds.coords['era5_channel'].values
        print(f"\nERA5 Variables ({len(era5_channels)} channels):")
        print("-" * 80)
        for i, channel in enumerate(era5_channels):
            # Get variable name and pressure if available
            if 'era5_variable' in ds:
                var_name = ds['era5_variable'].values[i]
                pressure = ds['era5_pressure'].values[i]
                # Determine spatial size if possible
                size_str = "N/A"
                try:
                    if 'era5' in ds:
                        data_var = ds['era5']
                        # Use first available time if time coordinate exists
                        if 'time' in ds.coords and len(ds.coords['time']) > 0:
                            arr = data_var.isel(time=0).sel({'era5_channel': channel})
                        else:
                            arr = data_var.sel({'era5_channel': channel})
                        vals = arr.values
                        if hasattr(vals, 'shape') and len(vals.shape) >= 2:
                            nlat, nlon = vals.shape[-2], vals.shape[-1]
                            # Correct: lat=y-axis (south-north), lon=x-axis (west-east)  
                            size_str = f"x: {nlon}, y: {nlat}"
                        elif hasattr(vals, 'shape') and len(vals.shape) == 1:
                            size_str = f"x: {vals.shape[0]}, y: 1"
                except Exception:
                    # If anything goes wrong, leave size as N/A
                    size_str = "N/A"

                if np.isnan(pressure):
                    print(f"  {channel:20s} - {var_name} (surface) - size ({size_str})")
                else:
                    print(f"  {channel:20s} - {var_name} ({int(pressure)} hPa) - size ({size_str})")
            else:
                print(f"  {channel}")
    
    # RWRF variables
    if 'cwb_channel' in ds.coords:
        cwb_channels = ds.coords['cwb_channel'].values
        print(f"\nRWRF Variables ({len(cwb_channels)} channels):")
        print("-" * 80)
        for i, channel in enumerate(cwb_channels):
            # Get variable name and pressure if available
            if 'cwb_variable' in ds:
                var_name = ds['cwb_variable'].values[i]
                pressure = ds['cwb_pressure'].values[i]
                # Determine spatial size if possible
                size_str = "N/A"
                try:
                    if 'cwb' in ds:
                        data_var = ds['cwb']
                        if 'time' in ds.coords and len(ds.coords['time']) > 0:
                            arr = data_var.isel(time=0).sel({'cwb_channel': channel})
                        else:
                            arr = data_var.sel({'cwb_channel': channel})
                        vals = arr.values
                        if hasattr(vals, 'shape') and len(vals.shape) >= 2:
                            nlat, nlon = vals.shape[-2], vals.shape[-1]
                            size_str = f"x: {nlat}, y: {nlon}"
                        elif hasattr(vals, 'shape') and len(vals.shape) == 1:
                            size_str = f"x: {vals.shape[0]}, y: 1"
                except Exception:
                    size_str = "N/A"

                if np.isnan(pressure):
                    print(f"  {channel:20s} - {var_name} (surface) - size ({size_str})")
                else:
                    print(f"  {channel:20s} - {var_name} ({int(pressure)} hPa) - size ({size_str})")
            else:
                print(f"  {channel}")
    
    print("\n" + "=" * 80)
    ds.close()


def list_times(zarr_path: Path) -> None:
    """List all available timesteps in the Zarr dataset."""
    LOGGER.info("Opening Zarr dataset: %s", zarr_path)
    print(f"\nOpening Zarr dataset: {zarr_path}")
    ds = xr.open_zarr(zarr_path, consolidated=True)
    LOGGER.info("Successfully opened Zarr dataset")
    
    print("\n" + "=" * 80)
    print("AVAILABLE TIMESTEPS")
    print("=" * 80)
    
    if 'time' in ds.coords:
        times = ds.coords['time'].values
        print(f"\nTotal timesteps: {len(times)}")
        
        # Count valid overlaps
        era5_valid_count = 0
        cwb_valid_count = 0
        both_valid_count = 0
        
        print("-" * 80)
        for i, time in enumerate(times):
            # Convert numpy datetime64 to Python datetime
            time_dt = datetime.utcfromtimestamp(time.astype('datetime64[ns]').astype('int64') / 1e9)
            
            # Check validity flags
            era5_valid = True
            cwb_valid = True
            
            if 'era5_valid' in ds:
                era5_valid = ds['era5_valid'].values[i].all()
                
            if 'cwb_valid' in ds:
                # cwb_valid is now 2D (time, cwb_channel), so check if all channels are valid
                cwb_valid = ds['cwb_valid'].values[i].all()
            
            # Count valid times
            if era5_valid:
                era5_valid_count += 1
            if cwb_valid:
                cwb_valid_count += 1
            if era5_valid and cwb_valid:
                both_valid_count += 1
            
            era5_status = "✓" if era5_valid else "✗"
            cwb_status = "✓" if cwb_valid else "✗"
            
            print(f"  [{i:3d}] {time_dt.strftime('%Y-%m-%d %H:%M:%S')} | ERA5: {era5_status} | RWRF: {cwb_status}")
        
        # Print summary statistics
        print("-" * 80)
        print(f"\nValidity Summary:")
        print(f"  Total timesteps:              {len(times)}")
        print(f"  Valid ERA5 only:              {era5_valid_count - both_valid_count}")
        print(f"  Valid RWRF only:              {cwb_valid_count - both_valid_count}")
        print(f"  Valid both (overlapped):      {both_valid_count}")
        print(f"  Total valid ERA5:             {era5_valid_count} ({era5_valid_count/len(times)*100:.1f}%)")
        print(f"  Total valid RWRF:             {cwb_valid_count} ({cwb_valid_count/len(times)*100:.1f}%)")
        print(f"  Overlapped valid / total:     {both_valid_count} / {len(times)} ({both_valid_count/len(times)*100:.1f}%)")
    else:
        print("No time dimension found in dataset")
    
    print("\n" + "=" * 80)
    ds.close()


def plot_variable(
    zarr_path: Path,
    source: str,
    variable: str,
    time_index: int,
    output_file: Optional[str] = None,
    show_plot: bool = True,
    cmap: str = 'viridis',
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> None:
    """
    Plot a specific variable from the Zarr dataset.
    
    Args:
        zarr_path: Path to the Zarr dataset
        source: 'era5' or 'cwb'
        variable: Variable name (e.g., 'u@500', 't@850', 'T2@surface')
        time_index: Index of the timestep to plot
        output_file: If provided, save the plot to this file
        show_plot: If True, display the plot interactively
        cmap: Colormap name for the plot
        vmin: Minimum value for colorbar
        vmax: Maximum value for colorbar
    """
    LOGGER.info("Starting plot generation")
    LOGGER.info("Opening Zarr dataset: %s", zarr_path)
    print(f"\nOpening Zarr dataset: {zarr_path}")
    ds = xr.open_zarr(zarr_path, consolidated=True)
    LOGGER.info("Successfully opened Zarr dataset")
    
    # Validate source
    LOGGER.info("Validating source: %s", source)
    if source not in ['era5', 'cwb']:
        LOGGER.error("Invalid source: %s (must be 'era5' or 'cwb')", source)
        print(f"Error: source must be 'era5' or 'cwb', got '{source}'")
        ds.close()
        sys.exit(1)
    
    # Get data array
    LOGGER.info("Looking for data variable: %s", source)
    data_var = source
    channel_coord = f'{source}_channel'
    
    if data_var not in ds:
        LOGGER.error("Data variable '%s' not found in dataset", data_var)
        print(f"Error: '{data_var}' not found in dataset")
        ds.close()
        sys.exit(1)
    
    if channel_coord not in ds.coords:
        LOGGER.error("Channel coordinate '%s' not found in dataset", channel_coord)
        print(f"Error: '{channel_coord}' coordinate not found in dataset")
        ds.close()
        sys.exit(1)
    
    # Get available channels
    channels = ds.coords[channel_coord].values
    LOGGER.info("Found %d channels in %s", len(channels), source)
    
    # Find the variable
    LOGGER.info("Searching for variable: %s", variable)
    if variable not in channels:
        LOGGER.error("Variable '%s' not found in %s channels", variable, source)
        print(f"Error: Variable '{variable}' not found in {source} channels")
        print(f"Available channels: {', '.join(channels)}")
        ds.close()
        sys.exit(1)
    LOGGER.info("Variable '%s' found in channels", variable)
    
    # Get time information
    LOGGER.info("Validating time index: %d", time_index)
    times = ds.coords['time'].values
    if time_index < 0 or time_index >= len(times):
        LOGGER.error("Time index %d out of range [0, %d]", time_index, len(times)-1)
        print(f"Error: time_index {time_index} out of range [0, {len(times)-1}]")
        ds.close()
        sys.exit(1)
    
    # Convert numpy datetime64 to Python datetime
    time_val = times[time_index]
    time_dt = datetime.utcfromtimestamp(time_val.astype('datetime64[ns]').astype('int64') / 1e9)
    LOGGER.info("Selected timestep: %s", time_dt.strftime('%Y-%m-%d %H:%M:%S'))
    
    # Select data
    LOGGER.info("Extracting data for variable '%s' at time index %d", variable, time_index)
    data = ds[data_var].isel(time=time_index).sel({channel_coord: variable}).values
    LOGGER.info("Data shape: %s", data.shape)
    
    # Get coordinates
    LOGGER.info("Loading spatial coordinates")
    if 'XLAT' in ds and 'XLON' in ds:
        lat = ds['XLAT'].values
        lon = ds['XLON'].values
        LOGGER.info("Using XLAT/XLON coordinates: lat range [%.2f, %.2f], lon range [%.2f, %.2f]", 
                   lat.min(), lat.max(), lon.min(), lon.max())
    else:
        LOGGER.warning("XLAT/XLON not found, using indices")
        print("Warning: XLAT/XLON not found, using indices")
        lat = np.arange(data.shape[0])
        lon = np.arange(data.shape[1])
    
    # Get variable metadata
    LOGGER.info("Retrieving variable metadata")
    var_label = variable
    if f'{source}_variable' in ds:
        channel_idx = np.where(channels == variable)[0][0]
        var_label = ds[f'{source}_variable'].values[channel_idx]
        pressure = ds[f'{source}_pressure'].values[channel_idx]
        if not np.isnan(pressure):
            var_label = f"{var_label} ({int(pressure)} hPa)"
            LOGGER.info("Variable label: %s at %d hPa", var_label, int(pressure))
        else:
            LOGGER.info("Variable label: %s (surface level)", var_label)
    
    # Create figure
    LOGGER.info("Creating figure")
    fig = plt.figure(figsize=(12, 8))
    
    # Use PlateCarree projection if we have real lat/lon
    if lat.min() >= -90 and lat.max() <= 90:
        LOGGER.info("Using Cartopy PlateCarree projection")
        ax = plt.axes(projection=ccrs.PlateCarree())
        
        # Add map features
        LOGGER.info("Adding map features (coastlines, borders, land)")
        # ax.coastlines(resolution='10m', linewidth=0.5)
        # ax.add_feature(cfeature.BORDERS, linewidth=0.5)
        # ax.add_feature(cfeature.LAND, facecolor='lightgray', alpha=0.3)
        
        # Plot data
        LOGGER.info("Plotting data with colormap '%s'", cmap)
        im = ax.pcolormesh(lon, lat, data, transform=ccrs.PlateCarree(), 
                          cmap=cmap, vmin=vmin, vmax=vmax, shading='auto')
        
        # Add gridlines
        LOGGER.info("Adding gridlines")
        gl = ax.gridlines(draw_labels=True, linewidth=0.5, alpha=0.5, linestyle='--')
        gl.top_labels = False
        gl.right_labels = False
    else:
        # Simple plot without cartopy
        LOGGER.info("Using simple matplotlib plot (no cartopy)")
        ax = plt.axes()
        im = ax.pcolormesh(lon, lat, data, cmap=cmap, vmin=vmin, vmax=vmax, shading='auto')
        ax.set_xlabel('Longitude Index' if lon.max() < 360 else 'Longitude')
        ax.set_ylabel('Latitude Index' if lat.max() > 90 else 'Latitude')
    
    # Add colorbar
    LOGGER.info("Adding colorbar")
    cbar = plt.colorbar(im, ax=ax, orientation='horizontal', pad=0.05, aspect=40)
    cbar.set_label(var_label, fontsize=10)
    
    # Check validity
    LOGGER.info("Checking data validity flags")
    valid_flag = True
    if f'{source}_valid' in ds:
        if source == 'era5':
            valid_flag = ds['era5_valid'].isel(time=time_index).sel({channel_coord: variable}).values
        else:
            # cwb_valid is now 2D (time, cwb_channel), so select the specific channel
            valid_flag = ds['cwb_valid'].isel(time=time_index).sel({channel_coord: variable}).values
    
    validity_str = "✓ Valid" if valid_flag else "✗ Invalid (missing/error)"
    LOGGER.info("Data validity: %s", validity_str)
    
    # Add title
    title = f"{source.upper()}: {var_label}\n{time_dt.strftime('%Y-%m-%d %H:%M:%S UTC')} | {validity_str}"
    plt.title(title, fontsize=12, fontweight='bold')
    
    # Add statistics
    LOGGER.info("Computing data statistics")
    valid_data = data[np.isfinite(data)]
    if len(valid_data) > 0:
        stats_text = f"Min: {valid_data.min():.2f} | Mean: {valid_data.mean():.2f} | Max: {valid_data.max():.2f}"
        plt.figtext(0.5, 0.02, stats_text, ha='center', fontsize=9, style='italic')
        LOGGER.info("Statistics - Min: %.2f, Mean: %.2f, Max: %.2f", 
                   valid_data.min(), valid_data.mean(), valid_data.max())
    else:
        LOGGER.warning("No valid data points found (all NaN/Inf)")
    
    plt.tight_layout()
    
    # Save if requested
    if output_file:
        LOGGER.info("Saving plot to: %s", output_file)
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Plot saved to: {output_file}")
        LOGGER.info("Plot saved successfully")
    
    # Show if requested
    if show_plot:
        LOGGER.info("Displaying plot")
        plt.show()
    else:
        LOGGER.info("Closing plot without display")
        plt.close()
    
    ds.close()
    LOGGER.info("Plot generation completed")


def main():
    parser = argparse.ArgumentParser(
        description="Plot ERA5 or RWRF variables from a Zarr dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # List all available variables
  python plot_zarr.py <zarr_path>.zarr --list-variables
  
  # List all available timesteps
  python plot_zarr.py <zarr_path>.zarr --list-times
  
  # Plot ERA5 u-wind at 500 hPa at time index 0
  python plot_zarr.py <zarr_path>.zarr --source era5 --variable "u@500" --time 0
  
  # Plot RWRF temperature at 850 hPa at time index 5, save to file
  python plot_zarr.py <zarr_path>.zarr --source cwb --variable "tk_p@850" --time 5 --output plot.png
  
  # Plot with custom colormap and value range
  python plot_zarr.py <zarr_path>.zarr --source era5 --variable "t@850" --time 0 --cmap coolwarm --vmin 250 --vmax 300
        """
    )
    
    parser.add_argument('zarr_path', type=Path, help='Path to the Zarr dataset')
    parser.add_argument('--list-variables', action='store_true', 
                       help='List all available variables and exit')
    parser.add_argument('--list-times', action='store_true',
                       help='List all available timesteps and exit')
    parser.add_argument('--source', choices=['era5', 'cwb'],
                       help='Data source: era5 or cwb')
    parser.add_argument('--variable', type=str,
                       help='Variable name (e.g., "u@500", "T2@surface")')
    parser.add_argument('--time', type=int,
                       help='Time index to plot')
    parser.add_argument('--output', type=str,
                       help='Output file path (e.g., plot.png)')
    parser.add_argument('--no-show', action='store_true',
                       help='Do not display the plot interactively')
    parser.add_argument('--cmap', type=str, default='viridis',
                       help='Colormap name (default: viridis)')
    parser.add_argument('--vmin', type=float,
                       help='Minimum value for colorbar')
    parser.add_argument('--vmax', type=float,
                       help='Maximum value for colorbar')
    parser.add_argument('--log-level', type=str, default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
                       help='Logging level (default: INFO)')
    
    args = parser.parse_args()
    
    # Set up logging
    log_level = getattr(logging, args.log_level.upper())
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s | %(levelname)s | %(name)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    LOGGER.info("=" * 80)
    LOGGER.info("Starting Zarr Plot Utility")
    LOGGER.info("=" * 80)
    
    # Validate zarr path
    LOGGER.info("Validating Zarr path: %s", args.zarr_path)
    if not args.zarr_path.exists():
        LOGGER.error("Zarr dataset not found: %s", args.zarr_path)
        print(f"Error: Zarr dataset not found: {args.zarr_path}")
        sys.exit(1)
    LOGGER.info("Zarr path validated successfully")
    LOGGER.info("Zarr path validated successfully")
    
    # Handle list operations
    if args.list_variables:
        LOGGER.info("Listing variables")
        list_variables(args.zarr_path)
        LOGGER.info("Completed listing variables")
        return
    
    if args.list_times:
        LOGGER.info("Listing timesteps")
        list_times(args.zarr_path)
        LOGGER.info("Completed listing timesteps")
        return
    
    # Validate plot arguments
    if not args.source:
        LOGGER.error("Missing required argument: --source")
        print("Error: --source is required for plotting")
        print("Use --list-variables to see available variables")
        sys.exit(1)
    
    if not args.variable:
        LOGGER.error("Missing required argument: --variable")
        print("Error: --variable is required for plotting")
        print("Use --list-variables to see available variables")
        sys.exit(1)
    
    if args.time is None:
        LOGGER.error("Missing required argument: --time")
        print("Error: --time is required for plotting")
        print("Use --list-times to see available timesteps")
        sys.exit(1)
    
    LOGGER.info("All required arguments validated")
    LOGGER.info("Plot parameters: source=%s, variable=%s, time=%d, output=%s", 
               args.source, args.variable, args.time, args.output or "None")
    
    # Plot the variable
    plot_variable(
        zarr_path=args.zarr_path,
        source=args.source,
        variable=args.variable,
        time_index=args.time,
        output_file=args.output,
        show_plot=not args.no_show,
        cmap=args.cmap,
        vmin=args.vmin,
        vmax=args.vmax,
    )
    
    LOGGER.info("=" * 80)
    LOGGER.info("Zarr Plot Utility completed successfully")
    LOGGER.info("=" * 80)


if __name__ == '__main__':
    main()
