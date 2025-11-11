from __future__ import annotations

import argparse
import logging
import math
import os
import re
import shutil
import warnings
from collections import OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import netCDF4 as nc4
import numpy as np
import xarray as xr
import yaml
import zarr
from netCDF4 import num2date

LOGGER = logging.getLogger(__name__)

_EPOCH = datetime(2015, 1, 1)


# Helper function for defaultdict - must be at module level to be picklable
def _nested_defaultdict_list():
    return defaultdict(list)


@dataclass
class OutputConfig:
    path: Path
    zarr_format: int = 2
    consolidated: Optional[bool] = None


@dataclass
class NetCDFIndexEntry:
    path: Path
    times: np.ndarray  # dtype=datetime64[h]
    time_index_map: Dict[int, int]


@dataclass
class NetCDFCacheEntry:
    dataset: nc4.Dataset
    times: np.ndarray  # dtype=datetime64[h]
    lat: np.ndarray
    lon: np.ndarray


def _datetime64_key(value: np.datetime64) -> int:
    if isinstance(value, np.datetime64):
        dt64 = value.astype("datetime64[h]")
    elif isinstance(value, datetime):
        dt64 = np.datetime64(value, "h")
    else:
        raise TypeError(f"Unsupported time key type: {type(value)}")
    return int(dt64.astype("int64"))


def _to_datetime64(value: datetime) -> np.datetime64:
    return np.datetime64(value, "h")


def _hours_since_epoch(dt: datetime) -> int:
    return int((dt - _EPOCH).total_seconds() // 3600)

class FatalPreprocessError(RuntimeError):
    """Raised when preprocessing should abort immediately."""
    pass

class NetCDFDatasetCache:
    def __init__(self, time_variable: str, max_files: int = 4) -> None:
        self.time_variable = time_variable
        self.max_files = max_files
        self._datasets: OrderedDict[Path, NetCDFCacheEntry] = OrderedDict()

    def get(self, path: Path) -> NetCDFCacheEntry:
        path = path.resolve()
        cached = self._datasets.get(path)
        if cached is not None:
            self._datasets.move_to_end(path)
            LOGGER.debug("Reusing cached NetCDF dataset: %s", path)
            return cached

        LOGGER.debug("Opening NetCDF dataset: %s", path)
        ds = nc4.Dataset(path)
        time_var = ds.variables[self.time_variable]
        times = num2date(time_var[:], units=time_var.units, calendar=getattr(time_var, "calendar", "standard"))
        times64 = np.array([np.datetime64(t, "h") for t in times])

        lat = self._read_lat(ds)
        lon = self._read_lon(ds)

        entry = NetCDFCacheEntry(dataset=ds, times=times64, lat=lat, lon=lon)
        self._datasets[path] = entry
        if len(self._datasets) > self.max_files:
            old_path, old_entry = self._datasets.popitem(last=False)
            LOGGER.debug("Closing LRU NetCDF dataset: %s", old_path)
            old_entry.dataset.close()
        return entry

    def close(self) -> None:
        for entry in self._datasets.values():
            LOGGER.debug("Closing cached NetCDF dataset during shutdown.")
            entry.dataset.close()
        self._datasets.clear()

    @staticmethod
    def _read_lat(dataset: nc4.Dataset) -> np.ndarray:
        for candidate in ("latitude", "lat", "nav_lat"):
            if candidate in dataset.variables:
                arr = dataset.variables[candidate][:]
                return np.asarray(arr)
        raise KeyError("Latitude variable not found in ERA5 NetCDF dataset.")

    @staticmethod
    def _read_lon(dataset: nc4.Dataset) -> np.ndarray:
        for candidate in ("longitude", "lon", "nav_lon"):
            if candidate in dataset.variables:
                arr = dataset.variables[candidate][:]
                return np.asarray(arr)
        raise KeyError("Longitude variable not found in ERA5 NetCDF dataset.")


class Era5Source:
    def __init__(
        self,
        cfg: Mapping[str, object],
        time_points: Sequence[datetime],
        default_time_format: str,
        prebuilt_index_pressure: Optional[Dict[str, Dict[Optional[int], List[NetCDFIndexEntry]]]] = None,
        prebuilt_index_single: Optional[Dict[str, List[NetCDFIndexEntry]]] = None,
    ) -> None:
        self.cfg = cfg
        self.root_dir = Path(cfg["root_dir"])
        self.filename_time_format = str(cfg.get("filename_time_format", default_time_format))
        self.time_variable = str(cfg.get("time_variable", "time"))
        self.pressure_patterns = self._parse_pattern_config(cfg.get("pressure_file_patterns"))
        self.single_patterns = self._parse_pattern_config(cfg.get("single_level_file_patterns"))
        self.pressure_variables_cfg: Mapping[str, Sequence[int]] = cfg.get("pressure_variables", {})
        self.single_level_variables_list: List[str] = list(cfg.get("single_level_variables", []))
        self.variable_mapping: Mapping[str, str] = cfg.get("variable_mapping", {})
        self.time_points = list(time_points)
        self.time_start = min(time_points)
        self.time_end = max(time_points)
        self._time_margin = self._determine_time_margin()
        self._nc_cache: Optional[NetCDFDatasetCache] = None
        
        # Use prebuilt indices if provided, otherwise build them
        if prebuilt_index_pressure is not None and prebuilt_index_single is not None:
            LOGGER.info("Using prebuilt ERA5 file indices (skipping re-indexing)")
            self._nc_index_pressure = prebuilt_index_pressure
            self._nc_index_single = prebuilt_index_single
            self._nc_cache = NetCDFDatasetCache(self.time_variable)
        else:
            LOGGER.info(
                "Initialising ERA5 source under %s (filename pattern '%s', time margin %s)",
                self.root_dir,
                self.filename_time_format,
                self._time_margin,
            )
            self._nc_index_pressure = {}
            self._nc_index_single = {}
            self._initialise_indices()

    @staticmethod
    def _parse_pattern_config(raw: Optional[object]) -> Mapping[str, List[str]]:
        if raw is None:
            return {}
        if isinstance(raw, Mapping):
            return {str(key): Era5Source._ensure_patterns(value) for key, value in raw.items()}
        patterns = Era5Source._ensure_patterns(raw)
        return {"*": patterns}

    @staticmethod
    def _ensure_patterns(raw: Optional[object]) -> List[str]:
        if raw is None:
            return []
        if isinstance(raw, str):
            return [raw]
        if isinstance(raw, Iterable):
            return [str(pattern) for pattern in raw]
        raise TypeError("File patterns must be a string or an iterable of strings.")

    def _initialise_indices(self) -> None:
        self._nc_cache = NetCDFDatasetCache(self.time_variable)
        # Only index single-level variables now (no pressure-level logic needed)
        self._nc_index_pressure = {}  # Empty - no longer used
        self._nc_index_single = self._index_nc_files(self.single_patterns, self.single_level_variables_list, expect_levels=False)
        # write all indices to txt file for debugging
        with open("nc_indices_debug.txt", "w") as f:
            f.write("=== Pressure Variables Index ===\n")
            for var_name, level_map in self._nc_index_pressure.items():
                for level, entries in level_map.items():
                    f.write(f"Variable: {var_name}, Level: {level}\n")
                    for entry in entries:
                        times_str = ", ".join(str(t) for t in entry.times)
                        f.write(f"  File: {entry.path}, Times: [{times_str}]\n")
            f.write("\n=== Single Level Variables Index ===\n")
            for var_name, entries in self._nc_index_single.items():
                f.write(f"Variable: {var_name}\n")
                for entry in entries:
                    times_str = ", ".join(str(t) for t in entry.times)
                    f.write(f"  File: {entry.path}, Times: [{times_str}]\n")

    def close(self) -> None:
        if self._nc_cache is not None:
            self._nc_cache.close()

    def get_indices(self) -> Tuple[Dict[str, Dict[Optional[int], List[NetCDFIndexEntry]]], Dict[str, List[NetCDFIndexEntry]]]:
        """Return the file indices for serialization to worker processes."""
        return self._nc_index_pressure, self._nc_index_single

    # ---- NetCDF indexing ----------------------------------------------------------------

    @staticmethod
    def month_key(dt: datetime) -> str:
        return dt.strftime("%Y%m")

    def _index_nc_files(
        self,
        patterns: Mapping[str, Sequence[str]],
        variables: Iterable[str],
        expect_levels: bool,
    ) -> object:
        result = defaultdict(list)
        if not patterns:
            return result
        variables_set = set(variables)
        if not variables_set:
            return result

        # Updated: Support both compact and ISO-like timestamp formats
        # Pattern 1: var_YYYYMMDDTHH.nc (e.g., q250_20190801T00.nc)
        compact_pattern = re.compile(r"^([a-z0-9]+)_(\d{4})(\d{2})(\d{2})T(\d{2})\.nc$", re.IGNORECASE)
        # Pattern 2: var_YYYY-MM-DDTHH.nc or just YYYY-MM-DDTHH.nc (e.g., q250_2019-08-01T00.nc or 2019-08-01T00.nc)
        iso_pattern = re.compile(r"^(?:([a-z0-9]+)_)?(\d{4})-(\d{2})-(\d{2})T(\d{2})\.nc$", re.IGNORECASE)

        for var_key in self.single_variables():
            var_folder = self.root_dir / var_key
            if not var_folder.exists():
                LOGGER.warning("Variable folder %s does not exist, skipping", var_folder)
                continue
            LOGGER.info("Indexing ERA5 files in folder: %s", var_key)

            for path in var_folder.rglob("*.nc"):
                if not path.is_file():
                    continue
                
                # Try compact pattern first
                match = compact_pattern.match(path.name)
                if match:
                    file_var, year, month, day, hour = match.groups()
                else:
                    # Try ISO pattern
                    match = iso_pattern.match(path.name)
                    if match:
                        file_var, year, month, day, hour = match.groups()
                        # If no variable prefix in filename, use folder name
                        if file_var is None:
                            file_var = var_key
                    else:
                        LOGGER.debug("Skipping ERA5 NetCDF file %s (filename doesn't match expected patterns)", path)
                        continue
                
                # FIXED: This block must be indented to be inside the file loop
                # Check if this is the variable we're looking for
                if file_var != var_key:
                    LOGGER.debug("Skipping ERA5 NetCDF file %s (variable %s doesn't match folder %s)", path, file_var, var_key)
                    continue
                
                # Parse the timestamp
                try:
                    dt = datetime(int(year), int(month), int(day), int(hour))
                except ValueError as exc:
                    LOGGER.warning("Invalid timestamp in filename %s: %s", path.name, exc)
                    continue
                
                # Check if the extracted time is in range
                if not self._time_in_range(dt):
                    LOGGER.debug("Skipping ERA5 NetCDF file %s (timestamp %s out of range)", path, dt)
                    continue
                
                # Create a single-time index entry
                times64 = np.array([np.datetime64(dt, "h")])
                index_map = {_datetime64_key(times64[0]): 0}
                entry = NetCDFIndexEntry(path=path, times=times64, time_index_map=index_map)
                
                result[var_key].append(entry)
                LOGGER.debug("Indexed ERA5 NetCDF file %s for variable %s at time %s", path, var_key, dt)

        plain = {var_name: list(entries) for var_name, entries in result.items()}
        for var_name, entries in plain.items():
            LOGGER.info("ERA5 NetCDF entries for '%s': %d files", var_name, len(entries))
        return plain

    def _estimate_time_step(self) -> timedelta:
        if len(self.time_points) >= 2:
            step = self.time_points[1] - self.time_points[0]
            if step > timedelta(0):
                return step
        return timedelta(hours=6)

    def _determine_time_margin(self) -> timedelta:
        fmt = self.filename_time_format or ""
        step = self._estimate_time_step()
        if any(token in fmt for token in ("%H", "%I")):
            return max(step * 2, timedelta(hours=12))
        if any(token in fmt for token in ("%d", "%j")):
            return max(step * 2, timedelta(days=3))
        if "%m" in fmt:
            return timedelta(days=45)
        return timedelta(days=7)

    def _time_in_range(self, dt: datetime) -> bool:
        """Check if a datetime is within the configured range with a safety margin."""
        margin = self._time_margin
        return (dt + margin) >= self.time_start and (dt - margin) <= self.time_end

    def _infer_level_from_path(self, var_name: str, path: Path) -> Optional[int]:
        var_lower = var_name.lower()
        parts = [str(path.stem)] + [str(p) for p in path.parts]
        for part in parts:
            lower = part.lower()
            if var_lower not in lower:
                continue
            before, after = lower.split(var_lower, 1)
            prefix_digits = "".join(ch for ch in before if ch.isdigit())
            if prefix_digits:
                try:
                    return int(prefix_digits)
                except ValueError:
                    pass
            suffix_digits = ""
            for ch in after:
                if ch.isdigit():
                    suffix_digits += ch
                else:
                    break
            if suffix_digits:
                try:
                    return int(suffix_digits)
                except ValueError:
                    continue
        return None

    @staticmethod
    def _find_level_dimension(variable: nc4.Variable) -> Optional[str]:
        for dim in variable.dimensions:
            dim_lower = dim.lower()
            if any(token in dim_lower for token in ("level", "lev", "isobaric", "pressure")):
                return dim
        return None

    def _read_single_level_value(self, dataset: nc4.Dataset, level_dim: Optional[str]) -> Optional[int]:
        if level_dim is None or level_dim not in dataset.variables:
            return None
        level_var = dataset.variables[level_dim]
        values = level_var[:]
        try:
            count = int(values.size)
        except AttributeError:
            return None
        if count != 1:
            return None
        val = float(np.asarray(values).reshape(-1)[0])
        units = getattr(level_var, "units", "").lower()
        if units in {"pa", "pascal", "pascals"}:
            val /= 100.0
        return int(round(val))

    @staticmethod
    def month_key(dt: datetime) -> str:
        return dt.strftime("%Y%m")

    def _extract_time_from_name(self, name: str) -> Optional[datetime]:
        """Extract datetime from filename using configured or known patterns."""
        fmt = self.filename_time_format
        expected_len = self._estimated_format_length(fmt) if fmt else 0

        # Try the configured format first
        if fmt and expected_len > 0:
            for start in range(0, max(1, len(name) - expected_len + 1)):
                chunk = name[start:start + expected_len]
                try:
                    return datetime.strptime(chunk, fmt)
                except ValueError:
                    continue

        # Fallback to ISO-like timestamps (e.g. 2019-08-01T00 or 2019-08-01T00:00)
        iso_pattern = re.compile(r"\d{4}-\d{2}-\d{2}[T_]\d{2}(?::\d{2})?")
        for match in iso_pattern.finditer(name):
            chunk = match.group(0).replace("_", "T")
            try:
                return datetime.fromisoformat(chunk)
            except ValueError:
                continue

        # Fallback to compact YYYYMMDDHH patterns
        compact_pattern = re.compile(r"\d{10}")
        for match in compact_pattern.finditer(name):
            try:
                return datetime.strptime(match.group(0), "%Y%m%d%H")
            except ValueError:
                continue

        # Fallback to monthly YYYYMM markers
        monthly_pattern = re.compile(r"\d{6}")
        for match in monthly_pattern.finditer(name):
            try:
                return datetime.strptime(match.group(0), "%Y%m")
            except ValueError:
                continue

        return None

    @staticmethod
    def _estimated_format_length(fmt: str) -> int:
        """Estimate the length of a formatted datetime string."""
        # Use a known datetime to estimate the length
        sample = datetime(2020, 1, 1, 12, 0, 0)
        return len(sample.strftime(fmt))

    @staticmethod
    def _select_entry_for_times(
        candidate_lists: Sequence[Sequence[NetCDFIndexEntry]],
        time_keys: Sequence[int],
    ) -> Optional[NetCDFIndexEntry]:
        for entries in candidate_lists:
            for entry in entries:
                if any(time_key in entry.time_index_map for time_key in time_keys):
                    return entry
        return None

    def _resolve_level_index(self, dataset: nc4.Dataset, variable: nc4.Variable, level: int) -> Optional[int]:
        level_dim = self._find_level_dimension(variable)
        if level_dim is None:
            return None
        coord_var = dataset.variables[level_dim][:]
        coord_arr = np.asarray(coord_var, dtype=np.float64)
        units = getattr(dataset.variables[level_dim], "units", "").lower()
        desired = float(level)
        if units in {"pa", "pascal", "pascals"}:
            desired *= 100.0
        matches = np.where(np.isclose(coord_arr, desired, atol=1e-6))[0]
        if matches.size == 0:
            LOGGER.warning(
                "No matching index for level %s in dimension %s (available: %s)",
                level,
                level_dim,
                coord_arr,
            )
            return None
        return int(matches[0])

    def _log_nc_metadata(self, dataset: nc4.Dataset, var_name: str, level: int, available_levels: np.ndarray, units: str) -> None:
        LOGGER.error(
            "Pressure level %s not found for ERA5 variable '%s' in %s. Available levels: %s (units: %s)",
            level,
            var_name,
            dataset.filepath(),
            ", ".join(map(str, available_levels)),
            units or "unknown",
        )
        LOGGER.error("Dataset dimensions: %s", {name: len(dim) for name, dim in dataset.dimensions.items()})
        for name, var in dataset.variables.items():
            LOGGER.error(
                "Variable %s: dims=%s, shape=%s, units=%s",
                name,
                var.dimensions,
                getattr(var, "shape", "unknown"),
                getattr(var, "units", "unknown"),
            )

    # ---- Public API ---------------------------------------------------------------------

    def pressure_variables(self) -> Mapping[str, Sequence[int]]:
        return self.pressure_variables_cfg

    def single_variables(self) -> Sequence[str]:
        return self.single_level_variables_list

    def variable_label(self, short_name: str) -> str:
        return self.variable_mapping.get(short_name, short_name)

    def load_pressure_field(self, time_point: datetime, short_name: str, level: int) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Load ERA5 pressure field data. Returns None if the data cannot be loaded.
        
        NOTE: This method is maintained for API compatibility with CwbSource, but since
        ERA5 data is now preprocessed into single-level files (e.g., q250_YYYYMMDDTHH.nc),
        the level parameter is ignored and the variable name should already include the
        level designation (e.g., 'q250' for specific humidity at 250 hPa).
        """
        try:
            LOGGER.debug("Loading ERA5 NetCDF variable %s@%s for %s", short_name, level, time_point)
            # Level parameter is ignored - single-level files only
            return self._load_nc_field(time_point, short_name, level=None)
        except Exception as exc:
            LOGGER.warning(
                "Failed to load ERA5 pressure field '%s' at level %s for time %s. Marking as invalid. Error: %s",
                short_name,
                level,
                time_point,
                exc,
            )
            return None

    def load_single_field(self, time_point: datetime, short_name: str) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Load ERA5 surface field data. Returns None if the data cannot be loaded,
        allowing the caller to handle missing data gracefully.
        """
        try:
            LOGGER.debug("Loading ERA5 NetCDF surface variable %s for %s", short_name, time_point)
            return self._load_nc_field(time_point, short_name, level=None)
        except Exception as exc:
            LOGGER.warning(
                "Failed to load ERA5 surface field '%s' for time %s. Marking as invalid. Error: %s",
                short_name,
                time_point,
                exc,
            )
            return None

    # ---- Loading helpers ----------------------------------------------------------------

    def _load_nc_field(self, time_point: datetime, short_name: str, level: Optional[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Load ERA5 field data from single-level, single-timestep NetCDF files.
        The level parameter is kept for API compatibility but is ignored since all variables
        are now stored in separate single-level files (e.g., q250_YYYYMMDDTHH.nc).
        """
        target = _to_datetime64(time_point)
        target_key = _datetime64_key(target)

        if self._nc_cache is None:
            raise RuntimeError("NetCDF cache is not initialised")
        
        # All variables are now single-level with one timestep per file
        entries_list = self._nc_index_single.get(short_name) or self._nc_index_single.get("*")
        if not entries_list:
            raise KeyError(f"No NetCDF files indexed for ERA5 variable '{short_name}'")

        for entry in entries_list:
            idx = entry.time_index_map.get(target_key)
            if idx is None:
                continue
            cache_entry = self._nc_cache.get(entry.path)
            LOGGER.info("Timepoint: %s - Reading ERA5 NetCDF %s from %s", time_point, short_name, entry.path)
            try:
                # Since each file contains only one timestep, idx should always be 0
                data = self._slice_nc_variable(cache_entry.dataset, short_name, idx)
            except ValueError as exc:
                LOGGER.debug("Skipping ERA5 NetCDF file %s for %s: %s", entry.path, short_name, exc)
                continue
            lat_axis, lon_axis = self._prepare_lat_lon(cache_entry.lat, cache_entry.lon)
            return data, lat_axis, lon_axis
        raise KeyError(f"ERA5 NetCDF data for variable '{short_name}' at time {time_point} not found in indexed files.")

    @staticmethod
    def _prepare_lat_lon(lat: np.ndarray, lon: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        lat_axis = lat
        lon_axis = lon
        if lat_axis.ndim == 2:
            lat_axis = lat_axis[:, 0]
        if lon_axis.ndim == 2:
            lon_axis = lon_axis[0, :]
        return np.asarray(lat_axis), np.asarray(lon_axis)

    def _slice_nc_variable(self, dataset: nc4.Dataset, var_name: str, time_index: int) -> np.ndarray:
        """
        Extract a 2D field from a single-level, single-timestep ERA5 NetCDF file.
        
        Since each file now contains only one timestep and one level (encoded in the filename),
        this method simply reads the variable and slices by time_index (typically 0).
        """
        variable = dataset.variables[var_name]
        dims = variable.dimensions
        time_dim = self.time_variable

        # Build slicer: extract the specific time index, keep all spatial dimensions
        slicer: List[object] = []
        for dim in dims:
            if dim == time_dim:
                slicer.append(time_index)
            else:
                slicer.append(slice(None))

        data = variable[tuple(slicer)]
        if isinstance(data, np.ma.MaskedArray):
            data = data.filled(np.nan)
        arr = np.asarray(data, dtype=np.float64)
        arr = np.squeeze(arr)
        if arr.ndim != 2:
            raise ValueError(f"Expected ERA5 variable '{var_name}' to be 2D after slicing; got shape {arr.shape}")
        return arr


class CwbSource:
    def __init__(
        self,
        cfg: Mapping[str, object],
        time_points: Sequence[datetime],
        prebuilt_time_to_path: Optional[Dict[datetime, Path]] = None,
        prebuilt_qpepre_index: Optional[Dict[datetime, Path]] = None,
    ) -> None:
        self.root_dir = Path(cfg["root_dir"])
        self.file_patterns = self._ensure_patterns(cfg.get("file_patterns"))
        self.filename_time_format = str(cfg.get("filename_time_format", "%Y-%m-%d_%H"))
        self.pressure_variables_cfg: Mapping[str, Sequence[int]] = cfg.get("pressure_variables", {})
        self.single_level_variables: Sequence[str] = cfg.get("single_level_variables", [])
        self.variable_mapping: Mapping[str, str] = cfg.get("variable_mapping", {})
        self.pres_levels_variable = str(cfg.get("pressure_levels_variable", "pres_levels"))
        self.time_points = list(time_points)
        
        # QPE precipitation data path
        self.qpepre_root = Path(cfg.get("qpepre_path", "")) if cfg.get("qpepre_path") else None
        
        # Use prebuilt index if provided, otherwise build it
        if prebuilt_time_to_path is not None:
            LOGGER.info("Using prebuilt RWRF file index (skipping re-indexing)")
            self._time_to_path = prebuilt_time_to_path
        else:
            LOGGER.info("Initialising RWRF source from %s", self.root_dir)
            self._time_to_path = self._index_files()
        
        # Index qpepre files
        if prebuilt_qpepre_index is not None:
            LOGGER.info("Using prebuilt QPEPRE index (skipping re-indexing)")
            self._qpepre_index = prebuilt_qpepre_index
        elif self.qpepre_root and self.qpepre_root.exists():
            LOGGER.info("Indexing QPEPRE files from %s", self.qpepre_root)
            self._qpepre_index = self._index_qpepre_files()
        else:
            LOGGER.warning("QPEPRE path not configured or does not exist")
            self._qpepre_index = {}

    @staticmethod
    def _ensure_patterns(raw: Optional[object]) -> List[str]:
        if raw is None:
            return []
        if isinstance(raw, str):
            return [raw]
        if isinstance(raw, Iterable):
            return [str(pattern) for pattern in raw]
        raise TypeError("File patterns must be a string or an iterable of strings.")

    def _index_files(self) -> Dict[datetime, Path]:
        mapping: Dict[datetime, Path] = {}
        if not self.file_patterns:
            return mapping

        for pattern in self.file_patterns:
            for path in self.root_dir.rglob(pattern):
                if not path.is_file():
                    continue
                dt = self._extract_time(path.name)
                if dt is None:
                    continue
                if dt in mapping and mapping[dt] != path:
                    raise ValueError(f"Multiple RWRF files map to {dt}: {mapping[dt]} and {path}")
                mapping[dt] = path
                LOGGER.debug("Indexed RWRF file %s for time %s", path, dt)
        LOGGER.info("Indexed %d RWRF files", len(mapping))
        return mapping

    def _extract_time(self, name: str) -> Optional[datetime]:
        fmt = self.filename_time_format
        expected_len = Era5Source._estimated_format_length(fmt)
        for start in range(0, max(1, len(name) - expected_len + 1)):
            chunk = name[start:start + expected_len]
            try:
                return datetime.strptime(chunk, fmt)
            except ValueError:
                continue
        return None

    def _index_qpepre_files(self) -> Dict[datetime, Path]:
        """Index QPEPRE text files by their end timestamp."""
        mapping: Dict[datetime, Path] = {}
        if not self.qpepre_root or not self.qpepre_root.exists():
            return mapping
        
        # Pattern: qpepre_YYYYMMDDHHMM-YYYYMMDDHHMM_1_h.txt
        pattern = re.compile(r"qpepre_(\d{12})-(\d{12})_")
        
        for path in self.qpepre_root.rglob("qpepre_*.txt"):
            if not path.is_file():
                continue
            match = pattern.search(path.name)
            if not match:
                continue
            
            # Use the end time of the accumulation period
            end_str = match.group(2)
            try:
                dt = datetime.strptime(end_str, "%Y%m%d%H%M")
                mapping[dt] = path
                LOGGER.debug("Indexed QPEPRE file %s for time %s", path, dt)
            except ValueError:
                LOGGER.warning("Could not parse QPEPRE timestamp from %s", path.name)
                continue
        
        LOGGER.info("Indexed %d QPEPRE files", len(mapping))
        return mapping

    def get_qpepre_index(self) -> Dict[datetime, Path]:
        """Return the QPEPRE index for serialization to worker processes."""
        return self._qpepre_index

    def pressure_variables(self) -> Mapping[str, Sequence[int]]:
        return self.pressure_variables_cfg

    def single_variables(self) -> Sequence[str]:
        return self.single_level_variables

    def variable_label(self, short_name: str) -> str:
        return self.variable_mapping.get(short_name, short_name)

    def get_time_index(self) -> Dict[datetime, Path]:
        """Return the time-to-path index for serialization to worker processes."""
        return self._time_to_path

    def dataset_for_time(self, time_point: datetime) -> Path:
        path = self._time_to_path.get(time_point)
        if path is None:
            LOGGER.error("Available RWRF timesteps: %s", sorted(self._time_to_path.keys()))
            LOGGER.error("Available RWRF files:")
            for dt, file_path in sorted(self._time_to_path.items()):
                LOGGER.error("  %s -> %s", dt, file_path)
            raise FileNotFoundError(f"No RWRF NetCDF file found for time {time_point}")
        return path

    def load_pressure_field(self, time_point: datetime, short_name: str, level: int) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Load RWRF pressure field data. Returns (data, lat, lon) tuple or None if the data cannot be loaded,
        allowing the caller to handle missing data gracefully.
        """
        try:
            path = self.dataset_for_time(time_point)
            LOGGER.debug("Loading RWRF variable %s@%s from %s", short_name, level, path)
            LOGGER.info("Reading RWRF NetCDF %s (level=%s) from %s", short_name, level, path)
            with nc4.Dataset(path) as ds:
                levels = np.asarray(ds[self.pres_levels_variable][:], dtype=np.float64)
                matches = np.where(np.isclose(levels, float(level), atol=1e-6))[0]
                if matches.size == 0:
                    LOGGER.warning(
                        "RWRF pressure level %s not found for variable '%s' at time %s in file %s. Available levels: %s",
                        level,
                        short_name,
                        time_point,
                        path,
                        levels.tolist(),
                    )
                    return None
                idx = int(matches[0])
                data = ds[short_name][0, idx].data  # type: ignore[index]
                if isinstance(data, np.ma.MaskedArray):
                    data = data.filled(np.nan)
                
                # Extract lat/lon grids
                lat = np.asarray(ds["XLAT"][0, :, 0], dtype=np.float32)
                lon = np.asarray(ds["XLONG"][0, 0, :], dtype=np.float32)
                
                return np.asarray(data, dtype=np.float32), lat, lon
        except FileNotFoundError as exc:
            LOGGER.warning(
                "RWRF file not found for variable '%s' at pressure level %s for time %s. Marking as invalid. Error: %s",
                short_name,
                level,
                time_point,
                exc,
            )
            return None
        except KeyError as exc:
            LOGGER.warning(
                "RWRF variable '%s' not found in file for time %s at pressure level %s. Marking as invalid. Error: %s",
                short_name,
                time_point,
                level,
                exc,
            )
            return None
        except Exception as exc:
            LOGGER.warning(
                "Unexpected error loading RWRF pressure field '%s' at level %s for time %s. Marking as invalid. Error: %s",
                short_name,
                level,
                time_point,
                exc,
            )
            return None

    def load_single_field(self, time_point: datetime, short_name: str) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Load RWRF surface field data. Returns (data, lat, lon) tuple or None if the data cannot be loaded,
        allowing the caller to handle missing data gracefully.
        """
        try:
            path = self.dataset_for_time(time_point)
            LOGGER.debug("Loading RWRF surface variable %s from %s", short_name, path)
            LOGGER.info("Reading RWRF NetCDF %s@surface from %s", short_name, path)
            with nc4.Dataset(path) as ds:
                data = ds[short_name][0].data  # type: ignore[index]
                if isinstance(data, np.ma.MaskedArray):
                    data = data.filled(np.nan)
                
                # Extract lat/lon grids
                lat = np.asarray(ds["XLAT"][0, :, 0], dtype=np.float32)
                lon = np.asarray(ds["XLONG"][0, 0, :], dtype=np.float32)
                
                return np.asarray(data, dtype=np.float32), lat, lon
        except FileNotFoundError as exc:
            LOGGER.warning(
                "RWRF file not found for surface variable '%s' for time %s. Marking as invalid. Error: %s",
                short_name,
                time_point,
                exc,
            )
            return None
        except KeyError as exc:
            LOGGER.warning(
                "RWRF surface variable '%s' not found in file for time %s. Marking as invalid. Error: %s",
                short_name,
                time_point,
                exc,
            )
            return None
        except Exception as exc:
            LOGGER.warning(
                "Unexpected error loading RWRF surface field '%s' for time %s. Marking as invalid. Error: %s",
                short_name,
                time_point,
                exc,
            )
            return None

    def load_qpepre_field(self, time_point: datetime, target_lat: np.ndarray, target_lon: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Load and interpolate QPEPRE precipitation data to target grid.
        Returns (data, lat, lon) tuple or None if data cannot be loaded.
        """
        # Find exact match or nearest time
        path = self._qpepre_index.get(time_point)
        if path is None:
            # Try to find nearest time within 1 hour
            best_dt = None
            best_diff = timedelta(hours=2)
            for dt, p in self._qpepre_index.items():
                diff = abs(dt - time_point)
                if diff < best_diff:
                    best_diff = diff
                    best_dt = dt
                    path = p
            
            if path is None or best_diff > timedelta(hours=1):
                LOGGER.warning(
                    "No QPEPRE file found within 1 hour of time %s. Marking as invalid.",
                    time_point
                )
                # log qpepre index for debugging
                LOGGER.debug("Available QPEPRE times: %s", sorted(self._qpepre_index.keys()))
                # Return None to mark as invalid instead of raising fatal error
                return None
            
            LOGGER.debug("Using QPEPRE file for %s (requested %s, diff: %s)", best_dt, time_point, best_diff)
        
        try:
            # Load QPEPRE text file: columns are [index, lon, lat, precipitation]
            data_raw = np.loadtxt(path, dtype=np.float32)
            if data_raw.ndim == 1:
                data_raw = data_raw.reshape(1, -1)
            
            _, lon_vals, lat_vals, rain_vals = data_raw.T
            
            # Get unique coordinates
            lat_unique = np.unique(lat_vals)
            lon_unique = np.unique(lon_vals)
            
            # Gridded data array
            val_grid = np.full((lat_unique.size, lon_unique.size), np.nan, dtype=np.float32)
            
            # Map coordinates to indices
            lat_to_idx = {v: i for i, v in enumerate(lat_unique)}
            lon_to_idx = {v: i for i, v in enumerate(lon_unique)}
            
            # Fill grid
            for lon_v, lat_v, rain in zip(lon_vals, lat_vals, rain_vals):
                val_grid[lat_to_idx[lat_v], lon_to_idx[lon_v]] = rain
            
            # Create coordinate grids
            lon_grid, lat_grid = np.meshgrid(lon_unique, lat_unique)
            
            # Interpolate to target grid using bilinear interpolation
            from scipy.interpolate import griddata
            
            # Flatten source grid
            src_points = np.column_stack((lat_grid.ravel(), lon_grid.ravel()))
            src_values = val_grid.ravel()
            
            # Target grid points
            target_points = np.column_stack((target_lat.ravel(), target_lon.ravel()))
            
            # Interpolate
            interp_values = griddata(
                src_points,
                src_values,
                target_points,
                method='linear',
                fill_value=0.0  # Fill missing values with 0 precipitation
            )
            
            # Reshape to target grid
            interp_grid = interp_values.reshape(target_lat.shape).astype(np.float32)
            
            LOGGER.debug("Loaded and interpolated QPEPRE data from %s", path)
            return interp_grid, target_lat.astype(np.float32), target_lon.astype(np.float32)
            
        except Exception as exc:
            LOGGER.warning(
                "Error loading QPEPRE file %s for time %s: %s. Marking as invalid.",
                path,
                time_point,
                exc
            )
            return None


class ZarrPreprocessor:
    """
    Stream large ERA5 NetCDF archives (monthly aggregates or hourly granules) and RWRF NetCDF outputs
    into a consolidated Zarr store. Files are indexed via recursive globbing based on the configuration,
    and per-time slices are appended to the Zarr store to remain memory efficient.
    """

    def __init__(self, config_path: Path) -> None:
        self.config_path = config_path
        self.config = self._load_config(config_path)
        self.time_format: str = self.config.get("time_format", "%Y%m%d%H")
        self.time_strings, self.time_points = self._build_time_axis(self.config["time_range"])
        
        # Domain configuration
        domain_size = self.config.get("domain-size", (256, 256))
        if isinstance(domain_size, str):
            domain_size = tuple(int(x) for x in domain_size.split(","))
        elif isinstance(domain_size, list):
            domain_size = tuple(int(x) for x in domain_size)
        self.domain_size = tuple(int(x) for x in domain_size)
        
        # Latitude/longitude bounds
        lon_bounds = self.config.get("lon-bounds", (121.0, 121.75))
        lat_bounds = self.config.get("lat-bounds", (25.0, 25.75))
        if isinstance(lon_bounds, str):
            lon_bounds = tuple(float(x) for x in lon_bounds.split(","))
        if isinstance(lat_bounds, str):
            lat_bounds = tuple(float(x) for x in lat_bounds.split(","))
        self.lon_min, self.lon_max = lon_bounds
        self.lat_min, self.lat_max = lat_bounds
        
        LOGGER.info("Domain configuration: size=%s, lon=[%.2f, %.2f], lat=[%.2f, %.2f]",
                   self.domain_size, self.lon_min, self.lon_max, self.lat_min, self.lat_max)
        
        self.era5_source = Era5Source(self.config["era5"], self.time_points, self.time_format)
        self.cwb_source = CwbSource(self.config["cwb"], self.time_points)
        self.output_cfg = self._parse_output_config(self.config.get("output", {}))
        
        # Load target grid from file or generate from domain configuration
        grid_ref_file = self.config.get("grid_reference_file")
        if grid_ref_file and grid_ref_file != "null":
            self.target_lat, self.target_lon = self._load_target_grid(grid_ref_file)
        else:
            self.target_lat, self.target_lon = self._generate_target_grid()
        
        LOGGER.info("Configured preprocessing for %d timesteps", len(self.time_points))

    @staticmethod
    def _load_config(config_path: Path) -> MutableMapping[str, object]:
        with config_path.open("r", encoding="utf-8") as handle:
            cfg = yaml.safe_load(handle)
        if not isinstance(cfg, MutableMapping):
            raise ValueError(f"Configuration file {config_path} must define a mapping at the top level.")
        return cfg

    @staticmethod
    def _parse_output_config(raw: Mapping[str, object]) -> OutputConfig:
        path = Path(raw.get("path", "preprocessed.zarr"))
        zarr_format = int(raw.get("zarr_format", 2))
        consolidated = raw.get("consolidated")
        if consolidated is not None and not isinstance(consolidated, bool):
            consolidated = None
        return OutputConfig(path=path, zarr_format=zarr_format, consolidated=consolidated)

    def _build_time_axis(self, time_cfg: Mapping[str, object]) -> Tuple[List[str], List[datetime]]:
        start_str = str(time_cfg["start"])
        end_str = str(time_cfg["end"])
        dt_hours = int(time_cfg.get("dt_hours", 6))
        if dt_hours <= 0:
            raise ValueError("time_range.dt_hours must be a positive integer")

        start_dt = datetime.strptime(start_str, self.time_format)
        end_dt = datetime.strptime(end_str, self.time_format)
        if start_dt > end_dt:
            raise ValueError("time_range.start must be before or equal to time_range.end")

        step = timedelta(hours=dt_hours)
        points: List[datetime] = []
        labels: List[str] = []

        current = start_dt
        max_iter = 200000
        iterations = 0
        while current <= end_dt:
            points.append(current)
            labels.append(current.strftime(self.time_format))
            current += step
            iterations += 1
            if iterations > max_iter:
                raise RuntimeError("Exceeded maximum iterations while building the time axis; check dt_hours.")

        if points[-1] != end_dt:
            points.append(end_dt)
            labels.append(end_dt.strftime(self.time_format))

        LOGGER.info(
            "Built time axis with %d entries from %s to %s (dt=%s)",
            len(points),
            start_dt,
            end_dt,
            step,
        )

        return labels, points

    @staticmethod
    def _bilinear_interpolate(data: np.ndarray,
                              lat_axis: np.ndarray,
                              lon_axis: np.ndarray,
                              target_lat: np.ndarray,
                              target_lon: np.ndarray) -> np.ndarray:
        data = np.asarray(data, dtype=np.float64)
        lat_axis = np.asarray(lat_axis, dtype=np.float64)
        lon_axis = np.asarray(lon_axis, dtype=np.float64)
        target_lat = np.asarray(target_lat, dtype=np.float64)
        target_lon = np.asarray(target_lon, dtype=np.float64)

        if data.ndim != 2:
            raise ValueError("Input field must be 2D with shape (lat, lon)")
        if lat_axis.ndim != 1 or lon_axis.ndim != 1:
            raise ValueError("Latitude and longitude axes must be 1D arrays")

        lat_order = np.argsort(lat_axis)
        data = data[lat_order, :]
        lat_axis = lat_axis[lat_order]

        lon_axis = np.mod(lon_axis, 360.0)
        lon_order = np.argsort(lon_axis)
        data = data[:, lon_order]
        lon_axis = lon_axis[lon_order]

        target_lon = np.mod(target_lon, 360.0)
        lat_target = np.clip(target_lat, lat_axis[0], lat_axis[-1])
        lon_target = np.clip(target_lon, lon_axis[0], lon_axis[-1])

        lat_idx = np.searchsorted(lat_axis, lat_target, side="right") - 1
        lon_idx = np.searchsorted(lon_axis, lon_target, side="right") - 1
        lat_idx = np.clip(lat_idx, 0, len(lat_axis) - 2)
        lon_idx = np.clip(lon_idx, 0, len(lon_axis) - 2)

        lat0 = lat_axis[lat_idx]
        lat1 = lat_axis[lat_idx + 1]
        lon0 = lon_axis[lon_idx]
        lon1 = lon_axis[lon_idx + 1]

        lat_den = np.where(lat1 != lat0, lat1 - lat0, 1.0)
        lon_den = np.where(lon1 != lon0, lon1 - lon0, 1.0)

        lat_weight = np.clip((lat_target - lat0) / lat_den, 0.0, 1.0)
        lon_weight = np.clip((lon_target - lon0) / lon_den, 0.0, 1.0)

        f00 = data[lat_idx, lon_idx]
        f10 = data[lat_idx + 1, lon_idx]
        f01 = data[lat_idx, lon_idx + 1]
        f11 = data[lat_idx + 1, lon_idx + 1]

        return (
            (1.0 - lat_weight) * (1.0 - lon_weight) * f00
            + lat_weight * (1.0 - lon_weight) * f10
            + (1.0 - lat_weight) * lon_weight * f01
            + lat_weight * lon_weight * f11
        )

    def _interpolate_to_grid(self,
                             data: np.ndarray,
                             src_lat: np.ndarray,
                             src_lon: np.ndarray) -> np.ndarray:
        target_shape = self.target_lat.shape
        interpolated = self._bilinear_interpolate(data, src_lat, src_lon, self.target_lat.ravel(), self.target_lon.ravel())
        return interpolated.reshape(target_shape).astype(np.float32)

    def _load_target_grid(self, nc_path_str: str) -> Tuple[np.ndarray, np.ndarray]:
        nc_path = Path(nc_path_str)
        if not nc_path.exists():
            raise FileNotFoundError(f"Grid reference file not found: {nc_path}")

        with nc4.Dataset(nc_path) as dataset:
            tlat = np.asarray(dataset["XLAT"][0].data, dtype=np.float32)
            tlon = np.asarray(dataset["XLONG"][0].data, dtype=np.float32)
        return tlat, tlon

    def _generate_target_grid(self) -> Tuple[np.ndarray, np.ndarray]:
        """Generate target grid from domain size and lat/lon bounds."""
        height, width = self.domain_size
        lat_1d = np.linspace(self.lat_min, self.lat_max, height, dtype=np.float32)
        lon_1d = np.linspace(self.lon_min, self.lon_max, width, dtype=np.float32)
        lon_grid, lat_grid = np.meshgrid(lon_1d, lat_1d)
        LOGGER.info("Generated target grid with shape %s from domain bounds", lat_grid.shape)
        return lat_grid, lon_grid

    # ---- Channel metadata ---------------------------------------------------------------

    def _build_era5_channels(self) -> Tuple[List[float], List[str], List[str]]:
        pressures: List[float] = []
        labels: List[str] = []
        channel_names: List[str] = []

        for var in self.era5_source.single_variables():
            pressures.append(np.nan)
            labels.append(self.era5_source.variable_label(var))
            channel_names.append(f"{var}")
        LOGGER.info("Configured %d ERA5 channels", len(channel_names))
        return pressures, labels, channel_names

    def _build_cwb_channels(self) -> Tuple[List[float], List[str], List[str]]:
        pressures: List[float] = []
        labels: List[str] = []
        channel_names: List[str] = []

        for var in self.cwb_source.single_variables():
            pressures.append(np.nan)
            labels.append(self.cwb_source.variable_label(var))
            channel_names.append(f"{var}")
        LOGGER.info("Configured %d CWB channels", len(channel_names))
        return pressures, labels, channel_names

    # ---- Main processing loop ----------------------------------------------------------

    def run(self) -> None:
        self._ensure_fresh_output()
        era5_pressures, era5_labels, era5_channels = self._build_era5_channels()
        cwb_pressures, cwb_labels, cwb_channels = self._build_cwb_channels()

        ny, nx = self.target_lat.shape
        n_era5 = len(era5_channels)
        n_cwb = len(cwb_channels)

        era5_sum = np.zeros(n_era5, dtype=np.float64)
        era5_sum_sq = np.zeros(n_era5, dtype=np.float64)
        era5_count = np.zeros(n_era5, dtype=np.int64)

        cwb_sum = np.zeros(n_cwb, dtype=np.float64)
        cwb_sum_sq = np.zeros(n_cwb, dtype=np.float64)
        cwb_count = np.zeros(n_cwb, dtype=np.int64)
        
        # Track invalid data counts
        era5_invalid_count = np.zeros(n_era5, dtype=np.int64)
        cwb_invalid_count = np.zeros(n_cwb, dtype=np.int64)
        total_timesteps = 0

        output_path = self.output_cfg.path
        first_write = True

        LOGGER.info(
            "Streaming %d timesteps into %s (ERA5 channels=%d, CWB channels=%d)",
            len(self.time_points),
            output_path,
            n_era5,
            n_cwb,
        )

        month_groups: Dict[str, List[datetime]] = defaultdict(list)
        for time_point in self.time_points:
            month_groups[self.era5_source.month_key(time_point)].append(time_point)

        # Build file indices once in the main process to avoid expensive re-indexing in each worker
        LOGGER.info("Extracting file indices for serialization to worker processes")
        era5_index_pressure, era5_index_single = self.era5_source.get_indices()
        cwb_time_index = self.cwb_source.get_time_index()
        cwb_qpepre_index = self.cwb_source.get_qpepre_index()


        max_workers = 20
        LOGGER.info("Using up to %d worker processes for timestep processing", max_workers)

        times_processed = 0
        for month_key in sorted(month_groups.keys()):
            month_times = month_groups[month_key]
            LOGGER.info("Processing month %s (%d timesteps)", month_key, len(month_times))

            month_results: List[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]]] = [None] * len(month_times)

            LOGGER.debug("Creating ProcessPoolExecutor with %d workers for month %s", max_workers, month_key)
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                LOGGER.debug("Submitting %d timestep tasks to executor", len(month_times))
                futures = {
                    executor.submit(
                        _process_timestep_worker,
                        self.config_path,
                        time_point,
                        n_era5,
                        n_cwb,
                        self.time_format,
                        era5_index_pressure,
                        era5_index_single,
                        cwb_time_index,
                        cwb_qpepre_index,
                    ): (idx, time_point)
                    for idx, time_point in enumerate(month_times)
                }
                LOGGER.debug("All tasks submitted, waiting for completion...")
                completed_count = 0
                failed_count = 0
                for future in as_completed(futures, timeout=600):  # 10 minute timeout per future
                    idx, time_point = futures[future]
                    try:
                        month_results[idx] = future.result(timeout=60)  # 1 minute to retrieve result
                        completed_count += 1
                        if completed_count % 10 == 0 or completed_count == len(month_times):
                            LOGGER.info("Worker completed %d/%d: timestep %s", completed_count, len(month_times), time_point)
                        else:
                            LOGGER.debug("Worker completed %d/%d: timestep %s", completed_count, len(month_times), time_point)
                    except TimeoutError:
                        LOGGER.error("TIMEOUT waiting for timestep %s - worker may have hung", time_point)
                        failed_count += 1
                    except Exception:
                        LOGGER.exception("Unexpected error processing timestep %s", time_point)
                        failed_count += 1
                
                if failed_count > 0:
                    LOGGER.error("FATAL: %d workers failed or timed out. Cannot continue.", failed_count)
                    executor.shutdown(wait=False, cancel_futures=True)
                    raise RuntimeError(f"{failed_count} worker processes failed or timed out")
                
                LOGGER.info("All %d futures completed successfully, exiting executor context...", len(month_times))
                # Explicitly shutdown to avoid hanging
                executor.shutdown(wait=True)
                LOGGER.info("Executor shutdown complete for month %s", month_key)
            
            # Verify all results are present
            missing_indices = [idx for idx, result in enumerate(month_results) if result is None]
            if missing_indices:
                missing_times = [month_times[idx] for idx in missing_indices]
                LOGGER.error("FATAL: %d timesteps have no results: %s", len(missing_indices), missing_times)
                raise RuntimeError(f"Missing results for {len(missing_indices)} timesteps: {missing_times}")
            
            LOGGER.info("All workers completed for month %s, now writing to Zarr...", month_key)
            for idx, time_point in enumerate(month_times):
                LOGGER.debug("Writing timestep %d/%d: %s", idx + 1, len(month_times), time_point)
                result = month_results[idx]
                if result is None:
                    raise RuntimeError(f"Processing for timestep {time_point} did not produce results")
                era5_data, era5_valid_flags, cwb_data, cwb_channel_flags = result
                LOGGER.debug("Retrieved results for %s - era5_data shape: %s, cwb_data shape: %s", 
                            time_point, era5_data.shape, cwb_data.shape)

                # Track invalid data
                total_timesteps += 1
                era5_invalid_count += (~era5_valid_flags).astype(np.int64)
                cwb_invalid_count += (~cwb_channel_flags).astype(np.int64)

                LOGGER.debug("Computing statistics for timestep %s", time_point)
                era5_flat = era5_data.reshape(n_era5, -1).astype(np.float64)
                era5_valid = np.isfinite(era5_flat)
                era5_count += era5_valid.sum(axis=1)
                era5_sum += np.where(era5_valid, era5_flat, 0.0).sum(axis=1)
                era5_sum_sq += np.where(era5_valid, era5_flat ** 2, 0.0).sum(axis=1)

                cwb_flat = cwb_data.reshape(n_cwb, -1).astype(np.float64)
                cwb_valid = np.isfinite(cwb_flat)
                cwb_count += cwb_valid.sum(axis=1)
                cwb_sum += np.where(cwb_valid, cwb_flat, 0.0).sum(axis=1)
                cwb_sum_sq += np.where(cwb_valid, cwb_flat ** 2, 0.0).sum(axis=1)

                era5_valid_slice = np.array([era5_valid_flags], dtype=np.bool_)
                cwb_valid_slice = np.array([cwb_channel_flags], dtype=np.bool_)

                time_val = np.array([_hours_since_epoch(time_point)], dtype="int64")

                LOGGER.debug("Creating xarray Dataset for timestep %s", time_point)
                ds_time = xr.Dataset(
                    data_vars={
                        "era5": (("time", "era5_channel", "south_north", "west_east"), era5_data[np.newaxis, ...]),
                        "era5_valid": (("time", "era5_channel"), era5_valid_slice),
                        "cwb": (("time", "cwb_channel", "south_north", "west_east"), cwb_data[np.newaxis, ...]),
                        "cwb_valid": (("time", "cwb_channel"), cwb_valid_slice),
                    },
                    coords={
                        "time": ("time", time_val, {
                            "units": "hours since 2015-01-01 00:00:00",
                            "calendar": "proleptic_gregorian",
                        }),
                        "era5_channel": np.array(era5_channels, dtype=str),
                        "cwb_channel": np.array(cwb_channels, dtype=str),
                        "south_north": np.arange(ny, dtype=np.int32),
                        "west_east": np.arange(nx, dtype=np.int32),
                    },
                )
                LOGGER.debug("xarray Dataset created successfully for %s", time_point)

                if first_write:
                    LOGGER.info("Writing FIRST timestep to Zarr: %s", time_point)
                    try:
                        ds_time.to_zarr(
                            str(output_path),
                            mode="w",
                            consolidated=self.output_cfg.consolidated,
                            zarr_format=self.output_cfg.zarr_format,
                        )
                        first_write = False
                        LOGGER.info("Successfully initialized Zarr store with timestep %s", time_point.strftime(self.time_format))
                    except Exception as e:
                        LOGGER.exception("FAILED to write first timestep %s to Zarr: %s", time_point, e)
                        raise
                else:
                    LOGGER.debug("Appending timestep %s to Zarr store", time_point)
                    try:
                        ds_time.to_zarr(
                            str(output_path),
                            mode="a",
                            append_dim="time",
                            consolidated=self.output_cfg.consolidated,
                            zarr_format=self.output_cfg.zarr_format,
                        )
                        LOGGER.debug("Successfully appended timestep %s to Zarr store", time_point.strftime(self.time_format))
                    except Exception as e:
                        LOGGER.exception("FAILED to append timestep %s to Zarr: %s", time_point, e)
                        raise

                times_processed += 1
                LOGGER.info("Progress: %d/%d timesteps written to Zarr", times_processed, len(self.time_points))
        
        LOGGER.info("Completed writing all time slices. Total timesteps written: %d", times_processed)

        # Write static coordinates and metadata
        LOGGER.info("Writing static coordinates and metadata to Zarr...")
        coords_ds = xr.Dataset(
            data_vars={
                "XLAT": (("south_north", "west_east"), self.target_lat.astype(np.float32)),
                "XLON": (("south_north", "west_east"), self.target_lon.astype(np.float32)),
                "era5_pressure": (("era5_channel",), np.array(era5_pressures, dtype=np.float32)),
                "era5_variable": (("era5_channel",), np.array(era5_labels, dtype=str)),
                "cwb_pressure": (("cwb_channel",), np.array(cwb_pressures, dtype=np.float32)),
                "cwb_variable": (("cwb_channel",), np.array(cwb_labels, dtype=str)),
            },
            coords={
                "era5_channel": np.array(era5_channels, dtype=str),
                "cwb_channel": np.array(cwb_channels, dtype=str),
                "south_north": np.arange(ny, dtype=np.int32),
                "west_east": np.arange(nx, dtype=np.int32),
            },
        )
        try:
            coords_ds.to_zarr(
                str(output_path),
                mode="a",
                consolidated=self.output_cfg.consolidated,
                zarr_format=self.output_cfg.zarr_format,
            )
            LOGGER.info("Successfully wrote static coordinates to Zarr")
        except Exception as e:
            LOGGER.exception("FAILED to write coordinates to Zarr: %s", e)
            raise

        LOGGER.info("Computing final statistics...")
        era5_center, era5_scale = self._finalise_stats(era5_sum, era5_sum_sq, era5_count)
        cwb_center, cwb_scale = self._finalise_stats(cwb_sum, cwb_sum_sq, cwb_count)
        LOGGER.info("Computed ERA5 statistics for %d channels", len(era5_center))
        LOGGER.info("Computed CWB statistics for %d channels", len(cwb_center))

        stats_ds = xr.Dataset(
            data_vars={
                "era5_center": (("era5_channel",), era5_center.astype(np.float32)),
                "era5_scale": (("era5_channel",), era5_scale.astype(np.float32)),
                "cwb_center": (("cwb_channel",), cwb_center.astype(np.float32)),
                "cwb_scale": (("cwb_channel",), cwb_scale.astype(np.float32)),
            },
            coords={
                "era5_channel": np.array(era5_channels, dtype=str),
                "cwb_channel": np.array(cwb_channels, dtype=str),
            },
        )
        try:
            stats_ds.to_zarr(
                str(output_path),
                mode="a",
                consolidated=self.output_cfg.consolidated,
                zarr_format=self.output_cfg.zarr_format,
            )
            LOGGER.info("Successfully wrote statistics to Zarr")
        except Exception as e:
            LOGGER.exception("FAILED to write statistics to Zarr: %s", e)
            raise

        LOGGER.info("Finished writing Zarr dataset to %s", output_path)

        # Release cached datasets
        self.era5_source.close()
        LOGGER.info("Released resources and completed preprocessing")
        
        # Print summary of invalid data
        LOGGER.info("=" * 80)
        LOGGER.info("DATA QUALITY SUMMARY")
        LOGGER.info("=" * 80)
        LOGGER.info("Total timesteps processed: %d", total_timesteps)
        LOGGER.info("")
        
        # ERA5 invalid summary
        LOGGER.info("ERA5 Invalid Data Summary:")
        LOGGER.info("-" * 80)
        era5_total_invalid = era5_invalid_count.sum()
        if era5_total_invalid > 0:
            LOGGER.info("Total ERA5 invalid channels across all timesteps: %d", era5_total_invalid)
            LOGGER.info("")
            LOGGER.info("Invalid count by channel:")
            for idx, (channel_name, invalid_count) in enumerate(zip(era5_channels, era5_invalid_count)):
                if invalid_count > 0:
                    percentage = (invalid_count / total_timesteps) * 100
                    LOGGER.info("  %s: %d/%d timesteps (%.2f%%)", 
                               channel_name, invalid_count, total_timesteps, percentage)
        else:
            LOGGER.info("All ERA5 data is valid (no missing files or errors)")
        LOGGER.info("")
        
        # CWB invalid summary
        LOGGER.info("CWB (RWRF) Invalid Data Summary:")
        LOGGER.info("-" * 80)
        cwb_total_invalid = cwb_invalid_count.sum()
        if cwb_total_invalid > 0:
            LOGGER.info("Total CWB invalid channels across all timesteps: %d", cwb_total_invalid)
            LOGGER.info("")
            LOGGER.info("Invalid count by channel:")
            for idx, (channel_name, invalid_count) in enumerate(zip(cwb_channels, cwb_invalid_count)):
                if invalid_count > 0:
                    percentage = (invalid_count / total_timesteps) * 100
                    LOGGER.info("  %s: %d/%d timesteps (%.2f%%)", 
                               channel_name, invalid_count, total_timesteps, percentage)
        else:
            LOGGER.info("All CWB data is valid (no missing files or errors)")
        LOGGER.info("")
        LOGGER.info("=" * 80)

    def _ensure_fresh_output(self) -> None:
        if self.output_cfg.path.exists():
            LOGGER.warning("Removing existing Zarr output at %s", self.output_cfg.path)
            shutil.rmtree(self.output_cfg.path)

    def _finalise_stats(self, total: np.ndarray, total_sq: np.ndarray, count: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mean = np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)
        mean_sq = np.where(count > 0, total_sq / count, np.nan)
        variance = mean_sq - mean ** 2
        variance = np.where(variance < 0.0, 0.0, variance)
        scale = np.sqrt(variance)
        return mean, scale

    def _process_era5_time_step(self, time_point: datetime, n_channels: int) -> Tuple[np.ndarray, np.ndarray]:
        results: List[np.ndarray] = []
        validity: List[bool] = []

        for var, levels in self.era5_source.pressure_variables().items():
            for level in levels:
                result = self.era5_source.load_pressure_field(time_point, var, level)
                if result is None:
                    # Create NaN-filled array if loading failed
                    interpolated = np.full(self.target_lat.shape, np.nan, dtype=np.float32)
                    results.append(interpolated)
                    validity.append(False)
                    LOGGER.warning("ERA5 pressure field '%s' at level %s for time %s marked as invalid (missing data)", var, level, time_point)
                else:
                    data, src_lat, src_lon = result
                    interpolated = self._interpolate_to_grid(data, src_lat, src_lon)
                    results.append(interpolated)
                    validity.append(np.isfinite(interpolated).all())

        for var in self.era5_source.single_variables():
            result = self.era5_source.load_single_field(time_point, var)
            if result is None:
                # Create NaN-filled array if loading failed
                interpolated = np.full(self.target_lat.shape, np.nan, dtype=np.float32)
                results.append(interpolated)
                validity.append(False)
                LOGGER.warning("ERA5 surface field '%s' for time %s marked as invalid (missing data)", var, time_point)
                return None
            else:
                data, src_lat, src_lon = result
                interpolated = self._interpolate_to_grid(data, src_lat, src_lon)
                results.append(interpolated)
                validity.append(np.isfinite(interpolated).all())

        if len(results) != n_channels:
            raise RuntimeError(f"ERA5 channel count mismatch. Expected {n_channels}, got {len(results)}.")

        stacked = np.stack(results, axis=0).astype(np.float32)
        LOGGER.info("Prepared ERA5 slice for %s with shape %s", time_point, stacked.shape)
        return stacked, np.array(validity, dtype=np.bool_)

    def _process_cwb_time_step(self, time_point: datetime, n_channels: int) -> Tuple[np.ndarray, np.ndarray]:
        results: List[np.ndarray] = []
        validity: List[bool] = []

        for var, levels in self.cwb_source.pressure_variables().items():
            for level in levels:
                result = self.cwb_source.load_pressure_field(time_point, var, level)
                if result is None:
                    # Create NaN-filled array if loading failed
                    nan_array = np.full(self.target_lat.shape, np.nan, dtype=np.float32)
                    results.append(nan_array)
                    validity.append(False)
                    LOGGER.warning("RWRF pressure field '%s' at level %s for time %s marked as invalid (missing data)", var, level, time_point)
                else:
                    data, src_lat, src_lon = result
                    interpolated = self._interpolate_to_grid(data, src_lat, src_lon)
                    results.append(interpolated)
                    validity.append(np.isfinite(interpolated).all())

        for var in self.cwb_source.single_variables():
            # Handle qpepre specially since it comes from text files
            if var == "qpepre":
                result = self.cwb_source.load_qpepre_field(time_point, self.target_lat, self.target_lon)
                if result is None:
                    # Create zero-filled array if loading failed (no precipitation)
                    zero_array = np.zeros(self.target_lat.shape, dtype=np.float32)
                    results.append(zero_array)
                    validity.append(False)  # Mark as invalid
                    LOGGER.warning("QPEPRE field for time %s marked as invalid (missing data), using zeros", time_point)
                else:
                    data, _, _ = result  # Already interpolated to target grid
                    results.append(data)
                    validity.append(True)  # QPEPRE data is valid
            else:
                result = self.cwb_source.load_single_field(time_point, var)
                if result is None:
                    # Create NaN-filled array if loading failed
                    nan_array = np.full(self.target_lat.shape, np.nan, dtype=np.float32)
                    results.append(nan_array)
                    validity.append(False)
                    LOGGER.warning("RWRF surface field '%s' for time %s marked as invalid (missing data)", var, time_point)
                else:
                    data, src_lat, src_lon = result
                    interpolated = self._interpolate_to_grid(data, src_lat, src_lon)
                    results.append(interpolated)
                    validity.append(np.isfinite(interpolated).all())

        if len(results) != n_channels:
            raise RuntimeError(f"CWB channel count mismatch. Expected {n_channels}, got {len(results)}.")

        stacked = np.stack(results, axis=0).astype(np.float32)
        LOGGER.info("Prepared CWB slice for %s with shape %s", time_point, stacked.shape)
        return stacked, np.array(validity, dtype=np.bool_)

    def _compute_time_step(
        self,
        time_point: datetime,
        n_era5: int,
        n_cwb: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        LOGGER.info("Processing timestep %s", time_point.strftime(self.time_format))
        era5_data, era5_valid_flags = self._process_era5_time_step(time_point, n_era5)
        cwb_data, cwb_channel_flags = self._process_cwb_time_step(time_point, n_cwb)
        return era5_data, era5_valid_flags, cwb_data, cwb_channel_flags


# Module-level function for multiprocessing (must be picklable)
def _process_timestep_worker(
    config_path: Path,
    time_point: datetime,
    n_era5: int,
    n_cwb: int,
    time_format: str,
    era5_index_pressure: Dict[str, Dict[Optional[int], List[NetCDFIndexEntry]]],
    era5_index_single: Dict[str, List[NetCDFIndexEntry]],
    cwb_time_index: Dict[datetime, Path],
    cwb_qpepre_index: Dict[datetime, Path],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Worker function for multiprocessing - uses prebuilt indices to avoid re-indexing."""
    # Each worker process creates its own preprocessor with fresh NetCDF handles
    # but reuses the file indices that were built in the main process
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    
    # Build minimal time axis for this worker (just needs the range for indexing)
    time_cfg = config["time_range"]
    start_str = str(time_cfg["start"])
    end_str = str(time_cfg["end"])
    start_dt = datetime.strptime(start_str, time_format)
    end_dt = datetime.strptime(end_str, time_format)
    dt_hours = int(time_cfg.get("dt_hours", 6))
    step = timedelta(hours=dt_hours)
    
    # Build time points list
    time_points = []
    current = start_dt
    while current <= end_dt:
        time_points.append(current)
        current += step
    
    # Create sources with prebuilt indices (skips expensive re-indexing)
    era5_source = Era5Source(
        config["era5"],
        time_points,
        time_format,
        prebuilt_index_pressure=era5_index_pressure,
        prebuilt_index_single=era5_index_single,
    )
    cwb_source = CwbSource(
        config["cwb"],
        time_points,
        prebuilt_time_to_path=cwb_time_index,
        prebuilt_qpepre_index=cwb_qpepre_index,
    )
    
    # Load or generate target grid
    grid_ref_file = config.get("grid_reference_file")
    if grid_ref_file and grid_ref_file != "null":
        nc_path = Path(grid_ref_file)
        with nc4.Dataset(nc_path) as dataset:
            target_lat = np.asarray(dataset["XLAT"][0].data, dtype=np.float32)
            target_lon = np.asarray(dataset["XLONG"][0].data, dtype=np.float32)
    else:
        # Generate grid from domain configuration
        domain_size = config.get("domain-size", (256, 256))
        if isinstance(domain_size, str):
            domain_size = tuple(int(x) for x in domain_size.split(","))
        elif isinstance(domain_size, list):
            domain_size = tuple(int(x) for x in domain_size)
        
        lon_bounds = config.get("lon-bounds", (121.0, 121.75))
        lat_bounds = config.get("lat-bounds", (25.0, 25.75))
        if isinstance(lon_bounds, str):
            lon_bounds = tuple(float(x) for x in lon_bounds.split(","))
        if isinstance(lat_bounds, str):
            lat_bounds = tuple(float(x) for x in lat_bounds.split(","))
        
        height, width = domain_size
        lat_min, lat_max = lat_bounds
        lon_min, lon_max = lon_bounds
        
        lat_1d = np.linspace(lat_min, lat_max, height, dtype=np.float32)
        lon_1d = np.linspace(lon_min, lon_max, width, dtype=np.float32)
        lon_grid, lat_grid = np.meshgrid(lon_1d, lat_1d)
        target_lat = lat_grid
        target_lon = lon_grid
    
    # Process ERA5
    era5_results = []
    era5_validity = []
    for var, levels in era5_source.pressure_variables().items():
        for level in levels:
            result = era5_source.load_pressure_field(time_point, var, level)
            if result is None:
                # Create NaN-filled array if loading failed
                interpolated = np.full(target_lat.shape, np.nan, dtype=np.float32)
                era5_results.append(interpolated)
                era5_validity.append(False)
                LOGGER.warning("ERA5 pressure field '%s' at level %s for time %s marked as invalid (missing data)", var, level, time_point)
            else:
                data, src_lat, src_lon = result
                interpolated = _bilinear_interpolate_worker(data, src_lat, src_lon, target_lat, target_lon)
                era5_results.append(interpolated)
                era5_validity.append(np.isfinite(interpolated).all())
    
    for var in era5_source.single_variables():
        result = era5_source.load_single_field(time_point, var)
        if result is None:
            # Create NaN-filled array if loading failed
            interpolated = np.full(target_lat.shape, np.nan, dtype=np.float32)
            era5_results.append(interpolated)
            era5_validity.append(False)
            LOGGER.warning("ERA5 surface field '%s' for time %s marked as invalid (missing data)", var, time_point)
        else:
            data, src_lat, src_lon = result
            interpolated = _bilinear_interpolate_worker(data, src_lat, src_lon, target_lat, target_lon)
            era5_results.append(interpolated)
            era5_validity.append(np.isfinite(interpolated).all())
    
    era5_data = np.stack(era5_results, axis=0).astype(np.float32)
    era5_valid_flags = np.array(era5_validity, dtype=np.bool_)
    
    # Process CWB
    cwb_results = []
    cwb_validity = []
    for var, levels in cwb_source.pressure_variables().items():
        for level in levels:
            result = cwb_source.load_pressure_field(time_point, var, level)
            if result is None:
                # Create NaN-filled array if loading failed
                nan_array = np.full(target_lat.shape, np.nan, dtype=np.float32)
                cwb_results.append(nan_array)
                cwb_validity.append(False)
                LOGGER.warning("RWRF pressure field '%s' at level %s for time %s marked as invalid (missing data)", var, level, time_point)
            else:
                data, src_lat, src_lon = result
                interpolated = _bilinear_interpolate_worker(data, src_lat, src_lon, target_lat, target_lon)
                cwb_results.append(interpolated)
                cwb_validity.append(np.isfinite(interpolated).all())
    
    for var in cwb_source.single_variables():
        # Handle qpepre specially since it comes from text files
        if var == "qpepre":
            result = cwb_source.load_qpepre_field(time_point, target_lat, target_lon)
            if result is None:
                # Create zero-filled array if loading failed (no precipitation)
                zero_array = np.zeros(target_lat.shape, dtype=np.float32)
                cwb_results.append(zero_array)
                cwb_validity.append(False)  # Mark as invalid
                LOGGER.warning("QPEPRE field for time %s marked as invalid (missing data), using zeros", time_point)
            else:
                data, _, _ = result  # Already interpolated to target grid
                cwb_results.append(data)
                cwb_validity.append(True)  # QPEPRE data is valid
        else:
            result = cwb_source.load_single_field(time_point, var)
            if result is None:
                # Create NaN-filled array if loading failed
                nan_array = np.full(target_lat.shape, np.nan, dtype=np.float32)
                cwb_results.append(nan_array)
                cwb_validity.append(False)
                LOGGER.warning("RWRF surface field '%s' for time %s marked as invalid (missing data)", var, time_point)
            else:
                data, src_lat, src_lon = result
                interpolated = _bilinear_interpolate_worker(data, src_lat, src_lon, target_lat, target_lon)
                cwb_results.append(interpolated)
                cwb_validity.append(np.isfinite(interpolated).all())
    
    cwb_data = np.stack(cwb_results, axis=0).astype(np.float32)
    cwb_channel_flags = np.array(cwb_validity, dtype=np.bool_)
    
    # Close sources
    era5_source.close()
    
    LOGGER.info("Completed processing timestep %s in worker process", time_point.strftime(time_format))
    return era5_data, era5_valid_flags, cwb_data, cwb_channel_flags


def _bilinear_interpolate_worker(
    data: np.ndarray,
    src_lat: np.ndarray,
    src_lon: np.ndarray,
    target_lat: np.ndarray,
    target_lon: np.ndarray,
) -> np.ndarray:
    """Worker version of bilinear interpolation."""
    target_shape = target_lat.shape
    data = np.asarray(data, dtype=np.float64)
    lat_axis = np.asarray(src_lat, dtype=np.float64)
    lon_axis = np.asarray(src_lon, dtype=np.float64)
    target_lat_flat = np.asarray(target_lat.ravel(), dtype=np.float64)
    target_lon_flat = np.asarray(target_lon.ravel(), dtype=np.float64)

    if data.ndim != 2:
        raise ValueError("Input field must be 2D with shape (lat, lon)")
    if lat_axis.ndim != 1 or lon_axis.ndim != 1:
        raise ValueError("Latitude and longitude axes must be 1D arrays")

    lat_order = np.argsort(lat_axis)
    data = data[lat_order, :]
    lat_axis = lat_axis[lat_order]

    lon_axis = np.mod(lon_axis, 360.0)
    lon_order = np.argsort(lon_axis)
    data = data[:, lon_order]
    lon_axis = lon_axis[lon_order]

    target_lon_flat = np.mod(target_lon_flat, 360.0)
    lat_target = np.clip(target_lat_flat, lat_axis[0], lat_axis[-1])
    lon_target = np.clip(target_lon_flat, lon_axis[0], lon_axis[-1])

    lat_idx = np.searchsorted(lat_axis, lat_target, side="right") - 1
    lon_idx = np.searchsorted(lon_axis, lon_target, side="right") - 1
    lat_idx = np.clip(lat_idx, 0, len(lat_axis) - 2)
    lon_idx = np.clip(lon_idx, 0, len(lon_axis) - 2)

    lat0 = lat_axis[lat_idx]
    lat1 = lat_axis[lat_idx + 1]
    lon0 = lon_axis[lon_idx]
    lon1 = lon_axis[lon_idx + 1]

    lat_den = np.where(lat1 != lat0, lat1 - lat0, 1.0)
    lon_den = np.where(lon1 != lon0, lon1 - lon0, 1.0)

    lat_weight = np.clip((lat_target - lat0) / lat_den, 0.0, 1.0)
    lon_weight = np.clip((lon_target - lon0) / lon_den, 0.0, 1.0)

    f00 = data[lat_idx, lon_idx]
    f10 = data[lat_idx + 1, lon_idx]
    f01 = data[lat_idx, lon_idx + 1]
    f11 = data[lat_idx + 1, lon_idx + 1]

    interpolated = (
        (1.0 - lat_weight) * (1.0 - lon_weight) * f00
        + lat_weight * (1.0 - lon_weight) * f10
        + (1.0 - lat_weight) * lon_weight * f01
        + lat_weight * lon_weight * f11
    )
    
    return interpolated.reshape(target_shape).astype(np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess ERA5 and RWRF archives into a Zarr dataset.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("config.yaml"),
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--log-level",
        default="DEBUG",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level for console output.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    
    # Set up logging to both console and file
    log_level = getattr(logging, args.log_level.upper(), logging.INFO)
    log_format = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    
    # Get log file path in the same directory as the script
    log_file = Path(__file__).parent / "zarrprocess.log"
    
    # Configure root logger
    logging.basicConfig(
        level=log_level,
        format=log_format,
        handlers=[
            logging.FileHandler(log_file, mode='w'),  # Write to file (overwrite)
            logging.StreamHandler()  # Write to console
        ]
    )
    
    LOGGER.info("Logging to file: %s", log_file)
    processor = ZarrPreprocessor(args.config)
    processor.run()


if __name__ == "__main__":
    main()
