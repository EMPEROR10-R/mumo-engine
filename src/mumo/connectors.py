"""Lazy data connectors for mumo-engine."""

from __future__ import annotations

import csv
import json
import math
import os
import sqlite3
import sys
import urllib.request
import warnings
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, Dict, Optional


def available_memory_bytes() -> Optional[int]:
    """Return platform/container available memory, or None when unknown."""
    try:
        if sys.platform == "win32":
            import ctypes
            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_ulong),
                    ("memory_load", ctypes.c_ulong),
                    ("total_phys", ctypes.c_ulonglong),
                    ("avail_phys", ctypes.c_ulonglong),
                    ("total_page_file", ctypes.c_ulonglong),
                    ("avail_page_file", ctypes.c_ulonglong),
                    ("total_virtual", ctypes.c_ulonglong),
                    ("avail_virtual", ctypes.c_ulonglong),
                    ("avail_extended_virtual", ctypes.c_ulonglong),
                ]
            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.avail_phys)
            return None

        if sys.platform == "darwin":
            try:
                import subprocess
                output = subprocess.check_output(
                    ["sysctl", "-n", "hw.memsize"], text=True, timeout=1
                )
                return int(output.strip())
            except Exception:
                return None

        candidates = []
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as stream:
                for line in stream:
                    if line.startswith("MemAvailable:"):
                        candidates.append(int(line.split()[1]) * 1024)
                        break
        except (OSError, ValueError, IndexError):
            pass

        try:
            with open("/sys/fs/cgroup/memory.max", "r", encoding="ascii") as stream:
                limit_bytes = stream.read().strip()
            if limit_bytes != "max":
                candidates.append(int(limit_bytes))
        except (OSError, ValueError):
            pass
        try:
            with open("/sys/fs/cgroup/memory.limit_in_bytes", "r", encoding="ascii") as stream:
                limit = int(stream.read().strip())
            if limit > 0:
                candidates.append(limit)
        except (OSError, ValueError):
            pass
        return min(candidates) if candidates else None
    except Exception:
        return None


def check_ram_guard(source: Any, safety_fraction: float = 0.2) -> dict:
    if isinstance(safety_fraction, bool) or not isinstance(safety_fraction, (int, float)):
        raise TypeError("safety_fraction must be a number")
    if not 0.0 <= safety_fraction <= 1.0:
        raise ValueError("safety_fraction must be between 0 and 1")
    path = Path(os.fspath(source)) if isinstance(source, (str, os.PathLike)) else None
    if path is None or not path.is_file():
        return {
            "estimated_bytes": None,
            "available_bytes": available_memory_bytes(),
            "warning": None,
            "streaming": True,
        }
    file_bytes = path.stat().st_size
    estimated = file_bytes * 4
    available = available_memory_bytes()
    warning = None
    if available is not None and estimated > available * safety_fraction:
        warning = "Dataset file is large relative to available RAM. Use chunked streaming."
        warnings.warn(warning, RuntimeWarning, stacklevel=2)
    return {
        "estimated_bytes": estimated,
        "file_bytes": file_bytes,
        "available_bytes": available,
        "warning": warning,
        "streaming": True,
    }


def _finite_float(value: Any, name: str = "value") -> float:
    if isinstance(value, (bool, str, bytes)):
        raise TypeError("{} must be a real number".format(name))
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError("{} must be a real number".format(name)) from exc
    if not math.isfinite(result):
        raise ValueError("{} must be finite".format(name))
    return result


def _value(row: Any, column: Any, columns: Optional[list] = None) -> Any:
    if column is None:
        if isinstance(row, dict):
            if len(row) == 1:
                return next(iter(row.values()))
            return row
        if isinstance(row, (tuple, list)) and len(row) == 1:
            return row[0]
        return row
    if isinstance(row, dict):
        try:
            return row[column]
        except KeyError as exc:
            raise ValueError("column {!r} was not found".format(column)) from exc
    if isinstance(column, int):
        try:
            return row[column]
        except (IndexError, TypeError) as exc:
            raise ValueError("column index {} is out of range".format(column)) from exc
    if columns and column in columns:
        return row[columns.index(column)]
    raise ValueError("a string column requires a named-column source")


def _detect_header(stream: Any, delimiter: str, has_header: Optional[bool]) -> bool:
    if has_header is not None:
        if not isinstance(has_header, bool):
            raise TypeError("has_header must be a boolean or None")
        return has_header
    try:
        position = stream.tell()
        sample = stream.read(8192)
        stream.seek(position)
        if not sample:
            return False
        try:
            return bool(csv.Sniffer().has_header(sample))
        except csv.Error:
            first = next(csv.reader([sample.splitlines()[0]], delimiter=delimiter), [])
            if not first:
                return False
            try:
                for item in first:
                    float(item)
                return False
            except (TypeError, ValueError):
                return True
    except (AttributeError, OSError):
        return False


def _detect_delimiter(stream: Any, extension: str) -> str:
    if extension == ".tsv":
        return "\t"
    if extension != ".csv":
        return ","
    try:
        position = stream.tell()
        sample = stream.read(8192)
        stream.seek(position)
        if not sample:
            return ","
        return csv.Sniffer().sniff(sample, delimiters=",;\t").delimiter
    except (AttributeError, OSError, csv.Error):
        return ","


def _pandas_frame_values(source: Any, column: Any) -> Iterator[Any]:
    shape = getattr(source, "shape", None)
    columns = getattr(source, "columns", None)
    if not isinstance(shape, tuple) or len(shape) != 2 or columns is None:
        raise TypeError("pandas source must be a DataFrame")
    if column is None:
        if shape[1] == 1:
            yield from source.iloc[:, 0].tolist()
        else:
            yield from source.itertuples(index=False, name=None)
        return
    if isinstance(column, int):
        try:
            yield from source.iloc[:, column].tolist()
        except IndexError as exc:
            raise ValueError("column index {} is out of range".format(column)) from exc
        return
    try:
        yield from source[column].tolist()
    except KeyError as exc:
        raise ValueError("column {!r} was not found".format(column)) from exc


def _coerce_values(
    values: Iterator[Any],
    as_float: bool,
    on_invalid: str,
    stats: Optional[Dict[str, int]],
) -> Iterator[Any]:
    if on_invalid not in ("raise", "skip"):
        raise ValueError('on_invalid must be "raise" or "skip"')
    if stats is not None and not isinstance(stats, dict):
        raise TypeError("stats must be a dict")
    row_number = 0
    skipped = 0
    for value in values:
        row_number += 1
        if not as_float:
            yield value
            continue
        try:
            yield _finite_float(value, "data value")
        except (TypeError, ValueError) as exc:
            if on_invalid == "skip":
                skipped += 1
                if stats is not None:
                    stats["skipped"] = skipped
                continue
            raise type(exc)("invalid value at row {}: {}".format(row_number, exc)) from exc


def _from_text_stream(
    stream: Any,
    extension: str,
    column: Any,
    chunk_size: int,
    as_float: bool = False,
    on_invalid: str = "raise",
    has_header: Optional[bool] = None,
    stats: Optional[Dict[str, int]] = None,
) -> Iterator[Any]:
    if extension in (".csv", ".tsv"):
        delimiter = _detect_delimiter(stream, extension)
        header = _detect_header(stream, delimiter, has_header)
        if isinstance(column, str):
            if not header:
                raise ValueError("string column requires a header row")
            dict_reader = csv.DictReader(stream, delimiter=delimiter)
            raw = (_value(row, column) for row in dict_reader)
        else:
            reader = csv.reader(stream, delimiter=delimiter)
            start = iter(reader)
            if header:
                next(start, None)
            raw = (_value(row, column) for row in start if row)
        yield from _coerce_values(raw, as_float, on_invalid, stats)
        return
    if extension in (".jsonl", ".ndjson"):
        raw = (
            _value(json.loads(line), column)
            for line in stream
            if line.strip()
        )
        yield from _coerce_values(raw, as_float, on_invalid, stats)
        return
    if extension == ".json":
        payload = json.load(stream)
        rows = payload if isinstance(payload, list) else [payload]
        raw = (_value(row, column) for row in rows)
        yield from _coerce_values(raw, as_float, on_invalid, stats)
        return
    if extension in (".txt", ".text"):
        raw = (token for line in stream for token in line.replace(",", " ").split())
        yield from _coerce_values(raw, as_float, on_invalid, stats)
        return
    raise ValueError("unsupported text data format: {}".format(extension))


def _path_values(
    source: Any,
    column: Any,
    chunk_size: int,
    as_float: bool,
    on_invalid: str,
    has_header: Optional[bool],
    stats: Optional[Dict[str, int]],
) -> Iterator[Any]:
    path = Path(os.fspath(source))
    extension = path.suffix.lower()
    check_ram_guard(path)
    if extension in (".csv", ".tsv", ".jsonl", ".ndjson", ".json", ".txt", ".text"):
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            yield from _from_text_stream(
                stream, extension, column, chunk_size, as_float, on_invalid, has_header, stats
            )
        return
    if extension == ".xlsx":
        try:
            import openpyxl
        except ImportError as exc:
            raise ImportError('Excel connectors require pip install "mumo-engine[data]"') from exc
        workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            rows = workbook.active.iter_rows(values_only=True)
            headers = next(rows, None)
            if headers is None:
                return
            if column is None:
                if len(headers) == 1:
                    index = 0
                else:
                    raw = (tuple(row) for row in rows)
                    yield from _coerce_values(iter(raw), as_float, on_invalid, stats)
                    return
            elif isinstance(column, int):
                index = column
            else:
                try:
                    index = list(headers).index(column)
                except ValueError as exc:
                    raise ValueError("column {!r} was not found".format(column)) from exc
            raw = (
                row[index]
                for row in rows
            )
            yield from _coerce_values(raw, as_float, on_invalid, stats)
        finally:
            workbook.close()
        return
    if extension == ".xls":
        try:
            import pandas as pandas
            import xlrd  # noqa: F401
        except ImportError as exc:
            raise ImportError('Legacy Excel requires pip install "mumo-engine[data]"') from exc
        frame = pandas.read_excel(path, engine="xlrd")
        if column is None:
            if frame.shape[1] == 1:
                raw = frame.iloc[:, 0].tolist()
            else:
                raw = frame.itertuples(index=False, name=None)
        elif isinstance(column, int):
            raw = frame.iloc[:, column].tolist()
        elif column in frame.columns:
            raw = frame[column].tolist()
        else:
            raise ValueError("column {!r} was not found".format(column))
        yield from _coerce_values(iter(raw), as_float, on_invalid, stats)
        return
    if extension in (".parquet", ".pq"):
        try:
            from pyarrow import parquet
        except ImportError as exc:
            raise ImportError('Parquet requires pip install "mumo-engine[data]"') from exc
        parquet_file = parquet.ParquetFile(path)
        names = parquet_file.schema.names
        selected = (
            [names[column] if isinstance(column, int) else column]
            if column is not None else None
        )
        raw_rows = (
            batch.column(0).to_pylist()
            if selected
            else (
                _value(row, column)
                for row in batch.to_pylist()
            )
            for batch in parquet_file.iter_batches(batch_size=chunk_size, columns=selected)
        )
        for batch_values in raw_rows:
            yield from _coerce_values(iter(batch_values), as_float, on_invalid, stats)
        return
    if extension in (".db", ".sqlite", ".sqlite3"):
        connection = sqlite3.connect(str(path))
        try:
            table = connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name LIMIT 1"
            ).fetchone()
            if table is None:
                raise ValueError("SQLite database contains no tables")
            table_name = str(table[0]).replace('"', '""')
            cursor = connection.execute('SELECT * FROM "{}"'.format(table_name))
            names = [item[0] for item in cursor.description or ()]
            while True:
                rows = cursor.fetchmany(chunk_size)
                if not rows:
                    break
                raw = (_value(row, column, names) for row in rows)
                yield from _coerce_values(raw, as_float, on_invalid, stats)
        finally:
            connection.close()
        return
    raise ValueError("unsupported file format: {}".format(extension))


def _remote_values(
    source: str,
    column: Any,
    chunk_size: int,
    as_float: bool,
    on_invalid: str,
    has_header: Optional[bool],
    stats: Optional[Dict[str, int]],
    timeout: float = 30,
    max_bytes: int = 2 * 1024 * 1024 * 1024,
) -> Iterator[Any]:
    if not source.startswith(("http://", "https://", "s3://", "gs://")):
        raise ValueError("remote sources must use http, https, s3, or gs")
    extension = Path(source.split("?", 1)[0]).suffix.lower()
    if source.startswith(("http://", "https://")):
        if max_bytes is not None and (isinstance(max_bytes, bool) or not isinstance(max_bytes, int)):
            raise TypeError("max_bytes must be an integer or None")
        request = urllib.request.Request(source, headers={"User-Agent": "mumo-engine"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            import io
            content_length = response.headers.get("Content-Length") if hasattr(response, "headers") else None
            if content_length is not None:
                try:
                    if int(content_length) > max_bytes:
                        raise ValueError("remote response exceeds max_bytes")
                except (TypeError, ValueError) as exc:
                    if str(exc) == "remote response exceeds max_bytes":
                        raise
            data = response.read(max_bytes + 1) if max_bytes is not None else response.read()
            if max_bytes is not None and len(data) > max_bytes:
                raise ValueError("remote response exceeds max_bytes")
            stream = io.TextIOWrapper(io.BytesIO(data), encoding="utf-8-sig")
            yield from _from_text_stream(
                stream, extension, column, chunk_size, as_float, on_invalid, has_header, stats
            )
        return
    try:
        fsspec = __import__("fsspec")
    except ImportError as exc:
        raise ImportError('Cloud URLs require pip install "mumo-engine[cloud]"') from exc
    with fsspec.open(source, "rt", encoding="utf-8") as stream:
        yield from _from_text_stream(
            stream, extension, column, chunk_size, as_float, on_invalid, has_header, stats
        )


def _cursor_values(
    cursor: Any,
    column: Any,
    chunk_size: int,
    as_float: bool,
    on_invalid: str,
    stats: Optional[Dict[str, int]],
) -> Iterator[Any]:
    names = [item[0] for item in (cursor.description or ())]
    while True:
        rows = cursor.fetchmany(chunk_size)
        if not rows:
            break
        raw = (_value(row, column, names) for row in rows)
        yield from _coerce_values(raw, as_float, on_invalid, stats)


def connect_data(
    source: Any,
    column: Any = None,
    chunk_size: int = 100_000,
    as_float: bool = False,
    on_invalid: str = "raise",
    timeout: float = 30,
    max_bytes: Optional[int] = 2 * 1024 * 1024 * 1024,
    has_header: Optional[bool] = None,
    stats: Optional[Dict[str, int]] = None,
) -> Iterator[Any]:
    """Stream values from local/remote sources with strict optional float conversion."""
    if not isinstance(as_float, bool):
        raise TypeError("as_float must be a boolean")
    if on_invalid not in ("raise", "skip"):
        raise ValueError('on_invalid must be "raise" or "skip"')
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise TypeError("chunk_size must be an integer")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise TypeError("timeout must be a number")
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    if max_bytes is not None:
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int):
            raise TypeError("max_bytes must be an integer or None")
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
    if isinstance(source, (str, os.PathLike)):
        text = os.fspath(source)
        if text.startswith(("https://", "http://", "s3://", "gs://")):
            yield from _remote_values(
                text, column, chunk_size, as_float, on_invalid, has_header, stats,
                timeout, max_bytes if max_bytes is not None else 0,
            )
        elif text.startswith("sqlite:///"):
            yield from _path_values(
                text[len("sqlite:///"):], column, chunk_size, as_float,
                on_invalid, has_header, stats,
            )
        else:
            yield from _path_values(
                text, column, chunk_size, as_float, on_invalid, has_header, stats
            )
        return
    if hasattr(source, "fetchmany"):
        yield from _cursor_values(source, column, chunk_size, as_float, on_invalid, stats)
        return
    if (
        source.__class__.__module__.startswith("pandas")
        and hasattr(source, "columns")
        and hasattr(source, "iloc")
    ):
        raw = _pandas_frame_values(source, column)
        yield from _coerce_values(raw, as_float, on_invalid, stats)
        return
    if isinstance(source, Iterable):
        raw = (_value(row, column) for row in source)
        yield from _coerce_values(raw, as_float, on_invalid, stats)
        return
    raise TypeError("source must be a path, URL, database cursor, or iterable")


__all__ = ["available_memory_bytes", "check_ram_guard", "connect_data"]
