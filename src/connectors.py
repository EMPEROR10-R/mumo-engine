"""Lazy, chunk-oriented data connectors for mumo-engine."""

from __future__ import annotations

import csv
import json
import os
import sqlite3
import urllib.request
import warnings
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, Optional, Tuple


def available_memory_bytes() -> Optional[int]:
    """Return available physical memory when the platform exposes it."""
    if os.name == "nt":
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
    try:
        import os as os_module

        return int(
            os_module.sysconf("SC_AVPHYS_PAGES")
            * os_module.sysconf("SC_PAGE_SIZE")
        )
    except (AttributeError, OSError, ValueError):
        return None


def check_ram_guard(source: Any, safety_fraction: float = 0.2) -> dict:
    """Warn when a local file is large relative to available RAM."""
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
        warning = (
            "Dataset file is large relative to available RAM. Use connect_data() "
            "with chunked streaming. If it fits in memory, optional acceleration: "
            'pip install "mumo-engine[fast]".'
        )
        warnings.warn(warning, RuntimeWarning, stacklevel=2)
    return {
        "estimated_bytes": estimated,
        "file_bytes": file_bytes,
        "available_bytes": available,
        "warning": warning,
        "streaming": True,
    }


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


def _from_text_stream(
    stream: Any, extension: str, column: Any, chunk_size: int
) -> Iterator[Any]:
    if extension in (".csv", ".tsv"):
        delimiter = "\t" if extension == ".tsv" else ","
        if isinstance(column, str):
            reader = csv.DictReader(stream, delimiter=delimiter)
            for row in reader:
                yield _value(row, column)
            return
        reader = csv.reader(stream, delimiter=delimiter)
        for row in reader:
            if row:
                yield _value(row, column)
        return
    if extension in (".jsonl", ".ndjson"):
        for line in stream:
            if line.strip():
                yield _value(json.loads(line), column)
        return
    if extension == ".json":
        payload = json.load(stream)
        rows = payload if isinstance(payload, list) else [payload]
        for row in rows:
            yield _value(row, column)
        return
    if extension in (".txt", ".text"):
        for line in stream:
            for token in line.replace(",", " ").split():
                yield token
        return
    raise ValueError("unsupported text data format: {}".format(extension))


def _path_values(
    source: Any, column: Any, chunk_size: int
) -> Iterator[Any]:
    path = Path(os.fspath(source))
    extension = path.suffix.lower()
    check_ram_guard(path)
    if extension in (".csv", ".tsv", ".jsonl", ".ndjson", ".json", ".txt", ".text"):
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            yield from _from_text_stream(stream, extension, column, chunk_size)
        return
    if extension == ".xlsx":
        try:
            openpyxl = __import__("openpyxl")
        except ImportError as exc:
            raise ImportError(
                'Excel connectors require the data extra: pip install "mumo-engine[data]"'
            ) from exc
        workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            rows = workbook.active.iter_rows(values_only=True)
            headers = next(rows, None)
            if headers is None:
                return
            if column is None and len(headers) > 1:
                yield from rows
                return
            if column is None:
                index = 0
            elif isinstance(column, int):
                index = column
            else:
                try:
                    index = list(headers).index(column)
                except ValueError as exc:
                    raise ValueError("column {!r} was not found".format(column)) from exc
            for row in rows:
                try:
                    yield row[index]
                except IndexError as exc:
                    raise ValueError("column index {} is out of range".format(index)) from exc
        finally:
            workbook.close()
        return
    if extension == ".xls":
        try:
            pandas = __import__("pandas")
        except ImportError as exc:
            raise ImportError(
                'Excel connectors require the data extra: pip install "mumo-engine[data]"'
            ) from exc
        frame = pandas.read_excel(path)
        if column is None:
            if frame.shape[1] == 1:
                column = frame.columns[0]
            else:
                yield from frame.itertuples(index=False, name=None)
                return
        if column not in frame.columns and not isinstance(column, int):
            raise ValueError("column {!r} was not found".format(column))
        series = frame.iloc[:, column] if isinstance(column, int) else frame[column]
        yield from series.tolist()
        return
    if extension in (".parquet", ".pq"):
        try:
            parquet = __import__("pyarrow.parquet", fromlist=["ParquetFile"])
        except ImportError as exc:
            raise ImportError(
                'Parquet connectors require the data extra: pip install "mumo-engine[data]"'
            ) from exc
        parquet_file = parquet.ParquetFile(path)
        names = parquet_file.schema.names
        selected = [names[column] if isinstance(column, int) else column] if column is not None else None
        for batch in parquet_file.iter_batches(batch_size=chunk_size, columns=selected):
            if selected:
                yield from batch.column(0).to_pylist()
            else:
                for row in batch.to_pylist():
                    yield _value(row, column)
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
            selected = (
                names[column]
                if isinstance(column, int) and 0 <= column < len(names)
                else column
            )
            if column is not None and selected not in names:
                raise ValueError("column {!r} was not found".format(column))
            while True:
                rows = cursor.fetchmany(chunk_size)
                if not rows:
                    break
                for row in rows:
                    yield _value(row, selected, names)
        finally:
            connection.close()
        return
    raise ValueError("unsupported file format: {}".format(extension))


def _remote_values(
    source: str, column: Any, chunk_size: int
) -> Iterator[Any]:
    extension = Path(source.split("?", 1)[0]).suffix.lower()
    if extension in (".parquet", ".pq"):
        try:
            parquet = __import__("pyarrow.parquet", fromlist=["ParquetFile"])
        except ImportError as exc:
            raise ImportError(
                'Remote Parquet requires pip install "mumo-engine[data,cloud]"'
            ) from exc
        try:
            fsspec = __import__("fsspec")
        except ImportError as exc:
            raise ImportError(
                'Remote Parquet requires pip install "mumo-engine[cloud]"'
            ) from exc
        with fsspec.open(source, "rb") as stream:
            parquet_file = parquet.ParquetFile(stream)
            names = parquet_file.schema.names
            selected = (
                [names[column] if isinstance(column, int) else column]
                if column is not None
                else None
            )
            for batch in parquet_file.iter_batches(
                batch_size=chunk_size, columns=selected
            ):
                if selected:
                    yield from batch.column(0).to_pylist()
                else:
                    for row in batch.to_pylist():
                        yield _value(row, column)
        return
    if source.startswith(("s3://", "gs://")):
        try:
            fsspec = __import__("fsspec")
        except ImportError as exc:
            raise ImportError(
                'Cloud URLs require the cloud extra: pip install "mumo-engine[cloud]"'
            ) from exc
        with fsspec.open(source, "rt", encoding="utf-8") as stream:
            yield from _from_text_stream(stream, extension, column, chunk_size)
        return
    request = urllib.request.Request(source, headers={"User-Agent": "mumo-engine"})
    with urllib.request.urlopen(request) as response:
        import io

        stream = io.TextIOWrapper(response, encoding="utf-8-sig")
        yield from _from_text_stream(stream, extension, column, chunk_size)


def _cursor_values(cursor: Any, column: Any, chunk_size: int) -> Iterator[Any]:
    description = getattr(cursor, "description", None)
    names = [item[0] for item in description] if description else None
    while True:
        rows = cursor.fetchmany(chunk_size)
        if not rows:
            break
        for row in rows:
            yield _value(row, column, names)


def connect_data(
    source: Any, column: Any = None, chunk_size: int = 100_000
) -> Iterator[Any]:
    """Stream values from supported local files, URLs, SQLite, or DB cursors.

    The returned iterator yields individual values (or rows when no column is
    selected); ``chunk_size`` controls connector fetch sizes.
    """
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise TypeError("chunk_size must be an integer")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if isinstance(source, (str, os.PathLike)):
        text = os.fspath(source)
        if text.startswith(("s3://", "gs://", "https://", "http://")):
            yield from _remote_values(text, column, chunk_size)
        elif text.startswith("sqlite:///"):
            yield from _path_values(text[len("sqlite:///") :], column, chunk_size)
        else:
            yield from _path_values(text, column, chunk_size)
        return
    if hasattr(source, "fetchmany"):
        yield from _cursor_values(source, column, chunk_size)
        return
    if isinstance(source, Iterable):
        for row in source:
            yield _value(row, column)
        return
    raise TypeError("source must be a path, URL, database cursor, or iterable")


__all__ = ["available_memory_bytes", "check_ram_guard", "connect_data"]
