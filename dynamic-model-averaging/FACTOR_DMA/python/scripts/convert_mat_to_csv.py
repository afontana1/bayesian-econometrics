"""Convert the legacy MATLAB data files used by this repository into CSV.

The converter intentionally supports only the subset of MATLAB v5 MAT-file
features needed by the included project assets:

- compressed miMATRIX payloads
- double numeric matrices
- cell arrays whose elements are char arrays
- standalone char arrays

That is enough for the UK data matrix and the label/name tables bundled
with the original codebase.
"""

from __future__ import annotations

import csv
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np


MI_INT8 = 1
MI_UINT8 = 2
MI_INT16 = 3
MI_UINT16 = 4
MI_INT32 = 5
MI_UINT32 = 6
MI_SINGLE = 7
MI_DOUBLE = 9
MI_INT64 = 12
MI_UINT64 = 13
MI_MATRIX = 14
MI_COMPRESSED = 15
MI_UTF8 = 16
MI_UTF16 = 17
MI_UTF32 = 18

MX_CELL_CLASS = 1
MX_CHAR_CLASS = 4
MX_DOUBLE_CLASS = 6

DTYPE_MAP = {
    MI_INT8: np.int8,
    MI_UINT8: np.uint8,
    MI_INT16: np.int16,
    MI_UINT16: np.uint16,
    MI_INT32: np.int32,
    MI_UINT32: np.uint32,
    MI_SINGLE: np.float32,
    MI_DOUBLE: np.float64,
    MI_INT64: np.int64,
    MI_UINT64: np.uint64,
    MI_UTF8: np.uint8,
    MI_UTF16: np.uint16,
    MI_UTF32: np.uint32,
}


def _iter_data_elements(buf: bytes):
    pos = 0
    while pos + 8 <= len(buf):
        tag = buf[pos : pos + 8]
        dtype, size = struct.unpack("<II", tag)
        if dtype >> 16:
            size = dtype >> 16
            dtype = dtype & 0xFFFF
            data = tag[4 : 4 + size]
            advance = 8
        else:
            start = pos + 8
            data = buf[start : start + size]
            advance = 8 + ((size + 7) // 8) * 8
        yield dtype, size, data
        pos += advance


def _decode_char_array(data: bytes, dtype: int, dims: tuple[int, ...]) -> str:
    arr = np.frombuffer(data, dtype=DTYPE_MAP[dtype])
    if arr.size == 0:
        return ""
    arr = arr.reshape(dims, order="F")
    if len(dims) == 2 and dims[0] == 1:
        chars = arr[0, :]
    elif len(dims) == 2 and dims[1] == 1:
        chars = arr[:, 0]
    else:
        chars = arr.reshape(-1, order="F")
    return "".join(chr(int(x)) for x in chars).rstrip()


def _parse_matrix(element_bytes: bytes) -> tuple[str, Any]:
    items = list(_iter_data_elements(element_bytes))
    flags_dtype, _, flags_bytes = items[0]
    if flags_dtype != MI_UINT32:
        raise ValueError("Unexpected flags element in MAT matrix")
    class_bits = struct.unpack("<I", flags_bytes[:4])[0]
    mx_class = class_bits & 0xFF

    dims_dtype, _, dims_bytes = items[1]
    if dims_dtype != MI_INT32:
        raise ValueError("Unexpected dimensions element in MAT matrix")
    dims = tuple(int(x) for x in np.frombuffer(dims_bytes, dtype=np.int32))

    _, _, name_bytes = items[2]
    name = name_bytes.decode("latin1")

    if mx_class == MX_DOUBLE_CLASS:
        value_dtype, _, value_bytes = items[3]
        arr = np.frombuffer(value_bytes, dtype=DTYPE_MAP[value_dtype]).reshape(dims, order="F")
        return name, arr

    if mx_class == MX_CHAR_CLASS:
        value_dtype, _, value_bytes = items[3]
        return name, _decode_char_array(value_bytes, value_dtype, dims)

    if mx_class == MX_CELL_CLASS:
        rows, cols = dims
        values: list[str] = []
        for _, _, submatrix_bytes in items[3:]:
            _, value = _parse_matrix(submatrix_bytes)
            values.append(str(value))
        arr = np.asarray(values, dtype=object).reshape((rows, cols), order="F")
        return name, arr

    raise ValueError(f"Unsupported MATLAB class {mx_class} in {name}")


def read_mat_file(path: Path) -> tuple[str, Any]:
    data = path.read_bytes()
    if data[:4] != b"MATL":
        raise ValueError(f"{path} is not a MATLAB v5 MAT-file")
    dtype, size = struct.unpack("<II", data[128:136])
    payload = data[136 : 136 + size]
    if dtype == MI_COMPRESSED:
        payload = zlib.decompress(payload)
        dtype, size = struct.unpack("<II", payload[:8])
        if dtype != MI_MATRIX:
            raise ValueError(f"Unsupported top-level element in {path}")
        return _parse_matrix(payload[8 : 8 + size])
    if dtype == MI_MATRIX:
        return _parse_matrix(payload[:size])
    raise ValueError(f"Unsupported top-level data type {dtype} in {path}")


def write_csv(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, np.ndarray) and value.dtype != object:
        if value.ndim == 1:
            value = value.reshape(-1, 1)
        np.savetxt(path, value, delimiter=",", fmt="%.18g")
        return

    rows: list[list[str]]
    if isinstance(value, np.ndarray) and value.dtype == object:
        if value.ndim == 1:
            rows = [[str(v)] for v in value.tolist()]
        else:
            rows = [[str(v) for v in row] for row in value.tolist()]
    elif isinstance(value, str):
        rows = [[value]]
    else:
        rows = [[str(value)]]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(rows)


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    matlab_root = project_root / "matlab"
    csv_root = project_root / "python" / "data"

    conversions = {
        matlab_root / "UKdata.mat": csv_root / "uk_data.csv",
        matlab_root / "namesX.mat": csv_root / "names_x.csv",
        matlab_root / "namesX11.mat": csv_root / "names_x11.csv",
        matlab_root / "yearlab.mat": csv_root / "yearlab.csv",
        matlab_root / "tvp_ar" / "namesY.mat": csv_root / "names_y.csv",
    }

    for src, dst in conversions.items():
        _, value = read_mat_file(src)
        write_csv(dst, value)

    prices = np.loadtxt(matlab_root / "prices.dat").reshape(-1, 1)
    np.savetxt(csv_root / "prices.csv", prices, delimiter=",", fmt="%.18g")


if __name__ == "__main__":
    main()
