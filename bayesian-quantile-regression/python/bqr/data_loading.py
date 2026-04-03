from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import numpy as np

from .config import DEFAULT_SERIES_SPECS, SeriesSpec

XML_NS = {
    "a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}


@dataclass(frozen=True)
class LoadedDataset:
    series_names: tuple[str, ...]
    tcodes: np.ndarray
    values: np.ndarray
    dates: tuple[str, ...]
    source_path: Path


def load_dataset(
    path: str | Path,
    series_specs: tuple[SeriesSpec, ...] = DEFAULT_SERIES_SPECS,
) -> LoadedDataset:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        return load_dataset_from_xlsx(path, series_specs=series_specs)
    if suffix == ".mat":
        sibling_workbook = path.with_name("ALL_DATA.xlsx")
        if sibling_workbook.exists():
            return load_dataset_from_xlsx(sibling_workbook, series_specs=series_specs)
        raise NotImplementedError(
            "Direct .mat loading is not implemented in this environment, and "
            "no sibling ALL_DATA.xlsx workbook was found for fallback loading."
        )
    raise ValueError(f"Unsupported dataset format: {path.suffix}")


def load_dataset_from_xlsx(
    path: str | Path,
    series_specs: tuple[SeriesSpec, ...] = DEFAULT_SERIES_SPECS,
) -> LoadedDataset:
    path = Path(path)
    with ZipFile(path) as workbook:
        shared_strings = _read_shared_strings(workbook)
        sheet_targets = _sheet_targets(workbook)

        dates: tuple[str, ...] | None = None
        columns: list[np.ndarray] = []
        names: list[str] = []
        tcodes: list[int] = []

        for spec in series_specs:
            rows = _read_sheet_rows(
                workbook,
                "xl/" + sheet_targets[spec.workbook_sheet],
                shared_strings,
            )
            sheet_dates, series = _extract_latest_vintage(rows)
            if dates is None:
                dates = sheet_dates
            elif dates != sheet_dates:
                raise ValueError(f"Date index mismatch in sheet {spec.workbook_sheet}")

            columns.append(series)
            names.append(spec.name)
            tcodes.append(spec.tcode)

    if dates is None:
        raise ValueError(f"No data loaded from workbook: {path}")

    values = np.column_stack(columns)
    return LoadedDataset(
        series_names=tuple(names),
        tcodes=np.asarray(tcodes, dtype=int),
        values=values,
        dates=dates,
        source_path=path,
    )


def _read_shared_strings(workbook: ZipFile) -> list[str]:
    try:
        root = ET.fromstring(workbook.read("xl/sharedStrings.xml"))
    except KeyError:
        return []

    strings: list[str] = []
    for si in root.findall("a:si", XML_NS):
        strings.append("".join(t.text or "" for t in si.iterfind(".//a:t", XML_NS)))
    return strings


def _sheet_targets(workbook: ZipFile) -> dict[str, str]:
    wb_root = ET.fromstring(workbook.read("xl/workbook.xml"))
    rels_root = ET.fromstring(workbook.read("xl/_rels/workbook.xml.rels"))
    rel_map = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels_root}

    targets: dict[str, str] = {}
    for sheet in wb_root.find("a:sheets", XML_NS):
        rid = sheet.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
        targets[sheet.attrib["name"]] = rel_map[rid]
    return targets


def _read_sheet_rows(workbook: ZipFile, target: str, shared_strings: list[str]) -> list[list[str]]:
    root = ET.fromstring(workbook.read(target))
    rows: list[list[str]] = []
    for row in root.findall(".//a:sheetData/a:row", XML_NS):
        values: list[str] = []
        for cell in row.findall("a:c", XML_NS):
            cell_type = cell.attrib.get("t")
            value = cell.find("a:v", XML_NS)
            if value is None:
                values.append("")
            elif cell_type == "s":
                values.append(shared_strings[int(value.text)])
            else:
                values.append(value.text or "")
        rows.append(values)
    return rows


def _extract_latest_vintage(rows: list[list[str]]) -> tuple[tuple[str, ...], np.ndarray]:
    if len(rows) < 2:
        raise ValueError("Expected at least a header row and one data row")

    header = rows[0]
    data_rows = rows[1:]
    latest_index = _find_latest_nonempty_column(header, data_rows)
    dates = tuple(row[0] for row in data_rows if row and row[0] != "")
    values = [
        _to_float(row[latest_index]) if latest_index < len(row) else np.nan
        for row in data_rows
        if row and row[0] != ""
    ]
    return dates, np.asarray(values, dtype=float)


def _find_latest_nonempty_column(header: list[str], data_rows: list[list[str]]) -> int:
    for idx in range(len(header) - 1, 0, -1):
        if header[idx] == "":
            continue
        for row in data_rows:
            if idx < len(row) and row[idx] != "":
                return idx
    raise ValueError("Could not identify a non-empty vintage column")


def _to_float(value: str) -> float:
    if value == "":
        return np.nan
    return float(value)
