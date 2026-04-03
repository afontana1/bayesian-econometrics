from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SeriesSpec:
    name: str
    tcode: int
    sheet_name: str | None = None

    @property
    def workbook_sheet(self) -> str:
        return self.sheet_name or self.name


# The workbook does not expose transformation codes, so the Python port makes
# them explicit here. This mapping follows the modeling assumptions implied by
# the original MATLAB script: CPI is modeled as quarterly inflation, most real
# activity quantities use log growth, and rates / diffusion indexes stay in
# levels.
DEFAULT_SERIES_SPECS: tuple[SeriesSpec, ...] = (
    SeriesSpec("CPI", 5),
    SeriesSpec("IPM", 5),
    SeriesSpec("HSTARTS", 5),
    SeriesSpec("CUM", 1),
    SeriesSpec("M1", 5),
    SeriesSpec("RCOND", 5),
    SeriesSpec("RCONS", 5),
    SeriesSpec("RG", 5),
    SeriesSpec("RINVBF", 5),
    SeriesSpec("ROUTPUT", 5),
    SeriesSpec("RUC", 1),
    SeriesSpec("ULC", 5),
    SeriesSpec("WSD", 5),
    SeriesSpec("DYS", 1, sheet_name="DYS (BAA-AAA)"),
    SeriesSpec("NAPM", 1),
    SeriesSpec("NAPMII", 1),
    SeriesSpec("NAPMNOI", 1),
)
