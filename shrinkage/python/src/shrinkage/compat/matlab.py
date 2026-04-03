"""Compatibility bridge for preserved MATLAB scripts.

This module keeps the repository usable during the native Python port by
exposing a registry of the preserved MATLAB entry scripts.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[4]
MATLAB_ROOT = ROOT / "matlab"

SCRIPT_REGISTRY = {
    "bayes_hdte_main": MATLAB_ROOT / "BayesHDTE" / "main.m",
    "bayes_shrinkage_lasso": MATLAB_ROOT / "Bayes_shrinkage" / "Lasso.m",
    "bayes_shrinkage_adaptive_t": MATLAB_ROOT / "Bayes_shrinkage" / "Adaptive_t_prior.m",
    "bss_forecast": MATLAB_ROOT / "BSS_WEB" / "FORE_BSS.m",
    "tvp_monte_carlo": MATLAB_ROOT / "Time-varying parameter models" / "MONTE_CARLO.m",
    "tvp_shrinkage_lasso": MATLAB_ROOT / "TVP_SHRINKAGE_LASSO" / "TVP_SHRINK_INFL_SV.m",
    "tvp_replication": MATLAB_ROOT / "Replication_TVP" / "TVP_LASSO_SHRINK_INFL_SV.m",
}


def available_scripts() -> dict[str, Path]:
    """Return the known MATLAB workflow registry.

    Returns
    -------
    dict[str, Path]
        Mapping from stable workflow keys to preserved MATLAB script paths.
    """
    return SCRIPT_REGISTRY.copy()


@dataclass(slots=True)
class MatlabScript:
    """Handle for a preserved MATLAB workflow script.

    Parameters
    ----------
    key:
        Stable key from :func:`available_scripts`.
    """

    key: str

    @property
    def path(self) -> Path:
        """Resolve the underlying MATLAB script path.

        Returns
        -------
        Path
            Filesystem path to the MATLAB entry script.
        """
        return SCRIPT_REGISTRY[self.key]

    def run(self, matlab_executable: str = "matlab") -> subprocess.CompletedProcess[str]:
        """Execute the preserved MATLAB script via the MATLAB batch interface.

        Parameters
        ----------
        matlab_executable:
            Command used to invoke MATLAB.

        Returns
        -------
        subprocess.CompletedProcess[str]
            Completed process object with captured output.
        """
        executable = shutil.which(matlab_executable)
        if executable is None:
            raise FileNotFoundError(
                f"{matlab_executable!r} is not available. Install MATLAB or Octave and run the preserved script at {self.path}."
            )
        workdir = str(self.path.parent)
        command = [
            executable,
            "-batch",
            f"cd('{workdir.replace(chr(92), '/')}'); run('{self.path.name}');",
        ]
        return subprocess.run(command, cwd=workdir, check=True, capture_output=True, text=True)
