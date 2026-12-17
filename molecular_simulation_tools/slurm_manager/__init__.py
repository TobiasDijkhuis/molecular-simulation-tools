"""Tools to manage slurm jobs."""

import warnings

from molecular_simulation_tools.utils import is_slurm_active

from . import job, manager, options, utils

if not is_slurm_active():
    warnings.warn(
        f"{__name__} imported, but slurm is not installed or not active. "
        "Job tools will likely fail.",
        RuntimeWarning,
        stacklevel=1,
    )
