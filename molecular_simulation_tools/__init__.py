"""Collection of useful tools to run molecular simulations."""

from . import (
    _version,
    benchmark,
    connectivity,
    eon,
    geometry,
    io,
    neb,
    orca,
    plot,
    properties,
    utils,
)

if utils.is_slurm_active():
    from . import slurm_manager
