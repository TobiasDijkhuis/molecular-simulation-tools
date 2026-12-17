"""Tools for creating plots."""

import itertools
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms
from ase.mep.neb import NEB
from ase.units import eV, kcal, mol
from ase.utils.forcecurve import ForceFit, fit_images
from matplotlib import patches
from matplotlib.axes._secondary_axes import SecondaryAxis


def plot_neb_from_images(
    images: list[Atoms] | NEB,
    ax: plt.Axes | None = None,
    *,
    mark_transition: bool = True,
    **kwargs,
) -> plt.Axes:
    """Plot a NEB calculation.

    Parameters
    ----------
    images : list[Atoms] | NEB
        Images to plot, or NEB instance to get images from
    ax : plt.Axes | None
        Axes to plot on, or None to create a new one. Default = None.
    mark_transition : bool
        Whether to mark the maximum along the path with a star. See :func:`plot_neb`.
        Default = False.
    **kwargs : dict
        Keyword arguments passed to :meth:`matplotlib.pyplot.Axes.plot`.

    Returns
    -------
    ax : plt.Axes
        Axes that was plotted on.

    """
    if isinstance(images, NEB):
        images = list(images.iterimages())
    force_fit: ForceFit = fit_images(images)
    return plot_neb(
        force_fit.path,
        force_fit.energies,
        ax=ax,
        mark_transition=mark_transition,
        **kwargs,
    )


def plot_neb(
    path: np.ndarray,
    energies: np.ndarray,
    ax: plt.Axes | None = None,
    *,
    mark_transition: bool = False,
    include_secondary_axis: bool = True,
    **kwargs,
) -> plt.Axes:
    """Plot the images of the NEB, from the path lengths and energies.

    Parameters
    ----------
    path : np.ndarray
        Path lengths along the NEB
    energies : np.ndarray
        Relative or absolute energies along the NEB
    ax : plt.Axes | None
        Axes to plot on, or None to create a new one. Default = None.
    mark_transition : bool
        Whether to mark the maximum along the path with a star. See :func:`plot_neb`.
        Default = False.
    include_secondary_axis : bool
        Whether to create a secondary y-axis in units of kcal/mol. Default = True.
    **kwargs : dict
        Keyword arguments passed to :meth:`matplotlib.pyplot.Axes.plot`.

    Returns
    -------
    ax : plt.Axes
        Axes that was plotted on.

    """
    if ax is None:
        ax = plt.gca()

    relative_energies = energies - energies[0]
    ax.plot(path, relative_energies, marker="o", **kwargs)
    if mark_transition:
        ts_index = np.argmax(relative_energies)
        ax.scatter(
            path[ts_index],
            relative_energies[ts_index],
            marker="*",
            s=200,
            color="yellow",
            edgecolor="black",
            zorder=5,
        )

    ax.set_xlabel(r"Reaction coordinate ($\mathrm{\AA}$)")
    ax.set_ylabel("Energy (eV)")
    if include_secondary_axis:
        create_secondary_energy_axis(ax)
    return ax


def create_secondary_energy_axis(
    ax: plt.Axes, axis: Literal["x", "y"] = "y"
) -> tuple[plt.Axes, SecondaryAxis]:
    """Create a secondary energy axis in kcal/mol.

    Parameters
    ----------
    ax : plt.Axes
        Axes object to modify
    axis : Literal['x', 'y']
        Which axis to add the secondary axis to. Default = 'y'

    Returns
    -------
    ax : plt.Axes
        Original Axes object.
    secax : SecondaryAxis
        Newly created secondary axis.

    Raises
    ------
    ValueError
        If `axis` is not ``"x"`` or ``"y"``.

    """
    ev_to_kcal_per_mol = lambda energy_ev: energy_ev * eV / (kcal / mol)
    kcal_per_mol_to_ev = lambda energy_kcal_per_mol: (
        energy_kcal_per_mol * (kcal / mol) / eV
    )

    if axis == "y":
        secax = ax.secondary_yaxis("right", (ev_to_kcal_per_mol, kcal_per_mol_to_ev))
        ax.tick_params(axis="y", right=False, which="both")
        secax.set_ylabel("Energy (kcal/mol)")
    elif axis == "x":
        secax = ax.secondary_xaxis("top", (ev_to_kcal_per_mol, kcal_per_mol_to_ev))
        ax.tick_params(axis="x", top=False, which="both")
        secax.set_xlabel("Energy (kcal/mol)")
    else:
        msg = f"'axis' should be one of ['x', 'y'], but was '{axis}'"
        raise ValueError(msg)
    return ax, secax


def set_up_periodic_plot(
    box_size: np.ndarray, ax: plt.Axes | None = None, additional_width: float = 0.1
) -> plt.Axes:
    """Set up a plot of a periodic box.

    Parameters
    ----------
    box_size : np.ndarray
        Size of the box. 3x3 array or 1d array of the diagonal.
    ax : plt.Axes | None
        Axes to plot on. If None, uses :func:`matplotlib.pyplot.gca()`.
        Default = None.
    additional_width : float
        Additional width (margins) to include around the central image.
        Default = 0.1.

    Returns
    -------
    ax : plt.Axes
        Axes to plot on.

    """
    if ax is None:
        ax = plt.gca()

    ax.set_aspect("equal")
    ax.set_xlabel(r"$x$ ($\mathrm{\AA}$)")
    ax.set_ylabel(r"$y$ ($\mathrm{\AA}$)")

    if box_size.ndim == 2:
        box_size = np.diag(box_size)

    x_extra = box_size[0] * additional_width
    y_extra = box_size[1] * additional_width
    ax.set_xlim((-x_extra, box_size[0] + x_extra))
    ax.set_ylim((-y_extra, box_size[1] + y_extra))

    box = patches.Rectangle(
        (0, 0), box_size[0], box_size[1], edgecolor="k", facecolor="none", lw=0.25
    )
    ax.add_patch(box)

    return ax


def plot_periodic_images(
    x: np.ndarray | list | float,
    y: np.ndarray | list | float,
    box_size: np.ndarray,
    ax: plt.Axes | None = None,
    periodic_alpha: float = 1.0,
    **kwargs,
) -> plt.Axes:
    """Plot periodic images of the data as well.

    Parameters
    ----------
    x : np.ndarray | list | float
        X-data
    y : np.ndarray | list | float
        Y-data
    box_size : np.ndarray
        Size of the box. 3x3 array or 1d array of the diagonal.
    ax : plt.Axes | None
        Axes to plot on. If None, uses :func:`matplotlib.pyplot.gca()`.
        Default = None.
    periodic_alpha : float
        Transparency of points coming from outside central image.
        Default = 1.0, same transparency as central image.
    **kwargs : dict
        Keyword arguments passed to :meth:`matplotlib.pyplot.axes.Axes.plot`.

    Returns
    -------
    ax : plt.Axes
        Axes that was plotted on.

    """
    if box_size.ndim == 2:
        box_size = np.diag(box_size)
    if ax is None:
        ax = plt.gca()

    x = np.atleast_1d(np.asarray(x))
    y = np.atleast_1d(np.asarray(y))

    # TODO: Better inference of which periodic images are necessary.
    if np.any(np.abs(x) > box_size[0]) or np.any(np.abs(y) > box_size[1]):
        # Outside of first periodic image
        images_to_include: tuple[int, ...] = (-2, -1, 0, 1, 2)
    else:
        images_to_include = (-1, 0, 1)

    images = itertools.product(images_to_include, images_to_include)
    xs, ys = [], []
    for x_index, y_index in images:
        if x_index == 0 and y_index == 0:
            continue
        xs += [x + x_index * box_size[0], [np.nan]]
        ys += [y + y_index * box_size[1], [np.nan]]

    # Central image: takes the next color and the legend label
    (line,) = ax.plot(x, y, **kwargs)

    # All other images as one NaN-separated line
    xs: list = []
    ys: list = []
    for x_index, y_index in itertools.product(images_to_include, images_to_include):
        if x_index == 0 and y_index == 0:
            continue
        xs += [x + x_index * box_size[0], [np.nan]]
        ys += [y + y_index * box_size[1], [np.nan]]

    periodic_kwargs = {
        k: v for k, v in kwargs.items() if k not in {"c", "color", "label", "alpha"}
    }
    periodic_kwargs["color"] = line.get_color()
    periodic_kwargs["alpha"] = (kwargs.get("alpha") or 1.0) * periodic_alpha
    periodic_kwargs["label"] = "_nolegend_"  # no extra legend entry
    periodic_kwargs.setdefault("zorder", line.get_zorder() - 0.01)  # behind the data

    ax.plot(np.concatenate(xs[:-1]), np.concatenate(ys[:-1]), **periodic_kwargs)
    return ax
