# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: simspadeops-YbNxeWqo-py3.11
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Momentum budgets for steady and surging actuator-disk LES
#
# Refactored from the original analysis script.
#
# Conventions:
# - Density is set to one throughout; no density variable or density arguments.
# - CV budgets are evaluated in the turbine frame.
# - Local budgets can be plotted in either the turbine or ground frame.
# - `uu`, `uv`, and `uw` are the resolved Reynolds stresses about the
#   phase/time mean and are passed through without reconstructing moments.
# - Steady simulations do not request or include an Eulerian storage field.
#
# The file uses Jupytext percent-format cells and retains the project's
# `lib.analysis_utils`, `padeopsIO`, and `UnifiedMomentumModel` dependencies.

# %%
import os

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import lib.analysis_utils as au
import padeopsIO as pio
from UnifiedMomentumModel.Momentum import UnifiedMomentum

# %matplotlib inline
mpl.rcParams['figure.dpi'] = 100


# %% [markdown]
# ## Field extraction and numerical integration

# %%
def get_cv_axis(grid, bounds):
    """Construct coordinates on the CV, including the exact boundaries."""
    lower, upper = bounds
    interior = grid[(grid > lower) & (grid < upper)]
    return np.concatenate(([lower], interior, [upper]))


def get_bracketing_bounds(grid, bounds):
    """Return grid coordinates bracketing the requested bounds."""
    lower, upper = bounds
    i0 = max(np.searchsorted(grid, lower, side="right") - 1, 0)
    i1 = min(np.searchsorted(grid, upper, side="left"), len(grid) - 1)
    return grid[i0], grid[i1]


def unpack_momentum_fields(
    vals,
    storage_key=None,
    sgs_keys=("tau11", "tau12", "tau13"),
):
    """Map a padeopsIO slice to the common momentum-field dictionary.

    If `storage_key` is None, storage is set to zero. This is used for the
    time-averaged steady simulation, for which no Eulerian storage field is
    requested from padeopsIO.
    """
    u = np.asarray(vals["ubar"])

    return {
        "u": u,
        "v": np.asarray(vals["vbar"]),
        "w": np.asarray(vals["wbar"]),
        "uu_p": np.asarray(vals["uu"]),
        "uv_p": np.asarray(vals["uv"]),
        "uw_p": np.asarray(vals["uw"]),
        "p": np.asarray(vals["pbar"]),
        "fx": np.asarray(vals["xAD"]),
        "tau11": np.asarray(vals[sgs_keys[0]]),
        "tau12": np.asarray(vals[sgs_keys[1]]),
        "tau13": np.asarray(vals[sgs_keys[2]]),
        "du_dt": (
            np.asarray(vals[storage_key])
            if storage_key is not None
            else np.zeros_like(u)
        ),
    }


def get_cv_fields(
    sim,
    phase,
    x_bounds,
    y_bounds,
    z_bounds,
    xturb,
    sgs_keys=("tau11", "tau12", "tau13"),
    storage_key="uStor",
):
    """Extract phase-conditioned fields on a turbine-relative rectangular CV.

    `sim.slice` is taken in ground coordinates, with the requested x bounds
    shifted by the instantaneous turbine position. The returned x coordinate
    is then shifted back to the turbine frame.
    """
    xlim_ground = np.asarray(x_bounds) + xturb

    x_cv_ground = get_cv_axis(sim.x, xlim_ground)
    y_cv = get_cv_axis(sim.y, y_bounds)
    z_cv = get_cv_axis(sim.z, z_bounds)

    x_slice = get_bracketing_bounds(sim.x, xlim_ground)
    y_slice = get_bracketing_bounds(sim.y, y_bounds)
    z_slice = get_bracketing_bounds(sim.z, z_bounds)

    budget_terms = [
        "ubar", "vbar", "wbar",
        "uu", "uv", "uw",
        "pbar", "xAD",
        *sgs_keys,
    ]
    if phase is not None:
        budget_terms.append(storage_key)

    vals = sim.slice(
        budget_terms=budget_terms,
        phase=phase,
        xlim=x_slice,
        ylim=y_slice,
        zlim=z_slice,
    )

    vals = vals.interp(
        x=x_cv_ground,
        y=y_cv,
        z=z_cv,
        method="linear",
    )

    fields = unpack_momentum_fields(
        vals,
        storage_key=storage_key if phase is not None else None,
        sgs_keys=sgs_keys,
    )

    return x_cv_ground - xturb, y_cv, z_cv, fields


def integrate_volume(q, x, y, z):
    """Integrate a 3D field over a rectangular control volume."""
    return np.trapezoid(
        np.trapezoid(
            np.trapezoid(q, x=z, axis=2),
            x=y,
            axis=1,
        ),
        x=x,
        axis=0,
    )


def integrate_face(q, coord_1, coord_2):
    """Integrate a 2D field over a control-volume face."""
    return np.trapezoid(
        np.trapezoid(q, x=coord_2, axis=1),
        x=coord_1,
        axis=0,
    )


def signed_face_integrals(qx, qy, qz, x, y, z):
    """Return signed outward face integrals of a vector field.

    `qx` is evaluated on x-normal faces, `qy` on y-normal faces, and `qz`
    on z-normal faces. Pass None to omit a component.
    """
    faces = {}

    if qx is not None:
        faces["x_min"] = -integrate_face(qx[0, :, :], y, z)
        faces["x_max"] = integrate_face(qx[-1, :, :], y, z)

    if qy is not None:
        faces["y_min"] = -integrate_face(qy[:, 0, :], x, z)
        faces["y_max"] = integrate_face(qy[:, -1, :], x, z)

    if qz is not None:
        faces["z_min"] = -integrate_face(qz[:, :, 0], x, y)
        faces["z_max"] = integrate_face(qz[:, :, -1], x, y)

    return faces


def sum_by_direction(faces):
    """Sum minimum and maximum faces for each coordinate direction."""
    return {
        direction: (
            faces.get(f"{direction}_min", 0.0)
            + faces.get(f"{direction}_max", 0.0)
        )
        for direction in ("x", "y", "z")
    }


# %% [markdown]
# ## Integral control-volume budgets

# %%
def mass_conservation_cv(x, y, z, u, v, w, u_t):
    """Mass conservation for a CV translating with the turbine.

    Velocities are phase-averaged ground-frame velocities. The CV moves at
    `(u_t, 0, 0)`. Density is unity, so the returned quantities are volume
    fluxes rather than mass fluxes.
    """
    u_rel = u - u_t

    mass_flux = {
        "x_min": -integrate_face(u_rel[0, :, :], y, z),
        "x_max": integrate_face(u_rel[-1, :, :], y, z),
        "y_min": -integrate_face(v[:, 0, :], x, z),
        "y_max": integrate_face(v[:, -1, :], x, z),
        "z_min": -integrate_face(w[:, :, 0], x, y),
        "z_max": integrate_face(w[:, :, -1], x, y),
    }

    mass_storage = 0.0
    net_mass_flux = sum(mass_flux.values())

    return {
        "mass_storage": mass_storage,
        "mass_flux": mass_flux,
        "net_mass_flux": net_mass_flux,
        "residual": mass_storage + net_mass_flux,
    }


def x_momentum_conservation_cv(
    x, y, z,
    u, v, w,
    uu_p, uv_p, uw_p,
    p,
    du_dt,
    tau11, tau12, tau13,
    u_t, a_t,
    fx=None,
    Ro=None,
    latitude=45.0,
    G_y=0.0,
    fx_other=None,
):
    """Integral turbine-frame x-momentum budget on a rectangular CV.

    All inputs are fields sampled on the instantaneous CV and have shape
    `(x, y, z)`. Density is unity.

    LHS:
        Eulerian storage + coordinate-motion storage + mean advection
        + the turbine-frame fictitious-acceleration bookkeeping term.

    RHS:
        pressure + resolved Reynolds stress + SGS stress + actuator force
        + optional Coriolis and other forcing.

    The `storage_acceleration` and `frame_acceleration_lhs` terms have
    opposite signs and cancel when the transformed Eulerian storage and
    fictitious force are assembled. They are returned separately to make
    that bookkeeping visible.
    """
    volume = (
        (x[-1] - x[0])
        * (y[-1] - y[0])
        * (z[-1] - z[0])
    )

    # I. Storage: Eulerian derivative plus motion of the CV boundaries.
    storage_time = integrate_volume(du_dt, x, y, z)
    dQx = (
        integrate_face(u[-1, :, :], y, z)
        - integrate_face(u[0, :, :], y, z)
    )
    storage_motion = u_t * dQx

    storage_acceleration = -a_t * volume
    frame_acceleration_lhs = a_t * volume
    storage = storage_time + storage_motion

    # II. Mean advection of turbine-frame x momentum.
    u_rel = u - u_t
    mean_x = u_rel * u_rel
    mean_y = u_rel * v
    mean_z = u_rel * w

    advection_faces = signed_face_integrals(
        mean_x, mean_y, mean_z, x, y, z
    )
    advection_by_direction = sum_by_direction(advection_faces)
    advection = sum(advection_faces.values())

    # III. Pressure force: -integral(p n_x dA).
    pressure_faces = {
        key: -value
        for key, value in signed_face_integrals(
            p, None, None, x, y, z
        ).items()
    }
    pressure_force = sum(pressure_faces.values())

    # IV. Resolved Reynolds-stress force.
    reynolds_faces = {
        key: -value
        for key, value in signed_face_integrals(
            uu_p, uv_p, uw_p, x, y, z
        ).items()
    }
    reynolds_by_direction = sum_by_direction(reynolds_faces)
    reynolds_force = sum(reynolds_faces.values())

    # V. SGS stress force.
    sgs_faces = {
        key: -value
        for key, value in signed_face_integrals(
            tau11, tau12, tau13, x, y, z
        ).items()
    }
    sgs_by_direction = sum_by_direction(sgs_faces)
    sgs_force = sum(sgs_faces.values())
    turbulent_stress_force = reynolds_force + sgs_force

    # VI. Actuator force on the fluid (negative of turbine thrust).
    actuator_force = (
        integrate_volume(fx, x, y, z)
        if fx is not None else 0.0
    )

    # VII. Optional Coriolis and other body forces; density is unity.
    if Ro is not None:
        f_hat = 2.0 * np.sin(np.deg2rad(latitude)) / Ro
        coriolis_force = f_hat * integrate_volume(v - G_y, x, y, z)
    else:
        coriolis_force = 0.0

    other_force = (
        integrate_volume(fx_other, x, y, z)
        if fx_other is not None else 0.0
    )

    # VIII. Ground-frame net volume flux, used for the frame conversion check.
    Q_faces = signed_face_integrals(u, v, w, x, y, z)
    Q_net = sum(Q_faces.values())
    frame_mass_discrepancy = -u_t * Q_net

    # IX. Assemble budget. The two acceleration bookkeeping terms cancel.
    lhs_terms = {
        "storage_time": storage_time,
        "storage_motion": storage_motion,
        "storage_acceleration": storage_acceleration,
        "advection_x": advection_by_direction["x"],
        "advection_y": advection_by_direction["y"],
        "advection_z": advection_by_direction["z"],
        "frame_acceleration": frame_acceleration_lhs,
    }
    rhs_terms = {
        "pressure_x_min": pressure_faces["x_min"],
        "pressure_x_max": pressure_faces["x_max"],
        "reynolds_x": reynolds_by_direction["x"],
        "reynolds_y": reynolds_by_direction["y"],
        "reynolds_z": reynolds_by_direction["z"],
        "sgs_x": sgs_by_direction["x"],
        "sgs_y": sgs_by_direction["y"],
        "sgs_z": sgs_by_direction["z"],
        "actuator_force": actuator_force,
        "coriolis_force": coriolis_force,
        "other_force": other_force,
    }

    lhs = sum(lhs_terms.values())
    rhs = sum(rhs_terms.values())

    thrust_direct = -actuator_force
    thrust_cv = (
        pressure_force
        + reynolds_force
        + sgs_force
        + coriolis_force
        + other_force
        - lhs
    )

    return {
        "frame": "turbine",
        "volume": volume,
        "storage_time": storage_time,
        "storage_motion": storage_motion,
        "storage_acceleration": storage_acceleration,
        "storage": storage,
        "advection_faces": advection_faces,
        "advection_x": advection_by_direction["x"],
        "advection_y": advection_by_direction["y"],
        "advection_z": advection_by_direction["z"],
        "advection": advection,
        "pressure_faces": pressure_faces,
        "pressure_force": pressure_force,
        "reynolds_faces": reynolds_faces,
        "reynolds_x": reynolds_by_direction["x"],
        "reynolds_y": reynolds_by_direction["y"],
        "reynolds_z": reynolds_by_direction["z"],
        "reynolds_force": reynolds_force,
        "sgs_faces": sgs_faces,
        "sgs_x": sgs_by_direction["x"],
        "sgs_y": sgs_by_direction["y"],
        "sgs_z": sgs_by_direction["z"],
        "sgs_force": sgs_force,
        "turb_stress_force": turbulent_stress_force,
        "actuator_force": actuator_force,
        "coriolis_force": coriolis_force,
        "other_force": other_force,
        "frame_acceleration_lhs": frame_acceleration_lhs,
        "Q_faces": Q_faces,
        "Q_net": Q_net,
        "frame_mass_discrepancy": frame_mass_discrepancy,
        "lhs_terms": lhs_terms,
        "rhs_terms": rhs_terms,
        "lhs": lhs,
        "rhs": rhs,
        "residual": lhs - rhs,
        "thrust_cv": thrust_cv,
        "thrust_direct": thrust_direct,
    }


# %% [markdown]
# ## Integral-budget plotting

# %%
def plot_mass_budget(mass, phase=None, mass_scale=None):
    """Plot normalized volume flux through the CV faces."""
    scale = 1.0 if mass_scale is None else mass_scale
    faces = ["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"]
    labels = ["x−", "x+", "y−", "y+", "z−", "z+", "Residual"]
    values = np.array([
        *[mass["mass_flux"][face] for face in faces],
        mass["residual"],
    ]) / scale

    colors = (
        ["tab:blue"] * 2
        + ["tab:orange"] * 2
        + ["tab:green"] * 2
        + ["black"]
    )

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(labels, values, color=colors)
    ax.axhline(0, color="k", linewidth=0.8)
    ax.set_ylabel(
        "Volume flux"
        if mass_scale is None
        else r"Normalized volume flux, $Q_i/Q_{ref}$"
    )

    title = f"Mass conservation budget\nResidual = {mass['residual']:.3e}"
    if phase is not None:
        title += f", Phase = {phase}"
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(handles=[
        Patch(color="tab:blue", label="Streamwise"),
        Patch(color="tab:orange", label="Lateral"),
        Patch(color="tab:green", label="Vertical"),
        Patch(color="black", label="Residual"),
    ])
    fig.tight_layout()
    return fig, ax


TERM_META = {
    # LHS
    "storage": ("Storage", "tab:blue", "LHS"),
    "storage_time": ("Eulerian storage", "tab:blue", "LHS"),
    "storage_motion": ("Coordinate motion", "tab:cyan", "LHS"),
    "storage_acc": ("Storage acceleration", "tab:red", "LHS"),
    "frame_acc": ("Frame acceleration", "salmon", "LHS"),
    "adv_x": ("Mean adv. x", "tab:orange", "LHS"),
    "adv_y": ("Mean adv. y", "tab:orange", "LHS"),
    "adv_z": ("Mean adv. z", "tab:orange", "LHS"),
    # RHS
    "p_xmin": ("Pressure x−", "tab:green", "RHS"),
    "p_xmax": ("Pressure x+", "tab:green", "RHS"),
    "rey_x": ("Reynolds x", "tab:brown", "RHS"),
    "rey_y": ("Reynolds y", "tab:brown", "RHS"),
    "rey_z": ("Reynolds z", "tab:brown", "RHS"),
    "sgs_x": ("SGS x", "tab:pink", "RHS"),
    "sgs_y": ("SGS y", "tab:pink", "RHS"),
    "sgs_z": ("SGS z", "tab:pink", "RHS"),
    "actuator": ("Actuator force", "tab:purple", "RHS"),
    "coriolis": ("Coriolis", "tab:gray", "RHS"),
    "other": ("Other forcing", "tab:olive", "RHS"),
    # Closure and aggregates
    "residual": ("Residual", "black", "Closure"),
    "adv_total": ("Mean adv. total", "tab:orange", "LHS"),
    "p_net": ("Pressure net", "tab:green", "RHS"),
    "rey_total": ("Reynolds total", "tab:brown", "RHS"),
    "sgs_total": ("SGS total", "tab:pink", "RHS"),
    "turb_total": ("Reynolds + SGS", "tab:red", "RHS"),
    "thrust_cv": ("Thrust (CV)", "black", "Closure"),
    "thrust_direct": ("Thrust (actuator)", "tab:purple", "Closure"),
}

STORAGE_LABELS = {
    "turbine": "Eulerian storage +\ncoordinate motion",
}
SIDE_ORDER = ("LHS", "RHS", "Closure")

_STORAGE_KEYS = {
    False: ["storage"],
    True: ["storage_time", "storage_motion"],
}
_STRESS_KEYS = {
    "direction": ["rey_x", "rey_y", "rey_z", "sgs_x", "sgs_y", "sgs_z"],
    "total": ["rey_total", "sgs_total"],
    "combined": ["turb_total"],
}


def bar_keys(split_storage=False, stress_detail="direction"):
    return (
        _STORAGE_KEYS[split_storage]
        + [
            "storage_acc", "frame_acc",
            "adv_x", "adv_y", "adv_z",
            "p_xmin", "p_xmax",
        ]
        + _STRESS_KEYS[stress_detail]
        + ["actuator", "coriolis", "other", "residual"]
    )


LINE_KEYS = [
    "storage", "adv_total", "p_net",
    "rey_total", "sgs_total", "actuator", "residual",
]

_DROP_IF_ZERO = {
    "storage_acc", "frame_acc", "storage_motion", "coriolis", "other"
}


def budget_values(momentum, scale=1.0):
    """Return budget contributions normalized by `scale`."""
    values = {
        "storage": momentum["storage_time"] + momentum["storage_motion"],
        "storage_time": momentum["storage_time"],
        "storage_motion": momentum["storage_motion"],
        "storage_acc": momentum["storage_acceleration"],
        "frame_acc": momentum["frame_acceleration_lhs"],
        "adv_x": momentum["advection_x"],
        "adv_y": momentum["advection_y"],
        "adv_z": momentum["advection_z"],
        "adv_total": momentum["advection"],
        "p_xmin": momentum["pressure_faces"]["x_min"],
        "p_xmax": momentum["pressure_faces"]["x_max"],
        "p_net": momentum["pressure_force"],
        "rey_x": momentum["reynolds_x"],
        "rey_y": momentum["reynolds_y"],
        "rey_z": momentum["reynolds_z"],
        "rey_total": momentum["reynolds_force"],
        "sgs_x": momentum["sgs_x"],
        "sgs_y": momentum["sgs_y"],
        "sgs_z": momentum["sgs_z"],
        "sgs_total": momentum["sgs_force"],
        "turb_total": momentum["reynolds_force"] + momentum["sgs_force"],
        "actuator": momentum["actuator_force"],
        "coriolis": momentum.get("coriolis_force", 0.0),
        "other": momentum.get("other_force", 0.0),
        "residual": momentum["residual"],
        "thrust_cv": momentum.get("thrust_cv", np.nan),
        "thrust_direct": momentum.get("thrust_direct", np.nan),
    }
    return {key: float(value) / scale for key, value in values.items()}


def _label(key, frame="turbine"):
    if key == "storage":
        return STORAGE_LABELS.get(frame, TERM_META[key][0])
    return TERM_META[key][0]


def plot_momentum_budget(
    momentum,
    phase=None,
    force_scale=None,
    show_acceleration_terms=True,
    split_storage=False,
    stress_detail="direction",
    hide_zero_terms=True,
    references=None,
    ylim=(-2, 1),
):
    """Plot an integral x-momentum budget with LHS/RHS separated."""
    scale = 1.0 if force_scale is None else force_scale
    values = budget_values(momentum, scale)
    frame = momentum["frame"]

    keys = bar_keys(split_storage, stress_detail)
    if not show_acceleration_terms:
        keys = [key for key in keys if key not in ("storage_acc", "frame_acc")]
    if hide_zero_terms:
        keys = [
            key for key in keys
            if not (key in _DROP_IF_ZERO and values[key] == 0.0)
        ]

    keys.sort(key=lambda key: SIDE_ORDER.index(TERM_META[key][2]))
    labels = [_label(key, frame) for key in keys]
    colors = [TERM_META[key][1] for key in keys]
    sides = [TERM_META[key][2] for key in keys]
    bars = np.array([values[key] for key in keys])
    positions = np.arange(len(keys))

    fig, ax = plt.subplots(figsize=(max(12, 0.7 * len(keys)), 5))
    ax.bar(positions, bars, color=colors)
    ax.axhline(0, color="black", linewidth=0.8)

    trans = ax.get_xaxis_transform()
    start = 0
    for side in SIDE_ORDER:
        count = sides.count(side)
        if count == 0:
            continue
        end = start + count
        ax.text(
            (start + end - 1) / 2,
            1.02,
            side,
            ha="center",
            transform=trans,
            weight="bold",
        )
        if end < len(keys):
            ax.axvline(
                end - 0.5,
                color="black" if side == "LHS" else "gray",
                linestyle="--" if side == "LHS" else ":",
                linewidth=1.2 if side == "LHS" else 1.0,
            )
        start = end

    handles = []
    for ref in references or []:
        color = ref.get("color", "k")
        linestyle = ref.get("linestyle", "--")
        for position, key in zip(positions, keys):
            if key in ref["values"]:
                ax.hlines(
                    ref["values"][key],
                    position - 0.42,
                    position + 0.42,
                    colors=color,
                    linestyles=linestyle,
                    linewidth=2.2,
                    zorder=4,
                )
        handles.append(Line2D(
            [0], [0], color=color, linestyle=linestyle,
            linewidth=2.2, label=ref["label"],
        ))
    if handles:
        ax.legend(
            handles=handles,
            loc="center left",
            bbox_to_anchor=(1.01, 0.5),
            frameon=False,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=40, ha="right")
    ax.set_ylabel(
        "X-momentum contribution"
        if force_scale is None
        else r"Normalized contribution, $C_i/F_{ref}$"
    )
    if ylim is not None:
        ax.set_ylim(*ylim)

    title = f"X-momentum budget ({frame} frame)"
    if phase is not None:
        title += f", Phase = {phase}"
    title += (
        f"\nResidual = {values['residual']:.3e}"
        f"   |   T_CV = {values['thrust_cv']:.3f}"
        f",  T_act = {values['thrust_direct']:.3f}"
    )
    ax.set_title(title, pad=28)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig, ax


def plot_budget_vs_phase(momenta, phases, keys=LINE_KEYS, force_scale=None, ax=None):
    """Plot CV budget outputs versus phase."""
    scale = 1.0 if force_scale is None else force_scale
    data = {
        key: np.array([budget_values(momentum, scale)[key] for momentum in momenta])
        for key in keys
    }
    frame = momenta[0]["frame"]

    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 5))
    else:
        fig = ax.figure

    for key in keys:
        linestyle = "--" if TERM_META[key][2] == "RHS" else "-"
        if key == "residual":
            linestyle = ":"
        ax.plot(
            phases,
            data[key],
            linestyle,
            color=TERM_META[key][1],
            label=_label(key, frame).replace("\n", " "),
            marker="o",
            markersize=3,
        )

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel(r"Surge phase $\phi$")
    ax.set_ylabel(
        "X-momentum contribution"
        if force_scale is None
        else r"$C_i/F_{ref}$"
    )
    ax.set_title(f"X-momentum budget vs. phase ({frame} frame)")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig, ax, data


# %% [markdown]
# ## UMM reference and sweep plotting

# %%
def umm_cv_reference(sol, Ct_prime, UInf=1.0, D=1.0):
    """UMM streamtube momentum terms, normalized by 0.5*Ct'*A*UInf**2."""
    induction = float(np.squeeze(sol.an))
    u4 = float(np.squeeze(sol.u4))
    dp = float(np.squeeze(sol.dp))
    x0 = float(np.squeeze(sol.x0)) * D

    area = np.pi * D**2 / 4
    u_disk = (1 - induction) * UInf
    mdot = area * u_disk
    area4 = area * u_disk / u4
    force_ref = 0.5 * Ct_prime * area * UInf**2
    thrust = 0.5 * Ct_prime * area * u_disk**2

    values = {
        "actuator": -thrust / force_ref,
        "adv_total": mdot * (u4 - UInf) / force_ref,
        "p_net": -dp * area4 / force_ref,
    }

    closure = values["adv_total"] - values["p_net"] - values["actuator"]
    print(
        f"UMM: a={induction:.4f}, u4={u4:.4f}, "
        f"dp={dp:.4f}, x0/D={x0 / D:.3f}"
    )
    print(f"UMM streamtube momentum closure = {closure:.2e} (should be ~0)")
    return values, x0


def sweep_xmax(
    sim,
    phase_list,
    xmax_values,
    x_min,
    y_bounds,
    z_bounds,
    motion=None,
):
    """Return one normalized budget row per (phase, xmax)."""
    rows = []
    for phase in phase_list:
        for xmax in xmax_values:
            if phase is None:
                xturb = uturb = aturb = 0.0
            else:
                xturb, uturb, aturb = motion.loc[
                    phase, ["xturb", "uturb", "aturb"]
                ]

            x, y, z, fields = get_cv_fields(
                sim,
                phase,
                (x_min, xmax),
                y_bounds,
                z_bounds,
                xturb,
            )
            momentum = x_momentum_conservation_cv(
                x, y, z,
                **fields,
                u_t=uturb,
                a_t=aturb,
            )
            force_scale = 0.5 * Ct_prime * A * (UInf - uturb) ** 2
            rows.append({
                "phase": np.nan if phase is None else float(phase),
                "xmax": float(xmax),
                **budget_values(momentum, force_scale),
            })

    return pd.DataFrame(rows)


def to_uinf_norm(data, motion):
    """Convert U_rel**2-normalized surge rows to U_inf**2 normalization."""
    out = data.copy()
    out["uturb"] = np.interp(
        out["phase"],
        motion.index.to_numpy(dtype=float),
        motion["uturb"].to_numpy(dtype=float),
    )
    factor = ((UInf - out["uturb"]) / UInf) ** 2
    keys = [key for key in TERM_META if key in out.columns]
    out[keys] = out[keys].mul(factor, axis=0)
    out["qs_fac"] = factor
    return out


def _term_panels(keys, ncols=5):
    nrows = int(np.ceil(len(keys) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(3.3 * ncols, 3.3 * nrows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    axes = axes.ravel()
    for ax in axes[len(keys):]:
        ax.set_visible(False)
    return fig, axes[:len(keys)]


def _finish_panels(fig, axes, keys, xlabel, title):
    for ax, key in zip(axes, keys):
        ax.axhline(0, color="k", linewidth=0.6)
        ax.set_title(TERM_META[key][0].replace("\n", " "), fontsize=10)
        ax.grid(alpha=0.3)
    for ax in axes[-min(5, len(axes)):]:
        ax.set_xlabel(xlabel)

    seen = {}
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(label, handle)

    fig.suptitle(title)
    fig.supylabel(r"Normalized contribution, $C_i/F_{ref}$")
    fig.tight_layout()
    if seen:
        fig.legend(
            seen.values(),
            seen.keys(),
            loc="center left",
            bbox_to_anchor=(1.0, 0.5),
            frameon=False,
        )
    return fig


def plot_budget_vs_xmax(
    surge_df,
    phase,
    steady_df=None,
    umm_ref=None,
    keys=LINE_KEYS,
):
    """Plot selected normalized terms versus downstream CV boundary."""
    data = surge_df[np.isclose(surge_df["phase"], phase)].sort_values("xmax")
    fig, axes = _term_panels(keys)

    steady = None if steady_df is None else steady_df.sort_values("xmax")

    for ax, key in zip(axes, keys):
        ax.plot(
            data["xmax"], data[key], "-o",
            color=TERM_META[key][1], markersize=4, label="Surge LES",
        )
        if steady is not None:
            ax.plot(steady["xmax"], steady[key], "--", color="0.3", label="Steady LES")
        if umm_ref is not None and key == "actuator" and key in umm_ref:
            ax.axhline(
                umm_ref[key], color="crimson", linestyle=":", linewidth=1.8,
                label="UMM",
            )

    return _finish_panels(
        fig, axes, keys, r"$x_{max}/D$",
        f"X-momentum budget vs. $x_{{max}}$, phase = {phase}",
    )


def plot_budget_vs_phase_at_xmax(
    surge_df,
    xmax,
    steady_df=None,
    umm_ref=None,
    keys=LINE_KEYS,
):
    """Plot selected normalized terms versus phase at one xmax."""
    data = surge_df[np.isclose(surge_df["xmax"], xmax)].sort_values("phase")
    steady = None
    if steady_df is not None:
        steady = steady_df[np.isclose(steady_df["xmax"], xmax)]

    fig, axes = _term_panels(keys)
    for ax, key in zip(axes, keys):
        ax.plot(
            data["phase"], data[key], "-o",
            color=TERM_META[key][1], markersize=4, label="Surge LES",
        )
        if steady is not None and not steady.empty:
            ax.axhline(steady[key].iloc[0], color="0.3", linestyle="--", label="Steady LES")
        if umm_ref is not None and key == "actuator" and key in umm_ref:
            ax.axhline(
                umm_ref[key], color="crimson", linestyle=":", linewidth=1.8,
                label="UMM",
            )

    return _finish_panels(
        fig, axes, keys, "Phase",
        f"X-momentum budget vs. phase, $x_{{max}}/D$ = {xmax}",
    )


def plot_budget_vs_phase_limits(
    surge_df,
    xmax_values,
    steady_df,
    motion,
    umm_ref=None,
    umm_x0=None,
    keys=LINE_KEYS,
    show_steady=True,
    show_quasi_steady=True,
):
    """Plot one row per xmax, comparing surge, steady, and quasi-steady LES.

    Actuator forcing is sign-reversed so positive values represent thrust on
    the turbine. All curves are normalized by 0.5*Ct'*A*U_inf**2.
    """
    if np.isscalar(xmax_values):
        xmax_values = [float(xmax_values)]
    else:
        xmax_values = list(dict.fromkeys(float(value) for value in xmax_values))

    keys = list(keys)
    if "actuator" in keys:
        keys = ["actuator"] + [key for key in keys if key != "actuator"]

    term_sign = {
        "actuator": -1.0,
        "storage": -1.0,
        "adv_total": -1.0,
        "p_net": 1.0,
        "rey_total": 1.0,
        "sgs_total": 1.0,
        "residual": 1.0,
    }

    fig, axes = plt.subplots(
        len(xmax_values),
        len(keys),
        figsize=(3.6 * len(keys), 3.8 * len(xmax_values)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    has_umm = False

    for i, xmax in enumerate(xmax_values):
        data = surge_df[np.isclose(surge_df["xmax"], xmax)]
        data = to_uinf_norm(data, motion).sort_values("phase")

        steady_row = None
        if steady_df is not None:
            steady_subset = steady_df[np.isclose(steady_df["xmax"], xmax)]
            if not steady_subset.empty:
                steady_row = steady_subset.iloc[0]

        near_umm_x0 = (
            umm_x0 is not None
            and abs(xmax - umm_x0) < 0.5
        )

        for j, key in enumerate(keys):
            ax = axes[i, j]
            sign = term_sign.get(key, 1.0)
            color = TERM_META[key][1]

            ax.plot(
                data["phase"],
                sign * data[key],
                color=color,
                linestyle="-",
                marker="o",
                markersize=5,
                linewidth=2.5,
            )

            if show_steady and steady_row is not None:
                ax.axhline(
                    sign * steady_row[key],
                    color="0.45",
                    linestyle="-",
                    linewidth=2.5,
                )

            if show_quasi_steady and steady_row is not None:
                ax.plot(
                    data["phase"],
                    sign * steady_row[key] * data["qs_fac"],
                    color=color,
                    linestyle="-.",
                    linewidth=2.5,
                )

            if (
                umm_ref is not None
                and key in umm_ref
                and (key == "actuator" or near_umm_x0)
            ):
                ax.plot(
                    data["phase"],
                    sign * umm_ref[key] * data["qs_fac"],
                    color="crimson",
                    linestyle=":",
                    linewidth=3,
                )
                has_umm = True

    for i, xmax in enumerate(xmax_values):
        for j, key in enumerate(keys):
            ax = axes[i, j]
            ax.axhline(0, color="k", linewidth=1.5, alpha=0.3)

            if i == 0:
                ax.set_title(TERM_META[key][0].replace("\n", " "), fontsize=18, pad=10)
            if j == 0:
                ax.set_ylabel(rf"$x_{{max}}/D = {xmax:g}$", fontsize=17)

            ax.grid(alpha=0.3)
            ax.tick_params(axis="both", which="major", labelsize=18, length=5, width=1.2)
            for spine in ax.spines.values():
                spine.set_linewidth(1.1)

    fig.supxlabel("Phase", fontsize=18, y=0.10)

    handles = [Line2D(
        [0], [0], color=TERM_META["actuator"][1], linestyle="-",
        marker="o", linewidth=2.0, label="Surging LES",
    )]
    if show_steady and steady_df is not None:
        handles.append(Line2D(
            [0], [0], color=TERM_META["actuator"][1], linestyle="-",
            linewidth=2.0, label="Steady LES",
        ))
    if show_quasi_steady and steady_df is not None:
        handles.append(Line2D(
            [0], [0], color=TERM_META["actuator"][1], linestyle="-.",
            linewidth=2.0, label="Quasi-steady LES",
        ))
    if has_umm:
        handles.append(Line2D(
            [0], [0], color="crimson", linestyle=":", linewidth=2.0,
            label="UMM turbine",
        ))

    ncol = min(6, len(handles))
    nrows = int(np.ceil(len(handles) / ncol))
    bottom = 0.08 + 0.035 * nrows
    fig.tight_layout(rect=(0, bottom, 1, 0.98))
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.05),
        ncol=ncol,
        fontsize=18,
        handlelength=2.8,
        columnspacing=1.5,
        labelspacing=0.8,
        frameon=False,
    )
    return fig


def get_sweep_slice(data, sim, phase_list, xmax, x_min, y_bounds, z_bounds, motion=None):
    """Get a cached xmax slice or compute it when absent."""
    subset = data[np.isclose(data["xmax"], xmax)]
    if subset.empty:
        subset = sweep_xmax(
            sim, phase_list, [xmax], x_min, y_bounds, z_bounds, motion
        )
    return subset


# %% [markdown]
# ## Deficit-form CV budget and thrust-error decomposition

# %%
def deficit_terms(sim, phase, xmax, motion=None):
    """Return the deficit-form turbine-frame CV budget.

    Values are normalized by `F_inf = 0.5*Ct'*A*U_inf**2`.
    """
    if phase is None:
        xturb = uturb = aturb = 0.0
    else:
        xturb, uturb, aturb = motion.loc[
            phase, ["xturb", "uturb", "aturb"]
        ]

    x, y, z, fields = get_cv_fields(
        sim,
        phase,
        (x_min, xmax),
        y_bounds,
        z_bounds,
        xturb,
    )
    momentum = x_momentum_conservation_cv(
        x, y, z,
        **fields,
        u_t=uturb,
        a_t=aturb,
    )

    u = fields["u"]
    v = fields["v"]
    w = fields["w"]
    deficit = u - UInf
    u_rel = u - uturb
    u_rel_ref = UInf - uturb

    def x_face_fluxes(q):
        return (
            -integrate_face(q[0, :, :], y, z),
            integrate_face(q[-1, :, :], y, z),
        )

    def lateral_face_fluxes(qy, qz):
        return (
            -integrate_face(qy[:, 0, :], x, z)
            + integrate_face(qy[:, -1, :], x, z)
            - integrate_face(qz[:, :, 0], x, y)
            + integrate_face(qz[:, :, -1], x, y)
        )

    flux_in, flux_out = x_face_fluxes(deficit * u_rel)
    flux_lateral = lateral_face_fluxes(deficit * v, deficit * w)
    leak = u_rel_ref * momentum["Q_net"]

    terms = {
        "storage": momentum["storage_time"] + momentum["storage_motion"],
        "flux_in": flux_in,
        "flux_out": flux_out,
        "flux_lat": flux_lateral,
        "leak": leak,
        "p_net": momentum["pressure_force"],
        "rey": momentum["reynolds_force"],
        "sgs": momentum["sgs_force"],
        "actuator": momentum["actuator_force"],
        "coriolis": momentum["coriolis_force"],
        "other": momentum["other_force"],
        "residual": momentum["residual"],
        "adv_check": momentum["advection"] - (
            flux_in + flux_out + flux_lateral + leak
        ),
        "acc_check": (
            momentum["storage_acceleration"]
            + momentum["frame_acceleration_lhs"]
        ),
        "wake_def_out": integrate_face(
            u[-1, :, :] * (UInf - u[-1, :, :]), y, z
        ),
    }

    return {
        "phase": np.nan if phase is None else float(phase),
        "xmax": float(xmax),
        "u_t": uturb,
        "a_t": aturb,
        **{key: value / F_inf for key, value in terms.items()},
    }


CONTRIBUTION_COLORS = {
    "Pressure": "tab:green",
    "Storage": "tab:blue",
    "Advection": "tab:orange",
    "SGS stress": "tab:pink",
    "Reynolds stress": "tab:brown",
    "Residual": "black",
}

THRUST_TERMS = {
    "Storage": ("storage", -1.0),
    "Advection": ("adv_total", -1.0),
    "Pressure": ("p_net", 1.0),
    "SGS stress": ("sgs_total", 1.0),
    "Reynolds stress": ("rey_total", 1.0),
    "Residual": ("residual", 1.0),
}


def thrust_deviation(surge_df, steady_df, motion, xmax):
    """Decompose surge-minus-quasi-steady thrust using the integral sweep."""
    surge = surge_df[np.isclose(surge_df["xmax"], xmax)]
    if surge.empty:
        raise ValueError(f"No surge data found for xmax={xmax}")
    surge = to_uinf_norm(surge, motion).sort_values("phase").reset_index(drop=True)

    steady = steady_df[np.isclose(steady_df["xmax"], xmax)]
    if steady.empty:
        raise ValueError(f"No steady reference found for xmax={xmax}")
    steady = steady.iloc[0]

    factor = surge["qs_fac"].to_numpy()
    out = surge[["phase"]].copy()
    out["dT"] = -(
        surge["actuator"].to_numpy()
        - steady["actuator"] * factor
    )

    for label, (key, sign) in THRUST_TERMS.items():
        out[label] = sign * (
            surge[key].to_numpy()
            - steady[key] * factor
        )

    out["check"] = out[list(THRUST_TERMS)].sum(axis=1) - out["dT"]
    return out


def plot_thrust_deviation(deviation, xmax, hide_zero=True):
    """Plot stacked contributions to surge-minus-quasi-steady thrust."""
    phases = deviation["phase"].to_numpy()
    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=120)
    positive = np.zeros(len(phases))
    negative = np.zeros(len(phases))

    unique_phases = np.sort(np.unique(phases))
    width = (
        0.85 * np.min(np.diff(unique_phases))
        if len(unique_phases) > 1 else 0.07
    )

    for label, color in CONTRIBUTION_COLORS.items():
        values = deviation[label].to_numpy()
        if hide_zero and (
            not np.any(np.isfinite(values))
            or np.nanmax(np.abs(values)) < 1e-10
        ):
            continue

        bottom = np.where(values >= 0, positive, negative)
        ax.bar(
            phases,
            values,
            width,
            bottom=bottom,
            color=color,
            edgecolor="none",
            label=label,
            zorder=2,
        )
        positive += np.clip(values, 0, None)
        negative += np.clip(values, None, 0)

    ax.plot(
        phases,
        deviation["dT"],
        "k-o",
        linewidth=2.2,
        markersize=4,
        label=r"$\Delta T=T_{LES}-T_{QS}$",
        zorder=5,
    )
    ax.axhline(0, color="k", linewidth=0.8)
    ax.set_xlabel("Phase", fontsize=16)
    ax.set_ylabel(
        r"Contribution to $\Delta T/(0.5 C_T' A U_\infty^2)$",
        fontsize=15,
    )
    ax.set_title(
        rf"Contributions to quasi-steady thrust error, $x_{{max}}/D={xmax:g}$",
        fontsize=17,
    )
    ax.tick_params(axis="both", labelsize=13, length=5, width=1.2)
    ax.grid(axis="y", alpha=0.3, zorder=0)
    ax.legend(
        fontsize=12,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig, ax


# %% [markdown]
# ## Local (differential) momentum-budget fields

# %%
def local_momentum_budget_fields(
    fields,
    x,
    y,
    z,
    uturb,
    aturb,
    ground_frame=False,
    Ro=None,
    latitude=45.0,
    G_y=0.0,
):
    """Calculate local x-momentum budget fields from unpacked LES fields.

    `x`, `y`, and `z` are the coordinates used for differentiation. For a
    surging case, pass the ground-frame x coordinates: the spatial derivative
    is Eulerian, while `uturb * du/dx` accounts for the coordinate motion.
    """
    u = fields["u"]
    v = fields["v"]
    w = fields["w"]
    p = fields["p"]
    fx = fields["fx"]
    uu = fields["uu_p"]
    uv = fields["uv_p"]
    uw = fields["uw_p"]
    tau11 = fields["tau11"]
    tau12 = fields["tau12"]
    tau13 = fields["tau13"]
    du_dt = fields["du_dt"]

    if ground_frame:
        uturb = 0.0
        aturb = 0.0

    def dx(q):
        return np.gradient(q, x, axis=0, edge_order=2)

    def dy(q):
        return np.gradient(q, y, axis=1, edge_order=2)

    def dz(q):
        return np.gradient(q, z, axis=2, edge_order=2)

    # I. Storage and non-inertial-frame bookkeeping.
    storage_time = du_dt
    storage_motion = uturb * dx(u)
    storage_acc = -aturb * np.ones_like(u)
    frame_acc = aturb * np.ones_like(u)
    storage = storage_time + storage_motion

    # II. Mean advection of turbine-frame x momentum.
    u_rel = u - uturb
    adv_x = dx(u_rel**2)
    adv_y = dy(u_rel * v)
    adv_z = dz(u_rel * w)
    adv_total = adv_x + adv_y + adv_z

    # III. Pressure force.
    pressure = -dx(p)

    # IV. Resolved Reynolds-stress force.
    rey_x = -dx(uu)
    rey_y = -dy(uv)
    rey_z = -dz(uw)
    rey_total = rey_x + rey_y + rey_z

    # V. SGS stress force.
    sgs_x = -dx(tau11)
    sgs_y = -dy(tau12)
    sgs_z = -dz(tau13)
    sgs_total = sgs_x + sgs_y + sgs_z

    # VI. Actuator force.
    actuator = fx

    # VII. Optional Coriolis force; density is unity.
    if Ro is not None:
        f_hat = 2.0 * np.sin(np.deg2rad(latitude)) / Ro
        coriolis = f_hat * (v - G_y)
    else:
        coriolis = np.zeros_like(u)

    lhs = (
        storage_time
        + storage_motion
        + storage_acc
        + frame_acc
        + adv_total
    )
    rhs = pressure + rey_total + sgs_total + actuator + coriolis
    residual = lhs - rhs

    return {
        "velocity": u_rel,
        "pbar": p,
        "storage": storage,
        "storage_time": storage_time,
        "storage_motion": storage_motion,
        "storage_acc": storage_acc,
        "frame_acc": frame_acc,
        "adv_x": adv_x,
        "adv_y": adv_y,
        "adv_z": adv_z,
        "adv_total": adv_total,
        "advection": adv_total,
        "pressure": pressure,
        "p_net": pressure,
        "pressure_force": pressure,
        "rey_x": rey_x,
        "rey_y": rey_y,
        "rey_z": rey_z,
        "rey_total": rey_total,
        "reynolds": rey_total,
        "sgs_x": sgs_x,
        "sgs_y": sgs_y,
        "sgs_z": sgs_z,
        "sgs_total": sgs_total,
        "sgs": sgs_total,
        "actuator": actuator,
        "actuator_force": actuator,
        "coriolis": coriolis,
        "residual": residual,
    }


def plot_phase_streamwise(
    sim,
    phases,
    motion,
    *,
    lims,
    ground_frame=False,
    z_value=0.0,
    D=1.0,
    U_h=1.0,
    key="storage",
    storage_key="uStor",
    sgs_keys=("tau11", "tau12", "tau13"),
    color_mode="deficit",
    color_limits=None,
    cmap="RdBu_r",
    nlevels=31,
    show_quiver=True,
    quiver_stride=8,
    quiver_scale=0.05,
    quiver_width=0.003,
    vector_min=0.01,
    Ro=None,
    latitude=45.0,
    G_y=0.0,
    figsize=None,
):
    """Plot local x-momentum terms in the x-y plane for each phase.

    Use `[None]` for the time-averaged steady simulation. Storage is then
    set to zero and is not requested from padeopsIO. To omit storage from the
    steady plot, simply leave the storage keys out of `key`.
    """
    single_key = isinstance(key, str)
    keys = [key] if single_key else list(key)
    frame_label = "Ground" if ground_frame else "Turbine"

    term_titles = {
        "velocity": "Streamwise velocity",
        "pbar": "Pressure",
        "storage": "Storage",
        "storage_time": "Eulerian storage",
        "storage_motion": "Coordinate motion",
        "storage_acc": "Storage acceleration",
        "frame_acc": "Frame acceleration",
        "adv_x": "Mean advection x",
        "adv_y": "Mean advection y",
        "adv_z": "Mean advection z",
        "adv_total": "Mean advection",
        "pressure": "Pressure force",
        "p_net": "Pressure force",
        "rey_x": "Reynolds stress x",
        "rey_y": "Reynolds stress y",
        "rey_z": "Reynolds stress z",
        "rey_total": "Reynolds stress",
        "sgs_x": "SGS stress x",
        "sgs_y": "SGS stress y",
        "sgs_z": "SGS stress z",
        "sgs_total": "SGS stress",
        "actuator": "Actuator force",
        "coriolis": "Coriolis force",
        "residual": "Residual (LHS - RHS)",
    }

    colorbar_labels = {
        "velocity": r"$(\bar{u}-U_{ref})/U_h$ [-]",
        "pbar": r"$\bar{p}$",
        "storage": r"$\partial_t\bar{u}+u_t\partial_x\bar{u}$",
        "storage_time": r"$\partial_t\bar{u}$",
        "storage_motion": r"$u_t\partial_x\bar{u}$",
        "storage_acc": r"$-a_t$",
        "frame_acc": r"$+a_t$",
        "adv_x": r"$\partial_x(u_r^2)$",
        "adv_y": r"$\partial_y(u_r\bar{v})$",
        "adv_z": r"$\partial_z(u_r\bar{w})$",
        "adv_total": r"$\nabla\cdot(u_r\bar{\mathbf{u}})$",
        "pressure": r"$-\partial_x\bar{p}$",
        "p_net": r"$-\partial_x\bar{p}$",
        "rey_x": r"$-\partial_x\overline{u'u'}$",
        "rey_y": r"$-\partial_y\overline{u'v'}$",
        "rey_z": r"$-\partial_z\overline{u'w'}$",
        "rey_total": r"$-\nabla\cdot\overline{u'\mathbf{u}'}$",
        "sgs_x": r"$-\partial_x\tau_{11}$",
        "sgs_y": r"$-\partial_y\tau_{12}$",
        "sgs_z": r"$-\partial_z\tau_{13}$",
        "sgs_total": r"$-\nabla\cdot\boldsymbol{\tau}_{1j}$",
        "actuator": r"$f_x$",
        "coriolis": "Coriolis contribution",
        "residual": "LHS - RHS",
    }

    phase_data = []

    for phase_value in phases:
        is_steady = phase_value is None or phase_value == "None"

        if is_steady:
            phase = None
            xturb = uturb = aturb = 0.0
        else:
            phase = phase_value
            xturb, uturb, aturb = motion.loc[
                phase, ["xturb", "uturb", "aturb"]
            ]

        budget_terms = [
            "ubar", "vbar", "wbar",
            "uu", "uv", "uw",
            "pbar", "xAD",
            *sgs_keys,
        ]
        if not is_steady:
            budget_terms.append(storage_key)

        xlim_ground = np.asarray(lims["xlim"]) + xturb
        vals = sim.slice(
            budget_terms=budget_terms,
            phase=phase,
            xlim=tuple(xlim_ground),
            ylim=lims["ylim"],
            zlim=lims["zlim"],
        )

        x_ground = np.asarray(vals["x"])
        x = x_ground - xturb
        y = np.asarray(vals["y"])
        z = np.asarray(vals["z"])

        fields = unpack_momentum_fields(
            vals,
            storage_key=storage_key if not is_steady else None,
            sgs_keys=sgs_keys,
        )
        local = local_momentum_budget_fields(
            fields,
            x_ground,
            y,
            z,
            uturb=uturb,
            aturb=aturb,
            ground_frame=ground_frame,
            Ro=Ro,
            latitude=latitude,
            G_y=G_y,
        )

        iz = np.argmin(np.abs(z - z_value))
        z_plane = z[iz]

        if color_mode == "deficit":
            reference_velocity = U_h if ground_frame else U_h - uturb
            velocity_field = (local["velocity"] - reference_velocity) / U_h
        elif color_mode == "normalized":
            velocity_field = local["velocity"] / U_h
        elif color_mode == "raw":
            velocity_field = local["velocity"]
        else:
            raise ValueError(
                "color_mode must be 'deficit', 'normalized', or 'raw'."
            )

        local["velocity"] = velocity_field
        u_vector = fields["u"] if ground_frame else fields["u"] - uturb

        phase_data.append({
            "phase": phase,
            "x": x,
            "y": y,
            "z": z_plane,
            "fields": {key: local[key][:, :, iz] for key in keys},
            "u_vector": u_vector[:, :, iz],
            "v_vector": fields["v"][:, :, iz],
        })

    ncols = 2
    nrows = int(np.ceil(len(phase_data) / ncols))
    if figsize is None:
        figsize = (10, 2.8 * nrows)

    figures = {}
    for key in keys:
        if isinstance(color_limits, dict):
            color_limit = color_limits.get(key)
        else:
            color_limit = color_limits

        all_values = np.concatenate([
            item["fields"][key].ravel() for item in phase_data
        ])
        if color_limit is None:
            vmax = max(np.nanmax(np.abs(all_values)), 1e-12)
            color_limit = (-vmax, vmax)

        levels = np.linspace(color_limit[0], color_limit[1], nlevels)
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=figsize,
            sharex=True,
            sharey=True,
            squeeze=False,
            constrained_layout=True,
            dpi=300,
        )
        axes_flat = axes.ravel()
        stride = max(1, int(quiver_stride))
        contour = None

        for i, item in enumerate(phase_data):
            ax = axes_flat[i]
            X, Y = np.meshgrid(
                item["x"] / D,
                item["y"] / D,
                indexing="ij",
            )
            contour = ax.contourf(
                X,
                Y,
                item["fields"][key],
                levels=levels,
                cmap=cmap,
                extend="both",
            )

            if key == "velocity" and show_quiver:
                Xs = X[::stride, ::stride]
                Ys = Y[::stride, ::stride]
                Us = item["u_vector"][::stride, ::stride] / U_h
                Vs = item["v_vector"][::stride, ::stride] / U_h
                speed = np.hypot(Us, Vs)
                valid = (
                    np.isfinite(Us)
                    & np.isfinite(Vs)
                    & (speed >= vector_min)
                )
                if np.any(valid):
                    ax.quiver(
                        Xs[valid],
                        Ys[valid],
                        Us[valid],
                        Vs[valid],
                        color="k",
                        angles="xy",
                        scale_units="xy",
                        scale=quiver_scale,
                        pivot="mid",
                        units="width",
                        width=quiver_width,
                        headwidth=3.5,
                        headlength=4.0,
                        headaxislength=3.5,
                        minlength=0,
                        minshaft=1.0,
                    )

            phase_title = (
                "Steady"
                if item["phase"] is None
                else rf"$\phi={float(item['phase']):.1f}$"
            )
            ax.set_title(phase_title)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlim(lims["xlim"][0] / D, lims["xlim"][1] / D)
            ax.set_ylim(lims["ylim"][0] / D, lims["ylim"][1] / D)

            if i // ncols == nrows - 1:
                ax.set_xlabel(r"$x/D$ [-]")
            if i % ncols == 0:
                ax.set_ylabel(r"$y/D$ [-]")

        for ax in axes_flat[len(phase_data):]:
            ax.set_visible(False)

        fig.colorbar(
            contour,
            ax=axes_flat[:len(phase_data)].tolist(),
            orientation="vertical",
            pad=0.02,
            shrink=0.9,
            label=colorbar_labels.get(key, key),
        )
        fig.suptitle(
            f"{term_titles.get(key, key)} ({frame_label} frame)\n"
            rf"Phase-conditioned fields at $z/D={z_plane / D:.3f}$",
            fontsize=14,
        )
        figures[key] = (fig, axes)

    return figures[keys[0]] if single_key else figures



def get_cv_surface_fluxes(
    fields,
    x, y, z,
    term="reynolds",
    p_ref=0.0,
):
    """
    Extract signed x-momentum surface traction on each CV face.

    All returned fields are RHS contributions per unit area:
        Pressure:  -p*n_x
        Reynolds:  -R_1j*n_j

    p_ref is a common pressure reference, used only for visualization.
    A constant reference does not change the net pressure force.
    """

    if term == "pressure":
        p = fields["p"] - p_ref

        # Pressure contributes to x-momentum only on x-normal faces.
        surfaces = {
            "x_min": (p[0, :, :], y, z, "y/D", "z/D"),
            "x_max": (-p[-1, :, :], y, z, "y/D", "z/D"),
        }

    elif term == "reynolds":
        uu = fields["uu_p"]
        uv = fields["uv_p"]
        uw = fields["uw_p"]

        surfaces = {
            "x_min": (uu[0, :, :], y, z, "y/D", "z/D"),
            "x_max": (-uu[-1, :, :], y, z, "y/D", "z/D"),

            "y_min": (uv[:, 0, :], x, z, "x/D", "z/D"),
            "y_max": (-uv[:, -1, :], x, z, "x/D", "z/D"),

            "z_min": (uw[:, :, 0], x, y, "x/D", "y/D"),
            "z_max": (-uw[:, :, -1], x, y, "x/D", "y/D"),
        }

    else:
        raise ValueError("term must be 'pressure' or 'reynolds'")

    face_integrals = {}

    for face, (q, c1, c2, _, _) in surfaces.items():
        face_integrals[face] = integrate_face(q, c1, c2)

    return surfaces, face_integrals


def plot_cv_surface_fluxes(
    fields,
    x, y, z,
    term="reynolds",
    faces=None,
    p_ref=0.0,
    D=1.0,
    nlevels=31,
    cmap="RdBu_r",
    figsize=None,
    vmax = None,
):
    """
    Plot signed x-momentum traction on selected CV surfaces.

    Parameters
    ----------
    term : {"pressure", "reynolds"}
        Surface contribution to the RHS of the x-momentum equation.

    faces : list or None
        Select surfaces to plot.
        Pressure defaults to x_min and x_max.
        Reynolds defaults to all six faces.

    p_ref : float
        Common pressure reference for pressure visualization.

    Returns
    -------
    fig, axes, face_integrals
    """

    surfaces, face_integrals = get_cv_surface_fluxes(
        fields, x, y, z,
        term=term,
        p_ref=p_ref,
    )

    if faces is None:
        faces = list(surfaces)

    faces = list(faces)

    invalid = set(faces) - set(surfaces)
    if invalid:
        raise ValueError(
            f"Invalid faces for {term}: {invalid}. "
            f"Available: {list(surfaces)}"
        )

    nfaces = len(faces)
    if nfaces == 0:
        raise ValueError("At least one face must be selected.")

    
    # Arrange opposing faces in rows.
    face_order = [
        "x_min", "x_max",
        "y_min", "y_max",
        "z_min", "z_max",
    ]
    faces = [f for f in face_order if f in faces]

    ncols = 2
    nrows = int(np.ceil(len(faces) / ncols))

    if figsize is None:
        figsize = (9, 3.5 * nrows)

    # Shared symmetric color limits for all selected surfaces.
    all_values = np.concatenate([
        surfaces[f][0].ravel() for f in faces
    ])
    if vmax is None:
        vmax = np.nanpercentile(np.abs(all_values), 99)
        vmax = max(vmax, 1e-14)

    levels = np.linspace(-vmax, vmax, nlevels)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize,
        squeeze=False,
    )

    contour = None

    for i, face in enumerate(faces):
        q, c1, c2, xlabel, ylabel = surfaces[face]

        row = i // ncols
        col = i % ncols
        ax = axes[row, col]

        C1, C2 = np.meshgrid(
            c1 / D,
            c2 / D,
            indexing="ij",
        )

        contour = ax.contourf(
            C1,
            C2,
            q,
            levels=levels,
            cmap=cmap,
            extend="both",
        )

        face_integral = face_integrals[face]

        ax.set_title(
            f"{face}: {face_integral:+.4e}",
            fontsize=12,
        )

        ax.set_xlabel(rf"${xlabel}$")
        ax.set_ylabel(rf"${ylabel}$")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.2)

    # Hide unused axes.
    for ax in axes.flat[len(faces):]:
        ax.set_visible(False)

    fig.colorbar(
        contour,
        ax=axes.flat[:len(faces)].tolist(),
        location="right",
        anchor=(2.5, 0.5),
        label=(
            r"$-p n_x$"
            if term == "pressure"
            else r"$-R_{1j}n_j$"
        ),
        shrink=0.9,
        pad=0.03,
    )

    fig.suptitle(
        f"{term.capitalize()} surface contributions to x-momentum",
        fontsize=14,
    )

    fig.tight_layout()

    return fig, axes, face_integrals


# %% [markdown]
# ## User configuration and simulation loading

# %%
Ct_prime = 2.0
f = 1.0
Av = 0.3
D = 1.0
R = D / 2
A = np.pi * R**2
UInf = 1.0
F_inf = 0.5 * Ct_prime * A * UInf**2
omega = 2 * np.pi * f

Lx, Ly, Lz = 25.0, 8.5, 8.5
n = 256
dx, dy, dz = Lx / n, Ly / n, Lz / n
filterwidth = np.sqrt(dx**2 + dy**2 + dz**2)
M_inv = 1 + (Ct_prime * filterwidth) / (2 * np.sqrt(3 * np.pi))

surge_run_id = 1
steady_run_id = 2
sim_folder = os.path.join(au.DATA_PATH, "F_0030_SU_Files/")
surge_run_folder = au.get_run_folder(sim_folder, surge_run_id)
steady_run_folder = au.get_run_folder(sim_folder, steady_run_id)

surge_sim = pio.BudgetIO(
    surge_run_folder,
    padeops=True,
    runid=surge_run_id,
    normalize_origin="turbine",
)
steady_sim = pio.BudgetIO(
    steady_run_folder,
    padeops=True,
    runid=steady_run_id,
    normalize_origin="turbine",
)

surge_data = pd.DataFrame(
    au.load_simulation_timeseries(
        surge_run_folder,
        "000" + str(surge_run_id),
        f,
        spinup_time=75,
    )
)

surge_data["ATurb"] = -(2 * np.pi * f) ** 2 * surge_data["DeltaX"]
motion = surge_data.groupby("PhaseBin", sort=True).agg(
    xturb=("DeltaX", "mean"),
    uturb=("UTurb", "mean"),
    aturb=("ATurb", "mean"),
    udisk=("UDisk", "mean"),
)
phases = motion.index.to_numpy(dtype=float)

x_bounds = (-4.9, 2.5)
y_bounds = (-1.25, 1.25)
z_bounds = (-1.25, 1.25)
x_min = x_bounds[0]


# %% [markdown]
# ## One steady budget and phase-resolved budgets

# %%
steady_x, steady_y, steady_z, steady_fields = get_cv_fields(
    steady_sim,
    None,
    x_bounds,
    y_bounds,
    z_bounds,
    0.0,
)
steady_mass = mass_conservation_cv(
    steady_x,
    steady_y,
    steady_z,
    steady_fields["u"],
    steady_fields["v"],
    steady_fields["w"],
    u_t=0.0,
)
steady_momentum = x_momentum_conservation_cv(
    steady_x,
    steady_y,
    steady_z,
    **steady_fields,
    u_t=0.0,
    a_t=0.0,
)

phase_momenta = {}
for phase in phases:
    xturb, uturb, aturb = motion.loc[phase, ["xturb", "uturb", "aturb"]]
    x, y, z, fields = get_cv_fields(
        surge_sim,
        phase,
        x_bounds,
        y_bounds,
        z_bounds,
        xturb,
    )
    phase_momenta[phase] = x_momentum_conservation_cv(
        x,
        y,
        z,
        **fields,
        u_t=uturb,
        a_t=aturb,
    )

steady_scale = 0.5 * Ct_prime * A * UInf**2
steady_ref = budget_values(steady_momentum, steady_scale)

model = UnifiedMomentum()
umm_sol = model(Ct_prime, yaw=0.0, tilt=0.0)
umm_ref, umm_x0 = umm_cv_reference(
    umm_sol,
    Ct_prime,
    UInf=UInf,
    D=D,
)

REFERENCES = [
    {
        "values": steady_ref,
        "label": "Steady LES",
        "color": "0.2",
        "linestyle": "--",
    },
    {
        "values": umm_ref,
        "label": "UMM",
        "color": "crimson",
        "linestyle": ":",
    },
]

# Example single-CV plots:
# fig, ax = plot_momentum_budget(
#     steady_momentum,
#     force_scale=steady_scale,
#     show_acceleration_terms=False,
#     references=[REFERENCES[1]],
# )
# for phase, momentum in phase_momenta.items():
#     uturb = motion.loc[phase, "uturb"]
#     force_scale = 0.5 * Ct_prime * A * (UInf - uturb)**2
#     plot_momentum_budget(
#         momentum,
#         phase=phase,
#         force_scale=force_scale,
#         show_acceleration_terms=False,
#         references=REFERENCES,
#     )


# %% [markdown]
# ## CV sweep versus downstream boundary

# %%
xmax_values = np.arange(1.0, 12.01, 0.5)
surge_cache = "cv_sweep_v2_surge.csv"
steady_cache = "cv_sweep_v2_steady.csv"

if os.path.exists(surge_cache):
    surge_df = pd.read_csv(surge_cache)
else:
    surge_df = sweep_xmax(
        surge_sim,
        phases,
        xmax_values,
        x_min,
        y_bounds,
        z_bounds,
        motion,
    )
    surge_df.to_csv(surge_cache, index=False)

if os.path.exists(steady_cache):
    steady_df = pd.read_csv(steady_cache)
else:
    steady_df = sweep_xmax(
        steady_sim,
        [None],
        xmax_values,
        x_min,
        y_bounds,
        z_bounds,
    )
    steady_df.to_csv(steady_cache, index=False)

# Examples:
# for phase in phases:
#     plot_budget_vs_xmax(surge_df, phase, steady_df, umm_ref)

# xmax_user = 1.5
# surge_at_x = get_sweep_slice(
#     surge_df, surge_sim, phases, xmax_user, x_min,
#     y_bounds, z_bounds, motion,
# )
# steady_at_x = get_sweep_slice(
#     steady_df, steady_sim, [None], xmax_user, x_min,
#     y_bounds, z_bounds,
# )
# plot_budget_vs_phase_limits(
#     surge_at_x,
#     [xmax_user],
#     steady_at_x,
#     motion,
#     umm_ref=umm_ref,
#     umm_x0=umm_x0,
# )

xmax_plot = [2, 4, 8, 12]

plot_budget_vs_phase_limits(
    surge_df,
    xmax_plot,
    steady_df,
    motion,
    umm_ref=umm_ref,
    umm_x0=umm_x0,
)


# %% [markdown]
# ## Deficit-form sweep and thrust-error decomposition

# %%
xmax_fine = np.round(np.arange(1.0, 6.01, 0.2), 2)
deficit_cache = (
    f"cv_deficit_v3_xmin{x_min}_y{y_bounds[1]}_z{z_bounds[1]}"
    f"_x{xmax_fine[0]}-{xmax_fine[-1]}-{len(xmax_fine)}.csv"
)

if os.path.exists(deficit_cache):
    deficit_df = pd.read_csv(deficit_cache)
else:
    deficit_rows = []
    for xmax in xmax_fine:
        deficit_rows.append(deficit_terms(steady_sim, None, xmax))
        deficit_rows.extend(
            deficit_terms(surge_sim, phase, xmax, motion)
            for phase in phases
        )
    deficit_df = pd.DataFrame(deficit_rows)
    deficit_df.to_csv(deficit_cache, index=False)

print("max |adv_check| =", deficit_df["adv_check"].abs().max())
print("max |acc_check| =", deficit_df["acc_check"].abs().max())

# Example:
# xmax_user = 5.0
# thrust_error = thrust_deviation(surge_df, steady_df, motion, xmax_user)
# print("Maximum thrust-decomposition closure error:", thrust_error["check"].abs().max())
# plot_thrust_deviation(thrust_error, xmax_user)


# %% [markdown]
# ## Local fields: phase-conditioned and time-averaged steady

# %%
budget_keys = [
    "storage",
    "adv_total",
    "p_net",
    "rey_total",
    "sgs_total",
    "actuator",
    "residual",
]

lims = {
    "xlim": (-5.0, 12.0),
    "ylim": (-4.0, 4.0),
    "zlim": (-4.0, 4.0),
}

# Surging fields, including storage:
surge_local_figures = plot_phase_streamwise(
    surge_sim,
    [0.0, 0.5],
    motion,
    lims=lims,
    ground_frame=False,
    z_value=0.0,
    D=D,
    U_h=UInf,
    key=budget_keys + ["rey_x", "rey_y", "rey_z"],
    color_mode="raw",
)

# Time-averaged steady fields: storage is deliberately excluded from the
# requested terms and `uStor` is not requested from padeopsIO.
steady_budget_keys = [
    key for key in budget_keys
    if key not in {
        "storage", "storage_time", "storage_motion",
        "storage_acc", "frame_acc",
    }
]
steady_local_figures = plot_phase_streamwise(
    steady_sim,
    [None],
    motion,
    lims=lims,
    ground_frame=False,
    z_value=0.0,
    D=D,
    U_h=UInf,
    key=steady_budget_keys + ["rey_x", "rey_y", "rey_z"],
    color_mode="raw",
)


# %% [markdown]
# ## Local-versus-integral consistency diagnostic
#
# Integrating the differential fields should approximately reproduce the
# corresponding CV terms. Differences are expected from `np.gradient` versus
# surface quadrature, but should be small relative to the terms themselves.

# %%
def compare_local_and_cv_budgets(
    fields,
    x,
    y,
    z,
    momentum,
    uturb,
    aturb,
    ground_frame=False,
):
    """Return differences between integrated local terms and CV terms."""
    local = local_momentum_budget_fields(
        fields,
        x,
        y,
        z,
        uturb=uturb,
        aturb=aturb,
        ground_frame=ground_frame,
    )

    return pd.Series({
        "advection": (
            integrate_volume(local["adv_total"], x, y, z)
            - momentum["advection"]
        ),
        "pressure": (
            integrate_volume(local["pressure"], x, y, z)
            - momentum["pressure_force"]
        ),
        "Reynolds": (
            integrate_volume(local["rey_total"], x, y, z)
            - momentum["reynolds_force"]
        ),
        "SGS": (
            integrate_volume(local["sgs_total"], x, y, z)
            - momentum["sgs_force"]
        ),
        "actuator": (
            integrate_volume(local["actuator"], x, y, z)
            - momentum["actuator_force"]
        ),
    })


# Example for the steady CV:
# local_cv_check = compare_local_and_cv_budgets(
#     steady_fields,
#     steady_x,
#     steady_y,
#     steady_z,
#     steady_momentum,
#     uturb=0.0,
#     aturb=0.0,
# )
# print(local_cv_check)


# %% [markdown]
# ## Pressure-recovery diagnostics
#
# The plane-averaged pressure is evaluated over the same finite y-z window as
# the CV. Repeat with a larger y-z window (ideally the full simulation span) to
# determine whether a nonzero net pressure force is caused by transverse
# truncation of the pressure field.

# %%
def plane_average(q, y, z):
    """Area-average a 3D scalar field over each x-normal plane."""
    area = (y[-1] - y[0]) * (z[-1] - z[0])
    return np.array([
        integrate_face(q_i, y, z) / area
        for q_i in q
    ])


def plot_streamwise_pressure(
    sim,
    xlim,
    y_bounds,
    z_bounds,
    xturb=0.0,
    reference="upstream",
):
    """Plot plane-averaged pressure relative to a selected reference plane."""
    x, y, z, fields = get_cv_fields(
        sim,
        None,
        xlim,
        y_bounds,
        z_bounds,
        xturb,
    )
    p_mean = plane_average(fields["p"], y, z)

    if reference == "upstream":
        p_ref = p_mean[0]
    elif reference == "downstream":
        p_ref = p_mean[-1]
    elif reference == "mean":
        p_ref = np.mean([p_mean[0], p_mean[-1]])
    else:
        raise ValueError("reference must be 'upstream', 'downstream', or 'mean'.")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x, p_mean - p_ref, "-o", markersize=3)
    ax.axhline(0, color="k", linewidth=0.8)
    ax.set_xlabel(r"$x/D$")
    ax.set_ylabel(r"$\langle p\rangle_A-p_{ref}$")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig, ax, pd.DataFrame({"x": x, "p_mean": p_mean})


# Example pressure recovery checks:
# Use the available simulation domain, rather than assuming it extends to
# +/-10D in x or +/-4D in y and z.
# pressure_xlim = (
#     max(float(steady_sim.x[0]), -10.0),
#     min(float(steady_sim.x[-1]), 12.0),
# )
# pressure_y_bounds = (float(steady_sim.y[0]), float(steady_sim.y[-1]))
# pressure_z_bounds = (float(steady_sim.z[0]), float(steady_sim.z[-1]))
# pressure_fig, pressure_ax, pressure_data = plot_streamwise_pressure(
#     steady_sim,
#     xlim=pressure_xlim,
#     y_bounds=pressure_y_bounds,
#     z_bounds=pressure_z_bounds,
# )

# %%
def _trim_field(q, ntrim=0):
    q = np.asarray(q)

    if ntrim <= 0:
        return q

    slices = tuple(
        slice(ntrim, -ntrim) if n > 2 * ntrim else slice(None)
        for n in q.shape
    )
    return q[slices]


def _field_stats(q, ntrim=0):
    q = _trim_field(q, ntrim)
    q = q[np.isfinite(q)]

    if q.size == 0:
        return {
            "mean": np.nan,
            "rms": np.nan,
            "max_abs": np.nan,
            "p99_abs": np.nan,
        }

    return {
        "mean": np.mean(q),
        "rms": np.sqrt(np.mean(q**2)),
        "max_abs": np.max(np.abs(q)),
        "p99_abs": np.percentile(np.abs(q), 99),
    }


def summarize_local_budget(local, ntrim=0):
    """Statistics of each local momentum-budget contribution."""

    keys = [
        "storage_time",
        "storage_motion",
        "storage_acc",
        "frame_acc",
        "adv_x",
        "adv_y",
        "adv_z",
        "adv_total",
        "pressure",
        "rey_x",
        "rey_y",
        "rey_z",
        "rey_total",
        "sgs_total",
        "actuator",
        "coriolis",
        "residual",
    ]

    summary = pd.DataFrame({
        key: _field_stats(local[key], ntrim)
        for key in keys
    }).T

    # Acceleration terms cancel in the complete equation, so exclude
    # them from the normalization scale.
    physical_keys = [
        "storage_time",
        "storage_motion",
        "adv_total",
        "pressure",
        "rey_total",
        "sgs_total",
        "actuator",
        "coriolis",
    ]

    residual_scale = summary.loc[physical_keys, "rms"].sum()
    relative_residual = (
        summary.loc["residual", "rms"]
        / max(residual_scale, 1e-14)
    )

    return summary, relative_residual


# %%
def check_continuity_and_advection(
    fields,
    x, y, z,
    uturb=0.0,
    ntrim=0,
):
    """Check continuity and conservative/primitive advection identities."""

    u = fields["u"]
    v = fields["v"]
    w = fields["w"]

    dx = lambda q: np.gradient(q, x, axis=0, edge_order=2)
    dy = lambda q: np.gradient(q, y, axis=1, edge_order=2)
    dz = lambda q: np.gradient(q, z, axis=2, edge_order=2)

    div_u = dx(u) + dy(v) + dz(w)

    ur = u - uturb

    # Conservative turbine-frame advection.
    adv_conservative = (
        dx(ur**2)
        + dy(ur * v)
        + dz(ur * w)
    )

    # Primitive turbine-frame advection.
    adv_primitive = (
        ur * dx(u)
        + v * dy(u)
        + w * dz(u)
    )

    # Ground-frame conservative advection.
    adv_ground = (
        dx(u**2)
        + dy(u * v)
        + dz(u * w)
    )

    # Expected difference between conservative and primitive forms.
    continuity_correction = ur * div_u

    # Expected ground/turbine-frame transformation.
    storage_motion = uturb * dx(u)

    conservative_primitive_error = (
        adv_conservative
        - adv_primitive
        - continuity_correction
    )

    frame_transform_error = (
        adv_ground
        - adv_conservative
        - storage_motion
        - uturb * div_u
    )

    diagnostics = {
        "div_U": div_u,
        "adv_conservative": adv_conservative,
        "adv_primitive": adv_primitive,
        "continuity_correction": continuity_correction,
        "conservative_primitive_error": conservative_primitive_error,
        "adv_ground": adv_ground,
        "frame_transform_error": frame_transform_error,
    }

    summary = pd.DataFrame({
        key: _field_stats(value, ntrim)
        for key, value in diagnostics.items()
    }).T

    return diagnostics, summary


# %%
def compare_local_and_cv_budgets(
    fields,
    x, y, z,
    momentum,
    uturb,
    aturb,
    local=None,
    Ro=None,
    latitude=45.0,
    G_y=0.0,
):
    """Compare volume-integrated local terms with integral CV terms."""

    if local is None:
        local = local_momentum_budget_fields(
            fields,
            x, y, z,
            uturb=uturb,
            aturb=aturb,
            Ro=Ro,
            latitude=latitude,
            G_y=G_y,
        )

    comparisons = {
        "storage_time": (
            local["storage_time"],
            momentum["storage_time"],
        ),
        "storage_motion": (
            local["storage_motion"],
            momentum["storage_motion"],
        ),
        "storage_acceleration": (
            local["storage_acc"],
            momentum["storage_acceleration"],
        ),
        "frame_acceleration": (
            local["frame_acc"],
            momentum["frame_acceleration_lhs"],
        ),
        "advection": (
            local["adv_total"],
            momentum["advection"],
        ),
        "pressure": (
            local["pressure"],
            momentum["pressure_force"],
        ),
        "Reynolds": (
            local["rey_total"],
            momentum["reynolds_force"],
        ),
        "SGS": (
            local["sgs_total"],
            momentum["sgs_force"],
        ),
        "actuator": (
            local["actuator"],
            momentum["actuator_force"],
        ),
        "Coriolis": (
            local["coriolis"],
            momentum["coriolis_force"],
        ),
    }

    rows = {}

    for key, (local_field, cv_value) in comparisons.items():

        local_integral = integrate_volume(
            local_field, x, y, z
        )

        difference = local_integral - cv_value

        scale = max(
            abs(local_integral),
            abs(cv_value),
            1e-14,
        )

        rows[key] = {
            "local_integral": local_integral,
            "cv": cv_value,
            "difference": difference,
            "relative_difference": abs(difference) / scale,
        }

    return pd.DataFrame(rows).T


# %%
def run_momentum_checks(
    sim,
    phase,
    x_bounds,
    y_bounds,
    z_bounds,
    motion=None,
    Ro=None,
    latitude=45.0,
    G_y=0.0,
    ntrim=2,
):
    """Run pointwise, continuity, and local-versus-CV diagnostics."""

    if phase is None:
        xturb = uturb = aturb = 0.0
    else:
        xturb, uturb, aturb = motion.loc[
            phase, ["xturb", "uturb", "aturb"]
        ]

    # Extract common fields.
    x, y, z, fields = get_cv_fields(
        sim,
        phase,
        x_bounds,
        y_bounds,
        z_bounds,
        xturb,
    )

    # Integral momentum budget.
    momentum = x_momentum_conservation_cv(
        x, y, z,
        **fields,
        u_t=uturb,
        a_t=aturb,
        Ro=Ro,
        latitude=latitude,
        G_y=G_y,
    )

    # Integral mass conservation.
    mass = mass_conservation_cv(
        x, y, z,
        fields["u"],
        fields["v"],
        fields["w"],
        u_t=uturb,
    )

    # Local budget. The x derivative is Eulerian, so use ground coordinates.
    local = local_momentum_budget_fields(
        fields,
        x + xturb, y, z,
        uturb=uturb,
        aturb=aturb,
        Ro=Ro,
        latitude=latitude,
        G_y=G_y,
    )

    # Pointwise budget statistics.
    local_summary, relative_residual = summarize_local_budget(
        local, ntrim=ntrim
    )

    # Continuity and frame identities.
    kinematics, kinematic_summary = check_continuity_and_advection(
        fields,
        x + xturb, y, z,
        uturb=uturb,
        ntrim=ntrim,
    )

    # Integrated local versus CV comparison.
    local_cv_comparison = compare_local_and_cv_budgets(
        fields,
        x + xturb, y, z,
        momentum,
        uturb=uturb,
        aturb=aturb,
        local=local,
        Ro=Ro,
        latitude=latitude,
        G_y=G_y,
    )

    # Integral budget closure.
    momentum_scale = (
        sum(abs(value) for value in momentum["lhs_terms"].values())
        + sum(abs(value) for value in momentum["rhs_terms"].values())
    )

    mass_scale = sum(
        abs(value) for value in mass["mass_flux"].values()
    )

    cv_summary = pd.Series({
        "mass_flux": mass["net_mass_flux"],
        "mass_relative_residual": (
            abs(mass["residual"]) / max(mass_scale, 1e-14)
        ),
        "momentum_lhs": momentum["lhs"],
        "momentum_rhs": momentum["rhs"],
        "momentum_residual": momentum["residual"],
        "momentum_relative_residual": (
            abs(momentum["residual"])
            / max(momentum_scale, 1e-14)
        ),
        "ground_frame_Q_net": momentum["Q_net"],
        "frame_mass_discrepancy": momentum["frame_mass_discrepancy"],
    })

    return {
        "x": x,
        "y": y,
        "z": z,
        "fields": fields,
        "momentum": momentum,
        "mass": mass,
        "local": local,
        "kinematics": kinematics,
        "local_summary": local_summary,
        "relative_pointwise_residual": relative_residual,
        "kinematic_summary": kinematic_summary,
        "local_cv_comparison": local_cv_comparison,
        "cv_summary": cv_summary,
    }


# %%
xmax_check = 10.0

steady_checks = run_momentum_checks(
    steady_sim,
    phase=None,
    x_bounds=(x_min, 7),
    y_bounds=(-1.0, 1.0),
    z_bounds=(-1.0, 1.0),
)

print("INTEGRAL CV CLOSURE")
display(steady_checks["cv_summary"])

print("POINTWISE MOMENTUM TERMS")
display(steady_checks["local_summary"])

print(
    "Normalized pointwise residual:",
    steady_checks["relative_pointwise_residual"],
)

print("CONTINUITY AND ADVECTION")
display(steady_checks["kinematic_summary"])

print("LOCAL VS. INTEGRAL")
display(steady_checks["local_cv_comparison"])

# %%
phase_check = 0.5

surge_checks = run_momentum_checks(
    surge_sim,
    phase=phase_check,
    x_bounds=(x_min, 7),
    y_bounds=(-1.0, 1.0),
    z_bounds=(-1.0, 1.0),
    motion=motion,
)

print("INTEGRAL CV CLOSURE")
display(surge_checks["cv_summary"])

print("POINTWISE MOMENTUM TERMS")
display(surge_checks["local_summary"])

print(
    "Normalized pointwise residual:",
    surge_checks["relative_pointwise_residual"],
)

print("CONTINUITY AND ADVECTION")
display(surge_checks["kinematic_summary"])

print("LOCAL VS. INTEGRAL")
display(surge_checks["local_cv_comparison"])

# %%
fig, axes, p_faces = plot_cv_surface_fluxes(
    surge_checks["fields"],
    surge_checks["x"],
    surge_checks["y"],
    surge_checks["z"],
    term="pressure",
    vmax = 0.025
)

print(pd.Series(p_faces))

# %%
fig, axes, p_faces = plot_cv_surface_fluxes(
    steady_checks["fields"],
    steady_checks["x"],
    steady_checks["y"],
    steady_checks["z"],
    term="pressure",
    vmax = 0.025
)

print(pd.Series(p_faces))

# %%
fig, axes, rey_faces = plot_cv_surface_fluxes(
    surge_checks["fields"],
    surge_checks["x"],
    surge_checks["y"],
    surge_checks["z"],
    term="reynolds",
)

print(pd.Series(rey_faces))

# %%
checks = surge_checks

surfaces, rey_faces = get_cv_surface_fluxes(
    checks["fields"],
    checks["x"],
    checks["y"],
    checks["z"],
    term="reynolds",
)

for face, (q, *_rest) in surfaces.items():
    print(
        f"{face:6s}: "
        f"min={np.nanmin(q):+.5e}, "
        f"max={np.nanmax(q):+.5e}, "
        f"integral={rey_faces[face]:+.5e}"
    )

# %%
for name, checks in [
    ("Steady", steady_checks),
    ("Surge", surge_checks),
]:
    _, faces = get_cv_surface_fluxes(
        checks["fields"],
        checks["x"],
        checks["y"],
        checks["z"],
        term="reynolds",
    )

    surface_total = sum(faces.values())
    cv_total = checks["momentum"]["reynolds_force"]

    print(f"\n{name}")
    print(f"Surface sum: {surface_total:+.8e}")
    print(f"CV budget:   {cv_total:+.8e}")
    print(f"Difference:  {surface_total - cv_total:+.8e}")

# %%
fig, axes, rey_faces = plot_cv_surface_fluxes(
    steady_checks["fields"],
    steady_checks["x"],
    steady_checks["y"],
    steady_checks["z"],
    term="reynolds",
    vmax = 0.025
)

print(pd.Series(rey_faces))

# %%
momentum = surge_checks["momentum"]

print("PRESSURE")
print(pd.DataFrame({
    "Surface plot": pd.Series(p_faces),
    "CV budget": pd.Series(momentum["pressure_faces"]),
}))

print("\nREYNOLDS")
print(pd.DataFrame({
    "Surface plot": pd.Series(rey_faces),
    "CV budget": pd.Series(momentum["reynolds_faces"]),
}))


# %%
def compare_frame_residual(checks, uturb, ntrim=2):

    r = checks["local"]["residual"]
    div_u = checks["kinematics"]["div_U"]

    r_ground = r + uturb * div_u

    return pd.DataFrame({
        "Turbine-frame residual": _field_stats(r, ntrim),
        "Ground-frame equivalent": _field_stats(r_ground, ntrim),
        "Frame correction": _field_stats(uturb * div_u, ntrim),
    }).T


# %%
uturb = motion.loc[phase_check, "uturb"]

display(compare_frame_residual(surge_checks, uturb))


# %%
def sweep_reynolds_faces(
    sim,
    xmax_values,
    x_min,
    y_bounds,
    z_bounds,
    phase=None,
    motion=None,
    force_scale=1.0,
):
    """
    Compute individual Reynolds-stress surface contributions
    as the downstream CV boundary moves.

    Returns one row per xmax.
    """

    rows = []

    for xmax in xmax_values:

        if phase is None:
            xturb = 0.0
        else:
            xturb = motion.loc[phase, "xturb"]

        x, y, z, fields = get_cv_fields(
            sim,
            phase,
            (x_min, xmax),
            y_bounds,
            z_bounds,
            xturb,
        )

        _, faces = get_cv_surface_fluxes(
            fields,
            x, y, z,
            term="reynolds",
        )

        x_faces = faces["x_min"] + faces["x_max"]

        y_faces = faces["y_min"] + faces["y_max"]

        z_faces = faces["z_min"] + faces["z_max"]

        rows.append({
            "xmax": xmax,
            **faces,
            "x_faces": x_faces,
            "y_faces": y_faces,
            "z_faces": z_faces,
            "transverse": y_faces + z_faces,
            "total": x_faces + y_faces + z_faces,
        })

    df = pd.DataFrame(rows)

    values = df.columns.difference(["xmax"])
    df[values] = df[values] / force_scale

    return df


# %%
xmax_values = np.arange(1.0, 12.01, 0.5)

steady_rey_faces = sweep_reynolds_faces(
    steady_sim,
    xmax_values,
    x_min,
    y_bounds,
    z_bounds,
    phase=None,
    force_scale=F_inf,
)

surge_rey_faces = sweep_reynolds_faces(
    surge_sim,
    xmax_values,
    x_min,
    y_bounds,
    z_bounds,
    phase=0.5,
    motion=motion,
    force_scale=F_inf,
)


# %%
def plot_reynolds_face_sweep(
    steady_df,
    surge_df=None,
):
    face_keys = ["x_max", "y_max", "z_max"]

    face_colors = {
        "x_max": "tab:blue",
        "y_max": "tab:orange",
        "z_max": "tab:green",
    }

    fig, axes = plt.subplots(
        3, 1,
        figsize=(10, 12),
        sharex=True,
    )

    # ---------------------------------------------------------
    # 1. Signed individual face contributions
    # ---------------------------------------------------------
    for key in face_keys:
        color = face_colors[key]

        axes[0].plot(
            steady_df["xmax"],
            steady_df[key],
            "-o",
            color=color,
            ms=3,
            label=f"Steady: {key}",
        )

        if surge_df is not None:
            axes[0].plot(
                surge_df["xmax"],
                surge_df[key],
                "--",
                color=color,
                alpha=0.7,
                label=f"Surge: {key}",
            )

    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_ylabel(r"$F_{R,i}/F_\infty$")
    axes[0].set_title("Signed Reynolds-stress face contributions")
    axes[0].legend(ncol=3)
    axes[0].grid(alpha=0.3)

    # ---------------------------------------------------------
    # 2. Absolute individual face contributions
    # ---------------------------------------------------------
    for key in face_keys:
        color = face_colors[key]

        axes[1].plot(
            steady_df["xmax"],
            steady_df[key].abs(),
            "-o",
            color=color,
            ms=3,
            label=f"Steady: |{key}|",
        )

        if surge_df is not None:
            axes[1].plot(
                surge_df["xmax"],
                surge_df[key].abs(),
                "--",
                color=color,
                alpha=0.7,
                label=f"Surge: |{key}|",
            )

    axes[1].set_ylabel(r"$|F_{R,i}|/F_\infty$")
    axes[1].set_title("Absolute Reynolds-stress contributions and cancellation")
    axes[1].legend(ncol=3)
    axes[1].grid(alpha=0.3)

    # ---------------------------------------------------------
    # 3. Grouped signed contributions
    # ---------------------------------------------------------
    for key, label, color in [
        ("x_faces", "Streamwise faces", "tab:blue"),
        ("transverse", "Transverse faces", "tab:green"),
    ]:
        axes[2].plot(
            steady_df["xmax"],
            steady_df[key],
            "-o",
            ms=3,
            label=f"Steady: {label}",
            color = color
        )

        if surge_df is not None:
            axes[2].plot(
                surge_df["xmax"],
                surge_df[key],
                "--",
                label=f"Surge: {label}",
                color = color,
            )

    axes[2].axhline(0, color="k", lw=0.8)
    axes[2].set_xlabel(r"$x_{\max}/D$")
    axes[2].set_ylabel(r"$F_R/F_\infty$")
    axes[2].set_title("Grouped Reynolds-stress contributions")
    axes[2].legend(ncol=3)
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    return fig, axes


# %%
fig, axes = plot_reynolds_face_sweep(
    steady_rey_faces,
    surge_rey_faces,
)

# %%
