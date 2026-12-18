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

# %%
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

import lib.analysis_utils as au
import padeopsIO as pio
from UnifiedMomentumModel.Momentum import UnifiedMomentum

# %matplotlib inline
mpl.rcParams["figure.dpi"] = 100

# %% [markdown]
# ## Parameters

# %%
Ct_prime = 2
f = 1.0
D = 1
R = D / 2
A = np.pi * R**2
rho = 1
UInf = 1

Ro = None          # set to enable Coriolis in the CV budget
latitude = 45.0

surge_run_id = 1
steady_run_id = 6

# Control volume (turbine-relative). xmax is swept.
x_min = -9.9
y_bounds = (-1.25, 1.25)
z_bounds = (-1.25, 1.25)
xmax_values = np.round(np.arange(1.0, 12.01, 0.5), 6)

# %% [markdown]
# ## Load simulations and phase-averaged motion

# %%
sim_folder = os.path.join(au.DATA_PATH, "F_0042_SU_Files/")

surge_run_folder = au.get_run_folder(sim_folder, surge_run_id)
surge_sim = pio.BudgetIO(surge_run_folder, padeops=True, runid=surge_run_id,
                         normalize_origin="turbine")
surge_data = pd.DataFrame(au.load_simulation_timeseries(
    surge_run_folder, "000" + str(surge_run_id), f, spinup_time=75))

steady_run_folder = au.get_run_folder(sim_folder, steady_run_id)
steady_sim = pio.BudgetIO(steady_run_folder, padeops=True, runid=steady_run_id,
                          normalize_origin="turbine")

# %%
surge_data["ATurb"] = -(2 * np.pi * f) ** 2 * surge_data["DeltaX"]
motion = surge_data.groupby("PhaseBin", sort=True).agg(
    xturb=("DeltaX", "mean"),
    uturb=("UTurb", "mean"),
    aturb=("ATurb", "mean"),
    udisk=("UDisk", "mean"),
)
phases = motion.index.to_numpy(dtype=float)


def phase_motion(motion, phase):
    """(x_t, u_t, a_t) at a phase; zeros for the steady case (phase=None)."""
    if phase is None:
        return 0.0, 0.0, 0.0
    return tuple(float(v) for v in motion.loc[phase, ["xturb", "uturb", "aturb"]])


# %%
umm_sol = UnifiedMomentum(cached=False)(Ct_prime, yaw=0.0, tilt=0.0)
umm_an = float(np.squeeze(umm_sol.an))
umm_thrust = 0.5 * rho * Ct_prime * A * ((1 - umm_an) * UInf) ** 2   # dimensional, steady


# %% [markdown]
# ## Control-volume field extraction

# %%
def get_cv_axis(grid, bounds):
    """Construct CV coordinates, including exact boundaries."""
    lower, upper = bounds
    interior = grid[(grid > lower) & (grid < upper)]
    return np.concatenate(([lower], interior, [upper]))


def get_bracketing_bounds(grid, bounds):
    """Return grid coordinates bracketing the requested bounds."""
    lower, upper = bounds
    i0 = max(np.searchsorted(grid, lower, side="right") - 1, 0)
    i1 = min(np.searchsorted(grid, upper, side="left"), len(grid) - 1)
    return grid[i0], grid[i1]


def get_cv_fields(sim, phase, x_bounds, y_bounds, z_bounds, xturb,
                  sgs_keys=("tau11", "tau12", "tau13"), storage_key="uStor"):
    """
    Phase-conditioned ground-frame fields on the box at its phase-phi
    position (turbine-relative x bounds shifted by xturb).
    Returns turbine-relative coordinates and fields shaped (x, y, z).
    """
    xlim = np.asarray(x_bounds) + xturb

    x_cv_ground = get_cv_axis(sim.x, xlim)
    y_cv = get_cv_axis(sim.y, y_bounds)
    z_cv = get_cv_axis(sim.z, z_bounds)

    budget_terms = ["ubar", "vbar", "wbar", "uu", "uv", "uw", "pbar", "xAD", *sgs_keys]
    if phase is not None:
        budget_terms.append(storage_key)

    vals = sim.slice(
        budget_terms=budget_terms,
        phase=phase,
        xlim=get_bracketing_bounds(sim.x, xlim),
        ylim=get_bracketing_bounds(sim.y, y_bounds),
        zlim=get_bracketing_bounds(sim.z, z_bounds),
    ).interp(x=x_cv_ground, y=y_cv, z=z_cv, method="linear")

    u = vals["ubar"].values
    fields = {
        "u": u, "v": vals["vbar"].values, "w": vals["wbar"].values,
        # Resolved stresses about the PHASE mean
        "uu_p": vals["uu"].values, "uv_p": vals["uv"].values, "uw_p": vals["uw"].values,
        "p": vals["pbar"].values,
        "du_dt": vals[storage_key].values if phase is not None else np.zeros_like(u),
        "tau11": vals[sgs_keys[0]].values,
        "tau12": vals[sgs_keys[1]].values,
        "tau13": vals[sgs_keys[2]].values,
        "fx": vals["xAD"].values,
    }
    return x_cv_ground - xturb, y_cv, z_cv, fields


# %% [markdown]
# ## Integration helpers

# %%
def integrate_volume(q, x, y, z):
    return np.trapezoid(np.trapezoid(np.trapezoid(q, x=z, axis=2), x=y, axis=1), x=x, axis=0)


def integrate_face(q, c1, c2):
    return np.trapezoid(np.trapezoid(q, x=c2, axis=1), x=c1, axis=0)


def _signed_face_integrals(qx, qy, qz, x, y, z):
    """Face contributions to oint q_j n_j dS (outward normals). None skips."""
    out = {}
    if qx is not None:
        out["x_min"] = -integrate_face(qx[0, :, :], y, z)
        out["x_max"] = +integrate_face(qx[-1, :, :], y, z)
    if qy is not None:
        out["y_min"] = -integrate_face(qy[:, 0, :], x, z)
        out["y_max"] = +integrate_face(qy[:, -1, :], x, z)
    if qz is not None:
        out["z_min"] = -integrate_face(qz[:, :, 0], x, y)
        out["z_max"] = +integrate_face(qz[:, :, -1], x, y)
    return out


def _by_direction(faces):
    return {d: faces.get(f"{d}_min", 0.0) + faces.get(f"{d}_max", 0.0) for d in "xyz"}


# %% [markdown]
# ## CV budgets (turbine frame, dimensional)

# %%
def x_momentum_cv(x, y, z, u, v, w, uu_p, uv_p, uw_p, p, du_dt,
                  tau11, tau12, tau13, fx, u_t,
                  rho=1.0, Ro=None, latitude=45.0, G_y=0.0, fx_other=None):
    """
    Phase-averaged x-momentum budget on a CV following the surging turbine.
    Turbine frame, inviscid LES, PadeOps SGS sign convention.

        LHS: storage_time + storage_motion + advection (x, y, z)
        RHS: pressure (x-, x+) + Reynolds (x, y, z) + SGS (x, y, z)
             + actuator + Coriolis + other
        residual = LHS - RHS

    The turbine-frame storage acceleration (-rho a_t V) and fictitious
    force (-rho a_t V on the RHS) cancel exactly and are omitted.
    All terms are dimensional.
    """
    ur = u - u_t

    # Storage: d/dt int_V(t) u dV = int du/dt dV + u_t * (Q_x+ - Q_x-)
    storage_time = rho * integrate_volume(du_dt, x, y, z)
    dQx = integrate_face(u[-1], y, z) - integrate_face(u[0], y, z)
    storage_motion = rho * u_t * dQx

    adv = _by_direction(_signed_face_integrals(ur * ur, ur * v, ur * w, x, y, z))
    pf = _signed_face_integrals(p, None, None, x, y, z)
    rey = _by_direction(_signed_face_integrals(uu_p, uv_p, uw_p, x, y, z))
    sgs = _by_direction(_signed_face_integrals(tau11, tau12, tau13, x, y, z))

    if Ro is not None:
        f_hat = 2.0 * np.sin(np.deg2rad(latitude)) / Ro
        coriolis = rho * f_hat * integrate_volume(v - G_y, x, y, z)
    else:
        coriolis = 0.0

    terms = {
        # LHS
        "storage_time": storage_time,
        "storage_motion": storage_motion,
        "adv_x": rho * adv["x"], "adv_y": rho * adv["y"], "adv_z": rho * adv["z"],
        # RHS
        "p_xmin": -rho * pf["x_min"], "p_xmax": -rho * pf["x_max"],
        "rey_x": -rho * rey["x"], "rey_y": -rho * rey["y"], "rey_z": -rho * rey["z"],
        "sgs_x": -rho * sgs["x"], "sgs_y": -rho * sgs["y"], "sgs_z": -rho * sgs["z"],
        "actuator": rho * integrate_volume(fx, x, y, z),        # = -T
        "coriolis": coriolis,
        "other": rho * integrate_volume(fx_other, x, y, z) if fx_other is not None else 0.0,
    }
    lhs_keys = ["storage_time", "storage_motion", "adv_x", "adv_y", "adv_z"]
    lhs = sum(terms[k] for k in lhs_keys)
    rhs = sum(v_ for k, v_ in terms.items() if k not in lhs_keys)
    terms["residual"] = lhs - rhs
    return terms


def mass_cv(x, y, z, u, v, w, u_t, rho=1.0):
    """Mass flux through each face of the moving CV (outward positive)."""
    faces = _signed_face_integrals(u - u_t, v, w, x, y, z)
    out = {"m_" + k.replace("_", ""): rho * q for k, q in faces.items()}
    out["m_residual"] = sum(out.values())     # storage = 0 (incompressible, fixed volume)
    return out


def cv_budget(sim, phase, xmax, motion=None):
    """All dimensional CV terms (momentum + mass) for one phase and xmax."""
    xt, ut, at = phase_motion(motion, phase)
    x, y, z, F = get_cv_fields(sim, phase, (x_min, xmax), y_bounds, z_bounds, xt)
    return {
        "phase": np.nan if phase is None else float(phase),
        "xmax": float(xmax),
        "u_t": ut,
        "a_t": at,
        **x_momentum_cv(x, y, z, **F, u_t=ut, rho=rho, Ro=Ro, latitude=latitude),
        **mass_cv(x, y, z, F["u"], F["v"], F["w"], u_t=ut, rho=rho),
    }


# %% [markdown]
# ## Sweep over xmax (cached; filename encodes the CV definition)

# %%
def cache_path(tag, run_id):
    return (f"cv_budget_{tag}_run{run_id}"
            f"_xmin{x_min:g}_y{y_bounds[0]:g}_{y_bounds[1]:g}"
            f"_z{z_bounds[0]:g}_{z_bounds[1]:g}"
            f"_xmax{xmax_values[0]:g}-{xmax_values[-1]:g}-n{len(xmax_values)}.csv")


def load_or_sweep(sim, phase_list, tag, run_id, motion=None, overwrite=False):
    path = cache_path(tag, run_id)
    if os.path.exists(path) and not overwrite:
        return pd.read_csv(path)
    df = pd.DataFrame([cv_budget(sim, ph, xm, motion)
                       for ph in phase_list for xm in xmax_values])
    df.to_csv(path, index=False)
    return df


surge_df = load_or_sweep(surge_sim, phases, "surge", surge_run_id, motion)
steady_df = load_or_sweep(steady_sim, [None], "steady", steady_run_id)

print("max |momentum residual| / F_inf:",
      surge_df["residual"].abs().max() / (0.5 * rho * Ct_prime * A * UInf**2))


# %% [markdown]
# ## Term registry, sign convention, normalization
#
# Thrust convention: T = -actuator = sum over groups of (sign * term).
# This follows from residual = LHS - RHS:
#     T = -storage - advection + pressure + Reynolds + SGS + Coriolis + other + residual

# %%
FORCE_GROUPS = {
    "thrust":    dict(label="Thrust $T$",   color="tab:purple", sign=-1.0,
                      parts={"actuator": "Thrust $T$"}),
    "storage":   dict(label="Storage",      color="tab:blue",   sign=-1.0,
                      parts={"storage_time": "Eulerian storage",
                             "storage_motion": "Coord. motion"}),
    "advection": dict(label="Mean advection", color="tab:orange", sign=-1.0,
                      parts={"adv_x": "Advection x", "adv_y": "Advection y",
                             "adv_z": "Advection z"}),
    "pressure":  dict(label="Pressure",     color="tab:green",  sign=+1.0,
                      parts={"p_xmin": "Pressure x−", "p_xmax": "Pressure x+"}),
    "reynolds":  dict(label="Reynolds stress", color="tab:brown", sign=+1.0,
                      parts={"rey_x": "Reynolds x", "rey_y": "Reynolds y",
                             "rey_z": "Reynolds z"}),
    "sgs":       dict(label="SGS stress",   color="tab:pink",   sign=+1.0,
                      parts={"sgs_x": "SGS x", "sgs_y": "SGS y", "sgs_z": "SGS z"}),
    "coriolis":  dict(label="Coriolis",     color="tab:gray",   sign=+1.0,
                      parts={"coriolis": "Coriolis"}),
    "other":     dict(label="Other forcing", color="tab:olive", sign=+1.0,
                      parts={"other": "Other forcing"}),
    "residual":  dict(label="Residual",     color="black",      sign=+1.0,
                      parts={"residual": "Residual"}),
}

MASS_GROUPS = {
    "m_x": dict(label="x faces (net)", color="tab:blue", sign=1.0,
                parts={"m_xmin": "x−", "m_xmax": "x+"}),
    "m_y": dict(label="y faces (net)", color="tab:orange", sign=1.0,
                parts={"m_ymin": "y−", "m_ymax": "y+"}),
    "m_z": dict(label="z faces (net)", color="tab:green", sign=1.0,
                parts={"m_zmin": "z−", "m_zmax": "z+"}),
    "m_residual": dict(label="Net (residual)", color="black", sign=1.0,
                       parts={"m_residual": "Net (residual)"}),
}

_OPTIONAL_GROUPS = {"coriolis", "other"}     # hidden when identically zero


def grouped_terms(df, groups, split):
    """Signed terms: components if split, else group totals."""
    out, meta = {}, {}
    for g, info in groups.items():
        parts = info["parts"]
        if split and len(parts) > 1:
            for k, lab in parts.items():
                out[k] = info["sign"] * df[k].to_numpy(float)
                meta[k] = dict(label=lab, color=info["color"], group=g)
        else:
            out[g] = info["sign"] * df[list(parts)].to_numpy(float).sum(axis=1)
            meta[g] = dict(label=info["label"], color=info["color"], group=g)
    return pd.DataFrame(out, index=df.index), meta


def reference_scale(u_t, norm, kind="force"):
    """Force: 0.5 rho Ct' A U^2. Mass: rho A U. U = U_inf or U_inf - u_t."""
    u_t = np.asarray(u_t, float)
    if norm is None:
        return np.ones_like(u_t)
    if norm == "uinf":
        U = np.full_like(u_t, UInf)
    elif norm == "urel":
        U = UInf - u_t
    else:
        raise ValueError("norm must be 'uinf', 'urel', or None")
    return 0.5 * rho * Ct_prime * A * U**2 if kind == "force" else rho * A * U


def ylabel_for(norm, kind="force"):
    if kind == "force":
        return {"uinf": r"$C_i\,/\,\frac{1}{2}\rho C_T' A U_\infty^2$",
                "urel": r"$C_i\,/\,\frac{1}{2}\rho C_T' A (U_\infty-u_t)^2$",
                None: "x-momentum contribution"}[norm]
    return {"uinf": r"$\dot m_i\,/\,\rho A U_\infty$",
            "urel": r"$\dot m_i\,/\,\rho A (U_\infty-u_t)$",
            None: r"Mass flux $\dot m_i$"}[norm]


def les_and_qs(surge_df, steady_df, groups, split=False, norm="uinf",
               kind="force", xmax=None, phase=None):
    """
    Normalized, signed LES and quasi-steady terms.

    QS = steady LES * ((U_inf - u_t)/U_inf)^p   (p = 2 force, 1 mass),
    normalized by the same reference as the LES value.

    Returns info (phase, xmax, u_t), les, qs, steady (unscaled steady
    normalized by its own u_t = 0 reference), meta.
    """
    d = surge_df
    if xmax is not None:
        d = d[np.isclose(d["xmax"], xmax)]
    if phase is not None:
        d = d[np.isclose(d["phase"], phase)]
    if d.empty:
        raise ValueError(f"No surge rows for xmax={xmax}, phase={phase}; "
                         "add the value to xmax_values and re-sweep.")
    d = d.sort_values(["phase", "xmax"]).reset_index(drop=True)

    s_all = steady_df.set_index(pd.Index(np.round(steady_df["xmax"].to_numpy(float), 6)))
    try:
        s = s_all.loc[np.round(d["xmax"].to_numpy(float), 6)].reset_index(drop=True)
    except KeyError as err:
        raise ValueError("Steady sweep is missing an xmax value.") from err

    ut = d["u_t"].to_numpy(float)
    power = 2 if kind == "force" else 1
    fac = ((UInf - ut) / UInf) ** power
    ref = reference_scale(ut, norm, kind)
    ref0 = reference_scale(np.zeros_like(ut), norm, kind)

    les, meta = grouped_terms(d, groups, split)
    s_terms, _ = grouped_terms(s, groups, split)

    les = les.div(ref, axis=0)
    qs = s_terms.mul(fac / ref, axis=0)
    steady = s_terms.div(ref0, axis=0)
    return d[["phase", "xmax", "u_t"]], les, qs, steady, meta


def visible_columns(meta, *frames, tol=1e-12):
    """Drop optional groups (Coriolis, other) when identically zero."""
    cols = list(frames[0].columns)
    return [c for c in cols
            if meta[c]["group"] not in _OPTIONAL_GROUPS
            or any(np.nanmax(np.abs(fr[c].to_numpy())) > tol for fr in frames)]


# %% [markdown]
# ## n x 1 paired-bar plots (one row per phase)

# %%
_QS_HATCH = "///"


def _paired_bar_rows(info, les, qs, meta, title, ylabel, phases=None,
                     divider_after=None, headers=(), row_height=2.0, ylim=None):
    rows = list(range(len(info)))
    if phases is not None:
        phases = np.atleast_1d(np.asarray(phases, float))
        rows = [i for i, ph in enumerate(info["phase"]) if np.any(np.isclose(ph, phases))]
        if not rows:
            raise ValueError(f"None of phases={phases} found.")

    cols = list(les.columns)
    pos = np.arange(len(cols))
    w = 0.4
    colors = [meta[c]["color"] for c in cols]
    qs_faces = [mpl.colors.to_rgba(c, 0.35) for c in colors]

    fig, axes = plt.subplots(
        len(rows), 1, figsize=(max(10, 0.75 * len(cols)), row_height * len(rows) + 1.5),
        sharex=True, sharey=True, squeeze=False,
    )
    axes = axes[:, 0]

    for ax, i in zip(axes, rows):
        ax.bar(pos - w / 2, les.iloc[i].to_numpy(), w, color=colors,
               edgecolor="k", lw=0.4, zorder=2)
        ax.bar(pos + w / 2, qs.iloc[i].to_numpy(), w, color=qs_faces,
               edgecolor="k", hatch=_QS_HATCH, lw=0.4, zorder=2)
        if divider_after is not None:
            ax.axvline(divider_after + 0.5, color="k", ls="--", lw=1)
        ax.axhline(0, color="k", lw=0.8)
        ax.grid(axis="y", alpha=0.3, zorder=0)
        ax.text(0.005, 0.93, rf"$\phi = {info['phase'].iloc[i]:.2f}$",
                transform=ax.transAxes, ha="left", va="top", fontsize=11,
                bbox=dict(fc="white", ec="none", alpha=0.8))

    trans = axes[0].get_xaxis_transform()
    for xpos, text in headers:
        axes[0].text(xpos, 1.05, text, transform=trans, ha="center", weight="bold")

    axes[-1].set_xticks(pos)
    axes[-1].set_xticklabels([meta[c]["label"] for c in cols], rotation=40, ha="right")
    if ylim is not None:
        axes[0].set_ylim(*ylim)

    handles = [
        Patch(facecolor="0.5", edgecolor="k", label="Surging LES"),
        Patch(facecolor=mpl.colors.to_rgba("0.5", 0.35), edgecolor="k",
              hatch=_QS_HATCH, label=r"Quasi-steady (steady LES $\times$ scaling)"),
    ]
    fig.supylabel(ylabel)
    fig.suptitle(title, y = 1.02)
    fig.tight_layout()
    fig.legend(handles=handles, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 0.0), frameon=False)
    return fig, axes


def plot_budget_bars_by_phase(surge_df, steady_df, xmax, phases=None, split=True,
                              norm="uinf", row_height=2.0, ylim=None):
    """
    X-momentum budget bars, one row per phase, thrust convention
    (T = sum of all other bars). split=True: components (storage
    Eulerian/motion, pressure x-/x+, x/y/z stresses and advection);
    split=False: group totals.
    """
    info, les, qs, _, meta = les_and_qs(surge_df, steady_df, FORCE_GROUPS,
                                        split=split, norm=norm, xmax=xmax)
    cols = visible_columns(meta, les, qs)
    les, qs = les[cols], qs[cols]
    title = (rf"X-momentum budget (turbine frame), $x_{{max}}/D = {xmax:g}$")
    headers = [(0, "Thrust"), ((len(cols)) / 2, r"$=\ \sum$ contributions")]
    return _paired_bar_rows(info, les, qs, meta, title, ylabel_for(norm, "force"),
                            phases=phases, divider_after=0, headers=headers,
                            row_height=row_height, ylim=ylim)


def plot_mass_budget(surge_df, steady_df, xmax, phases=None, split=True,
                     norm="uinf", row_height=2.0, ylim=None):
    """Mass flux through the moving CV, one row per phase (QS scales with U_rel)."""
    info, les, qs, _, meta = les_and_qs(surge_df, steady_df, MASS_GROUPS,
                                        split=split, norm=norm, kind="mass", xmax=xmax)
    title = rf"Mass conservation (turbine frame), $x_{{max}}/D = {xmax:g}$"
    return _paired_bar_rows(info, les, qs, meta, title, ylabel_for(norm, "mass"),
                            phases=phases, row_height=row_height, ylim=ylim)


# %%
xmax_user = 5.0

fig, axes = plot_budget_bars_by_phase(surge_df, steady_df, xmax_user,
                                      phases=None, split=True, norm="uinf")

# %%
fig, axes = plot_budget_bars_by_phase(surge_df, steady_df, xmax_user,
                                      phases=None, split=False, norm="uinf")

# %%
fig, axes = plot_mass_budget(surge_df, steady_df, xmax_user, split=True, norm="uinf")


# %% [markdown]
# ## Budget vs. phase (rows = xmax, columns = terms)

# %%
def plot_budget_vs_phase(surge_df, steady_df, xmax, norm="uinf", split=False,
                         show_steady=True, show_quasi_steady=True, umm_thrust=None):
    """
    Thrust-convention budget terms vs. phase; xmax may be scalar or list.
    With norm="urel" the steady line equals the QS line and is skipped.
    umm_thrust: dimensional steady UMM thrust, drawn quasi-steady on T.
    """
    xmax_list = [float(xmax)] if np.isscalar(xmax) else list(dict.fromkeys(map(float, xmax)))
    draw_steady = show_steady and norm != "urel"

    data = [les_and_qs(surge_df, steady_df, FORCE_GROUPS, split=split,
                       norm=norm, xmax=xm) for xm in xmax_list]
    meta = data[0][-1]
    cols = visible_columns(meta, *[d[1] for d in data], *[d[2] for d in data])

    fig, axes = plt.subplots(len(xmax_list), len(cols),
                             figsize=(3.6 * len(cols), 3.6 * len(xmax_list)),
                             sharex=True, sharey=True, squeeze=False)

    for i, (xm, (info, les, qs, steady, _)) in enumerate(zip(xmax_list, data)):
        ph = info["phase"].to_numpy()
        ut = info["u_t"].to_numpy()
        for j, c in enumerate(cols):
            ax = axes[i, j]
            color = meta[c]["color"]
            ax.plot(ph, les[c], "-o", color=color, ms=5, lw=2.5)
            if draw_steady:
                ax.axhline(steady[c].iloc[0], color="0.45", lw=2.5)
            if show_quasi_steady:
                ax.plot(ph, qs[c], "-.", color=color, lw=2.5)
            if umm_thrust is not None and c == "thrust":
                fac = ((UInf - ut) / UInf) ** 2
                ax.plot(ph, umm_thrust * fac / reference_scale(ut, norm),
                        ":", color="crimson", lw=3)

            ax.axhline(0, color="k", lw=1.5, alpha=0.3)
            ax.grid(alpha=0.3)
            ax.tick_params(labelsize=14, length=5, width=1.2)
            if i == 0:
                ax.set_title(meta[c]["label"], fontsize=16, pad=10)
            if j == 0:
                ax.set_ylabel(rf"$x_{{max}}/D = {xm:g}$", fontsize=15)

    fig.supxlabel("Phase", fontsize=16)
    fig.suptitle(f"Budget vs. phase (thrust convention), normalized by "
                 f"{ylabel_for(norm).split('/')[-1] if norm else 'none'}", fontsize=16)

    handles = [Line2D([0], [0], color="0.3", marker="o", lw=2, label="Surging LES")]
    if draw_steady:
        handles.append(Line2D([0], [0], color="0.45", lw=2, label="Steady LES"))
    if show_quasi_steady:
        handles.append(Line2D([0], [0], color="0.3", ls="-.", lw=2, label="Quasi-steady LES"))
    if umm_thrust is not None:
        handles.append(Line2D([0], [0], color="crimson", ls=":", lw=2,
                              label="UMM (quasi-steady)"))

    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               fontsize=15, frameon=False)
    return fig, axes


# %%
fig, axes = plot_budget_vs_phase(surge_df, steady_df, [2, 3, 4, 6, 8, 10, 12],
                                 norm="uinf", umm_thrust=umm_thrust)

# %%
fig, axes = plot_budget_vs_phase(surge_df, steady_df, 1.5, norm="urel")


# %% [markdown]
# ## Budget vs. xmax (one figure per phase)

# %%
def plot_budget_vs_xmax(surge_df, steady_df, phase, norm="uinf", split=False, ncols=5):
    info, les, qs, _, meta = les_and_qs(surge_df, steady_df, FORCE_GROUPS,
                                        split=split, norm=norm, phase=phase)
    cols = visible_columns(meta, les, qs)
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 3.3 * nrows),
                             sharex=True, sharey=True, squeeze=False)
    axes = axes.ravel()
    for ax in axes[len(cols):]:
        ax.set_visible(False)

    xm = info["xmax"].to_numpy()
    for ax, c in zip(axes, cols):
        ax.plot(xm, les[c], "-o", color=meta[c]["color"], ms=4, label="Surging LES")
        ax.plot(xm, qs[c], "-.", color=meta[c]["color"], lw=2, label="Quasi-steady LES")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(meta[c]["label"], fontsize=10)
        ax.grid(alpha=0.3)

    fig.supxlabel(r"$x_{max}/D$")
    fig.supylabel(ylabel_for(norm))
    fig.suptitle(f"X-momentum budget vs. $x_{{max}}$ (thrust convention), phase = {phase:g}")
    fig.tight_layout()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="center left",
               bbox_to_anchor=(1.0, 0.5), frameon=False)
    return fig, axes


# %%
for phase in phases:
    plot_budget_vs_xmax(surge_df, steady_df, phase, norm="uinf")


# %% [markdown]
# ## Quasi-steady thrust error decomposition

# %%
def plot_thrust_deviation(surge_df, steady_df, xmax, split=False, norm="uinf"):
    """
    Delta T = T_LES - T_QS, decomposed into the same (signed) terms as
    plot_budget_bars_by_phase. Components of one group share a color and
    are distinguished by hatch.
    """
    info, les, qs, _, meta = les_and_qs(surge_df, steady_df, FORCE_GROUPS,
                                        split=split, norm=norm, xmax=xmax)
    cols = visible_columns(meta, les, qs)
    dev = (les - qs)[cols]
    contribs = [c for c in cols if c != "thrust"]

    ph = info["phase"].to_numpy()
    uph = np.unique(ph)
    width = 0.85 * np.min(np.diff(uph)) if len(uph) > 1 else 0.07
    hatches = ["", "///", "...", "xxx"]
    count = {}

    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=120)
    pos, neg = np.zeros(len(ph)), np.zeros(len(ph))
    for c in contribs:
        g = meta[c]["group"]
        idx = count.get(g, 0)
        count[g] = idx + 1
        vals = dev[c].to_numpy()
        ax.bar(ph, vals, width, bottom=np.where(vals >= 0, pos, neg),
               color=meta[c]["color"], hatch=hatches[idx % len(hatches)],
               edgecolor="white", lw=0.5, label=meta[c]["label"], zorder=2)
        pos += np.clip(vals, 0, None)
        neg += np.clip(vals, None, 0)

    ax.plot(ph, dev["thrust"], "k-o", lw=2.2, ms=4, zorder=5,
            label=r"$\Delta T = T_{\mathrm{LES}} - T_{\mathrm{QS}}$")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Phase", fontsize=16)
    ax.set_ylabel(r"Contribution to $\Delta T$" + "\n" + ylabel_for(norm), fontsize=14)
    ax.set_title(rf"Contributions to quasi-steady thrust error, $x_{{max}}/D = {xmax:g}$",
                 fontsize=17, pad=12)
    ax.tick_params(labelsize=13, length=5, width=1.2)
    ax.grid(axis="y", alpha=0.3, zorder=0)
    ax.legend(fontsize=11, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.15),
              frameon=False)
    fig.tight_layout()

    out = pd.concat([info[["phase", "u_t"]], dev], axis=1)
    out["check"] = dev[contribs].sum(axis=1) - dev["thrust"]
    return fig, ax, out


# %%
fig, ax, dev_user = plot_thrust_deviation(surge_df, steady_df, xmax_user, split=False)
print("Maximum closure error:", dev_user["check"].abs().max())

# %%
fig, ax, dev_user_split = plot_thrust_deviation(surge_df, steady_df, xmax_user, split=True)


# %% [markdown]
# ## Local (pointwise) budget fields, x-y planes
#
# Same thrust convention as the bar plots (signs taken from FORCE_GROUPS):
#     thrust = storage + advection + pressure + Reynolds + SGS + Coriolis + residual
# Fields are per unit mass; integrating over the CV (times rho) gives the bars.

# %%
LOCAL_GROUP = {
    "thrust": "thrust",
    "storage": "storage", "storage_time": "storage", "storage_motion": "storage",
    "adv_x": "advection", "adv_y": "advection", "adv_z": "advection",
    "adv_total": "advection",
    "p_net": "pressure",
    "rey_x": "reynolds", "rey_y": "reynolds", "rey_z": "reynolds",
    "rey_total": "reynolds",
    "sgs_x": "sgs", "sgs_y": "sgs", "sgs_z": "sgs", "sgs_total": "sgs",
    "coriolis": "coriolis",
    "residual": "residual",
}


# %%
def local_momentum_budget_fields(vals, x, y, z, u_t, has_storage=True,
                                 storage_key="uStor", sgs_keys=("tau11", "tau12", "tau13"),
                                 Ro=None, latitude=45.0, G_y=0.0):
    """
    Local turbine-frame x-momentum budget fields in the thrust convention.
    Shapes (x, y, z). Also returns "velocity" (u - u_t) and "pbar" unsigned.
    """
    u, v, w = (np.asarray(vals[k]) for k in ("ubar", "vbar", "wbar"))
    p, fx = np.asarray(vals["pbar"]), np.asarray(vals["xAD"])
    # pdx = np.asarray(vals["dpdx"])
    uu, uv, uw = (np.asarray(vals[k]) for k in ("uu", "uv", "uw"))
    t11, t12, t13 = (np.asarray(vals[k]) for k in sgs_keys)
    du_dt = np.asarray(vals[storage_key]) if has_storage else np.zeros_like(u)

    dx = lambda q: np.gradient(q, x, axis=0, edge_order=2)
    dy = lambda q: np.gradient(q, y, axis=1, edge_order=2)
    dz = lambda q: np.gradient(q, z, axis=2, edge_order=2)

    ur = u - u_t

    # ---- Raw LHS/RHS terms (same definitions as x_momentum_cv) ----
    raw = {
        "storage_time": du_dt,
        "storage_motion": u_t * dx(u),
        "adv_x": dx(ur**2), "adv_y": dy(ur * v), "adv_z": dz(ur * w),
        "p_net": -dx(p),
        "rey_x": -dx(uu), "rey_y": -dy(uv), "rey_z": -dz(uw),
        "sgs_x": -dx(t11), "sgs_y": -dy(t12), "sgs_z": -dz(t13),
        "coriolis": (2.0 * np.sin(np.deg2rad(latitude)) / Ro * (v - G_y)
                     if Ro is not None else np.zeros_like(u)),
    }
    raw["storage"] = raw["storage_time"] + raw["storage_motion"]
    raw["adv_total"] = raw["adv_x"] + raw["adv_y"] + raw["adv_z"]
    raw["rey_total"] = raw["rey_x"] + raw["rey_y"] + raw["rey_z"]
    raw["sgs_total"] = raw["sgs_x"] + raw["sgs_y"] + raw["sgs_z"]
    raw["residual"] = (raw["storage"] + raw["adv_total"]
                       - (raw["p_net"] + raw["rey_total"] + raw["sgs_total"]
                          + fx + raw["coriolis"]))
    raw["thrust"] = fx                      # sign -1 below -> thrust density = -f_x

    # ---- Apply thrust-convention signs ----
    out = {k: FORCE_GROUPS[LOCAL_GROUP[k]]["sign"] * q for k, q in raw.items()}
    out["velocity"] = ur
    out["pbar"] = p
    return out

# %%
# BASE_TERMS = ["ubar", "vbar", "wbar", "uu", "uv", "uw", "pbar", "dpdx", "xAD"]

# def _rms(q):
#     return float(np.sqrt(np.nanmean(np.square(np.asarray(q)))))

# def _safe(a, b):
#     return a / max(b, 1e-30)

# def _spec_deriv(q, d, axis):
#     """Spectral derivative along one axis. Only valid on a full periodic domain."""
#     n = q.shape[axis]
#     k = 2.0 * np.pi * np.fft.fftfreq(n, d=d)
#     if n % 2 == 0:
#         k[n // 2] = 0.0
#     shape = [1, 1, 1]
#     shape[axis] = -1
#     return np.real(np.fft.ifft(1j * k.reshape(shape) * np.fft.fft(q, axis=axis), axis=axis))

# def make_derivatives(x, y, z, spectral_xy=False):
#     """x, y: spectral if spectral_xy (full periodic domain only). z: always np.gradient."""
#     if spectral_xy:
#         dx = lambda q: _spec_deriv(q, x[1] - x[0], 0)
#         dy = lambda q: _spec_deriv(q, y[1] - y[0], 1)
#     else:
#         dx = lambda q: np.gradient(q, x, axis=0, edge_order=2)
#         dy = lambda q: np.gradient(q, y, axis=1, edge_order=2)
#     dz = lambda q: np.gradient(q, z, axis=2, edge_order=2)
#     return dx, dy, dz


# def budget_checks(A, u_t, dx, dy, dz, verbose=True):
#     """
#     A: dict of arrays with keys
#        u, v, w, p, uu, uv, uw, t11, t12, t13, fx, cor, S, pdx
#        (S = storage uStor, zeros if steady; cor = Coriolis term, zeros if none;
#         pdx = solver's dpdx field, sign as dumped)
#     Returns dimensionless diagnostics. Ratios are normalized by a common scale.
#     """
#     u, v, w, p = A["u"], A["v"], A["w"], A["p"]
#     uu, uv, uw = A["uu"], A["uv"], A["uw"]
#     t11, t12, t13 = A["t11"], A["t12"], A["t13"]
#     fx, cor, S, pdx = A["fx"], A["cor"], A["S"], A["pdx"]
#     ur = u - u_t

#     # --- discrete divergence of the phase mean ---
#     div = dx(u) + dy(v) + dz(w)

#     # --- right-hand side, identical in ground and turbine frame ---
#     dpdx_np = dx(p)
#     RHS = (-dpdx_np - dx(uu) - dy(uv) - dz(uw)
#            - dx(t11) - dy(t12) - dz(t13) + fx + cor)

#     # --- ground-frame closure (no turbine-frame terms) ---
#     LHS_ground = S + dx(u * u) + dy(v * u) + dz(w * u)
#     R_ground = LHS_ground - RHS

#     # skew-symmetric form: LHS -> LHS - 0.5*u*div
#     R_ground_skew = R_ground - 0.5 * u * div

#     # --- turbine-frame residuals ---
#     store_t = S + u_t * dx(u)
#     R_correct = store_t + dx(ur * u) + dy(v * u) + dz(w * u) - RHS   # flux uses u
#     R_code    = store_t + dx(ur * ur) + dy(ur * v) + dz(ur * w) - RHS  # current code

#     # common scale: largest single-term rms
#     scale = max(_rms(dx(u * u) + dy(v * u) + dz(w * u)), _rms(dpdx_np), _rms(fx), 1e-30)

#     diag = {
#         # 1. Is the phase-mean divergence small relative to its gradients?
#         "div_rel": _safe(_rms(div), _rms(dx(u)) + _rms(dy(v)) + _rms(dz(w))),
#         # 2. Solver dpdx vs derivative of pbar (which sign?)
#         "dpdx_err_same_sign": _safe(_rms(pdx - dpdx_np), _rms(pdx)),
#         "dpdx_err_opp_sign":  _safe(_rms(pdx + dpdx_np), _rms(pdx)),
#         # 3. Bookkeeping, both should be round-off (linearity of the operators)
#         "bookkeeping_correct_vs_ground": _safe(_rms(R_correct - R_ground), scale),
#         "code_minus_correct_plus_udiv":  _safe(_rms((R_code - R_correct) + u_t * div), scale),
#         # 4. Size of the frame-error term relative to the code residual
#         "mass_term_over_R_code": _safe(_rms(u_t * div), _rms(R_code)),
#         # 5. Physics: the decisive numbers
#         "R_code_over_scale":    _safe(_rms(R_code), scale),
#         "R_correct_over_scale": _safe(_rms(R_correct), scale),
#         "R_ground_over_scale":  _safe(_rms(R_ground), scale),
#         "R_ground_skew_over_scale": _safe(_rms(R_ground_skew), scale),
#         "skew_term_over_scale": _safe(_rms(0.5 * u * div), scale),
#         "scale": scale,
#     }

#     if verbose:
#         print("  div_rel (|div|/|grads|)            : %.3e" % diag["div_rel"])
#         print("  dpdx err (same sign / opp sign)    : %.3e / %.3e"
#               % (diag["dpdx_err_same_sign"], diag["dpdx_err_opp_sign"]))
#         print("  bookkeeping (correct vs ground)    : %.3e  [expect ~1e-12]"
#               % diag["bookkeeping_correct_vs_ground"])
#         print("  code-correct + u_t*div             : %.3e  [expect ~1e-12]"
#               % diag["code_minus_correct_plus_udiv"])
#         print("  |u_t div| / |R_code|               : %.3e" % diag["mass_term_over_R_code"])
#         print("  |R_code|/scale                     : %.3e" % diag["R_code_over_scale"])
#         print("  |R_correct|/scale                  : %.3e" % diag["R_correct_over_scale"])
#         print("  |R_ground|/scale  (decisive)       : %.3e" % diag["R_ground_over_scale"])
#         print("  |R_ground_skew|/scale              : %.3e" % diag["R_ground_skew_over_scale"])
#     return diag


# def local_momentum_budget_fields(vals, x, y, z, u_t, has_storage=True,
#                                  storage_key="uStor", sgs_keys=("tau11", "tau12", "tau13"),
#                                  Ro=None, latitude=45.0, G_y=0.0,
#                                  flux_form="correct", spectral_xy=False, verbose=False):
#     """
#     Turbine-frame x-momentum budget fields (thrust convention) plus diagnostics.
#     flux_form="correct": advective flux uses u (ground-frame momentum), with u_r as the flux velocity.
#     flux_form="code":    reproduces the previous (incorrect) flux, for comparison.
#     Returns (out, diag).
#     """
#     a = lambda k: np.asarray(vals[k])
#     u, v, w, p, fx = a("ubar"), a("vbar"), a("wbar"), a("pbar"), a("xAD")
#     uu, uv, uw = a("uu"), a("uv"), a("uw")
#     t11, t12, t13 = (a(k) for k in sgs_keys)
#     pdx = a("dpdx")
#     S = a(storage_key) if has_storage else np.zeros_like(u)
#     cor = (2.0 * np.sin(np.deg2rad(latitude)) / Ro * (v - G_y)
#            if Ro is not None else np.zeros_like(u))

#     dx, dy, dz = make_derivatives(x, y, z, spectral_xy)
#     ur = u - u_t

#     if flux_form == "correct":
#         Fx, Fy, Fz = ur * u, v * u, w * u
#     elif flux_form == "code":
#         Fx, Fy, Fz = ur * ur, ur * v, ur * w
#     else:
#         raise ValueError("flux_form must be 'correct' or 'code'")

#     raw = {
#         "storage_time": S,
#         "storage_motion": u_t * dx(u),
#         "adv_x": dx(Fx), "adv_y": dy(Fy), "adv_z": dz(Fz),
#         "p_net": -dx(p),
#         "rey_x": -dx(uu), "rey_y": -dy(uv), "rey_z": -dz(uw),
#         "sgs_x": -dx(t11), "sgs_y": -dy(t12), "sgs_z": -dz(t13),
#         "coriolis": cor,
#     }
#     raw["storage"] = raw["storage_time"] + raw["storage_motion"]
#     raw["adv_total"] = raw["adv_x"] + raw["adv_y"] + raw["adv_z"]
#     raw["rey_total"] = raw["rey_x"] + raw["rey_y"] + raw["rey_z"]
#     raw["sgs_total"] = raw["sgs_x"] + raw["sgs_y"] + raw["sgs_z"]
#     raw["residual"] = (raw["storage"] + raw["adv_total"]
#                        - (raw["p_net"] + raw["rey_total"] + raw["sgs_total"]
#                           + fx + raw["coriolis"]))
#     raw["thrust"] = fx

#     out = {k: FORCE_GROUPS[LOCAL_GROUP[k]]["sign"] * q for k, q in raw.items()}
#     out["velocity"] = ur
#     out["pbar"] = p

#     diag = budget_checks(
#         dict(u=u, v=v, w=w, p=p, uu=uu, uv=uv, uw=uw, t11=t11, t12=t12, t13=t13,
#              fx=fx, cor=cor, S=S, pdx=pdx),
#         u_t, dx, dy, dz, verbose=verbose)
#     return out, diag


# def run_budget_checks(
#     sim, phases, motion, lims,
#     Ro=None, latitude=45.0, G_y=0.0,
#     storage_key="uStor",
#     sgs_keys=("tau11", "tau12", "tau13"),
#     flux_form="both",
#     spectral_xy=False,
# ):
#     results = {}

#     for phase in phases:
#         xt, ut, _ = phase_motion(motion, phase)
#         has_storage = phase is not None

#         terms = BASE_TERMS + list(sgs_keys)
#         if has_storage:
#             terms.append(storage_key)

#         shift = 0.0 if spectral_xy else xt

#         vals = sim.slice(
#             budget_terms=terms,
#             phase=phase,
#             xlim=tuple(np.asarray(lims["xlim"]) + shift),
#             ylim=lims["ylim"],
#             zlim=lims["zlim"],
#         )

#         x = np.asarray(vals["x"])
#         y = np.asarray(vals["y"])
#         z = np.asarray(vals["z"])

#         a = lambda k: np.asarray(vals[k])

#         u, v, w = a("ubar"), a("vbar"), a("wbar")
#         p = a("pbar")
#         uu, uv, uw = a("uu"), a("uv"), a("uw")
#         t11, t12, t13 = (a(k) for k in sgs_keys)
#         fx = a("xAD")
#         pdx = a("dpdx")

#         S = a(storage_key) if has_storage else np.zeros_like(u)

#         cor = (
#             2.0 * np.sin(np.deg2rad(latitude)) / Ro * (v - G_y)
#             if Ro is not None else 0.0
#         )

#         dx, dy, dz = make_derivatives(x, y, z, spectral_xy)

#         print(f"phase={'steady' if phase is None else f'{phase:.2f}'}")

#         diag = budget_checks(
#             dict(
#                 u=u, v=v, w=w, p=p,
#                 uu=uu, uv=uv, uw=uw,
#                 t11=t11, t12=t12, t13=t13,
#                 fx=fx, cor=cor, S=S, pdx=pdx,
#             ),
#             ut, dx, dy, dz,
#             verbose=True,
#         )

#         results[phase] = diag

#         # Release references before loading the next phase
#         del vals, u, v, w, p, uu, uv, uw
#         del t11, t12, t13, fx, pdx, S, cor
#         del dx, dy, dz

#         # Clear padeopsIO's loaded budget arrays
#         sim.clear_budgets()

#     return results

# %%
# lims = dict(xlim=(2, 12), ylim=(-2.5, 2.5), zlim=(-2.5, 2.5))

# %%
# import gc

# # A. Pointwise diagnostics (both flux formulations)
# res = run_budget_checks(
#     surge_sim,
#     phases,
#     motion,
#     lims,
# )

# gc.collect()

# # B. Full-domain spectral diagnostics
# # Run separately, initially for one phase
# res_spec_one = run_budget_checks(
#     surge_sim,
#     [phases[0]],
#     motion,
#     FULL,
#     spectral_xy=True,
# )

# gc.collect()

# # C. Local field plots
# # Only calculate the phases and terms needed for each figure.

# %%
LOCAL_TITLES = {
    "velocity": "Streamwise velocity", "pbar": "Pressure",
    "thrust": "Thrust density",
    "storage": "Storage", "storage_time": "Eulerian storage",
    "storage_motion": "Coordinate motion",
    "adv_x": "Mean advection x", "adv_y": "Mean advection y",
    "adv_z": "Mean advection z", "adv_total": "Mean advection",
    "p_net": "Pressure force",
    "rey_x": "Reynolds stress x", "rey_y": "Reynolds stress y",
    "rey_z": "Reynolds stress z", "rey_total": "Reynolds stress",
    "sgs_x": "SGS stress x", "sgs_y": "SGS stress y",
    "sgs_z": "SGS stress z", "sgs_total": "SGS stress",
    "coriolis": "Coriolis force",
    "residual": "Residual (LHS − RHS)",
}

LOCAL_CBAR = {
    "velocity": r"$(\bar{u}-U_h)/U_h$ [-]", "pbar": r"$\bar{p}$",
    "thrust": r"$-f_x$",
    "storage": r"$-(\partial_t\bar{u}+u_t\partial_x\bar{u})$",
    "storage_time": r"$-\partial_t\bar{u}$",
    "storage_motion": r"$-u_t\partial_x\bar{u}$",
    "adv_x": r"$-\partial_x(u_r^2)$", "adv_y": r"$-\partial_y(u_r\bar{v})$",
    "adv_z": r"$-\partial_z(u_r\bar{w})$",
    "adv_total": r"$-\nabla\cdot(u_r\bar{\mathbf{u}})$",
    "p_net": r"$-\partial_x\bar{p}$",
    "rey_x": r"$-\partial_x\overline{u'u'}$", "rey_y": r"$-\partial_y\overline{u'v'}$",
    "rey_z": r"$-\partial_z\overline{u'w'}$",
    "rey_total": r"$-\nabla\cdot\overline{u'\mathbf{u}'}$",
    "sgs_x": r"$-\partial_x\tau_{11}$", "sgs_y": r"$-\partial_y\tau_{12}$",
    "sgs_z": r"$-\partial_z\tau_{13}$",
    "sgs_total": r"$-\nabla\cdot\boldsymbol{\tau}_{1j}$",
    "coriolis": r"$\hat f(\bar v - G_y)$",
    "residual": "LHS − RHS",
}


def plot_phase_streamwise(sim, phases, motion, *, lims, key="storage",
                          color_limits=None, z_value=0, D=1, U_h=1,
                          color_mode="deficit", cmap="RdBu_r", nlevels=31,
                          show_quiver=True, quiver_stride=8, quiver_scale=0.05,
                          quiver_width=0.003, vector_min=0.01,
                          storage_key="uStor", sgs_keys=("tau11", "tau12", "tau13"),
                          Ro=None, latitude=45.0, G_y=0.0, figsize=None):
    """
    Phase-conditioned x-y fields (turbine frame, thrust convention) at the
    z plane nearest z_value.

    phases : iterable; use [None] for a steady simulation.
    key    : str or list of keys in LOCAL_TITLES.
    color_limits :
        tuple    -> same limits for every term and phase
        "shared" -> automatic symmetric limits shared by all terms and phases
        dict     -> per-key limits (missing keys -> automatic)
        None     -> automatic symmetric limits per term (shared across phases)
    """
    single_key = isinstance(key, str)
    keys = [key] if single_key else list(key)
    unknown = [k for k in keys if k not in LOCAL_TITLES]
    if unknown:
        raise KeyError(f"Unknown key(s) {unknown}. Options: {list(LOCAL_TITLES)}")

    base_terms = ["ubar", "vbar", "wbar", "uu", "uv", "uw", "pbar", "xAD", *sgs_keys]

    # ---- Extract once per phase ----
    phase_data = []
    for phase in phases:
        xt, ut, _ = phase_motion(motion, phase)
        has_storage = phase is not None
        vals = sim.slice(
            budget_terms=base_terms + ([storage_key] if has_storage else []),
            phase=phase,
            xlim=tuple(np.asarray(lims["xlim"]) + xt),
            ylim=lims["ylim"], zlim=lims["zlim"],
        )
        x_ground = np.asarray(vals["x"])
        y, z = np.asarray(vals["y"]), np.asarray(vals["z"])

        fields, _diag = local_momentum_budget_fields(
            vals, x_ground, y, z, ut, has_storage=has_storage,
            storage_key=storage_key, sgs_keys=sgs_keys,
            Ro=Ro, latitude=latitude, G_y=G_y
        )

        if color_mode == "deficit":
            fields["velocity"] = (fields["velocity"] - (U_h - ut)) / U_h
        elif color_mode == "normalized":
            fields["velocity"] = fields["velocity"] / U_h
        elif color_mode != "raw":
            raise ValueError("color_mode must be 'deficit', 'normalized', or 'raw'.")

        iz = np.argmin(np.abs(z - z_value))
        phase_data.append({
            "phase": phase,
            "x": (x_ground - xt).copy(),
            "y": y.copy(),
            "z": z[iz],
            "fields": {k: fields[k][:, :, iz].copy() for k in keys},
            "u": fields["velocity"][:, :, iz].copy(),
            "v": np.asarray(vals["vbar"])[:, :, iz].copy(),
        })
        del vals, fields

    def auto_clim(ks):
        vmax = max(np.nanmax(np.abs(d["fields"][k])) for d in phase_data for k in ks)
        vmax = max(vmax, 1e-12)
        return (-vmax, vmax)

    shared = (auto_clim(keys)
              if isinstance(color_limits, str) and color_limits == "shared" else None)

    ncols = 2 if len(phases) > 1 else 1
    nrows = int(np.ceil(len(phases) / ncols))
    figsize = figsize or (5 * ncols, 2.8 * nrows + 0.8)
    figures = {}

    for k in keys:
        if shared is not None:
            clim = shared
        elif isinstance(color_limits, dict):
            clim = color_limits.get(k) or auto_clim([k])
        elif color_limits is None:
            clim = auto_clim([k])
        else:
            clim = tuple(color_limits)
        levels = np.linspace(clim[0], clim[1], nlevels)

        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True, sharey=True,
                                 squeeze=False, constrained_layout=True, dpi=300)
        axes_flat = axes.ravel()
        stride = max(1, int(quiver_stride))
        contour = None

        for i, d in enumerate(phase_data):
            ax = axes_flat[i]
            X, Y = np.meshgrid(d["x"] / D, d["y"] / D, indexing="ij")
            contour = ax.contourf(X, Y, d["fields"][k], levels=levels,
                                  cmap=cmap, extend="both")

            if k == "velocity" and show_quiver:
                Xs, Ys = X[::stride, ::stride], Y[::stride, ::stride]
                Us = d["u"][::stride, ::stride] / U_h
                Vs = d["v"][::stride, ::stride] / U_h
                ok = np.isfinite(Us) & np.isfinite(Vs) & (np.hypot(Us, Vs) >= vector_min)
                if np.any(ok):
                    ax.quiver(Xs[ok], Ys[ok], Us[ok], Vs[ok], color="k", angles="xy",
                              scale_units="xy", scale=quiver_scale, pivot="mid",
                              units="width", width=quiver_width, headwidth=3.5,
                              headlength=4.0, headaxislength=3.5, minlength=0,
                              minshaft=1.0)

            ax.set_title("Steady" if d["phase"] is None
                         else rf"$\phi = {float(d['phase']):.1f}$")
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlim(lims["xlim"][0] / D, lims["xlim"][1] / D)
            ax.set_ylim(lims["ylim"][0] / D, lims["ylim"][1] / D)
            if i // ncols == nrows - 1:
                ax.set_xlabel(r"$x/D$ [-]")
            if i % ncols == 0:
                ax.set_ylabel(r"$y/D$ [-]")

        for ax in axes_flat[len(phases):]:
            ax.set_visible(False)

        fig.colorbar(contour, ax=axes_flat[:len(phases)].tolist(), orientation="vertical",
                     pad=0.02, shrink=0.9, label=LOCAL_CBAR[k])
        fig.suptitle(f"{LOCAL_TITLES[k]} (turbine frame, thrust convention)\n"
                     rf"Phase-conditioned fields at $z/D = {phase_data[0]['z'] / D:.3f}$",
                     fontsize=14)
        figures[k] = (fig, axes)

    return figures[key] if single_key else figures


# %%
lims = dict(xlim=(-10, 20), ylim=(-5, 5), zlim=(-5, 5))
cmap="RdBu_r"
xt, ut, _ = phase_motion(motion, 0.5)

# %%
steady = False

# %%
if steady:
    vals = steady_sim.slice(
        budget_terms=["pbar"],
        xlim=tuple(np.asarray(lims["xlim"]) + xt),
        ylim=lims["ylim"], zlim=lims["zlim"],
    )
    xt, ut = 0, 0
else:
    vals = surge_sim.slice(
        budget_terms=["pbar"],
        phase=0.5,
        xlim=tuple(np.asarray(lims["xlim"]) + xt),
        ylim=lims["ylim"], zlim=lims["zlim"],
    )
x, y, z = np.asarray(vals["x"]), np.asarray(vals["y"]), np.asarray(vals["z"])

# %%
from matplotlib.colors import TwoSlopeNorm

fig, ax = plt.subplots()
X, Y = np.meshgrid(x, y, indexing="ij")

iz = np.argmin(np.abs(z - 0.0))
pbar = vals["pbar"][:, :, iz]

levels = np.linspace(-0.4, 0.4, 101)
norm = TwoSlopeNorm(vmin=-0.4, vcenter=0.0, vmax=0.4)

c = ax.contourf(
    X, Y, pbar,
    levels=levels,
    cmap="seismic",
    norm=norm,
    extend="both",
)

fig.colorbar(c, ax=ax)

# %%
# sgs_keys=("tau11", "tau12", "tau13")
# base_terms = ["ubar", "vbar", "wbar", "uu", "uv", 'vv', 'vw', "uw", 'ww', "pbar", "xAD", *sgs_keys]
# lims = dict(xlim=(-10, 20), ylim=(-2.5, 2.5), zlim=(-2.5, 2.5))
# cmap="RdBu_r"

# xt, ut, _ = phase_motion(motion, 0.5)

# vals = surge_sim.slice(
#     budget_terms=base_terms + (["uStor", "dpdx"] ),
#     phase=0.5,
#     xlim=tuple(np.asarray(lims["xlim"]) + xt),
#     ylim=lims["ylim"], zlim=lims["zlim"],
# )
# x_ground = np.asarray(vals["x"])
# y, z = np.asarray(vals["y"]), np.asarray(vals["z"])

# fields, dpdx, div = local_momentum_budget_fields(
#     vals, x_ground, y, z, ut, has_storage=True,
#     storage_key="uStor", sgs_keys=sgs_keys
# )

# dp = dpdx - fields["p_net"]
# iz = np.argmin(np.abs(z - 0.0))
# dp_vals = dp[:, :, iz]

# fig, ax = plt.subplots()
# X, Y = np.meshgrid(vals["x"], vals["y"], indexing="ij")
# c = ax.contourf(X, Y, dp_vals, cmap=cmap, extend="both")
# fig.colorbar(c)

# %%
budget_keys = ["thrust", "storage", "adv_total", "p_net", "rey_total", "sgs_total", "residual"]
lims = dict(xlim=(-10, 20), ylim=(-2.5, 2.5), zlim=(-2.5, 2.5))
clim = (-0.5, 0.5)      # same scale for every term, surge and steady

surge_figs = plot_phase_streamwise(surge_sim, phases, motion, lims=lims, key=budget_keys,
                                   color_limits=clim, D=D, U_h=UInf, color_mode="raw")

# %%
# steady_figs = plot_phase_streamwise(steady_sim, [None], motion, lims=lims, key=budget_keys,
#                                     color_limits=clim, D=D, U_h=UInf, color_mode="raw")
