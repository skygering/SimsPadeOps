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
import numpy as np
import pandas as pd
import os
import lib.analysis_utils as au
import lib.quick_metadata_plots as mplts
import padeopsIO as pio
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from UnifiedMomentumModel.Momentum import UnifiedMomentum
from matplotlib.lines import Line2D
from pathlib import Path
from matplotlib.patches import Rectangle

# %%
surge_run_id = 0
Ct_prime = 2
f = 0.5
Av = 0.3
D = 1
R = D / 2
A = np.pi * R**2
rho = 1
UInf = 1

# %%
sim_folder =  os.path.join(au.DATA_PATH, "F_0042_SU_Files/")
surge_run_folder = au.get_run_folder(sim_folder, surge_run_id)
surge_sim = pio.BudgetIO(surge_run_folder, padeops=True, runid=surge_run_id, normalize_origin="turbine")
surge_data = pd.DataFrame(au.load_simulation_timeseries(surge_run_folder, "000" + str(surge_run_id), f, spinup_time=75))

# %%
tidx_list = surge_sim.unique_tidx()
tidx_list = tidx_list[tidx_list >= 15000]
surge_data = surge_data[surge_data["TIDX"].isin(tidx_list)]

# %%
vmin, vmax =-0.5, 2.5
field = "u"
xlim = [-3, 15]
ylim =  [-3, 3]
zlim = 0
colormap = "bwr"
dpi = 300
rotor_width=0.1
rotor_height=1.0

# %%
ground_frame = True

# %%
if ground_frame:
    save_folder = os.path.join(surge_run_folder,  "u_plots_ground")
else:
    save_folder = os.path.join(surge_run_folder,  "u_plots_turb")
Path(save_folder).mkdir(parents=True, exist_ok=True)

for (i, tidx) in enumerate(tidx_list):
    rotor_x = surge_data.iloc[i]["DeltaX"]
    rotor_u = surge_data.iloc[i]["UTurb"]
    ds = surge_sim.slice(field_terms=["u"], xlim = xlim, ylim = ylim, zlim = zlim, tidx = tidx)
    if not ground_frame:
        ds["u"] = ds["u"] - rotor_u
    fig, ax = plt.subplots(dpi = dpi)
    ds["u"].imshow(ax = ax, cmap = colormap, vmin = vmin, vmax = vmax)
    if ground_frame:
        rotor_loc = (rotor_x - rotor_width / 2, -rotor_height / 2)
    else:
        rotor_loc = (- rotor_width / 2, -rotor_height / 2)

    rotor = Rectangle(
        rotor_loc, rotor_width, rotor_height,
        facecolor="black", edgecolor="black", zorder=10,
    )
    ax.add_patch(rotor)
    plt.savefig(os.path.join(save_folder, 'u_' + str(tidx) + '.png'))

# %%
if ground_frame:    
    mplts.film_instantaneous_field(save_folder, fps = 10, video_name = "ground_frame_u.mp4")
else:
    mplts.film_instantaneous_field(save_folder, fps = 10, video_name = "turb_frame_u.mp4")

# %%
phi05 = surge_data[np.isclose(surge_data["Phase"], 0.5, atol = 0.05)][:-1]

# %%
phi05_tidx = phi05["TIDX"].values

ufield = None

for i, tidx in enumerate(phi05_tidx):
    rotor_u = phi05.iloc[i]["UTurb"]

    ds = surge_sim.slice(
        field_terms=["u"],
        xlim=xlim,
        ylim=ylim,
        zlim=zlim,
        tidx=tidx
    )

    # Preserve the original DataArray and its metadata
    u = ds["u"].copy()

    if not ground_frame:
        u.values -= rotor_u

    if ufield is None:
        ufield = u.copy()
        ufield.values = u.values.copy()
    else:
        ufield.values += u.values

# Average
ufield.values /= len(phi05_tidx)

# %%
fig, ax = plt.subplots(dpi=dpi)

ufield.imshow(
    ax=ax,
    cmap=colormap,
    vmin=vmin,
    vmax=vmax
)

if ground_frame:
    rotor_x = phi05["xturb"].mean()
else:
    rotor_x = 0.0

rotor_loc = (
    rotor_x - rotor_width / 2,
    -rotor_height / 2
)

rotor = Rectangle(
    rotor_loc,
    rotor_width,
    rotor_height,
    facecolor="black",
    edgecolor="black",
    zorder=10,
)

ax.add_patch(rotor)

plt.savefig(os.path.join(save_folder, "u_phi05.png"))
plt.close()
