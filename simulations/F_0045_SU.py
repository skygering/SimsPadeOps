import itertools
import jinja_sim_utils as ju
from pathlib import Path
import pandas as pd
import numpy as np

# This set of simulations tests the sensitivity of ADM induction
# to filter width and disk velocity correction for different
# surge amplitudes and frequencies.
# Only turbine quantities are of interest; time budgets are disabled.

sim_template = ju.TEMPLATE_PATH.joinpath("sim_template.jinja")
turb_template = ju.TEMPLATE_PATH.joinpath("turb_template.jinja")
run_template = ju.TEMPLATE_PATH.joinpath("run_template.jinja")
default_inputs = ju.DEFAULTS_PATH.joinpath("floating_defaults.json")

df = pd.read_csv("/scratch/10264/sgering/SimsPadeOps/simulations/F_0029_SU.csv")

# Fixed domain and grid resolution
Lx, Ly, Lz = 20, 10, 10
nx, ny, nz = 256, 256, 256

dx, dy, dz = Lx / nx, Ly / ny, Lz / nz
h = np.sqrt(dx**2 + dy**2 + dz**2)

dt = np.unique(df["dt"])[0]

# ADM filter widths and disk velocity correction
filter_widths = [
    (3 * h / 2, True),   # Largest filter, correction on
    (3 * h / 2, False),  # Largest filter, correction off
    (h, False),
    (2 * h / 3, False),
    (h / 3, False),      # Smallest filter, correction off
]

# Surge conditions
surge_cases = [
    (0.3, 2.0),
    (0.3, 0.2),
    (0.1, 2.0),
    (0.1, 0.2),
]

# File name based on current script name
curr_script_name = Path(__file__).with_suffix('').name

single_inputs = dict(
    sim=dict(
        # always need to provide the filepaths (no defaults)
        inputdir=ju.DATA_PATH + curr_script_name + "_Files",
        outputdir=ju.DATA_PATH + curr_script_name + "_Files",

        # Domain and grid
        nx=nx,
        ny=ny,
        nz=nz,
        Lx=Lx,
        Ly=Ly,
        Lz=Lz,

        time_budgetType=1,
        phase_tol=0.05,
        t_dataDump=1000,
        tidx_dump_time_budget=10000,
        do_time_budgets=False,
        do_multi_phase_budgets=False,
        time_budget_start=75,
        phases=[0.0, 0.1, 0.2, 0.3, 0.4,
                0.5, 0.6, 0.7, 0.8, 0.9],
        tstop=475,
        CFL=-1,
        dt=dt,
    ),
    turb=dict(
        # Turbine location
        xLoc=5,
        yLoc=Ly / 2,
        zLoc=Lz / 2,

        pitch_amplitude=0,
        surge_amplitude=0.3,
        surge_freq=2.0,
        cT=2.00,

        useCorrection=True,
        filterWidth=3 * h / 2,
    ),
    run=dict(
        # always need to provide the filepaths (no defaults)
        problem_dir="turbines",
        problem_name="AD_coriolis_shear",
        job_name="filter_sensitivity",
        build_folder="build_opti_phase",
        queue="spr",
        n_hrs=24,
    )
)

# Generate all filter-width and surge combinations
varied_inputs = []

for sa, sf in surge_cases:
    for filterWidth, useCorrection in filter_widths:
        varied_inputs.append((
            sa,
            sf,
            filterWidth,
            useCorrection,
        ))

varied_header = [
    "surge_amplitude",
    "surge_freq",
    "filterWidth",
    "useCorrection",
]

# Preview simulation configurations
case_df = pd.DataFrame(
    varied_inputs,
    columns=varied_header,
)

print(case_df.to_string(index=False))

# Write needed simulation files
ju.write_padeops_suite(
    single_inputs,
    varied_inputs,
    varied_header=varied_header,
    default_input=default_inputs,
    sim_template=sim_template,
    run_template=run_template,
    turb_template=turb_template,
    node_cap=12,
)