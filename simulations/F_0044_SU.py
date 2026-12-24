import jinja_sim_utils as ju
from pathlib import Path
import pandas as pd
import numpy as np

# Domain-size sensitivity study for surge phase budgets

sim_template = ju.TEMPLATE_PATH.joinpath("sim_template.jinja")
turb_template = ju.TEMPLATE_PATH.joinpath("turb_template.jinja")
run_template = ju.TEMPLATE_PATH.joinpath("run_template.jinja")
default_inputs = ju.DEFAULTS_PATH.joinpath("floating_defaults.json")

df = pd.read_csv("/scratch/10264/sgering/SimsPadeOps/simulations/F_0029_SU.csv")

# Maintain constant grid spacing across all cases
dx, dy, dz = 30 / 384, 10 / 256, 10 / 256
h = np.sqrt(dx**2 + dy**2 + dz**2)
dt = np.unique(df["dt"])[0]
filterWidth = 3 * h / 2

# File name based on current script name
curr_script_name = Path(__file__).with_suffix('').name

single_inputs = dict(
    sim=dict(
        inputdir=ju.DATA_PATH + curr_script_name + "_Files",
        outputdir=ju.DATA_PATH + curr_script_name + "_Files",
        time_budgetType=1,
        phase_tol=0.05,
        t_dataDump=1000,
        tidx_dump_time_budget=10000,
        do_time_budgets=True,
        do_multi_phase_budgets=True,
        phases=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        CFL=-1,
        dt=dt,
    ),
    turb=dict(
        pitch_amplitude=0,
        surge_amplitude=0.3,
        surge_freq=1.0,
        cT=2.00,
        useCorrection=True,
        filterWidth=filterWidth,
    ),
    run=dict(
        problem_dir="turbines",
        problem_name="AD_coriolis_shear",
        job_name="phase_budgets",
        build_folder="build_opti_phase",
        queue="spr",
        n_hrs=24,
    )
)

# (upstream distance, downstream distance, transverse domain size)
# Downstream distance includes the 5D fringe region
cases = [
    # Baseline
    (10, 20, 10),

    # Downstream sensitivity
    (10, 25, 10),
    (10, 30, 10),
    (10, 35, 10),

    # Upstream sensitivity
    (7.5, 30, 10),
    (5,   30, 10),
    (2.5, 30, 10),

    # Transverse sensitivity
    (10, 30, 12.5),
    (10, 30, 15),

    # Potential production domain
    (5, 30, 12.5),
]

varied_header = [
    "Lx", "Ly", "Lz",
    "nx", "ny", "nz",
    "xLoc", "yLoc", "zLoc",
    "time_budget_start", "tstop",
]

varied_inputs = []

for L_up, L_down, L_trans in cases:

    Lx = L_up + L_down
    Ly = Lz = L_trans

    nx = int(round(Lx / dx))
    ny = int(round(Ly / dy))
    nz = int(round(Lz / dz))

    xLoc = L_up
    yLoc = Ly / 2
    zLoc = Lz / 2

    # Maintain the original number of spinup flow-through times
    time_budget_start = int(np.ceil(75 * Lx / 30))
    tstop = time_budget_start + 400

    varied_inputs.append((
        Lx, Ly, Lz,
        nx, ny, nz,
        xLoc, yLoc, zLoc,
        time_budget_start, tstop,
    ))

# Preview simulation configurations
print(pd.DataFrame(varied_inputs, columns=varied_header))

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