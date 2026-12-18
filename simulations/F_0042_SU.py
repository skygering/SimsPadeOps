import itertools
import jinja_sim_utils as ju
from pathlib import Path
import pandas as pd
import numpy as np

# this set of simulations is to run a phase-budget on 2-3 different cases for surge (as defined in F_0029)

sim_template = ju.TEMPLATE_PATH.joinpath("sim_template.jinja")
turb_template = ju.TEMPLATE_PATH.joinpath("turb_template.jinja")
run_template = ju.TEMPLATE_PATH.joinpath("run_template.jinja")
default_inputs = ju.DEFAULTS_PATH.joinpath("floating_defaults.json")

df = pd.read_csv("/scratch/10264/sgering/SimsPadeOps/simulations/F_0029_SU.csv")
n = 1.5
nx, ny, nz = 256 * n, 256, 256
Lx, Ly, Lz = 30, 10, 10
dx, dy, dz = Lx/nx, Ly/ny, Lz/nz
h = np.sqrt(dx**2 + dy**2 +dz**2)
dt = np.unique(df["dt"])[0]
filterWidth = 3 * h / 2

# file name based on current script name
curr_script_name = Path(__file__).with_suffix('').name
single_inputs = dict(
    sim = dict(
        # always need to provide the filepaths (no defaults)
        inputdir = ju.DATA_PATH + curr_script_name + "_Files",
        outputdir = ju.DATA_PATH + curr_script_name + "_Files",
        # if not provided, default_inputs will be used
        nx = nx,
        ny = ny,
        nz = nz,
        Lx = Lx,
        Ly = Ly,
        Lz = Lz,
        time_budgetType = 1,
        phase_tol = 0.05,
        t_dataDump = 1000, # how often insantanous data is dumped
        tidx_dump_time_budget = 10000, # how often budget is dumped
        do_time_budgets = True,
        time_budget_start = 75,
        phases = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        tstop = 475,
        CFL = -1,
        dt = dt,
    ),
    turb = dict(  # can only provide one turbine right now - update when needed
        # if not provided, default_inputs will be used
        xLoc = 10,
        yLoc = Ly / 2,
        zLoc = Lz / 2,
        pitch_amplitude = 0,
        cT = 2.00,
        useCorrection = True,
        filterWidth = filterWidth,
    ),
    run = dict(
        # always need to provide the filepaths (no defaults)
        problem_dir = "turbines",
        problem_name = "AD_coriolis_shear",
        job_name = "phase_budgets",
        # if not provided, default_inputs will be used
        build_folder = "build_opti_phase",
        queue = "spr",
        n_hrs = 24,
    )
)

# sa = 0.3 with sf = 0.25, 0.5, 1.0, 2.0
# sf = 1.0, sa = 0.1, 0.2, 0.3

sa = [0.3, 0.3, 0.3, 0.1, 0.2, 0.3, 0.0]
sf = [0.25, 0.5, 2.0, 1.0, 1.0, 1.0, 0.0]
do_multi_phase_budgets = [True] * 6 + [False]

# TODO lets add in one that tests the use of the filter and if that changes the physics

varied_inputs = itertools.zip_longest(sa, sf, do_multi_phase_budgets)
varied_header = ["surge_amplitude", "surge_freq", "do_multi_phase_budgets"]

# for v in varied_inputs: 
#     print(v)                                   

# # write needed simulation files
ju.write_padeops_suite(single_inputs, varied_inputs, varied_header = varied_header, default_input = default_inputs,
    sim_template = sim_template, run_template = run_template, turb_template = turb_template, node_cap = 12)

