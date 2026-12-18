import itertools
import jinja_sim_utils as ju
from pathlib import Path
import pandas as pd
import numpy as np

sim_template = ju.TEMPLATE_PATH.joinpath("sim_template.jinja")
turb_template = ju.TEMPLATE_PATH.joinpath("turb_template.jinja")
run_template = ju.TEMPLATE_PATH.joinpath("run_template.jinja")
default_inputs = ju.DEFAULTS_PATH.joinpath("floating_defaults.json")
df = pd.read_csv("/scratch/10264/sgering/SimsPadeOps/simulations/F_0029_SU.csv")

# (Optional) re-assign your series after filtering/remapping
nx, ny, nz = df["nx"][0], df["ny"][0], df["nz"][0]
Lx, Ly, Lz = df["Lx"][0], df["Ly"][0], df["Lz"][0]
dx, dy, dz = Lx/nx, Ly/ny, Lz/nz
print(dx,dy,dz)
h = np.sqrt(dx**2 + dy**2 +dz**2)
dt = df["dt"][0]
filterWidth, useCorrection = df["filterWidth"][0], df["useCorrection"][0]

curr_script_name = Path(__file__).with_suffix('').name
single_inputs = dict(
    sim = dict(
        # always need to provide the filepaths (no defaults)
        inputdir = ju.DATA_PATH + curr_script_name + "_Files",
        outputdir = ju.DATA_PATH + curr_script_name + "_Files",
        # if not provided, default_inputs will be used
        CFL = -1,
        do_time_budgets = False,
        do_multi_phase_budgets = False,
        t_dataDump = 100,
        nx = nx,
        ny = ny,
        nz = nz,
        Lx = Lx,
        Ly = Ly,
        Lz = Lz,
    ),
    turb = dict(  # can only provide one turbine right now - update when needed
        # if not provided, default_inputs will be used
        yLoc = Ly / 2,
        zLoc = Lz / 2,
        pitch_amplitude = 0,
    ),
    run = dict(
        # always need to provide the filepaths (no defaults)
        problem_dir = "turbines",
        problem_name = "AD_coriolis_shear",
        job_name = "finalSurge",
        # if not provided, default_inputs will be used
        build_folder = "build_opti_phase",
        queue = "spr",
    )
)

# CT', A, (f,  dt, tstop, n_hrs, filderWidth, useCorrection)
f1 = [1.0, 2.0, 3.0]
ctp1 = itertools.product([1.0], [0.05, 0.1], itertools.zip_longest(f1, [1/(f*100) if f > 2 else 0.005 for f in f1], [75 + 10/f for f in f1], [12, 12, 16]), [filterWidth], [True])

f2_33 = [7.2, 8]           
ctp2_33 = itertools.product([2.33], [0.05, 0.1, 0.2], itertools.zip_longest(f2_33, [1/(f*100) if f > 2 else 0.005 for f in f2_33], [75 + 10/f for f in f2_33], [32, 32]), [0.29 * h], [False])

f2_33_correct = [8]    
ctp2_33_correct = itertools.product([2.33], [0.1, 0.2], itertools.zip_longest(f2_33_correct, [1/(f*100) if f > 2 else 0.005 for f in f2_33_correct], [75 + 10/f for f in f2_33_correct], [32]), [filterWidth], [True])

stationary = itertools.zip_longest([1.0, 2.33], [0.0, 0.0], [0.0, 0.0], [0.005, 0.005], [100, 100], [18, 18], [filterWidth, 0.29 * h], [True, False])
          
ctp2_33_addA = itertools.product([2.33], [0.3], itertools.zip_longest(f2_33, [1/(f*100) if f > 2 else 0.005 for f in f2_33], [75 + 10/f for f in f2_33], [18, 18]), [0.29 * h], [False])

varied_inputs =  itertools.chain.from_iterable([ctp1, ctp2_33, ctp2_33_correct, stationary, ctp2_33_addA])
varied_header = ["cT", "surge_amplitude", "surge_freq", "dt", "tstop", "n_hrs", "filterWidth", "useCorrection"]

# for v in varied_inputs: 
#     print(v)                                   

# # # write needed simulation files
ju.write_padeops_suite(single_inputs, varied_inputs, varied_header = varied_header, default_input = default_inputs,
    sim_template = sim_template, run_template = run_template, turb_template = turb_template, node_cap = 8)