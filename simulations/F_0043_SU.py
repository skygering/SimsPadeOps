
import jinja_sim_utils as ju
from pathlib import Path
import pandas as pd

# ============================================================
# Templates and defaults
# ============================================================

sim_template = ju.TEMPLATE_PATH.joinpath("sim_template.jinja")
turb_template = ju.TEMPLATE_PATH.joinpath("turb_template.jinja")
run_template = ju.TEMPLATE_PATH.joinpath("run_template.jinja")
default_inputs = ju.DEFAULTS_PATH.joinpath("floating_defaults.json")

curr_script_name = Path(__file__).with_suffix("").name

# ============================================================
# Physical/numerical setup
# ============================================================

df = pd.read_csv(
    "/scratch/10264/sgering/SimsPadeOps/simulations/F_0029_SU.csv"
)

# Keep the original timestep!
dt = float(df["dt"].iloc[0])

nx, ny, nz = 256, 256, 256

Lx, Ly, Lz = 20, 10, 10

dx, dy, dz = Lx/nx, Ly/ny, Lz/nz
h = (dx**2 + dy**2 + dz**2)**0.5
filterWidth = 3 * h / 2

# ============================================================
# Turbine motion
# ============================================================

SURGE_AMPLITUDE = 0.2
SURGE_FREQ = 0.5

PERIOD = 1.0 / SURGE_FREQ  # 2 simulation-time units

# Restart at t = 3.5, corresponding to phase = 0.75
RESTART_TIME_TARGET = 3.5

# Continue for four complete periods after restart
RESTART_CONTINUATION_TIME_TARGET = 4 * PERIOD  # 8.0

# Independent regular-budget test duration
BUDGET_TEST_TIME_TARGET = RESTART_TIME_TARGET + RESTART_CONTINUATION_TIME_TARGET

# ============================================================
# Convert physical times to timestep indices
# ============================================================

N_SOURCE_STEPS = int(round(RESTART_TIME_TARGET / dt))
N_RESTART_STEPS = int(round(RESTART_CONTINUATION_TIME_TARGET / dt))
N_BUDGET_STEPS = int(round(BUDGET_TEST_TIME_TARGET / dt))

# Actual times aligned with the numerical timestep
RESTART_TIME = N_SOURCE_STEPS * dt
RESTART_CONTINUATION_TIME = N_RESTART_STEPS * dt
BUDGET_TEST_TIME = N_BUDGET_STEPS * dt

RESTART_TID = N_SOURCE_STEPS
SOURCE_RID = 0

FINAL_TIME = RESTART_TIME + RESTART_CONTINUATION_TIME

# Use exact timestep-aligned stop times
TSTOP_SOURCE = RESTART_TIME
TSTOP_RESTART = FINAL_TIME
TSTOP_BUDGET = BUDGET_TEST_TIME

# Budget output interval: approximately once per turbine period
TID_BUDGET_DUMP = max(1, int(round(PERIOD / dt)))

# ============================================================
# Verify test configuration
# ============================================================

assert RESTART_TIME < 20.0
assert RESTART_CONTINUATION_TIME < 20.0
assert BUDGET_TEST_TIME < 20.0
assert FINAL_TIME < 20.0

RESTART_PHASE = (SURGE_FREQ * RESTART_TIME) % 1.0
FINAL_PHASE = (SURGE_FREQ * FINAL_TIME) % 1.0

print("========== RESTART TEST CONFIGURATION ==========")
print(f"dt:                       {dt}")
print(f"Surge frequency:          {SURGE_FREQ}")
print(f"Period:                   {PERIOD}")
print()
print(f"Source timesteps:         {N_SOURCE_STEPS}")
print(f"Source duration:          {RESTART_TIME}")
print(f"Restart checkpoint:       {RESTART_TID}")
print(f"Expected restart phase:   {RESTART_PHASE}")
print()
print(f"Restart timesteps:        {N_RESTART_STEPS}")
print(f"Restart duration:         {RESTART_CONTINUATION_TIME}")
print(f"Periods after restart:    {RESTART_CONTINUATION_TIME / PERIOD}")
print(f"Final simulation time:    {FINAL_TIME}")
print(f"Expected final phase:     {FINAL_PHASE}")
print()
print(f"Budget test duration:     {BUDGET_TEST_TIME}")
print(f"Budget dump interval:     {TID_BUDGET_DUMP} timesteps")
print("================================================")

# ============================================================
# Shared input/output directory
# ============================================================

files_dir = str(
    Path(ju.DATA_PATH) / (curr_script_name + "_Files")
)

# All cases share this directory.
# Submit sequentially so restart cases can read previous outputs.

# ============================================================
# Base simulation inputs
# ============================================================

single_inputs = dict(
    sim=dict(
        inputdir=files_dir,
        outputdir=files_dir,

        nx=nx,
        ny=ny,
        nz=nz,

        Lx=Lx,
        Ly=Ly,
        Lz=Lz,

        CFL = -1,
        dt = dt,

        # ----------------------------------------------------
        # Flow restart settings
        # ----------------------------------------------------

        useRestartFile=False,
        restartFile_RID=SOURCE_RID,
        restartFile_TID=RESTART_TID,
        t_restartDump=RESTART_TID,

        # ----------------------------------------------------
        # Budget settings
        # ----------------------------------------------------

        time_budgetType=1,
        time_budget_start=0.0,

        tidx_compute_time_budget=1,
        tidx_dump_time_budget=TID_BUDGET_DUMP,

        restart_budgets=False,
        restart_rid=SOURCE_RID,
        restart_tid=RESTART_TID,
        restart_counter=0,

        # ----------------------------------------------------
        # Other output
        # ----------------------------------------------------

        t_dataDump=1000,

        # ----------------------------------------------------
        # Phase-budget settings
        # ----------------------------------------------------

        phase_tol=0.05,
        phases=[0.25, 0.50, 0.80],
    ),

    turb=dict(
        xLoc=5,
        yLoc=Ly / 2,
        zLoc=Lz / 2,

        pitch_amplitude=0,
        cT=2.00,
        useCorrection=True,
        filterWidth=filterWidth,

        surge_amplitude=SURGE_AMPLITUDE,
        surge_freq=SURGE_FREQ,
    ),

    run=dict(
        problem_dir="turbines",
        problem_name="AD_coriolis_shear",
        job_name="restart_budget_test",

        build_folder="build_opti_restart_test",
        queue="spr",
        n_hrs=4,
    )
)

# ============================================================
# Test cases
# ============================================================

cases = [

    # --------------------------------------------------------
    # CASE 1: Fresh simulation WITHOUT budgets
    # --------------------------------------------------------
    # Runs from t=0 to t=3.5.
    # Writes flow restart files at RESTART_TID.
    #
    # Expected phase at restart: 0.75

    dict(
        do_time_budgets=False,
        do_multi_phase_budgets=False,

        tstop=TSTOP_SOURCE,

        useRestartFile=False,
        restartFile_RID=SOURCE_RID,
        restartFile_TID=RESTART_TID,

        restart_budgets=False,
        restart_rid=SOURCE_RID,
        restart_tid=RESTART_TID,
        restart_counter=0,
    ),

    # --------------------------------------------------------
    # CASE 2: Restart simulation WITHOUT budgets
    # --------------------------------------------------------
    # Reads flow restart files from Case 1.
    # Advances another 8 simulation-time units.
    #
    # Expected phase:
    #   At restart: 0.75
    #   After restart: continues from 0.75
    #   At final time: 0.75
    #
    # Four complete periods occur after restarting.

    dict(
        do_time_budgets=False,
        do_multi_phase_budgets=False,

        tstop=TSTOP_RESTART,

        useRestartFile=True,
        restartFile_RID=SOURCE_RID,
        restartFile_TID=RESTART_TID,

        restart_budgets=False,
        restart_rid=SOURCE_RID,
        restart_tid=RESTART_TID,
        restart_counter=0,
    ),

    # --------------------------------------------------------
    # CASE 3: Fresh simulation WITH regular time budgets
    # --------------------------------------------------------
    # Runs for 8 simulation-time units (four periods).
    # Tests output of the new budget counter metadata file.

    dict(
        do_time_budgets=True,
        do_multi_phase_budgets=False,

        tstop=TSTOP_BUDGET,

        useRestartFile=False,
        restartFile_RID=SOURCE_RID,
        restartFile_TID=RESTART_TID,

        restart_budgets=False,
        restart_rid=SOURCE_RID,
        restart_tid=RESTART_TID,
        restart_counter=0,
    ),

    # --------------------------------------------------------
    # CASE 4: Fresh simulation WITH phase budgets
    # --------------------------------------------------------
    #
    dict(
        do_time_budgets=True,
        do_multi_phase_budgets=True,
    
        tstop=TSTOP_SOURCE,
    
        useRestartFile=False,
        restartFile_RID=SOURCE_RID,
        restartFile_TID=RESTART_TID,
    
        restart_budgets=False,
        restart_rid=SOURCE_RID,
        restart_tid=RESTART_TID,
        restart_counter=0,
    ),

    # --------------------------------------------------------
    # CASE 5: Restart simulation WITH phase budgets
    # --------------------------------------------------------
    #
    dict(
        do_time_budgets=True,
        do_multi_phase_budgets=True,
    
        tstop=TSTOP_RESTART,
    
        useRestartFile=True,
        restartFile_RID=SOURCE_RID,
        restartFile_TID=RESTART_TID,
    
        restart_budgets=True,
        restart_rid=SOURCE_RID,
        restart_tid=RESTART_TID,
        restart_counter=0,  # Individual counters from metadata
    ),

]

# ============================================================
# Generate simulation inputs
# ============================================================

varied_header = list(cases[0].keys())

varied_inputs = [
    tuple(case[key] for key in varied_header)
    for case in cases
]

print("\nGenerating restart/budget test cases:")

for idx, case in enumerate(cases):
    print(f"\nCase {idx + 1}:")
    for key, value in case.items():
        print(f"    {key}: {value}")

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
