from __future__ import print_function

# ---------------------------------------------------------------------------
# Main command script for the Blumberger Group CTMQC scripts - v1
# Contributors: M. Ellis, A. Dines, B.S. Humphries, P(CN). Ng
# Date last edited: 25.11.25, by BSH
# ---------------------------------------------------------------------------
#                        Global configuration
# Accessible methods: Min17-CTMQC, CTMQC_DI, CTMQC_DI_2
# ---------------------------------------------------------------------------

# Parallelisation control
do_parallel = False

# Folder structure of the outputted data (used in CTMQC.create_folderpath)
mfolder_structure = ["model", "mom"]

# Number of repeats of the same parameter set
numRepeats = 1

# Root folder for saving (unused in most of this script; rootFolder is used)
rootSaveFold = "."

# Initial dt scan (later overwritten by atosec-based value below)
all_dt = [2.0670687287875 / (1 * i) for i in range(5, 500)]
all_elec_steps = [10] * len(all_dt)

# Nuclear mass (atomic units)
mass = 2000

# CTMQC-specific folder structure
mfolder_structure = ["ctmqc", "model", "mom"]  # Folder structure of output data

# Model and initial conditions
model_num = 4

# Initial momentum “multiplier” (used to set v_mean)
kinit = 4.0  # previous choices: 2.5, 1.0, 3.0, 1.6, 2.5, 1.5

# Average initial position
posinit = -20  # previous: -15, -8, -20
# posinit = 0.0001  # small but finite initial position if you want near-zero start

# WARNING:
# The code “corrects” mean velocities and positions when sampled.
# If the mean is exactly zero, rescaling will send them all to zero.
# If you want 0 initial position/velocity, use a small but finite value instead.
maxtim = 2000  # max nuclear time; previous: 2000, 6000, 1500, 5000, 2500, 4000

# Langevin thermostat / temperature
do_Langevin_F = False  # Turn on to use Langevin nuclear forces
beta = 0.3
# beta = 0.05  # alternative temperature

# Root folder where each CTMQC run will be saved
rootFolder = "Aaron_replica"  # previous: "Ehrenfest_epsilon_1_test"

friction_const = 2
doQM_NACV = False  # keep False unless testing NACV*QM force variant
TD_sigma = False   # time-dependent sigma switch (Gossel-style if enabled)

# Time step control (in atomic units, derived from atoseconds)
atosec = 10
all_dt = [atosec / 2 * 0.4134137457575 / 5]  # overwrite earlier all_dt
all_elec_steps = [1] * len(all_dt)

# Number of replicas per repeat
all_nRep = [200] * numRepeats

# Model selection, per repeat (Tully 1–4 or 'SB', 'ASB', etc.)
all_model = [model_num] * numRepeats  # 'SB' picks SB model in doSim

# Per-repeat parameters
all_velMultiplier = [kinit] * numRepeats  # momentum multiplier
all_maxTime = [maxtim] * numRepeats       # total propagation time
all_p_mean = [posinit] * numRepeats       # mean initial position

# Toggle CTMQC options
all_doCTMQC_C = [True] * numRepeats  # use CTMQC coefficients equation
all_doCTMQC_F = [True] * numRepeats  # use CTMQC force equation

# Minimum width for nuclear Gaussians
all_sig_min = [2 / (5 ** 0.5)]  # previous: [0.4]

# Energy correction & thresholds
energy_corr = True        # activates -E in CTMQC-E
grad_switch = True        # gradient-based switch for QM / EC
denom_thresh = 0.0001     # denominator threshold for f_EC (mv^2)
rescale_vels = False      # rescale velocities + decohere if below threshold

# Other options
do_SH = False             # surface-hopping style MASH force
renorm_it = True          # renormalise wavefunction after propagation

E_or_norm = "SB"          # unused here; kept for compatibility
# E_or_norm = "Model_1"

seed_num = 1              # RNG seed for initial sampling
method_str = "CTMQC_DI_2" # label for the QM method / variant

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
import os
import re
import time
import json
import copy
import datetime
import collections
import random as rd

import numpy as np

import benchmark_hamiltonian as Ham
import benchmark_nucl_prop
import benchmark_elec_prop as e_prop
import benchmark_QM_utils as qUt

# ---------------------------------------------------------------------------
# Electronic basis choice: "adiab" or "diab"
# ---------------------------------------------------------------------------
BASIS = "adiab"
# BASIS = "diab"

def get_time_taken_ordering_dict(all_nrep, all_max_time, all_dt, all_elec_steps):
    """
    Return a dictionary mapping index -> simulation index, ordered from
    lowest to highest estimated total cost (nrep * max_time * elec_steps).
    """
    # Convert max_time to approximate number of steps. Maximum nuclear time for each simulation (atomic units).
    if all_dt is False:
        # default conversion (legacy)
        all_max_time = [i / 0.41341373336565040 for i in all_max_time] # list[float] or False
    else:
        all_max_time = [float(i) / dt for i, dt in zip(all_max_time, all_dt)]

    # Default number of electronic substeps if not provided, if False, defaults to 5.
    if all_elec_steps is False:
        all_elec_steps = [5 for _ in range(len(all_nrep))] # list[int] or False

    # Rough estimate of computational cost per simulation
    all_estimates = [
        nrep * max_time * elec_steps
        for (nrep, max_time, elec_steps) in zip(
            all_nrep, all_max_time, all_elec_steps
        )
    ]
    all_inds = list(range(len(all_estimates)))

    # Sort by estimated cost and return ordered indices
    all_sorted_inds = {
        i: ind[1] for i, ind in enumerate(sorted(zip(all_estimates, all_inds)))
    }
    return all_sorted_inds # dict[int, int] Dictionary i -> sim_index in order of increasing estimated cost.

all_lens = [
    len(all_velMultiplier),
    len(all_maxTime),
    len(all_model),
    len(all_p_mean),
    len(all_doCTMQC_C),
    len(all_doCTMQC_F),
    len(all_nRep),
]
if all_dt is not False:
    all_lens.append(len(all_dt))
if all_elec_steps is not False:
    all_lens.append(len(all_elec_steps))
nSim = min(all_lens)
print("Nsim = %i" % nSim)

def get_sig_figs_diff(num1, num2):
    """
    Function to see how many significant figures two floats share.
    Accepts num1, num2, as floats and returns an int or float. 
    Number of shared significant figures, or 0 if none, or np.inf if
    they agree to all digits considered.
    """
    # Length of numeric parts (digits only)
    min_len = min(
        len(re.sub("[^0-9]", "", str(num))) for num in (num1, num2)
    )

    for sig_figs in range(1, 12):
        fmt = "%." + ("%i" % sig_figs) + "g"
        str1 = fmt % num1
        str2 = fmt % num2

        if sig_figs == min_len - 1:
            break

        if str1 != str2:
            if sig_figs == 1:
                print("The numbers don't share any common s.f")
                return 0
            print("Same to %i sf" % sig_figs)
            return sig_figs

    print("The numbers are the same")
    return np.inf

def setup(
    pos,
    vel,
    coeff,
    sigma,
    maxTime,
    model,
    doCTMQC_C,
    doCTMQC_F,
    dt=0.41341373336565040,
    elec_steps=5,
):
    """
    Build the CTMQC environment dictionary used to initialise a single run.

    Parameters
    ----------
    pos : array-like
        Initial nuclear positions (bohr), length nrep.
    vel : array-like
        Initial nuclear velocities (a.u.), length nrep.
    coeff : array-like
        Initial electronic coefficients, shape (nrep, 2).
    sigma : array-like or float
        Initial Gaussian widths for nuclear distribution.
    maxTime : float
        Maximum nuclear time (a.u.).
    model : int or str
        Tully model number (1–4) or 'SB', 'ASB', etc.
    doCTMQC_C : bool
        Use CTMQC correction in coefficient equations.
    doCTMQC_F : bool
        Use CTMQC quantum-momentum force in nuclear equations.
    dt : float, optional
        Nuclear time step (a.u.).
    elec_steps : int, optional
        Number of electronic substeps per nuclear step.

    Returns
    -------
    dict
        Fully-populated environment dictionary for CTMQC.
    """
    coeffSymb = "u" if BASIS == "diab" else "C"

    print(
        f"Nuclear Timestep = {dt:.4f} au "
        f"({dt * 0.02418884254:.2g} fs | {dt * 24.18884254:.2g} as)"
    )
    print(
        f"Electronic Timestep = {dt / elec_steps:.4f} au "
        f"({(dt / elec_steps) * 0.02418884254:.4f} fs | "
        f"{(dt / elec_steps) * 24.18884254:.2g} as))"
    )
    print(f"Basis: {BASIS}, coeff symbol: {coeffSymb}")

    # All units must be atomic units
    ctmqc_env = {
        "pos": pos,                     # initial nuclear positions | nrep | bohr
        "vel": vel,                     # initial nuclear velocities | nrep | a.u.
        coeffSymb: coeff,               # initial WF | nrep x 2 | dimensionless
        "mass": mass,                   # nuclear mass | scalar or array | a.u.
        "tullyModel": model,            # which model to use
        "max_time": maxTime,            # maximum simulation time (a.u.)
        "dx": 1e-5,                     # increment for NACV and grad E (bohr)
        "dt": dt,                       # nuclear timestep (a.u.)
        "elec_steps": elec_steps,       # electronic steps per nuclear step
        "do_QM_F": doCTMQC_F,           # include QM force
        "do_QM_C": doCTMQC_C,           # include QM correction in coeffs
        "do_sigma_calc": "no",          # dynamic sigma update disabled here
        "sigma": sigma,                 # Gaussian width(s)
        "const": 40,                    # constant in sigma calc (default 40)
        "nSmoothStep": 0,               # smoothing steps for QM intercept
        "gradTol": 0.15,                # max allowed gradient in Rlk vs time
        "renorm": renorm_it,            # renormalise WF after each step
        "Qlk_type": "NACV",             # method to compute quantum momentum
        "Rlk_smooth": "",               # Rlk smoothing method (if any)
        "do_EC": energy_corr,           # activate CTMQC-E energy correction
        "QM_method": method_str,        # label for QM method
        "do_Langevin_F": do_Langevin_F,
        "beta": beta,
        "friction_const": friction_const,
        "doQM_NACV": doQM_NACV,         # NACV*QM contributions
        "grad_switch": grad_switch,
        "do_SH": do_SH,                 # MASH / surface-hopping variant
        "TD_sigma": TD_sigma,           # Gossel-like time-dependent sigma
        "denom_thresh": denom_thresh,   # denominator threshold for f_EC (mv^2)
        "rescale_vels": rescale_vels,   # rescale & decohere when below thresh
    }
    return ctmqc_env

def print_timings(timings_dict, ntabs=0, max_len=50, depth=0):
    """
    Will print timing data in a pretty way.

    Inputs:
        * timings_dict  =>  A dictionary containing all the timings data
        * ntabs         =>  OPTIONAL (not recommended to change). Number of
                            tabs in the printout.
    Ouputs:
        None
    """
    bullets = ["*", ">", "#", "-", "+", "="]

    def print_line(line):
        line = line + " " * (max_len - len(line))
        print(line)

    tab = "    "
    for Tkey in timings_dict:
        if isinstance(timings_dict[Tkey], (dict, collections.OrderedDict)):
            line = "%s%s %s:" % (tab * ntabs, bullets[depth], Tkey)
            print_line(line)
            print_timings(timings_dict[Tkey], ntabs + 1, depth=depth + 1)
        elif isinstance(timings_dict[Tkey], (list,)):
            line = "%s%s %s:" % (tab * ntabs, bullets[depth], Tkey)
            str_num = "%.3f s" % np.mean(timings_dict[Tkey])
            line = (
                line
                + " " * (max_len - 26 - (len(line) + len(str_num)) + ntabs * 5)
                + str_num
            )
            print_line(line)
        else:
            line = "%s%s %s:" % (tab * ntabs, bullets[depth], Tkey)
            str_num = "%.3f s" % timings_dict[Tkey]
            line = (
                line
                + " " * (max_len - 26 - (len(line) + len(str_num)) + ntabs * 5)
                + str_num
            )
            print_line(line)
    return

class CTMQC(object):
    """
    Carry out CTMQC/EF propagation from initialisation to finalisation.

    This class:
      * sets up the environment (Hamiltonian, arrays, time steps),
      * runs velocity-Verlet + electronic propagation in a loop,
      * stores trajectories, forces, populations, etc.,
      * and optionally writes results to disk.
    """

    # Class attributes (not really used as shared state, but kept for compatibility)
    allR = []
    allt = []

    def __init__(
        self,
        ctmqc_env,
        root_folder=False,
        folder_structure=["ctmqc", "model", "mom"],
        para=False,
    ):
        """
        Parameters
        ----------
        ctmqc_env : dict
            Environment dictionary built by setup(...).
        root_folder : str or bool
            Root folder where data will be stored. If False, no saving.
        folder_structure : list[str]
            Keys from ctmqc_env that define subfolder structure.
        para : bool
            True if running in parallel mode (affects printing and saving).
        """
        # Basic attributes
        self.root_folder = root_folder
        if root_folder:
            self.root_folder = os.path.abspath(self.root_folder)

        self.ctmqc_env = ctmqc_env
        self.para = para
        self.save_folder = False
        self.folder_structure = folder_structure

        # Set up everything needed before time propagation
        self.__init_tully_model()   # choose the Hamiltonian function
        self.__init_nsteps()        # compute number of time steps
        self.__init_pos_vel_wf()    # set pos/vel/coeffs as arrays, determine nrep
        self.__init_arrays()        # allocate storage arrays
        self.__init_sigma()         # initialise nuclear widths

        # Create folder structure if not running in parallel
        if not para:
            self.create_folderpath()

        # Run the propagation
        self.__init_step()   # prepare for RK4-like propagation / initial step
        self.__main_loop()   # loop over all time steps
        self.__finalise()    # tidy up and save data if requested

    def create_folderpath(self):
        """
        Determine where to store the data and set self.save_folder.

        The folder structure is based on selected keys in ctmqc_env, with
        some “special” parameters (CTMQC/Ehrenfest, model, momentum, sigma)
        promoted to top-level folder names for clarity.

        If the target folder already exists, old .npy files are moved into
        a "Repeat" subfolder and new runs are numbered as Repeat_1, Repeat_2, ...
        """
        if bool(self.root_folder) is False:
            self.save_folder = False
            return

        # Determine type of quantum treatment string (Ehrenfest / CTMQC variants)
        CT_str = "Ehren"
        if self.ctmqc_env["do_QM_C"] and self.ctmqc_env["do_QM_F"]:
            CT_str = "CTMQC"
        elif self.ctmqc_env["do_QM_F"] and not self.ctmqc_env["do_QM_C"]:
            CT_str = "n-CTMQC"
        elif not self.ctmqc_env["do_QM_F"] and self.ctmqc_env["do_QM_C"]:
            CT_str = "e-CTMQC"

        # Construct momentum label from mass * mean velocity
        mom = round(self.ctmqc_env["mass"] * self.ctmqc_env["velInit"], 7)
        if int(mom) == mom:
            mom = int(mom)
        mom_str = "Kinit_%s" % (str(mom).replace(".", "x").strip())

        # Model label
        model_str = f"Model_{self.ctmqc_env['tullyModel']}"

        # Base parameters (stringified) from the environment
        params = {
            i: str(i) + "=" + str(self.ctmqc_env[i]) for i in self.ctmqc_env
        }
        params["ctmqc"] = CT_str
        params["model"] = model_str
        params["mom"] = mom_str
        params["sigma"] = "Sig_%.3g" % np.mean(self.ctmqc_env["sigma"])

        # Build folder path from the folder_structure keys
        folderPath = "/".join(params[i] for i in self.folder_structure)
        self.save_folder = "%s/%s" % (self.root_folder, folderPath)

        # If the main folder already exists, move old .npy files into a Repeat folder
        if os.path.isdir(self.save_folder):
            original = self.save_folder[:]
            self.save_folder = "%s/Repeat" % self.save_folder

            if not os.path.isdir(self.save_folder):
                os.mkdir(self.save_folder)
                for f in os.listdir(original):
                    oldFile = "%s/%s" % (original, f)
                    if os.path.isfile(oldFile) and ".npy" in oldFile:
                        os.rename(oldFile, "%s/%s" % (self.save_folder, f))

            # Create a new repeat folder with an incrementing suffix
            count = 1
            base_repeat_folder = self.save_folder[:]
            while os.path.isdir(self.save_folder):
                self.save_folder = base_repeat_folder + "_%i" % count
                count += 1

    def __init_nsteps(self):
        """
        Calculate the number of nuclear steps from max_time and dt,
        and store it in ctmqc_env['nsteps'].
        """
        max_time = self.ctmqc_env["max_time"]
        dt = self.ctmqc_env["dt"]
        nsteps = int(max_time // dt)
        self.ctmqc_env["nsteps"] = nsteps

    def __init_sigma(self):
        """
        Initialise the nuclear widths (sigma) and related parameters.

        Ensures sigma is an (nrep,) array, plus time-marked copy 'sigma_tm'
        and float-valued 'const'.
        """
        nrep = self.ctmqc_env["nrep"]

        # If a single float is given, broadcast it to all replicas
        if isinstance(self.ctmqc_env["sigma"], float):
            self.ctmqc_env["sigma"] = [self.ctmqc_env["sigma"]]
            self.ctmqc_env["sigma"] = [
                self.ctmqc_env["sigma"] for _ in range(nrep)
            ]

        self.ctmqc_env["sigma"] = np.array(self.ctmqc_env["sigma"])
        self.ctmqc_env["sigma"] = self.ctmqc_env["sigma"][:nrep]
        self.ctmqc_env["sigma_tm"] = np.array(self.ctmqc_env["sigma"])
        self.ctmqc_env["const"] = float(self.ctmqc_env["const"])

    def __check_pos_vel_QM(self):
        """
        Check whether there is any variation in positions/velocities when
        quantum momentum is enabled.

        If all positions and velocities are identical, QM = 0, and a warning
        is printed since CTMQC corrections will vanish.
        """
        if self.ctmqc_env["do_QM_F"] or self.ctmqc_env["do_QM_C"]:
            v_std = np.std(self.ctmqc_env["vel"])
            pos_std = np.std(self.ctmqc_env["pos"])
            if pos_std == 0 and v_std == 0:
                print("\n\n\nWARNING\n\n")
                print("The initial positions and velocities are all the same,")
                print(" meaning that the quantum momentum will be 0. If this ")
                print("is OK then ignore this warning.\n\n")
                print("WARNING\n\n\n")

    def __init_pos_vel_wf(self):
        """
        Determine number of replicas and states from the wavefunction array,
        and ensure pos/vel arrays are present and consistent.

        Sets:
            self.ctmqc_env['nrep']
            self.ctmqc_env['nstate']
            self.adiab_diab
            pos, vel, and u/C arrays truncated to consistent nrep if needed.
        """
        changes = False

        # -----------------------------
        # Check coefficient array
        # -----------------------------
        if "u" in self.ctmqc_env:
            # Diabatic WF
            self.adiab_diab = "diab"
            self.ctmqc_env["u"] = np.array(self.ctmqc_env["u"])
            nrep, nstate = np.shape(self.ctmqc_env["u"])
        elif "C" in self.ctmqc_env:
            # Adiabatic WF
            self.adiab_diab = "adiab"
            self.ctmqc_env["C"] = np.array(self.ctmqc_env["C"])
            nrep, nstate = np.shape(self.ctmqc_env["C"])
        else:
            msg = "Can't find initial wavefunction\n\t"
            msg += "(specify this as 'u' or 'C')"
            raise SystemExit(msg)

        if nstate != 2:
            raise SystemExit("The models currently only work with 2 states")

        # -----------------------------
        # Check position array
        # -----------------------------
        if "pos" in self.ctmqc_env:
            self.ctmqc_env["pos"] = np.array(
                self.ctmqc_env["pos"], dtype=np.float64
            )
            nrep_pos, = np.shape(self.ctmqc_env["pos"])
            if nrep != nrep_pos:
                changes = True
            nrep = np.min([nrep_pos, nrep])
        else:
            msg = "Can't find initial positions\n\t"
            msg += "(specify this as 'pos')"
            raise SystemExit(msg)

        # -----------------------------
        # Check velocity array
        # -----------------------------
        if "vel" in self.ctmqc_env:
            self.ctmqc_env["velInit"] = np.mean(self.ctmqc_env["vel"])
            self.ctmqc_env["vel"] = np.array(
                self.ctmqc_env["vel"], dtype=np.float64
            )
            nrep_vel, = np.shape(self.ctmqc_env["vel"])
            if nrep != nrep_vel:
                changes = True
            nrep = np.min([nrep_vel, nrep])
        else:
            msg = "Can't find initial velocities\n\t"
            msg += "(specify this as 'vel')"
            raise SystemExit(msg)

        # -----------------------------
        # If sizes mismatch, truncate arrays consistently
        # -----------------------------
        if changes:
            print("\n\nWARNING: Not all arrays have same num of replicas")
            print("Changing size of arrays so num of replicas is consistent\n")
            print("New Num Rep = %i" % nrep)
            print("\n")
            self.ctmqc_env["pos"] = self.ctmqc_env["pos"][:nrep]
            self.ctmqc_env["vel"] = self.ctmqc_env["vel"][:nrep]
            if "u" in self.ctmqc_env:
                self.ctmqc_env["u"] = self.ctmqc_env["u"][:nrep, :]
            else:
                self.ctmqc_env["C"] = self.ctmqc_env["C"][:nrep, :]

        self.ctmqc_env["nrep"] = nrep
        self.ctmqc_env["nstate"] = nstate

        # Check that QM will be non-zero (or warn if not)
        self.__check_pos_vel_QM()

    def __init_arrays(self):
        """
        Allocate arrays in ctmqc_env and on the CTMQC instance for:
        forces, positions, velocities, energies, populations, NACVs,
        quantum momentum quantities, etc.

        Also sets up control flags related to saving frequency (tenSteps),
        Rlk smoothing, and Qlk_type variants.
        """
        nrep = self.ctmqc_env["nrep"]
        nstate = self.ctmqc_env["nstate"]
        nstep = self.ctmqc_env["nsteps"] + 1

        # Mass must be provided
        if "mass" in self.ctmqc_env:
            self.ctmqc_env["mass"] = np.array(self.ctmqc_env["mass"])
        else:
            raise SystemExit("Mass not specified in startup")

        # Saving frequency control
        self.saveIter = 0
        self.tenSteps = False
        if nstep > 10000:
            nstep = int(np.ceil(nstep / 10)) + 1
            self.tenSteps = True

        # Rlk smoothing options (polynomial extrapolation order)
        if "extrapolation" in self.ctmqc_env["Rlk_smooth"]:
            nums = re.findall("[0-9]", self.ctmqc_env["Rlk_smooth"])
            self.ctmqc_env["polynomial_order"] = 4
            if len(nums) > 1:
                self.ctmqc_env["polynomial_order"] = int("".join(nums))

        # ------------------------------------------------------------------
        # Arrays for saving the data (time series)
        # ------------------------------------------------------------------
        self.allR = np.zeros((nstep, nrep))
        self.allF = np.zeros((nstep, nrep))
        self.allNACV = np.zeros((nstep, nrep, nstate, nstate), dtype=complex)
        self.allFeh = np.zeros((nstep, nrep))
        self.allFqm = np.zeros((nstep, nrep))
        self.allt = np.zeros((nstep,))
        self.allv = np.zeros((nstep, nrep))
        self.allE = np.zeros((nstep, nrep, nstate))
        self.allC = np.zeros((nstep, nrep, nstate), dtype=complex)
        self.allu = np.zeros((nstep, nrep, nstate), dtype=complex)
        self.allAdPop = np.zeros((nstep, nrep, nstate))
        self.allH = np.zeros((nstep, nrep, nstate, nstate))
        self.allAdMom = np.zeros((nstep, nrep, nstate))

        if self.ctmqc_env["do_EC"]:
            self.allAdMom_EC = np.zeros((nstep, nrep, nstate))

        self.allAdFrc = np.zeros((nstep, nrep, nstate))

        # Quantum momentum (update rule arrays, state-resolved)
        self.allQlk_update = np.zeros((nstep, nrep, nstate, nstate))
        self.allQP_update = np.zeros((nstep, nrep, nstate, nstate))

        # Gradient (Gamma) – initialised to a constant
        self.allGamma = (1 / (all_sig_min[0] * 2000)) * np.ones(
            (nstep, nstate, nstate)
        )

        self.allQlk = np.zeros((nstep, nrep, nstate, nstate))
        self.allAlphal = np.zeros(nstep)
        self.allAlpha = np.zeros((nstep, nrep))
        self.allRlk = np.zeros((nstep, nstate, nstate))
        self.allEffR = np.zeros((nstep, nstate, nstate, nrep))

        if self.ctmqc_env["Rlk_smooth"] == "taylor":
            self.allIsSpiking = np.zeros(nstep, dtype=bool)

        self.allClusters = []

        # R_l storage depends on Qlk_type
        if self.ctmqc_env["Qlk_type"] == "sigmal":
            self.allRl = np.zeros((nstep, nstate))
        elif self.ctmqc_env["Qlk_type"] == "Min17":
            self.allRl = np.zeros((nstep, nrep))
        elif self.ctmqc_env["Qlk_type"] == "update":
            self.allRl = np.zeros((nstep, nrep))
            self.ctmqc_env["isSpiking"] = False
        elif self.ctmqc_env["Qlk_type"] == "NACV":
            self.allRl = np.zeros((nstep, nrep))
        elif self.ctmqc_env["Qlk_type"] == "GWP_with_correction":
            self.allRl = np.zeros((nstep, nrep))
        elif self.ctmqc_env["Qlk_type"] == "DSH":
            self.allRl = np.zeros((nstep, nrep))
        else:
            raise SystemExit(
                "Either use `sigmal`, `Min17` or 'update' for the Qlk_type"
            )

        self.allSigma = np.zeros((nstep, nrep))
        self.allSigmal = np.zeros((nstep, nstate))

        # ------------------------------------------------------------------
        # Arrays for propagating dynamics (single-time-step quantities)
        # ------------------------------------------------------------------
        # New keys
        self.ctmqc_env["Gamma"] = np.zeros((nstate, nstate))
        self.ctmqc_env["Qlk_update"] = np.zeros((nrep, nstate, nstate))
        self.ctmqc_env["QP_update"] = np.zeros((nrep, nstate, nstate))

        self.ctmqc_env["frc"] = np.zeros((nrep,))
        self.ctmqc_env["F_eh"] = np.zeros((nrep,))
        self.ctmqc_env["F_qm"] = np.zeros((nrep,))
        self.ctmqc_env["acc"] = np.zeros((nrep,))
        self.ctmqc_env["H"] = np.zeros((nrep, nstate, nstate))
        self.ctmqc_env["NACV"] = np.zeros((nrep, nstate, nstate), dtype=complex)
        self.ctmqc_env["clusters"] = {}
        self.ctmqc_env["E_tm"] = np.zeros((nrep, nstate))
        self.ctmqc_env["NACV_tm"] = np.zeros((nrep, nstate, nstate), dtype=complex)
        self.ctmqc_env["U"] = np.zeros((nrep, nstate, nstate))
        self.ctmqc_env["E"] = np.zeros((nrep, nstate))
        self.ctmqc_env["adFrc"] = np.zeros((nrep, nstate))
        self.ctmqc_env["adPops"] = np.zeros((nrep, nstate))
        self.ctmqc_env["adMom"] = np.zeros((nrep, nstate))
        self.ctmqc_env["adMom_tm"] = np.zeros((nrep, nstate))

        if self.ctmqc_env["do_EC"]:
            self.ctmqc_env["adMom_EC"] = np.zeros((nrep, nstate))
            self.ctmqc_env["adMom_EC_tm"] = np.zeros((nrep, nstate))

        self.ctmqc_env["adMom_tilde"] = np.zeros((nrep, nstate))
        self.ctmqc_env["adMom_tm_tilde"] = np.zeros((nrep, nstate))
        self.ctmqc_env["alpha"] = np.zeros((nrep,))
        self.ctmqc_env["alphal"] = 0.0
        self.ctmqc_env["sigmal"] = np.zeros(nstate)
        self.ctmqc_env["effR"] = np.zeros((nstate, nstate, nrep))

        # altR depends on Qlk_type
        if self.ctmqc_env["Qlk_type"] == "sigmal":
            self.ctmqc_env["altR"] = np.zeros(nstate)
        elif self.ctmqc_env["Qlk_type"] == "Min17":
            self.ctmqc_env["altR"] = np.zeros(nrep)
        elif self.ctmqc_env["Qlk_type"] == "update":
            self.ctmqc_env["altR"] = np.zeros(nrep)
        elif self.ctmqc_env["Qlk_type"] == "NACV":
            self.ctmqc_env["altR"] = np.zeros(nrep)
        elif self.ctmqc_env["Qlk_type"] == "GWP_with_correction":
            self.ctmqc_env["altR"] = np.zeros(nrep)
        elif self.ctmqc_env["Qlk_type"] == "DSH":
            self.ctmqc_env["altR"] = np.zeros(nrep)
            # self.ctmqc_env['topological_phase'] = np.zeros((nrep, nstate))
        else:
            raise SystemExit(
                "Either use `sigmal`, `Min17` or 'update' for the Qlk_type"
            )

        # New keys (time-marked Qlk/QP)
        self.ctmqc_env["Qlk_update_tm"] = np.zeros((nrep, nstate, nstate))
        self.ctmqc_env["QP_update_tm"] = np.zeros((nrep, nstate, nstate))

        self.ctmqc_env["Qlk"] = np.zeros((nrep, nstate, nstate))
        self.ctmqc_env["Qlk_tm"] = np.zeros((nrep, nstate, nstate))
        self.ctmqc_env["Rlk"] = np.zeros((nstate, nstate))
        self.ctmqc_env["Rlk_tm"] = np.zeros((nstate, nstate))

    def __init_tully_model(self):
        """
        Set the Hamiltonian constructor function in ctmqc_env['Hfunc']
        based on the chosen 'tullyModel' (Tully models, SB, etc.).
        """
        options = {
            1: Ham.create_H1,
            2: Ham.create_H2,
            3: Ham.create_H3,
            4: Ham.create_H4,
            "lin": Ham.create_Hlin,
            "big": Ham.createBigHam,
            "mult1": Ham.createManyCross,
            "constHigh": Ham.constantHighCouplings,
            "new_3": Ham.new_M3,
            "SB": Ham.create_SB,
            "ASB": Ham.create_ASB,
            "SB_ET": Ham.create_SB_ET,
            "SB_ELM": Ham.create_SB_ELM,
        }

        model_key = self.ctmqc_env["tullyModel"]
        if model_key in options:
            self.ctmqc_env["Hfunc"] = options[model_key]
        else:
            print("Tully Model = %s" % str(model_key))
            # NOTE: this error-message formatting follows the original code
            msg = "Incorrect tully model chosen. Choose from:\n\t*" % (
                "\n\t* ".join(options.keys())
            )
            raise SystemExit(msg)

    def __init_step(self):
        """
        Carry out the initialisation step (one step without WF propagation),
        to prepare for the main RK4/velocity-Verlet style loop.
        """
        nrep = self.ctmqc_env["nrep"]
        nstate = self.ctmqc_env["nstate"]

        # Reset smoothing / spike detection state
        self.ctmqc_env["iSmoothStep"] = -1
        self.ctmqc_env["prevSpike"] = False
        self.ctmqc_env["t"] = 0
        self.ctmqc_env["iter"] = 0
        self.ctmqc_env["extrapCount"] = 0
        self.ctmqc_env["spike_region_count"] = 0
        self.ctmqc_env["poss_spike"] = False
        self.ctmqc_env["threshold"] = 9999
        # 9999
        # -----------------------------------------------------------------
        # if self.ctmqc_env['Rlk_smooth'] == "RI0":
        #     self.ctmqc_env['nSmoothStep'] = 0
        # -----------------------------------------------------------------

        # Timing breakdown (populated during run)
        self.allTimes = {
            "step": [],
            "force": [],
            "wf_prop": [],
            "transform": [],
            "calcQM": [],
            "prep": [],
            "get pops": [],
        }

        # --------------------------------------------------------------
        # Initial Hamiltonian and eigen-decomposition for each replica
        # --------------------------------------------------------------
        for irep in range(nrep):
            pos = self.ctmqc_env["pos"][irep]
            self.ctmqc_env["H"][irep] = self.ctmqc_env["Hfunc"](pos)
            E, U = np.linalg.eigh(self.ctmqc_env["H"][irep])
            self.ctmqc_env["E"][irep], self.ctmqc_env["U"][irep] = E, U

        # --------------------------------------------------------------
        # Transform coefficients to the working basis
        # --------------------------------------------------------------
        if "u" in self.ctmqc_env:
            # Original option would be:
            #   self.ctmqc_env['C'] = np.zeros((nrep, nstate), dtype=complex)
            #   e_prop.trans_diab_to_adiab(self.ctmqc_env)

            # Hack: simulate adiabatic ground state initialisation
            # using diabatic propagation.
            self.ctmqc_env["C"] = np.array(
                [[complex(1, 0), complex(0, 0)] for _ in range(nrep)]
            )
            self.ctmqc_env["u"] = np.zeros((nrep, nstate), dtype=complex)
            e_prop.trans_adiab_to_diab(self.ctmqc_env)
        else:
            # If initial C is given, build an empty diabatic array and
            # transform C -> u.
            self.ctmqc_env["u"] = np.zeros((nrep, nstate), dtype=complex)
            e_prop.trans_adiab_to_diab(self.ctmqc_env)

        # --------------------------------------------------------------
        # Calculate QM-related quantities, adMom, etc, and forces
        # --------------------------------------------------------------
        if self.ctmqc_env["do_sigma_calc"].lower() == "no":
            self.ctmqc_env["alpha"][:] = 1 / (2 * (self.ctmqc_env["sigma"] ** 2))

        self.__calc_quantities()
        self.__calc_F()

        # Uncomment to add an frc component. Based on changes from AD. 
        # self.ctmqc_env['frc'] = self.ctmqc_env['frc']-np.mean(self.ctmqc_env['F_qm'])

        # Save initial step to the time series buffers
        self.__update_vars_step()

    def __calc_quantities(self):
        """
        Calculate Hamiltonian-dependent quantities needed by the force
        and electronic propagators, and store them in ctmqc_env.

        This includes:
          * adiabatic populations
          * adiabatic energies / eigenvectors
          * adiabatic forces
          * NACVs
          * adiabatic momenta (with/without EC)
          * quantum momentum Qlk (depending on Qlk_type)
        """
        # --------------------------------------------------------------
        # Adiabatic populations from current coefficients
        # --------------------------------------------------------------
        # Don't use np.conjugate for pops due to potential issues with large
        # imaginary parts; use |C|^2 directly.
        adPops = abs(self.ctmqc_env["C"]) * abs(self.ctmqc_env["C"])
        if np.any(np.abs(adPops.imag) > 0):
            raise SystemExit("Something funny with adiabatic populations")
        self.ctmqc_env["adPops"] = adPops.real

        # --------------------------------------------------------------
        # Per-replica quantities: H, E, U, adFrc, NACV, adMom, ...
        # --------------------------------------------------------------
        for irep in range(self.ctmqc_env["nrep"]):
            # Get Hamiltonian
            pos = self.ctmqc_env["pos"][irep]
            self.ctmqc_env["H"][irep] = self.ctmqc_env["Hfunc"](pos)

            # Eigen decomposition
            E, U = np.linalg.eigh(self.ctmqc_env["H"][irep])
            self.ctmqc_env["E"][irep], self.ctmqc_env["U"][irep] = E, U

            # Adiabatic forces
            adFrc = qUt.calc_ad_frc(pos, self.ctmqc_env)
            self.ctmqc_env["adFrc"][irep] = adFrc

            # Adiabatic NACVs
            self.ctmqc_env["NACV"][irep] = Ham.calcNACV(irep, self.ctmqc_env)

            # Quantum momentum-related quantities
            if self.ctmqc_env["do_QM_F"] or self.ctmqc_env["do_QM_C"]:
                # If all adiabatic populations exceed 'threshold', set adMom to zero
                if all(
                    Ck > self.ctmqc_env["threshold"]
                    for Ck in self.ctmqc_env["adPops"][irep]
                ):
                    self.ctmqc_env["adMom"][:, :] = 0.0
                    if self.ctmqc_env["do_EC"]:
                        self.ctmqc_env["adMom_EC"] = 0.0

                doQM = True  # kept for compatibility with older debugging, but is not currently utilised. 

                # Adiabatic momenta f_l
                adMom = qUt.calc_ad_mom(self.ctmqc_env, irep, adFrc)
                self.ctmqc_env["adMom"][irep] = adMom

                # Energy-corrected adiabatic momenta f_l^EC
                if self.ctmqc_env["do_EC"]:
                    adMom_EC = qUt.calc_ad_mom_EC(self.ctmqc_env, irep)
                    self.ctmqc_env["adMom_EC"] = adMom_EC

            # (Topological phase, if ever activated)
            # if self.ctmqc_env['Qlk_type'] == 'GWP_with_correction':
            #     self.ctmqc_env['topological_phase'][irep] = \
            #         qUt.calc_topological_phase(self.ctmqc_env, irep)

        # --------------------------------------------------------------
        # All-replica quantum momentum Q_lk, depending on Qlk_type
        # --------------------------------------------------------------
        t1 = time.time()
        if self.ctmqc_env["do_QM_F"] or self.ctmqc_env["do_QM_C"]:
            # if self.ctmqc_env['do_sigma_calc']:
            #     qUt.calc_sigma(self.ctmqc_env)
            if self.ctmqc_env["Qlk_type"] == "Min17":
                self.ctmqc_env["Qlk"] = qUt.calc_Qlk_Min17_opt(self)
            if self.ctmqc_env["Qlk_type"] == "sigmal":
                self.ctmqc_env["Qlk"] = qUt.calc_Qlk_2state(self.ctmqc_env)
            if self.ctmqc_env["Qlk_type"] == "update":
                self.ctmqc_env["Ql"] = qUt.calc_Ql_Update(self)
            if self.ctmqc_env["Qlk_type"] == "NACV":
                self.ctmqc_env["Qlk"] = qUt.NACV_Qlk(self.ctmqc_env)
            if self.ctmqc_env["Qlk_type"] == "GWP_with_correction":
                self.ctmqc_env["Qlk"] = qUt.GWP_with_correction_Qlk(
                    self.ctmqc_env
                )
            if self.ctmqc_env["Qlk_type"] == "DSH":
                self.ctmqc_env["Qlk"] = qUt.DSH_Qlk(self.ctmqc_env)

        self.allTimes["calcQM"].append(time.time() - t1)
        # print("\n")

    def __main_loop(self):
        """
        Main time propagation loop: velocity-Verlet for nuclei + CTMQC/EF
        electronic propagation.
        """
        nstep = self.ctmqc_env["nsteps"]

        for istep in range(nstep):
            try:
                t1 = time.time()

                # Save data every step, or every 10 steps if tenSteps is on
                if self.tenSteps and self.ctmqc_env["iter"] % 10 == 0:
                    self.__save_data()
                elif self.tenSteps is False:
                    self.__save_data()

                # Do a single CTMQC step
                self.__ctmqc_step()
                self.ctmqc_env["t"] += self.ctmqc_env["dt"]
                self.ctmqc_env["iter"] += 1

                t2 = time.time()

                # Progress output (unless in parallel mode)
                if (not self.para) or self.ctmqc_env["iter"] % 100 == 0:
                    self.allTimes["step"].append(t2 - t1)
                    avgTime = np.mean(self.allTimes["step"])
                    msg = "\rStep %i/%i  Time Taken = %.2gs" % (
                        istep,
                        nstep,
                        avgTime,
                    )
                    timeLeft = int((nstep - istep) * avgTime)
                    timeLeft = str(datetime.timedelta(seconds=timeLeft))
                    msg += "  Time Left = %s" % (timeLeft)
                    percentComplete = (float(istep) / float(nstep)) * 100
                    msg += "  %i%% Complete" % (percentComplete)
                    print(msg, end="\r")

            except (KeyboardInterrupt, SystemExit) as E:
                print(
                    "\n\n\n\n\n\n\n\n\n------------\n\n\n\n\n\n\n\n\n\n\n\n"
                )
                print("\n\nOk Exiting Safely")
                print(
                    "\n\n\n\n\n\n\n\n\n------------\n\n\n\n\n\n\n\n\n\n\n\n"
                )
                print(E)
                return

        # Final save after loop
        if self.tenSteps and self.ctmqc_env["iter"] % 10 == 0:
            self.__save_data()
        elif self.tenSteps is False:
            self.__save_data()

    def __calc_F(self):
        """
        Calculate total nuclear forces on each replica, combining:
          * Ehrenfest forces
          * optional CTMQC quantum-momentum force
          * optional Langevin force
        Flavours selected by Qlk_type string in the ctmqc_env list. 
        """
        for irep in range(self.ctmqc_env["nrep"]):
            # ----------------------------------------------------------
            # Ehrenfest / MASH forces
            # ----------------------------------------------------------
            Feh = benchmark_nucl_prop.calc_ehren_adiab_force(
                irep,
                self.ctmqc_env["adFrc"][irep],
                self.ctmqc_env["adPops"][irep],
                self.ctmqc_env,
            )

            Fqm = 0.0

            if self.ctmqc_env["do_SH"]:
                Feh = benchmark_nucl_prop.calc_CTMQCSH_force(
                    irep,
                    self.ctmqc_env["adFrc"][irep],
                    self.ctmqc_env["adPops"][irep],
                    self.ctmqc_env,
                )

            # ----------------------------------------------------------
            # Quantum-momentum force (various flavours)
            # ----------------------------------------------------------
            if self.ctmqc_env["do_QM_F"]:
                if self.ctmqc_env["Qlk_type"] == "update":
                    Qlk_update = self.ctmqc_env["Qlk_update"][irep]
                    QP_update = self.ctmqc_env["QP_update"][irep]
                    Gamma = self.ctmqc_env["Gamma"]
                    Fqm = benchmark_nucl_prop.calc_QM_force_update(
                        C=self.ctmqc_env["adPops"][irep],
                        QM=Qlk_update,
                        QP=QP_update,
                        Gamma=Gamma,
                        f=self.ctmqc_env["adMom"][irep],
                        ctmqc_env=self.ctmqc_env,
                    )
                elif self.ctmqc_env["Qlk_type"] == "DSH":
                    Qlk = self.ctmqc_env["Qlk"][irep, 0, 1]
                    Fqm = benchmark_nucl_prop.calc_QM_force_DSH(
                        C=self.ctmqc_env["adPops"][irep],
                        QM=Qlk,
                        f=self.ctmqc_env["adMom"][irep],
                        ctmqc_env=self.ctmqc_env,
                    )
                elif self.ctmqc_env["do_EC"]:
                    Qlk = self.ctmqc_env["Qlk"][irep, 0, 1]
                    Fqm = benchmark_nucl_prop.calc_QM_force(
                        C=self.ctmqc_env["adPops"][irep],
                        QM=Qlk,
                        f=self.ctmqc_env["adMom_EC"][irep],
                        ctmqc_env=self.ctmqc_env,
                    )
                elif self.ctmqc_env["doQM_NACV"]:
                    Qlk = self.ctmqc_env["Qlk"][irep, 0, 1]
                    Fqm = benchmark_nucl_prop.calc_full_QM_force(
                        C=self.ctmqc_env["adPops"][irep],
                        QM=Qlk,
                        f=self.ctmqc_env["adMom"][irep],
                        NACV=self.ctmqc_env["NACV"][irep],
                        ctmqc_env=self.ctmqc_env,
                    )
                    # print(Fqm)
                else:
                    Qlk = self.ctmqc_env["Qlk"][irep, 0, 1]
                    Fqm = benchmark_nucl_prop.calc_QM_force(
                        C=self.ctmqc_env["adPops"][irep],
                        QM=Qlk,
                        f=self.ctmqc_env["adMom"][irep],
                        ctmqc_env=self.ctmqc_env,
                    )

            # ----------------------------------------------------------
            # Langevin thermostat (optional)
            # ----------------------------------------------------------
            Ftot = float(Feh) + float(Fqm)

            if self.ctmqc_env["do_Langevin_F"]:
                F_Lan = benchmark_nucl_prop.calc_Langevin_force(
                    vel=self.ctmqc_env["vel"][irep],
                    gamma=self.ctmqc_env["friction_const"],
                    beta=self.ctmqc_env["beta"],
                    delta_t=self.ctmqc_env["dt"],
                )
                Ftot += float(F_Lan)

            # Store forces and accelerations
            self.ctmqc_env["F_eh"][irep] = Feh
            self.ctmqc_env["F_qm"][irep] = Fqm
            self.ctmqc_env["frc"][irep] = Ftot
            self.ctmqc_env["acc"][irep] = Ftot / self.ctmqc_env["mass"]
            # print((np.meanself.ctmqc_env['adPops']*self.ctmqc_env['E']-self.ctmqc_env['E_tm'])/(self.ctmqc_env['E']))

    def __prop_wf(self):
        """
        Propagate the electronic coefficients in the chosen basis and
        transform between adiabatic/diabatic as needed.
        """
        t1 = time.time()

        # --------------------------------------------------------------
        # Propagate WF in the chosen basis
        # --------------------------------------------------------------
        if self.adiab_diab == "adiab":
            if self.ctmqc_env["Qlk_type"] == "update":
                e_prop.do_adiab_prop_update(self.ctmqc_env)
            elif self.ctmqc_env["Qlk_type"] == "DSH":
                e_prop.do_adiab_prop_DSH(self.ctmqc_env)
            else:
                e_prop.do_adiab_prop(self.ctmqc_env)
        else:
            e_prop.do_diab_prop(self.ctmqc_env)

        t2 = time.time()

        # --------------------------------------------------------------
        # Check the norm (global)
        # --------------------------------------------------------------
        norm = np.sum(self.ctmqc_env["adPops"], axis=1)
        if any(norm > 30):
            print("Error in conserving the norm.")
            print("Norms for all reps [%s]" % (", ".join(norm.astype(str))))
            raise SystemExit("ERROR: Norm Cons")

        # --------------------------------------------------------------
        # Transform WF between adiabatic / diabatic
        # --------------------------------------------------------------
        if self.adiab_diab == "adiab":
            if self.ctmqc_env["renorm"]:
                e_prop.renormalise_all_coeffs(self.ctmqc_env["C"])
            e_prop.trans_adiab_to_diab(self.ctmqc_env)
        else:
            if self.ctmqc_env["renorm"]:
                e_prop.renormalise_all_coeffs(self.ctmqc_env["u"])
            e_prop.trans_diab_to_adiab(self.ctmqc_env)

        t3 = time.time()

        # --------------------------------------------------------------
        # Recompute adiabatic populations |C|^2
        # --------------------------------------------------------------
        # Don't use np.conjugate to calculate populations because if
        # the imaginary part is large there may be precision issues.
        adPops = abs(self.ctmqc_env["C"]) * abs(self.ctmqc_env["C"])
        if np.any(np.abs(adPops.imag) > 0):
            raise SystemExit("Something funny with adiabatic populations")
        self.ctmqc_env["adPops"] = adPops.real

        t4 = time.time()

        # Timing breakdown
        self.allTimes["wf_prop"].append(t2 - t1)
        self.allTimes["transform"].append(t3 - t2)
        self.allTimes["get pops"].append(t4 - t3)

    def __ctmqc_step(self):
        """
        Carry out a single CTMQC step:
          1. half-step velocity
          2. full-step position
          3. update QM quantities + WF
          4. recompute forces
          5. second half-step velocity
          6. update "tm" (time-marked) variables
        """
        dt = self.ctmqc_env["dt"]

        # Velocity-Verlet: first half-step in velocity
        self.ctmqc_env["vel"] += 0.5 * self.ctmqc_env["acc"] * dt
        # Full-step in position
        self.ctmqc_env["pos"] += self.ctmqc_env["vel"] * dt

        t1 = time.time()
        # Recompute Hamiltonian / NACV / adMom / Qlk etc.
        self.__calc_quantities()
        t2 = time.time()
        # Propagate electronic coefficients
        self.__prop_wf()
        t3 = time.time()
        # Recompute forces (Ehrenfest + QM + Langevin)
        self.__calc_F()
        
        # Additional changes necessary for frc. Based on edits by AD. 
        # print(self.ctmqc_env['frc'][0])
        # self.ctmqc_env['frc'] = self.ctmqc_env['frc'] - np.mean(self.ctmqc_env['F_qm'])
        # print(np.mean(self.ctmqc_env['F_qm']))

        # Velocity-Verlet: second half-step in velocity
        self.ctmqc_env["vel"] += 0.5 * self.ctmqc_env["acc"] * dt
        t4 = time.time()

        # Timing diagnostics
        self.allTimes["prep"].append(t2 - t1)
        self.allTimes["force"].append(t4 - t3)

        # Update time-marked copies
        self.__update_vars_step()

    def __update_vars_step(self):
        """
        Update time-marked variables in ctmqc_env:
        H_tm, U_tm, NACV_tm, E_tm, C_tm, Qlk_tm, Rlk_tm,
        adMom_tm, adMom_EC_tm, adMom_tm_tilde, sigma_tm, etc.
        
        Use deepcopy as in original M.Ellis version. 
        """
        self.ctmqc_env["H_tm"] = copy.deepcopy(self.ctmqc_env["H"])
        self.ctmqc_env["U_tm"] = copy.deepcopy(self.ctmqc_env["U"])

        if self.adiab_diab == "adiab":
            self.ctmqc_env["vel_tm"] = copy.deepcopy(self.ctmqc_env["vel"])
            self.ctmqc_env["NACV_tm"] = copy.deepcopy(self.ctmqc_env["NACV"])
            self.ctmqc_env["E_tm"] = copy.deepcopy(self.ctmqc_env["E"])
            # if self.ctmqc_env['Qlk_type'] == 'GWP_with_correction':
            self.ctmqc_env["C_tm"] = copy.deepcopy(self.ctmqc_env["C"])

        if self.ctmqc_env["do_QM_C"]:
            # New keys
            self.ctmqc_env["Qlk_update_tm"] = copy.deepcopy(
                self.ctmqc_env["Qlk_update_tm"]
            )
            self.ctmqc_env["QP_update_tm"] = copy.deepcopy(
                self.ctmqc_env["QP_update_tm"]
            )
            # -------------------------------------------------------------------
            self.ctmqc_env["Qlk_tm"] = copy.deepcopy(self.ctmqc_env["Qlk"])
            self.ctmqc_env["Rlk_tm"] = copy.deepcopy(self.ctmqc_env["Rlk"])
            self.ctmqc_env["adMom_tm"] = copy.deepcopy(self.ctmqc_env["adMom"])
            if self.ctmqc_env["do_EC"]:
                self.ctmqc_env["adMom_EC_tm"] = copy.deepcopy(
                    self.ctmqc_env["adMom_EC"]
                )
            self.ctmqc_env["adMom_tm_tilde"] = copy.deepcopy(
                self.ctmqc_env["adMom_tilde"]
            )
            self.ctmqc_env["sigma_tm"] = np.array(self.ctmqc_env["sigma"])

    def __save_data(self):
        """
        Save current step's data into the class arrays in RAM (not to disk).
        """
        istep = self.saveIter

        self.allR[istep] = self.ctmqc_env["pos"]
        self.allNACV[istep] = self.ctmqc_env["NACV"]
        self.allF[istep] = self.ctmqc_env["frc"]
        self.allFeh[istep] = self.ctmqc_env["F_eh"]
        self.allFqm[istep] = self.ctmqc_env["F_qm"]
        self.allE[istep] = self.ctmqc_env["E"]
        self.allC[istep] = self.ctmqc_env["C"]
        self.allu[istep] = self.ctmqc_env["u"]
        self.allAdPop[istep] = self.ctmqc_env["adPops"]
        self.allH[istep] = self.ctmqc_env["H"]
        self.allAdMom[istep] = self.ctmqc_env["adMom"]

        if self.ctmqc_env["do_EC"]:
            self.allAdMom_EC[istep] = self.ctmqc_env["adMom_EC"]

        self.allAdFrc[istep] = self.ctmqc_env["adFrc"]
        self.allv[istep] = self.ctmqc_env["vel"]

        # New saves
        self.allGamma[istep] = self.ctmqc_env["Gamma"]
        self.allQlk_update[istep] = self.ctmqc_env["Qlk_update"]
        self.allQP_update[istep] = self.ctmqc_env["QP_update"]
        # -------------------------------------------------------------
        self.allQlk[istep] = self.ctmqc_env["Qlk"]
        self.allRlk[istep] = self.ctmqc_env["Rlk"]
        self.allEffR[istep] = self.ctmqc_env["effR"]
        self.allSigma[istep] = self.ctmqc_env["sigma"]
        self.allSigmal[istep] = self.ctmqc_env["sigmal"]
        self.allRl[istep] = self.ctmqc_env["altR"]
        self.allAlphal[istep] = self.ctmqc_env["alphal"]
        self.allAlpha[istep] = self.ctmqc_env["alpha"]
        self.allClusters.append(self.ctmqc_env["clusters"])

        if self.ctmqc_env["Rlk_smooth"] == "taylor":
            self.allIsSpiking[istep] = self.ctmqc_env["isSpiking"]

        self.allt[istep] = self.ctmqc_env["t"]

        self.saveIter += 1

    def __chop_arrays(self):
        """
        Splice arrays to the appropriate size (up to self.saveIter).

        This is useful if the simulation terminates early or if the
        effective number of stored steps is less than nsteps+1.
        """
        self.ctmqc_env["iter"] -= 1

        self.allR = self.allR[: self.saveIter]
        self.allt = self.allt[: self.saveIter]
        self.allNACV = self.allNACV[: self.saveIter]
        self.allF = self.allF[: self.saveIter]
        self.allFeh = self.allFeh[: self.saveIter]
        self.allFqm = self.allFqm[: self.saveIter]
        self.allE = self.allE[: self.saveIter]
        self.allC = self.allC[: self.saveIter]
        self.allu = self.allu[: self.saveIter]
        self.allAdPop = self.allAdPop[: self.saveIter]
        self.allH = self.allH[: self.saveIter]
        self.allAdMom = self.allAdMom[: self.saveIter]

        if self.ctmqc_env["do_EC"]:
            self.allAdMom_EC = self.allAdMom_EC[: self.saveIter]

        self.allAdFrc = self.allAdFrc[: self.saveIter]
        self.allv = self.allv[: self.saveIter]

        self.allGamma = self.allGamma[: self.saveIter]
        self.allQlk_update = self.allQlk_update[: self.saveIter]
        self.allQP_update = self.allQP_update[: self.saveIter]

        self.allQlk = self.allQlk[: self.saveIter]
        self.allRlk = self.allRlk[: self.saveIter]
        self.allEffR = self.allEffR[: self.saveIter]
        self.allSigma = self.allSigma[: self.saveIter]
        self.allSigmal = self.allSigmal[: self.saveIter]
        self.allRl = self.allRl[: self.saveIter]
        self.allAlphal = self.allAlphal[: self.saveIter]
        self.allAlpha = self.allAlpha[: self.saveIter]

    def __checkS26(self):
        """
        Check the S26 equation (from Min et al.) if a CTMQC run is being performed.

        Uses l=0, k=1 and compares the sum of 2 Q_lk (f_k - f_l) C_k C_l
        to a small tolerance.
        
        BSH NB: This version uses "adPop" rather than "adPops", and may need to be
        updated for consistency with other benchmarked parameters.
        """
        l, k = 0, 1
        Qlk = self.ctmqc_env["Qlk"][:, l, k]
        fl = self.ctmqc_env["adMom"][:, l]
        fk = self.ctmqc_env["adMom"][:, k]
        Cl = self.ctmqc_env["adPop"][:, l]
        Ck = self.ctmqc_env["adPop"][:, k]

        if self.ctmqc_env["do_EC"]:
            fl = self.ctmqc_env["adMom_EC"][:, l]
            fk = self.ctmqc_env["adMom_EC"][:, k]

        S26 = 2 * Qlk * (fk - fl) * Ck * Cl
        S26 = np.sum(S26, axis=0)
        if S26 > 1e-5:
            print("\nS26 being violated!\n")
            raise SystemExit("S26 Error")

    def store_data(self):
        """
        Save all arrays to disk as NumPy binary files, plus a JSON
        metadata file (tullyInfo.json) with scalar and string parameters.
        """
        if not os.path.isdir(self.save_folder):
            os.makedirs(self.save_folder)

        names = [
            "pos",
            "time",
            "Ftot",
            "Feh",
            "Fqm",
            "E",
            "C",
            "u",
            "modC_squared",
            "H",
            "f",
            "Fad",
            "vel",
            "Qlk",
            "Rlk",
            "sigma",
            "sigmal",
            "NACV",
            "RI0",
            "effR",
            "alpha",
        ]
        arrs = [
            self.allR,
            self.allt,
            self.allF,
            self.allFeh,
            self.allFqm,
            self.allE,
            self.allC,
            self.allu,
            self.allAdPop,
            self.allH,
            self.allAdMom,
            self.allAdFrc,
            self.allv,
            self.allQlk,
            self.allRlk,
            self.allSigma,
            self.allSigmal,
            self.allNACV,
            self.allRl,
            self.allEffR,
            self.allAlpha,
        ]

        if self.ctmqc_env["do_EC"]:
            names.append("f_EC")
            arrs.append(self.allAdMom_EC)

        # Save arrays to npy files
        for name, arr in zip(names, arrs):
            savepath = "%s/%s" % (self.save_folder, name)
            # Can manually turn off the save below if necessary. 
            np.save(savepath, arr)

        saveTypes = (str, int, float)
        tullyInfo = {
            i: self.ctmqc_env[i]
            for i in self.ctmqc_env
            if isinstance(self.ctmqc_env[i], saveTypes)
        }
        tullyInfo["propagation_basis"] = BASIS

        # np.save("%s/tullyInfo" % self.save_folder, tullyInfo)
        with open("%s/tullyInfo.json" % self.save_folder, "w") as f:
            json.dump(tullyInfo, f)

    def __checkVV(self):
        """
        Check velocity-Verlet consistency by comparing velocities
        to the time-derivative of positions.

        Raises a SystemExit if discrepancies are too large.
        """
        dx_dt = np.gradient(self.allR, self.ctmqc_env["dt"], axis=0)
        diff = np.abs(self.allv - dx_dt)

        worstCase = np.max(diff)
        avgCase = np.mean(diff)
        bestCase = np.min(diff)
        std = np.std(diff)

        if (worstCase > 1e-6 and bestCase > 1e-18) or worstCase > 1e-5:
            msg = "ERROR: Velocity Verlet gives bad velocities / positions"
            msg += "\n\t-Time differentiated positions are different to velocities!"
            msg += "\n\t* Best case: %.2g" % bestCase
            msg += "\n\t* Worst case: %.2g" % worstCase
            msg += "\n\t* Mean case: %.2g +/- %.2g" % (avgCase, std)
            raise SystemExit(msg)

    def __finalise(self):
        """
        Final tidy-up after the propagation:
          * convert lists to numpy arrays,
          * chop arrays to the actual size used,
          * optionally save to disk,
          * optionally run velocity-Verlet consistency check,
          * print timing diagnostics.
        """
        self.allR = np.array(self.allR)
        self.allt = np.array(self.allt)

        # Chop arrays to the number of saved steps
        self.__chop_arrays()

        # Save data if requested and not in parallel
        if self.save_folder and not self.para:
            self.store_data()

        # Run tests on data (only after pure Ehrenfest; CTMQC normally fails VV)
        if (self.ctmqc_env["do_QM_F"] or self.ctmqc_env["iter"] < 10) is False:
            if self.tenSteps is False:
                self.__checkVV()

        # Print timing info if not parallel
        if not self.para:
            sumTime = np.sum(self.allTimes["step"])
            nstep = self.ctmqc_env["iter"]
            msg = (
                "\r                                                             "
            )
            msg += "                                                              "
            msg += "\n\n***\n"
            timeTaken = np.ceil(sumTime)
            timeTaken = str(datetime.timedelta(seconds=timeTaken))
            msg += "Steps = %i   Total Time Taken__prop_wf = %ss" % (
                nstep,
                timeTaken,
            )
            msg += "  Avg. Time Per Step = %.2gs" % np.mean(
                self.allTimes["step"]
            )
            msg += "  All Done!\n***\n"
            msg += "\n\nAverage Times:"
            print(msg)

        if self.save_folder is not False:
            print("Finished. Saving in %s" % self.save_folder)
        if not self.para:
            print_timings(self.allTimes, 1)

    def plot_avg_vel(self):
        """
        Plot x(t) for the first replica and fit a linear line to estimate
        the average velocity.
        
        BSH NB: Legacy plotting function within the command script which is 
        left here for completeness. This would require importing matplotlib 
        within the command script to correctly run. Plotting has subsequently 
        been moved to 'plot_benchmark_non_adiabatic.py'. 
        """
        x = self.allR[:, 0]
        t = self.allt
        fit = np.polyfit(t, x, 1)
        print(fit[0])

        # Requires matplotlib 
        # import matplotlib.pyplot as plt
        #plt.plot(t, x)
        #plt.plot(t, np.polyval(fit, t))

def get_norm_drift(runData):
    """
    Compute the drift of the norm over time for a given run.

    Fit a line to the average norm vs time and return the slope in scaled units.
    """
    Ndt = runData.ctmqc_env["dt"]
    allNorms = np.sum(runData.allAdPop, axis=2)  # sum over states
    avgNorms = np.mean(allNorms, axis=1)         # average over replicas
    fit = np.polyfit(runData.allt, avgNorms, 1)
    return fit[0] * 41341.3745758 * Ndt

def get_ener_drift(runData):
    """
    Compute the total energy drift for a run.

    Fit a line to average total energy vs time and return the slope in
    scaled units.
    """
    potE = np.sum(runData.allAdPop * runData.allE, axis=2)
    kinE = 0.5 * runData.ctmqc_env["mass"] * (runData.allv ** 2)
    totE = potE + kinE
    avgTotE = np.mean(totE, axis=1)
    Ndt = runData.ctmqc_env["dt"]
    fit = np.polyfit(runData.allt, avgTotE, 1)
    return fit[0] * Ndt * 41341.3745758

def save_vitals(runData):
    """
    Append norm and energy drift diagnostics for a run to normEnerDrift.csv.

    Columns:
        Model, CTMQC-variant, NRep, NuclDt, ElecDt, Norm drift, Ener drift, GitCommit
    """
    normEnerFile = "normEnerDrift.csv"
    firstLine = "Model,CTMQC,NRep,NuclDt,ElecDt,Norm,Ener,GitCommit\n"

    # Create file with header if it doesn't exist
    if not os.path.isfile(normEnerFile):
        with open(normEnerFile, "w") as f:
            f.write(firstLine)

    with open(normEnerFile, "a") as f:
        model = runData.ctmqc_env["tullyModel"]

        # CTMQC variant label
        CTMQC = "CTMQC"
        if not runData.ctmqc_env["do_QM_C"] and runData.ctmqc_env["do_QM_F"]:
            CTMQC = "n-CTMQC"
        elif not runData.ctmqc_env["do_QM_F"] and runData.ctmqc_env["do_QM_C"]:
            CTMQC = "e-CTMQC"
        elif (
            not runData.ctmqc_env["do_QM_F"]
            and not runData.ctmqc_env["do_QM_C"]
        ):
            CTMQC = "Ehrenfest"

        nrep = runData.ctmqc_env["nrep"]
        Ndt = runData.ctmqc_env["dt"]
        Edt = Ndt / float(runData.ctmqc_env["elec_steps"])
        norm = get_norm_drift(runData)
        ener = get_ener_drift(runData)

        # commit = subprocess.check_output(
        #     ['git', 'rev-parse', 'HEAD']
        # ).decode("utf-8").strip("\n")

        line = (str(model), CTMQC, nrep, str(Ndt), str(Edt), norm, ener)
        f.write("%s,%s,%i,%s,%s,%.2g,%.2g" % line)

def get_nproc(nSim, maxProcs):
    """
    Determine a sensible number of processes to use for parallel runs.

    We try to:
        * use at most maxProcs,
        * not exceed nSim,
        * keep nsim-per-proc roughly constant,
        * and slightly prefer fewer procs if it divides nSim nicely.

    NB: This assumes each process costs the same, which is approximately
    true due to the way work is divided.
    """
    if nSim <= maxProcs:
        return nSim

    nProc = min([nSim, maxProcs])
    nProc = min([nProc, mp.cpu_count()])
    sims_to_procs = np.ceil(nSim / nProc)

    for i in range(nProc + 1, 1, -1):
        if np.ceil(nSim / i) == sims_to_procs:
            nProc = i
        else:
            break

    if nProc > 1 and nSim % (nProc - 1) == 0:
        nProc -= 1

    return nProc

def para_doSim(iSim):
    """
    Wrapper for doSim used in multiprocessing.Pool.map.

    Parameters
    ----------
    iSim : int
        Simulation index.

    Returns
    -------
    CTMQC
        Finished CTMQC runData object.
    """
    print("Starting Simulation %i" % iSim)
    runData = doSim(iSim, para=True)
    print("Completed Simulation %i\n" % iSim)
    return runData

def doSim(iSim, para=False):
    """
    Run a single CTMQC/EF simulation for the iSim-th parameter set.

    Parameters
    ----------
    iSim : int
        Index into the global all_* parameter lists.
    para : bool
        If True, treat as part of a parallel run (reduced printing, etc).

    Returns
    -------
    CTMQC
        The CTMQC instance containing all trajectory data.
    """
    # --------------------------------------------------------------
    # Extract parameters for this simulation
    # --------------------------------------------------------------
    velMultiplier = all_velMultiplier[iSim]
    maxTime = all_maxTime[iSim]
    model = all_model[iSim]
    p_mean = all_p_mean[iSim]
    doCTMQC_C = all_doCTMQC_C[iSim]
    doCTMQC_F = all_doCTMQC_F[iSim]
    nRep = all_nRep[iSim]

    # Base velocity and position spreads
    v_mean = 5e-3 * velMultiplier
    pos_std = np.sqrt(2)    # Other previously used values: 20. / float(v_mean * mass), 1
    
    #pos_std = 15. / (v_mean * mass) #original default, kept for legacy

    v_std = 1.0 / (2000.0 * pos_std)
    s_std = 0

    # --------------------------------------------------------------
    # Initial electronic coefficients
    # --------------------------------------------------------------
    coeff = [[complex(1, 0), complex(0, 0)] for _ in range(nRep)]

    if BASIS == "diab":
        if model == 3 or model == 4:
            coeff = [[complex(0, 0), complex(1, 0)] for _ in range(nRep)]

    # Spin-boson style models
    if model == "SB" or model == "ASB":
        print("SB initialization")
        coeff = [
            [complex(1 / np.sqrt(2), 0), complex(1 / np.sqrt(2), 0)]
            for _ in range(nRep)
        ]
        v_std = 1 / np.sqrt(beta)
        pos_std = 1 / (np.sqrt(beta))

    if model == "SB_ET":
        v_std = 1 / np.sqrt(beta)
        pos_std = 1 / (np.sqrt(beta))
        coeff = [[complex(1, 0), complex(0, 0)] for _ in range(nRep)]

    # --------------------------------------------------------------
    # Sample initial nuclear positions and velocities
    # --------------------------------------------------------------
    rd.seed(seed_num)
    pos = [rd.gauss(p_mean, pos_std) for _ in range(nRep)]
    # vel = [v_mean for _ in range(nRep)]
    vel = [abs(rd.gauss(v_mean, v_std)) for _ in range(nRep)]
    print(pos)

    # Correct mean velocity to exactly v_mean if non-zero
    corrV = 1
    if np.mean(vel) != 0:
        corrV = v_mean / np.mean(vel)
    vel = np.array(vel) * corrV

    # Correct mean position to exactly p_mean if non-zero
    corrP = 1
    if np.mean(pos) != 0:
        corrP = p_mean / np.mean(pos)
    pos = np.array(pos) * corrP

    # Sample nuclear width sigma
    s_min = all_sig_min[iSim]
    sigma = [rd.gauss(s_min, s_std) for _ in range(nRep)]

    # --------------------------------------------------------------
    # Time step and electronic substeps
    # --------------------------------------------------------------
    elec_steps = 5
    if all_elec_steps:
        elec_steps = all_elec_steps[iSim]

    dt = 0.41341373336565040
    if all_dt:
        dt = all_dt[iSim]

    # --------------------------------------------------------------
    # Special initialisation for SB / ASB models (diabatic init)
    # --------------------------------------------------------------
    if model == "SB" or model == "ASB":
        print("SB initialization")
        vel = [rd.gauss(v_mean, v_std) for _ in range(nRep)]

        # If you do not want diabatic initialisation, comment out below.
        u_init = [[complex(1, 0), complex(0, 0)] for _ in range(nRep)]
        coeff = []

        for iRep in range(nRep):
            if model == "SB":
                H_i = Ham.create_SB(x=pos[iRep])
            else:
                H_i = Ham.create_SB_ET(x=pos[iRep])
            E, U = np.linalg.eigh(H_i)
            coeff.append(np.matmul(np.array(U.T), np.array(u_init[iRep])))

    # --------------------------------------------------------------
    # Build environment and run CTMQC / EF propagation
    # --------------------------------------------------------------
    ctmqc_env = setup(
        pos, vel, coeff, sigma, maxTime, model, doCTMQC_C, doCTMQC_F, dt, elec_steps
    )
    runData = CTMQC(ctmqc_env, rootFolder, mfolder_structure, para)

    # save_vitals(runData)

    # --------------------------------------------------------------
    # Energy drift and diagnostics
    # --------------------------------------------------------------
    potE = np.sum(runData.allAdPop * runData.allE, axis=2)
    kinE = 0.5 * runData.ctmqc_env["mass"] * (runData.allv ** 2)

    ## Edit by AD kept for consistency
    # v_s = np.array([runData.allv]*2).swapaxes(0,-1).swapaxes(0,1)
    # exchange_energy = np.sum(
    #     runData.allAdPop * np.array([runData.allE[0, :, :]] * len(kinE)),
    #     axis=2
    # ) - np.sum(runData.allAdPop * (runData.allAdMom * v_s), axis=2)

    totE = kinE + potE
    avgTotE = np.mean(totE, axis=1)
    Ndt = runData.ctmqc_env["dt"]
    fit = np.polyfit(runData.allt, avgTotE, 1)
    print(fit[0] * 4000)
    # * 41341.3745758 if you want the original scaling

    # plot.plotPops(runData, False, False,{}) # NB BSH plotting requires matplotlib
    print("Norm Drift: " + str(get_norm_drift(runData)))

    # --------------------------------------------------------------
    # Append a simple text record of drifts
    # --------------------------------------------------------------
    os.chdir(rootFolder)
    with open(
        "CTMQC_records_M1_high_"
        + str(atosec)
        + "as_"
        + method_str
        + ".txt",
        "a",
    ) as text_file:
        text_file.write(
            "\n"
            + "\n"
            + "Time Step [as]:     "
            + str(round(Ndt / 0.0413413745758))
            + "\n"
            + "Norm Drift:         "
            + str(get_norm_drift(runData))
            + "\n"
            + "Energy Drift [a.u]: "
            + str(fit[0])
            + "\n"
        )

    # plot.plotNorm(runData, f=False, a=False, params={}) # NB BSH plotting requires matplotlib
    # plot.plotS26(runData, f=False, a=False, params={})  # NB BSH plotting requires matplotlib

    return runData

# ---------------------------------------------------------------------------
# Main: run simulations (parallel or serial)
# ---------------------------------------------------------------------------
if nSim > 1 and do_parallel:
    import multiprocessing as mp

    nProc = get_nproc(nSim, 12)
    print("Using %i processes" % (nProc))
    pool = mp.Pool(nProc)
    # print("Doing %i sims with %i processes" % (nSim, nProc))

    # Divide runs into blocks of nProc simulations; after each block,
    # data is saved to reduce loss if something crashes.
    order_dict = get_time_taken_ordering_dict(
        all_nRep, all_maxTime, all_dt, all_elec_steps
    )

    all_SimSets = []
    newArr = []
    count = 0
    while count < len(order_dict):
        if count % nProc == 0:
            if len(newArr) > 0:
                all_SimSets.append(newArr)
                newArr = []
        newArr.append(order_dict[count])
        count += 1
    all_SimSets.append(newArr)

    print("Doing %i simulations" % count)
    for simulation_set in all_SimSets:
        allRunData = pool.map(para_doSim, simulation_set)
        print("\n\n\nCompleted all procs, writing data\n\n\n")
        for runData in allRunData:
            runData.create_folderpath()
            runData.store_data()

else:
    # Serial execution
    # import test
    for iSim in range(nSim):
        runData = doSim(iSim)
        # test.vel_is_diff_x(runData)

# ---------------------------------------------------------------------------
# Optional plotting when a single long run is done

# BSH NB: Kept for legacy but plotting is now disabled by default and moved to
# the 'plot_benchmark_non_adiabatic.py' file. To use this chunk import 
# matplotlib. 
# ---------------------------------------------------------------------------
if nSim == 1 and runData.ctmqc_env["iter"] > 50:
    # plot.plotRlk_gradRlk(runData)
    # plotPaper.params['tullyModel'] = runData.ctmqc_env['tullyModel']
    # plotPaper.params['momentum'] = (runData.allv[0, 0] / 0.0005) > 20
    # plotPaper.params['whichSimType'] = ['CTMQC']
    # plotPaper.params['whichQuantity'] = 'pops'
    # f, a = plotPaper.plot_data(plotPaper.params)
    # plot.plotPops(runData)
    # plot.plotPos(runData)
    # plot.plotNACV(runData)
    # plot.plotNorm(runData)
    # plot.plotRabi(runData)
    # plot.plotDeco(runData)
    # plot.plotSigma(runData)
    # plot.plotRlk_Rl(runData)
    # plot.plotNorm(runData)
    # plot.plotEcons(runData)
    # plot.plotSigmal(runData)
    # plot.plotQlk(runData)
    # plot.plotS26(runData)
    # plot.plotEpotTime(runData, range(0, runData.ctmqc_env['iter']),
    #                   saveFolder='/scratch/mellis/Pics')
    pass

# plt.show()

