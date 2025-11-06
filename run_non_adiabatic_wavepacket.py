#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct  3 11:35:41 2025

@author: benhumphries
"""

from __future__ import print_function

do_parallel=False
mfolder_structure = ['model', 'mom']
numRepeats=1
rootSaveFold = "."
all_dt = [2.0670687287875/(1*i) for i in range(5, 500)]
all_elec_steps = [10] * len(all_dt)

mass = 2000

mfolder_structure = ["ctmqc", 'model', 'mom']  # What the folderstructure of the outputted data looks like.
model_num=4
kinit=4.0#2.5#1.0#3.0#1.0#3.0#1.6#2.5#1.5
posinit=-20#-15#-8#-20
#posinit=0.0001

df_A    = 1e-4
df_gamma= 2

# ---- Helmholtz–Hodge projection ----
HH_enable       = True         # master on/off
HH_apply_to     = 'total' #'qm'          # 'qm' | 'qm+df' | 'total'
HH_bw_factor    = 1.5#0.8           # kernel bandwidth factor (× median sigma)
HH_reg_alpha    = 1e-8          # Tikhonov regularization
HH_remove_mean  = True          # remove any residual constant force offset

# --- CTMQC-DF (PoU) switches ---
DF_POU_ENABLE   = True#False         # master on/off
DF_POU_ENERGY_DRIVER = True  # keep total energy closed via U_density
# --- CTMQC-DF (full replacement) ---
DF_POU_REPLACE_QM   = True     # if True, replace CTMQC QM force with PoU pairwise CT force
DF_POU_PHASE_DRIVER = False     # if True, apply per-replica scalar phase to conserve energy
DF_POU_H_FACTOR = 0.25          # h = DF_POU_H_FACTOR * median(sigma)

#WARNING: The code 'corrects' mean velocities and positions when sampled, but the rescaling will rescale all
#to zero if the mean is exactly zero. If you want to start with 0 initial position and velocity then enter a
#small but finite number instead
maxtim=2000#2000#6000#1500#5000#1500#2500#4000#6000
do_Langevin_F=False # If you want Langevin thermostat
beta=0.3
#beta = 0.05
rootFolder = "Peter_trial"#"Ehrenfest_epsilon_1_test"
friction_const=2
doQM_NACV = False # Can keep this false
TD_sigma = False 

atosec=10
all_dt = [atosec/2*0.4134137457575/5]
all_elec_steps = [1] * len(all_dt)
all_nRep = [200] * numRepeats  # How many replicas
#all_model = [model_num] * numRepeats  # What tully model to use
all_model = [model_num] * numRepeats  # 'SB' picks SB model
all_velMultiplier = [kinit] * numRepeats  # What momentum to select (this is divided by 10 so type 3 for 30)
all_maxTime = [maxtim] * numRepeats  # How long to run for
all_p_mean = [posinit] * numRepeats  # The average initial position
all_doCTMQC_C = [True] * numRepeats  # Whether to use the coeff CTMQC equations
all_doCTMQC_F = [True]  * numRepeats  # Whether the use the frc CTMQC equations
all_sig_min = [2/(5**0.5)]#[0.4]


energy_corr=False # activates -E in CTMQC-E
grad_switch=False 
denom_thresh=0.0001#0.0001
# denom_thresh=0.05
rescale_vels=False # can keep false
do_SH=False # can keep false

renorm_it=True
E_or_norm="SB"
#E_or_norm="Model_1"
seed_num=1 #1
method_str="CTMQC_DI_2" #"Min17" #"CTMQC_DI" #"CTMQC_DI_2"

import numpy as np
import copy
#import matplotlib.pyplot as plt
import random as rd
import datetime
import time
import os
import collections
import re
import subprocess
import json
#import matplotlib.pyplot as plt
import hamiltonian as Ham
import nucl_prop
import elec_prop as e_prop
import QM_utils as qUt
from QM_utils import hh_project_conservative_1d, hh_potential_from_force
# from QM_utils import df_pou_force_and_energy_1d

BASIS = "adiab"
#"diab"

def _phase_match_evecs(U_prev, U_cur):
    """
    Flip columns of U_cur so each eigenvector has positive overlap
    with its predecessor U_prev. Shapes (M,M) → (M,M).
    """
    # overlap per eigenvector (column-wise inner product)
    ov = np.real(np.sum(U_prev.conj() * U_cur, axis=0))
    sgn = np.sign(ov)
    sgn[sgn == 0.0] = 1.0
    return U_cur * sgn  # broadcast over rows

def get_time_taken_ordering_dict(all_nrep, all_max_time,
                                 all_dt, all_elec_steps):
    """
    Will return a dictionary with the ordering of simulation times from low to
    high.
    """
    if all_dt is False:
        all_max_time = [i/0.41341373336565040 for i in all_max_time]
    else:
        all_max_time = [float(i)/dt for i, dt in zip(all_max_time, all_dt)]

    if all_elec_steps is False:
        all_elec_steps = [5 for i in range(len(all_nrep))]

    all_estimates = [nrep * max_time * elec_steps
                     for (nrep, max_time, elec_steps) in zip(all_nrep,
                                                             all_max_time,
                                                             all_elec_steps)]
    all_inds = list(range(len(all_estimates)))
    all_sorted_inds = {i: ind[1] for i, ind in enumerate(sorted(zip(all_estimates, all_inds)))}
    return all_sorted_inds



all_lens = [len(all_velMultiplier), len(all_maxTime),
            len(all_model), len(all_p_mean), len(all_doCTMQC_C),
            len(all_doCTMQC_F), len(all_nRep)]
if all_dt is not False: all_lens.append(len(all_dt))
if all_elec_steps is not False: all_lens.append(len(all_elec_steps))
nSim = min(all_lens)
print("Nsim = %i" % nSim)


# A quick dirty function to see how similar 2 floats are
def get_sig_figs_diff(num1, num2):
    min_len = min([len(re.sub("[^0-9]", "", str(num)))
                   for num in (num1, num2)])
    for sig_figs in range(1, 12):
        str1 = ("%."+'%i' % sig_figs +'g') % num1
        str2 = ("%."+'%i' % sig_figs +'g') % num2
        if sig_figs == min_len-1:
             break
        if str1 != str2:
            if sig_figs == 1:
                print("The numbers don't share any common s.f")
                return 0
            print("Same to %i sf" % sig_figs)
            return sig_figs

    print("The numbers are the same")
    return np.inf


def setup(pos, vel, coeff, sigma, maxTime, model, doCTMQC_C, doCTMQC_F, 
          dt=0.41341373336565040, elec_steps=5):

    coeffSymb = 'u' if BASIS == 'diab' else 'C'

    print(f"Nuclear Timestep = {dt:.4f} au ({dt*0.02418884254:.2g} fs | {dt*24.18884254:.2g} as)")
    print(f"Electronic Timestep = {dt/elec_steps:.4f} au ({(dt/elec_steps)*0.02418884254:.4f} fs | {(dt/elec_steps)*24.18884254:.2g} as))")
    print(f"Basis: {BASIS}, coeff symbol: {coeffSymb}")


    # All units must be atomic units
    ctmqc_env = {
            'pos': pos,  # Intial Nucl. pos | nrep |in bohr
            'vel': vel,  # Initial Nucl. veloc | nrep |au_v
            coeffSymb: coeff,  # Intial WF |nrep, 2| -
            'mass': mass,  # nuclear mass |nrep| au_m
            'tullyModel': model,  # Which model | | -
            'max_time': maxTime,  # Maximum time to simulate to | | au_t
            'dx': 1e-5,  # The increment for the NACV and grad E calc | | bohr
            'dt': dt,  # The timestep | |au_t
            'elec_steps': elec_steps,  # Num elec. timesteps per nucl. one | | -
            'do_QM_F': doCTMQC_F,  # Do the QM force
            'do_QM_C': doCTMQC_C,  # Do the QM force
            'do_sigma_calc': 'no',  # Dynamically adapt the value of sigma
            'use_Qpot': False, 
            'sigma': sigma,  # The value of sigma (width of gaussian)
            'const': 40,#5,  # The constant in the sigma calc (40 default)
            'nSmoothStep': 0,  # The number of steps to take to smooth the QM intercept
            'gradTol': 0.15,  # The maximum allowed gradient in Rlk in time. 0.15
            'renorm': renorm_it,  # Choose whether renormalise the wf:  default = True 
            'Qlk_type': 'Min17',#'NACV',  # What method to use to calculate the QM: Min17, sigmal
            'Rlk_smooth': '',  # Apply the smoothing algorithm to Rlk
            'do_EC':energy_corr,  #Activates CTMQC-E energy correction
            'QM_method':method_str,
            'do_Langevin_F': do_Langevin_F,
            'beta': beta,
            'friction_const': friction_const,
            'doQM_NACV': doQM_NACV, #Give the nacv*quantum momentum contributions
            'grad_switch': grad_switch,
            'do_SH': do_SH, #Use MASH force     
            'TD_sigma': TD_sigma, #Will use Gossel method if true           
            'denom_thresh': denom_thresh, #The denominator threshold for f_EC, equal to mv**2
            'rescale_vels':rescale_vels, # Rescales velocities and decoheres trajectories to the ground state if they drop below the threshold                
            'debug_df': False,
            'debug_df_only': False,
            'HH_enable': HH_enable,
            'HH_apply_to': HH_apply_to,
            'HH_bw_factor': HH_bw_factor,
            'HH_reg_alpha': HH_reg_alpha,
            'HH_remove_mean': HH_remove_mean,
            # --- CTMQC-DF (PoU) wiring ---
            'DF_POU_enable': DF_POU_ENABLE,
            'DF_POU_h_factor': DF_POU_H_FACTOR,
            'DF_POU_energy_driver': DF_POU_ENERGY_DRIVER,
            'DF_POU_replace_qm': DF_POU_REPLACE_QM,
            'DF_POU_phase_driver': DF_POU_PHASE_DRIVER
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
    bullets = ['*', '>', '#', '-', '+', '=']

    def print_line(line):
        line = line+" "*(max_len-len(line))
        print(line)

    tab = "    "
    for Tkey in timings_dict:
        if isinstance(timings_dict[Tkey], (dict, collections.OrderedDict)):
            line = "%s%s %s:" % (tab*ntabs, bullets[depth], Tkey)
            print_line(line)
            print_timings(timings_dict[Tkey], ntabs+1, depth=depth+1)
        elif isinstance(timings_dict[Tkey], (list,)):
            line = "%s%s %s:" % (tab*ntabs, bullets[depth], Tkey)
            str_num = "%.3f s" % np.mean(timings_dict[Tkey])
            line = line + " " * (max_len-26 -
                                 (len(line) + len(str_num))
                                 + ntabs*5) + str_num
            print_line(line)
        else:
            line = "%s%s %s:" % (tab*ntabs, bullets[depth], Tkey)
            str_num = "%.3f s" % timings_dict[Tkey]
            line = line + " " * (max_len-26 -
                                 (len(line) + len(str_num))
                                 + ntabs*5) + str_num
            print_line(line)
    return


class CTMQC(object):
    """
    Will carry out the full propagation from intialisation to end.
    """
    allR = []
    allt = []

    def __init__(self, ctmqc_env, root_folder = False,
                 folder_structure=['ctmqc', 'model', 'mom'], para=False):

        # Set everything up
        self.root_folder = root_folder
        if root_folder: self.root_folder = os.path.abspath(self.root_folder)
        self.ctmqc_env = ctmqc_env
        self.para = para
        self.save_folder = False
        self.folder_structure = folder_structure

        self.__init_tully_model()  # Set the correct Hamiltonian function
        self.__init_nsteps()  # Find how many steps to take
        self.__init_pos_vel_wf()  # set pos vel wf as arrays, get nrep
        self.__init_arrays()  # Create the arrays used
        self.__init_sigma()  # Will initialise the nuclear width
        if not para:
            self.create_folderpath()

        # Carry out the propagation
        self.__init_step()  # Get things prepared for RK4 (propagate positions)
        self.__main_loop()  # Loop over all steps and propagate
        self.__finalise()  # Finish up and tidy

    def create_folderpath(self):
        """
        Will determine where to store the data.

        Inputs: folder_sStructure [list <str>] a list of keys to the ctmqc_env
           dictionary that determines the folderstructure of the
           data folders.

        What it does: This function will create the folder that the data
           will be saved in and stored as an attribute named self.save_folder.

        How it works: This is based on the parameters that are inputted into
           the simulation so different runs are stored in different places
           that are easy to find.
        """
        if bool(self.root_folder) is False:
            self.save_folder = False
            return

        # First determine some special params
        CT_str = "Ehren"
        if self.ctmqc_env['do_QM_C'] and self.ctmqc_env['do_QM_F']:
           CT_str = "CTMQC"
        elif self.ctmqc_env['do_QM_F'] and not self.ctmqc_env['do_QM_C']:
           CT_str = "n-CTMQC"
        elif not self.ctmqc_env['do_QM_F'] and self.ctmqc_env['do_QM_C']:
           CT_str = "e-CTMQC"

        mom = round(self.ctmqc_env['mass'] * self.ctmqc_env['velInit'], 7)
        if int(mom) == mom: mom = int(mom)
        mom_str = "Kinit_%s" % (str(mom).replace(".", "x").strip())

        model_str = f"Model_{self.ctmqc_env['tullyModel']}"

        params = {i: str(i) + "=" + str(self.ctmqc_env[i]) for i in self.ctmqc_env}
        params['ctmqc'] = CT_str
        params['model'] = model_str
        params['mom'] = mom_str
        params['sigma'] = "Sig_%.3g" % np.mean(self.ctmqc_env['sigma'])

        # Create the folderpath from the structure given
        folderPath = "/".join([params[i] for i in self.folder_structure])
        self.save_folder = "%s/%s" % (self.root_folder, folderPath)

        # If the folder already exists then move the contents into a Repeat
        #  folder and create more Repeats
        if os.path.isdir(self.save_folder):
            # move any straggling files into a Repeat folder
            oSaveF = self.save_folder[:]
            self.save_folder = "%s/Repeat" % self.save_folder
            if not os.path.isdir(self.save_folder):
               os.mkdir(self.save_folder)
               for f in os.listdir(oSaveF):
                  oldFile = "%s/%s" % (oSaveF, f)
                  if os.path.isfile(oldFile) and '.npy' in oldFile:
                     os.rename(oldFile, "%s/%s" % (self.save_folder, f))

            # Create a new repeat
            count = 1
            oSaveF = self.save_folder[:]
            while os.path.isdir(self.save_folder):
                self.save_folder = oSaveF + "_%i" % count
                count += 1


    def __init_nsteps(self):
        """
        Will calculate the number of steps from the maximum time needed and the
        timestep.
        """
        max_time = self.ctmqc_env['max_time']
        dt = self.ctmqc_env['dt']
        nsteps = int(max_time // dt)
        self.ctmqc_env['nsteps'] = nsteps

    def __init_sigma(self):
        """
        Init the nuclear width
        """
        nrep = self.ctmqc_env['nrep']
        if isinstance(self.ctmqc_env['sigma'], float):
            self.ctmqc_env['sigma'] = [self.ctmqc_env['sigma']]
            self.ctmqc_env['sigma'] = [self.ctmqc_env['sigma']
                                       for i in range(nrep)]

        self.ctmqc_env['sigma'] = np.array(self.ctmqc_env['sigma'])
        self.ctmqc_env['sigma'] = self.ctmqc_env['sigma'][:nrep]
        self.ctmqc_env['sigma_tm'] = np.array(self.ctmqc_env['sigma'])
        self.ctmqc_env['const'] = float(self.ctmqc_env['const'])

    def __check_pos_vel_QM(self):
        """
        Checks whether there is any variation in the positions and velocities
        if the quantum momentum term is being used because if all positions are
        the same then the QM is 0.
        """
        if self.ctmqc_env['do_QM_F'] or self.ctmqc_env['do_QM_C']:
            v_std = np.std(self.ctmqc_env['vel'])
            pos_std = np.std(self.ctmqc_env['pos'])
            if pos_std == 0 and v_std == 0:
                print("\n\n\nWARNING\n\n")
                print("The initial positions and velocities are all the same,")
                print(" meaning that the quantum momentum will be 0. If this ")
                print("is OK then ignore this warning.\n\n")
                print("WARNING\n\n\n")

    def __init_pos_vel_wf(self):
        """
        Will get the number of replicas and atoms from the size of the R, v
        and u arrays. Will also check they are there and convert them to numpy
        arrays
        """
        changes = False
        # Check coeff array
        if 'u' in self.ctmqc_env:
            self.adiab_diab = "diab"
            self.ctmqc_env['u'] = np.array(self.ctmqc_env['u'])
            nrep, nstate = np.shape(self.ctmqc_env['u'])
        elif 'C' in self.ctmqc_env:
            self.adiab_diab = "adiab"
            self.ctmqc_env['C'] = np.array(self.ctmqc_env['C'])
            nrep, nstate = np.shape(self.ctmqc_env['C'])
        else:
            msg = "Can't find initial wavefunction\n\t"
            msg += "(specify this as 'u' or 'C')"
            raise SystemExit(msg)
        if nstate != 2:
            raise SystemExit("The models currently only work with 2 states")

        # Check pos array
        if 'pos' in self.ctmqc_env:
            self.ctmqc_env['pos'] = np.array(self.ctmqc_env['pos'],
                                             dtype=np.float64)
            nrep1, = np.shape(self.ctmqc_env['pos'])
            if nrep != nrep1: changes = True
            nrep = np.min([nrep1, nrep])
        else:
            msg = "Can't find initial positions\n\t"
            msg += "(specify this as 'pos')"
            raise SystemExit(msg)

        # Check pos array
        if 'vel' in self.ctmqc_env:
            self.ctmqc_env['velInit'] = np.mean(self.ctmqc_env['vel'])
            self.ctmqc_env['vel'] = np.array(self.ctmqc_env['vel'],
                                             dtype=np.float64)
            nrep1, = np.shape(self.ctmqc_env['vel'])

            if nrep != nrep1: changes = True
            nrep = np.min([nrep1, nrep])
        else:
            msg = "Can't find initial velocities\n\t"
            msg += "(specify this as 'vel')"
            raise SystemExit(msg)

        if changes:
            print("\n\nWARNING: Not all arrays have same num of replicas")
            print("Changing size of arrays so num of replicas is consistent\n")
            print("New Num Rep = %i" % nrep)
            print("\n")
            self.ctmqc_env['pos'] = self.ctmqc_env['pos'][:nrep]
            self.ctmqc_env['vel'] = self.ctmqc_env['vel'][:nrep]
            if 'u' in self.ctmqc_env:
                self.ctmqc_env['u'] = self.ctmqc_env['u'][:nrep, :]
            else:
                self.ctmqc_env['C'] = self.ctmqc_env['C'][:nrep, :]

        self.ctmqc_env['nrep'] = nrep
        self.ctmqc_env['nstate'] = nstate

#        print("\n\nNumber Replicas = %i\n\n" % nrep)
        self.__check_pos_vel_QM()  # Just check that the QM will be non-zero

    def __init_arrays(self):
        """
        Will fill the ctmqc_env dictionary with the correct sized arrays such
        as the force array
        """
        nrep = self.ctmqc_env['nrep']
        nstate, nstep = self.ctmqc_env['nstate'], self.ctmqc_env['nsteps'] + 1
        if 'mass' in self.ctmqc_env:
            self.ctmqc_env['mass'] = np.array(self.ctmqc_env['mass'])
        else:
            raise SystemExit("Mass not specified in startup")
        self.saveIter = 0
        self.tenSteps = False
        if nstep > 10000:
            nstep = int(np.ceil(nstep / 10)) + 1
            self.tenSteps = True

        if 'extrapolation' in self.ctmqc_env['Rlk_smooth']:
            nums = re.findall("[0-9]", self.ctmqc_env['Rlk_smooth'])
            self.ctmqc_env['polynomial_order'] = 4
            if len(nums) > 1:
                self.ctmqc_env['polynomial_order'] = int(''.join(nums))

        # For saving the data
        self.allR = np.zeros((nstep, nrep))
        self.allF = np.zeros((nstep, nrep))
        self.allNACV = np.zeros((nstep, nrep, nstate, nstate), dtype=complex)
        self.allFeh = np.zeros((nstep, nrep))
        self.allFqm = np.zeros((nstep, nrep))
        self.allt = np.zeros((nstep))
        self.allv = np.zeros((nstep, nrep))
        self.allE = np.zeros((nstep, nrep, nstate))
        self.allC = np.zeros((nstep, nrep, nstate), dtype=complex)
        self.allu = np.zeros((nstep, nrep, nstate), dtype=complex)
        self.allAdPop = np.zeros((nstep, nrep, nstate))
        self.allH = np.zeros((nstep, nrep, nstate, nstate))
        self.allAdMom = np.zeros((nstep, nrep, nstate))
        self.allUdf = np.zeros((nstep,), dtype=float)   # DF scalar energy per time step
        self.allFdf = np.zeros((nstep, nrep))   # DF force per replica per step
        self.allUhh = np.zeros((nstep,), dtype=float)   # HH scalar potential per time step
        self.allLambda = np.zeros((nstep, nrep), dtype=float)
        self.allF_hh_cons = np.zeros((nstep, nrep), dtype=float)
        self.allF_hh_sol  = np.zeros((nstep, nrep), dtype=float)
        
        # Berry potential
        
        # d = self.ctmqc_env['NACV']   # either (nrep, M, M) or (nrep, M, M, D)
        # if d.ndim == 3:
        #     self.ctmqc_env['A']    = np.zeros(self.ctmqc_env['nrep'], dtype=float)          # (nrep,)
        #     self.ctmqc_env['A_tm'] = np.zeros_like(self.ctmqc_env['A'])
        #     self.allA = np.zeros((nstep, self.ctmqc_env['nrep']), dtype=float)              # (nstep, nrep)
        # elif d.ndim == 4:
        #     D = d.shape[-1]
        #     self.ctmqc_env['A']    = np.zeros((self.ctmqc_env['nrep'], D), dtype=float)     # (nrep, D)
        #     self.ctmqc_env['A_tm'] = np.zeros_like(self.ctmqc_env['A'])
        #     self.allA = np.zeros((nstep, self.ctmqc_env['nrep'], D), dtype=float)           # (nstep, nrep, D)

        self.ctmqc_env['A']    = np.zeros(self.ctmqc_env['nrep'], dtype=float)          # (nrep,)
        self.ctmqc_env['A_tm'] = np.zeros_like(self.ctmqc_env['A'])
        self.allA = np.zeros((nstep, self.ctmqc_env['nrep']), dtype=float)              # (nstep, nrep)
        # TDPES
        self.ctmqc_env['epsilon'] = np.zeros(nrep, dtype=float)
        self.allEpsilon = np.zeros((nstep, nrep), dtype=float)
        # Phase 
        self.ctmqc_env['S'] = np.zeros(nrep, dtype=float)
        self.ctmqc_env['S_tm'] = np.zeros(nrep, dtype=float)
        self.allS = np.zeros((nstep, nrep), dtype=float)
        # Quantum potential        
        self.ctmqc_env['Qpot'] = np.zeros(nrep, dtype=float)
        self.allQpot = np.zeros((nstep, nrep), dtype=float)
        # dP/dt
        self.ctmqc_env['dP_dt'] = np.zeros(nrep, dtype=float)        
        self.alldP_dt = np.zeros((nstep, nrep), dtype=float)  
        # after you create C_tm etc.
        self.ctmqc_env['C_tm']  = np.zeros((self.ctmqc_env['nrep'], self.ctmqc_env['nstate']), dtype=complex)
        self.ctmqc_env['C_tm2'] = np.zeros_like(self.ctmqc_env['C_tm'])


        if self.ctmqc_env['do_EC']:
            self.allAdMom_EC = np.zeros((nstep, nrep, nstate))

        self.allAdFrc = np.zeros((nstep, nrep, nstate))
        #Quantum momentum for the update rule only has one state index
        self.allQlk_update = np.zeros((nstep, nrep, nstate, nstate))
        self.allQP_update = np.zeros((nstep, nrep, nstate, nstate))
        #Store gradient
        self.allGamma = (1/(all_sig_min[0]*2000))*np.ones((nstep, nstate, nstate))
        self.allQlk = np.zeros((nstep, nrep, nstate, nstate))
        self.allAlphal = np.zeros(nstep)
        self.allAlpha = np.zeros((nstep, nrep))
        self.allRlk = np.zeros((nstep, nstate, nstate))
        self.allEffR = np.zeros((nstep, nstate, nstate, nrep))
        if self.ctmqc_env['Rlk_smooth']=='taylor':
            self.allIsSpiking = np.zeros(nstep, dtype=bool)
        self.allClusters = []
        if self.ctmqc_env['Qlk_type'] == 'sigmal':
            self.allRl = np.zeros((nstep, nstate))
        elif self.ctmqc_env['Qlk_type'] == 'Min17':
            self.allRl = np.zeros((nstep, nrep))
        elif self.ctmqc_env['Qlk_type'] == 'update':
            #Setting default values
            self.allRl = np.zeros((nstep, nrep))
            self.ctmqc_env['isSpiking'] = False
        elif self.ctmqc_env['Qlk_type'] == 'NACV':
            self.allRl = np.zeros((nstep, nrep))
        elif self.ctmqc_env['Qlk_type'] == 'GWP_with_correction':
            self.allRl = np.zeros((nstep, nrep))
        elif self.ctmqc_env['Qlk_type'] == 'DSH':
            self.allRl = np.zeros((nstep, nrep))        
        else:
            raise SystemExit("Either use `sigmal`, `Min17` or 'update' for the Qlk_type")
        self.allSigma = np.zeros((nstep, nrep))
        self.allSigmal = np.zeros((nstep, nstate))

        # For propagating dynamics
        
        #New keys
        self.ctmqc_env['Gamma'] = np.zeros((nstate, nstate))
        self.ctmqc_env['Qlk_update'] = np.zeros((nrep, nstate, nstate))
        self.ctmqc_env['QP_update'] = np.zeros((nrep, nstate, nstate))
        #-------------------------
        self.ctmqc_env['frc'] = np.zeros((nrep))
        self.ctmqc_env['F_eh'] = np.zeros((nrep))
        self.ctmqc_env['F_qm'] = np.zeros((nrep))
        self.ctmqc_env['acc'] = np.zeros((nrep))
        self.ctmqc_env['H'] = np.zeros((nrep, nstate, nstate))
        self.ctmqc_env['NACV'] = np.zeros((nrep, nstate, nstate),
                                          dtype=complex)
        self.ctmqc_env['U_hh'] = 0.0
        self.ctmqc_env['clusters'] = {}
        self.ctmqc_env['E_tm'] = np.zeros((nrep, nstate))
        self.ctmqc_env['NACV_tm'] = np.zeros((nrep, nstate, nstate),
                                             dtype=complex)
        self.ctmqc_env['U'] = np.zeros((nrep, nstate, nstate))
        self.ctmqc_env['E'] = np.zeros((nrep, nstate))
        self.ctmqc_env['adFrc'] = np.zeros((nrep, nstate))
        self.ctmqc_env['adPops'] = np.zeros((nrep, nstate))
        self.ctmqc_env['adMom'] = np.zeros((nrep, nstate))
        self.ctmqc_env['adMom_tm'] = np.zeros((nrep, nstate))    
    
        if self.ctmqc_env['do_EC']:
            self.ctmqc_env['adMom_EC'] = np.zeros((nrep, nstate))    
            self.ctmqc_env['adMom_EC_tm'] = np.zeros((nrep, nstate))
        
        self.ctmqc_env['adMom_tilde'] = np.zeros((nrep, nstate))
        self.ctmqc_env['adMom_tm_tilde'] = np.zeros((nrep, nstate))        
        self.ctmqc_env['alpha'] = np.zeros((nrep))
        self.ctmqc_env['alphal'] = 0.0
        self.ctmqc_env['sigmal'] = np.zeros(nstate)
        self.ctmqc_env['effR'] = np.zeros((nstate, nstate, nrep))
        if self.ctmqc_env['Qlk_type'] == 'sigmal':
            self.ctmqc_env['altR'] = np.zeros(nstate)
        elif self.ctmqc_env['Qlk_type'] == 'Min17':
            self.ctmqc_env['altR'] = np.zeros(nrep)
        elif self.ctmqc_env['Qlk_type'] == 'update':
            self.ctmqc_env['altR'] = np.zeros(nrep)
        elif self.ctmqc_env['Qlk_type'] == 'NACV':
            self.ctmqc_env['altR'] = np.zeros(nrep)
        elif self.ctmqc_env['Qlk_type'] == 'GWP_with_correction':
            self.ctmqc_env['altR'] = np.zeros(nrep)
        elif self.ctmqc_env['Qlk_type'] == 'DSH':
            self.ctmqc_env['altR'] = np.zeros(nrep)
            #self.ctmqc_env['topological_phase'] = np.zeros((nrep, nstate))
        else:
            raise SystemExit("Either use `sigmal`, `Min17` or 'update' for the Qlk_type")
        #New keys
        self.ctmqc_env['Qlk_update_tm'] = np.zeros((nrep, nstate, nstate))
        self.ctmqc_env['QP_update_tm'] = np.zeros((nrep, nstate, nstate))
        #-------------------------------------------------------------
        self.ctmqc_env['Qlk'] = np.zeros((nrep, nstate, nstate))
        self.ctmqc_env['Qlk_tm'] = np.zeros((nrep, nstate, nstate))
        self.ctmqc_env['Rlk'] = np.zeros((nstate, nstate))
        self.ctmqc_env['Rlk_tm'] = np.zeros((nstate, nstate))
        

    def __init_tully_model(self):
        """
        Will put the correct tully model in the ctmqc_env dict
        """
        options = {1: Ham.create_H1, 2: Ham.create_H2,
                   3: Ham.create_H3, 4: Ham.create_H4,
                   'lin': Ham.create_Hlin, 'big': Ham.createBigHam,
                   'mult1': Ham.createManyCross,
                   'constHigh': Ham.constantHighCouplings, 'new_3':Ham.new_M3,
                   'SB': Ham.create_SB, 'ASB': Ham.create_ASB, "SB_ET" : Ham.create_SB_ET,
                   'SB_ELM':Ham.create_SB_ELM,
                  }
        if self.ctmqc_env['tullyModel'] in options:
            self.ctmqc_env['Hfunc'] = options[self.ctmqc_env['tullyModel']]
        else:
            print("Tully Model = %s" % str(self.ctmqc_env['tullyModel']))
            msg = "Incorrect tully model chosen. Choose from:\n\t*" % \
                    ('\n\t* '.join(options.keys()))
            raise SystemExit(msg)

    def __init_step(self):
        """
        Will carry out the initialisation step (just 1 step without
        wf propagation for RK4)
        """
        nrep = self.ctmqc_env['nrep']
        nstate = self.ctmqc_env['nstate']
        self.ctmqc_env['iSmoothStep'] = -1
        self.ctmqc_env['prevSpike'] = False
        self.ctmqc_env['t'] = 0
        self.ctmqc_env['iter'] = 0
        self.ctmqc_env['extrapCount'] = 0
        self.ctmqc_env['spike_region_count'] = 0
        self.ctmqc_env['poss_spike'] = False
        self.ctmqc_env['threshold'] = 9999
        #9999
        
        # Phase
        self.ctmqc_env['S'][:] = 0.0
        self.ctmqc_env['Qpot'][:] = 0.0
        
# =============================================================================
#         if self.ctmqc_env['Rlk_smooth'] == "RI0":
#             self.ctmqc_env['nSmoothStep'] = 0
# =============================================================================
        self.allTimes = {'step': [], 'force': [], 'wf_prop': [],
                         'transform': [], 'calcQM':[], 'prep': [],
                         "get pops": [],}

        # Calculate the Hamiltonian
        for irep in range(nrep):
            pos = self.ctmqc_env['pos'][irep]
            self.ctmqc_env['H'][irep] = self.ctmqc_env['Hfunc'](pos)
#            E, U = np.linalg.eigh(self.ctmqc_env['H'][irep])
#            self.ctmqc_env['E'][irep], self.ctmqc_env['U'][irep] = E, U
            E, U = np.linalg.eigh(self.ctmqc_env['H'][irep])
            # phase-match to previous frame if available
            if self.ctmqc_env['iter'] > 0:
                U_prev = self.ctmqc_env['U_tm'][irep]
                U = _phase_match_evecs(U_prev, U)
            self.ctmqc_env['E'][irep], self.ctmqc_env['U'][irep] = E, U


        # Transform the coefficieints
        if 'u' in self.ctmqc_env:
            #self.ctmqc_env['C'] = np.zeros((nrep, nstate),
            #                               dtype=complex)
            #e_prop.trans_diab_to_adiab(self.ctmqc_env)

            # A quick hack to simulate adiabatic ground state initialisation
            # using the diabatic propagation.
            self.ctmqc_env['C'] = np.array([[complex(1, 0), complex(0, 0)]
                                   for iRep in range(nrep)])
            self.ctmqc_env['u'] = np.zeros((nrep, nstate),
                                           dtype=complex)
            e_prop.trans_adiab_to_diab(self.ctmqc_env)
        else:
            self.ctmqc_env['u'] = np.zeros((nrep, nstate),
                                           dtype=complex)
            e_prop.trans_adiab_to_diab(self.ctmqc_env)

        # Calculate the QM, adMom, adPop, adFrc.
        if self.ctmqc_env['do_sigma_calc'].lower() == 'no':
           self.ctmqc_env['alpha'][:] = 1 / (2 * (self.ctmqc_env['sigma']**2))
        self.__calc_quantities()
        # Calculate the forces
        self.__calc_F()
        #Aaron EDIT:
        #self.ctmqc_env['frc'] = self.ctmqc_env['frc']-np.mean(self.ctmqc_env['F_qm']) 

        #END Aaron EDIT
        
        self.__update_vars_step()


    def __calc_quantities(self):
        """
        Will calculate the various paramters to feed into the force and
        electronic propagators. These are then saved in the ctmqc_env dict.
        """
        # Get adiabatic populations
        #adPops = np.conjugate(self.ctmqc_env['C']) * self.ctmqc_env['C']
        adPops = abs(self.ctmqc_env['C']) * abs(self.ctmqc_env['C'])
        if np.any(np.abs(adPops.imag) > 0):
            raise SystemExit("Something funny with adiabatic populations")
        self.ctmqc_env['adPops'] = adPops.real

        # Do for each rep
        for irep in range(self.ctmqc_env['nrep']):
            # Get Hamiltonian
            pos = self.ctmqc_env['pos'][irep]
            self.ctmqc_env['H'][irep] = self.ctmqc_env['Hfunc'](pos)


            # Get Eigen properties
#            E, U = np.linalg.eigh(self.ctmqc_env['H'][irep])
#            self.ctmqc_env['E'][irep], self.ctmqc_env['U'][irep] = E, U
            E, U = np.linalg.eigh(self.ctmqc_env['H'][irep])
            if self.ctmqc_env['iter'] > 0:
                U_prev = self.ctmqc_env['U_tm'][irep]
                U = _phase_match_evecs(U_prev, U)
            self.ctmqc_env['E'][irep], self.ctmqc_env['U'][irep] = E, U
            

            # Get adiabatic forces
            adFrc = qUt.calc_ad_frc(pos, self.ctmqc_env)
            self.ctmqc_env['adFrc'][irep] = adFrc

            # Get adiabatic NACV
            self.ctmqc_env['NACV'][irep] = Ham.calcNACV(irep,
                                                        self.ctmqc_env)

            # Get the QM quantities
            if self.ctmqc_env['do_QM_F'] or self.ctmqc_env['do_QM_C']:
                if all(Ck > self.ctmqc_env['threshold']
                        for Ck in self.ctmqc_env['adPops'][irep]):
                    self.ctmqc_env['adMom'][:, :] =  0.0
                    if self.ctmqc_env['do_EC']:
                        self.ctmqc_env['adMom_EC'] = 0.0

                doQM = True
                adMom = qUt.calc_ad_mom(self.ctmqc_env, irep, adFrc)
                self.ctmqc_env['adMom'][irep] = adMom
                if self.ctmqc_env['do_EC']:
                    adMom_EC = qUt.calc_ad_mom_EC(self.ctmqc_env, irep)
                    self.ctmqc_env['adMom_EC'] = adMom_EC
        #Calculating the topolical phase       
            #if self.ctmqc_env['Qlk_type'] == 'GWP_with_correction':
            #    self.ctmqc_env['topological_phase'][irep] = qUt.calc_topological_phase(self.ctmqc_env, irep)

        # Do for all reps
        t1 = time.time()
        if self.ctmqc_env['do_QM_F'] or self.ctmqc_env['do_QM_C']: # and doQM:
            #if self.ctmqc_env['do_sigma_calc']:
            #    qUt.calc_sigma(self.ctmqc_env)
            if self.ctmqc_env['Qlk_type'] == 'Min17':
                self.ctmqc_env['Qlk'] = qUt.calc_Qlk_Min17_opt(self)
            if self.ctmqc_env['Qlk_type'] == 'sigmal':
                self.ctmqc_env['Qlk'] = qUt.calc_Qlk_2state(self.ctmqc_env)
            if self.ctmqc_env['Qlk_type'] == 'update':
                self.ctmqc_env['Ql'] = qUt.calc_Ql_Update(self)
            if self.ctmqc_env['Qlk_type'] =='NACV':               
                self.ctmqc_env['Qlk'] = qUt.NACV_Qlk(self.ctmqc_env)
            if self.ctmqc_env['Qlk_type'] =='GWP_with_correction':
                self.ctmqc_env['Qlk'] = qUt.GWP_with_correction_Qlk(self.ctmqc_env)
            if self.ctmqc_env['Qlk_type'] =='DSH':
                self.ctmqc_env['Qlk'] = qUt.DSH_Qlk(self.ctmqc_env)   
            if self.ctmqc_env['Qlk_type'] == 'DENSITY':
                self.ctmqc_env['Qlk'] = qUt.Qlk_from_density_ratio(self.ctmqc_env)
        # # ---- Density-functional conservative mode hook ----
        
        # if self.ctmqc_env.get('QM_method') == 'DF_SPH':
        #     F_df, U_df = qUt.df_sph_force_and_energy_1d(
        #     self.ctmqc_env,
        #     A=self.ctmqc_env.get('df_A', 1.0),
        #     gamma=self.ctmqc_env.get('df_gamma', 2.0),
        #     )
        #     # Use as-is: F_df is a mechanical force (shape (nrep,))
        #     self.ctmqc_env['F_extra']   = np.asarray(F_df, float)
        #     self.ctmqc_env['U_density'] = float(U_df)
        # else:
        #     self.ctmqc_env['F_extra']   = 0.0
        #     self.ctmqc_env['U_density'] = 0.0


        # ---- Density-functional conservative modes ----
        Fextra_vec = 0.0
        U_density  = float(self.ctmqc_env.get('U_density_tm', 0.0))

        # (1) New: CTMQC-DF with PoU + pairwise work
        if bool(self.ctmqc_env.get('DF_POU_enable', False)):
            hfac = float(self.ctmqc_env.get('DF_POU_h_factor', 1.0))
            sigma = np.asarray(self.ctmqc_env.get('sigma', 1.0), float).ravel()
            h = (float(np.median(sigma[sigma > 0])) if np.any(sigma > 0) else 1.0) * hfac

            F_df, U_df = df_pou_force_and_energy_1d(
                self.ctmqc_env,
                h=float(h),
                use_energy_driver=bool(self.ctmqc_env.get('DF_POU_energy_driver', True))
            )
            Fextra_vec = np.asarray(F_df, float)
            U_density  = float(U_df)

        # (2) Legacy DF_SPH path (optional, based on your existing QM_method flag)
        elif (self.ctmqc_env.get('QM_method') == 'DF_SPH'
            and not self.ctmqc_env.get('DF_POU_replace_qm', False)):
            F_df, U_df = qUt.df_sph_force_and_energy_1d(
                self.ctmqc_env,
                A=self.ctmqc_env.get('df_A', 1.0),
                gamma=self.ctmqc_env.get('df_gamma', 2.0),
            )
            Fextra_vec = np.asarray(F_df, float)
            U_density  = float(U_df)

        # write back (even if off, keep keys consistent)
        self.ctmqc_env['F_extra']   = Fextra_vec
        self.ctmqc_env['U_density'] = U_density
        
        # --- CTMQC-DF full replacement hooks ---
        self.ctmqc_env['F_qm_override'] = None
        self.ctmqc_env['lambda_ct']     = None
        
#        if self.ctmqc_env.get('DF_POU_replace_qm', False):
#            self.ctmqc_env['U_density'] = 0.0

        if bool(self.ctmqc_env.get('DF_POU_replace_qm', False)):
            hfac = float(self.ctmqc_env.get('DF_POU_h_factor', 1.0))
            sigma = np.asarray(self.ctmqc_env.get('sigma', 1.0), float).ravel()
            h = (float(np.median(sigma[sigma > 0])) if np.any(sigma > 0) else 1.0) * hfac
        
            F_ct, P_i = qUt.df_pou_ct_force_and_power_1d(self.ctmqc_env, h=h)
            self.ctmqc_env['F_qm_override'] = np.asarray(F_ct, float)      # (nrep,)
            self.ctmqc_env['lambda_ct']     = np.asarray(P_i,  float)      # (nrep,)
            
            # --- make DF force conservative and build its scalar potential U_DF ---
            Rvec  = np.asarray(self.ctmqc_env['pos'], float).ravel()
            alpha = float(self.ctmqc_env.get('HH_reg_alpha', 1e-8))
            # bandwidth consistent with your PoU h choice
            F_cons, F_sol, _ = hh_project_conservative_1d(Rvec, self.ctmqc_env['F_qm_override'], h=h, alpha=alpha)
            phi_df = hh_potential_from_force(Rvec, F_cons)  # returns nodal φ; F_cons = -∂φ/∂R
        
            # use the conservative force, and store a scalar DF energy for the ledger
            self.ctmqc_env['F_qm_override'] = F_cons
            self.ctmqc_env['U_density']     = float(np.mean(phi_df))  # or keep full field if you prefer


        self.allTimes['calcQM'].append(time.time() - t1)
#        print("\n")

    def __main_loop(self):
        """
        Will loop over all steps and propagate the dynamics
        """
        nstep = self.ctmqc_env['nsteps']

        for istep in range(nstep):
            try:
                t1 = time.time()
                if self.tenSteps and self.ctmqc_env['iter'] % 10 == 0:
                   self.__save_data()
                elif self.tenSteps is False:
                   self.__save_data()
                self.__ctmqc_step()
                self.ctmqc_env['t'] += self.ctmqc_env['dt']
                self.ctmqc_env['iter'] += 1

                t2 = time.time()

                # Print some useful info (if not doing parallel sims)
                if not self.para or self.ctmqc_env['iter'] % 100 == 0:
                    self.allTimes['step'].append(t2 - t1)
                    avgTime = np.mean(self.allTimes['step'])
                    msg = "\rStep %i/%i  Time Taken = %.2gs" % (istep, nstep,
                                                                avgTime)
                    timeLeft = int((nstep - istep) * avgTime)
                    timeLeft = str(datetime.timedelta(seconds=timeLeft))
                    msg += "  Time Left = %s" % (timeLeft)
                    percentComplete = (float(istep) / float(nstep)) * 100
                    msg += "  %i%% Complete" % (percentComplete)
        #            print(" "*200, end="\r")
                    print(msg,
                          end="\r")

            except (KeyboardInterrupt, SystemExit) as E:
                print("\n\n\n\n\n\n\n\n\n------------\n\n\n\n\n\n\n\n\n\n\n\n")
                print("\n\nOk Exiting Safely")
                print("\n\n\n\n\n\n\n\n\n------------\n\n\n\n\n\n\n\n\n\n\n\n")
                print(E)
                return
        if self.tenSteps and self.ctmqc_env['iter'] % 10 == 0:
           self.__save_data()
        elif self.tenSteps is False:
           self.__save_data()

#     def __calc_F(self):
#         """
#         Will calculate the force on the nuclei
#         """
#         for irep in range(self.ctmqc_env['nrep']):
#             # Get Ehrenfest Forces
#             Feh = nucl_prop.calc_ehren_adiab_force(
#                                          irep,
#                                          self.ctmqc_env['adFrc'][irep],
#                                          self.ctmqc_env['adPops'][irep],
#                                          self.ctmqc_env)

#             Fqm = 0.0
#             if self.ctmqc_env['do_SH']:
#                 Feh = nucl_prop.calc_CTMQCSH_force(
#                                          irep,
#                                          self.ctmqc_env['adFrc'][irep],
#                                          self.ctmqc_env['adPops'][irep],
#                                          self.ctmqc_env)

#             if self.ctmqc_env['do_QM_F']:
#                 if self.ctmqc_env['Qlk_type'] == 'update':
#                     Qlk_update = self.ctmqc_env['Qlk_update'][irep]
#                     QP_update = self.ctmqc_env['QP_update'][irep]
#                     Gamma = self.ctmqc_env['Gamma']
#                     Fqm = nucl_prop.calc_QM_force_update(C=self.ctmqc_env['adPops'][irep],QM=Qlk_update, QP = QP_update, Gamma = Gamma, f=self.ctmqc_env['adMom'][irep],ctmqc_env=self.ctmqc_env)
#                 elif self.ctmqc_env['Qlk_type'] == 'DSH':
#                     Qlk = self.ctmqc_env['Qlk'][irep, 0, 1]
#                     Fqm = nucl_prop.calc_QM_force_DSH(C=self.ctmqc_env['adPops'][irep],
#                                              QM=Qlk,
#                                              f=self.ctmqc_env['adMom'][irep],
#                                              ctmqc_env=self.ctmqc_env)
#                 elif self.ctmqc_env['do_EC']:
#                     Qlk = self.ctmqc_env['Qlk'][irep, 0, 1]
#                     Fqm = nucl_prop.calc_QM_force(
#                                              C=self.ctmqc_env['adPops'][irep],
#                                              QM=Qlk,
#                                              f=self.ctmqc_env['adMom_EC'][irep],
#                                              ctmqc_env=self.ctmqc_env)
                
#                 elif self.ctmqc_env['doQM_NACV']:
#                     Qlk = self.ctmqc_env['Qlk'][irep, 0, 1]
#                     Fqm = nucl_prop.calc_full_QM_force(
#                                              C=self.ctmqc_env['adPops'][irep],
#                                              QM=Qlk,
#                                              f=self.ctmqc_env['adMom'][irep],
#                                              NACV = self.ctmqc_env['NACV'][irep],
#                                              ctmqc_env=self.ctmqc_env)

#                     #print(Fqm)

#                 else:    
#                     Qlk = self.ctmqc_env['Qlk'][irep, 0, 1]
#                     Fqm = nucl_prop.calc_QM_force(
#                                              C=self.ctmqc_env['adPops'][irep],
#                                              QM=Qlk,
#                                              f=self.ctmqc_env['adMom'][irep],
#                                              ctmqc_env=self.ctmqc_env)

#             Ftot = float(Feh) + float(Fqm)
#             Fextra = self.ctmqc_env.get('F_extra', 0.0)
#             if np.ndim(Fextra) == 0:
#                 Ftot += float(Fextra)
#             else:
#                 Ftot += float(Fextra[irep])
                
                
#             # Decide what we want to project with HH
#             apply_HH = bool(self.ctmqc_env.get('HH_enable', False))
#             if apply_HH:
#                 target = self.ctmqc_env.get('HH_apply_to', 'qm')
#                 Rvec   = self.ctmqc_env['pos']
#                 bw_fac = float(self.ctmqc_env.get('HH_bw_factor', 1.0))
#                 alpha  = float(self.ctmqc_env.get('HH_reg_alpha', 1e-8))
#                 rm_mean = bool(self.ctmqc_env.get('HH_remove_mean', True))

#             # build the vector to project over ALL replicas at once
#             if target == 'qm':
#                 F_target_all = np.array(self.ctmqc_env['F_qm'], dtype=float)  # previous step value OK (will overwrite)
#             elif target == 'qm+df':
#                 F_target_all = np.array(self.ctmqc_env['F_qm'], dtype=float) + np.array(self.ctmqc_env.get('F_extra', 0.0), dtype=float)
#             elif target == 'total':
#                 F_target_all = np.array(self.ctmqc_env['F_eh'], dtype=float) + np.array(self.ctmqc_env['F_qm'], dtype=float) + np.array(self.ctmqc_env.get('F_extra', 0.0), dtype=float)
#             else:
#                 F_target_all = None

#             if F_target_all is not None:
#                 # choose bandwidth from sigmas (median) and a factor
#                 sigma = np.asarray(self.ctmqc_env.get('sigma', 1.0), float).ravel()
#                 h = float(np.median(sigma[sigma > 0])) if np.any(sigma > 0) else 1.0
#                 h *= bw_fac

#             # project once (vectorized outside the per-replica scalar loop)
#             from QM_utils import hh_project_conservative_1d
#             F_cons_all, F_sol_all, _a = hh_project_conservative_1d(Rvec, F_target_all, h=h, alpha=alpha)

#             if rm_mean:
#                 # Remove any residual constant bias (no net translation)
#                 F_cons_all = F_cons_all - np.mean(F_cons_all)

#             # now map back into the components according to the chosen target
#             if target == 'qm':
#                 # replace *only* the QM piece by its conservative projection
#                 self.ctmqc_env['F_qm'] = F_cons_all
#             elif target == 'qm+df':
#                 # keep DF as-is; fold difference into QM to preserve total
#                 self.ctmqc_env['F_qm'] = F_cons_all - np.array(self.ctmqc_env.get('F_extra', 0.0), float)
#             elif target == 'total':
#                 # overwrite total; later we recompute component bookkeeping
#                 pass

#             if apply_HH and target == 'total':
#                 Ftot_vec = F_cons_all  # the conservative projection of total
#                 Ftot = float(Ftot_vec[irep])
#                 # Re-assign components for logging if you like:
#                 self.ctmqc_env['F_eh'][irep] = Feh
#                 self.ctmqc_env['F_qm'][irep] = Ftot - Feh - Fextra
#             else:
#                 # normal composition with (possibly) projected F_qm
#                 Ftot = float(Feh + self.ctmqc_env['F_qm'][irep] + Fextra)

#             self.ctmqc_env['F_eh'][irep] = Feh
#             self.ctmqc_env['F_qm'][irep] = float(self.ctmqc_env['F_qm'][irep])
#             self.ctmqc_env['frc'][irep]  = Ftot
#             self.ctmqc_env['acc'][irep]  = Ftot / self.ctmqc_env['mass']

# ##### End HH

#             if self.ctmqc_env['do_Langevin_F']:
#                F_Lan = nucl_prop.calc_Langevin_force(vel = self.ctmqc_env['vel'][irep],
#                                                       gamma = self.ctmqc_env['friction_const'],
#                                                       beta = self.ctmqc_env['beta']           ,
#                                                       delta_t = self.ctmqc_env['dt']) 
#                Ftot += float(F_Lan)



#             self.ctmqc_env['F_eh'][irep] = Feh
#             self.ctmqc_env['F_qm'][irep] = Fqm
#             self.ctmqc_env['frc'][irep] = Ftot
#             self.ctmqc_env['acc'][irep] = Ftot/self.ctmqc_env['mass']
            
#             if self.ctmqc_env.get('debug_df_only', False):
#                 Feh = 0.0
#                 Fqm = 0.0
#             if self.ctmqc_env.get('debug_df', False) and irep == 0:
#                 Fdf = float(np.asarray(self.ctmqc_env.get('F_extra', 0.0))[0] if np.ndim(self.ctmqc_env.get('F_extra', 0.0)) else self.ctmqc_env.get('F_extra', 0.0))
#                 print(
#                     f"[step {self.ctmqc_env['iter']:5d}] "
#                     f"Feh={Feh: .3e}  Fqm={Fqm: .3e}  Fdf={Fdf: .3e}  "
#                     f"Ftot={Ftot: .3e}  acc={self.ctmqc_env['acc'][0]: .3e}"
#                     )

#             #print((np.meanself.ctmqc_env['adPops']*self.ctmqc_env['E']-self.ctmqc_env['E_tm'])/(self.ctmqc_env['E']))

    def __calc_F(self):
        """Assemble nuclear forces; optional DF_SPH and HH projection."""
        nrep = int(self.ctmqc_env['nrep'])
        M    = float(np.asarray(self.ctmqc_env['mass']).ravel()[0])
    
        # --- allocate component arrays ---
        F_eh = np.zeros(nrep, float)
        F_qm = np.zeros(nrep, float)
    
        # Normalize DF term to a vector
        Fextra = np.asarray(self.ctmqc_env.get('F_extra', 0.0), float)
        F_df = np.full(nrep, float(Fextra), float) if Fextra.ndim == 0 else Fextra.astype(float)
    
        # --- per-replica: Ehrenfest + QM pieces ---
        for irep in range(nrep):
            # Ehrenfest (or CTMQC-SH)
            Feh = nucl_prop.calc_ehren_adiab_force(
                irep, self.ctmqc_env['adFrc'][irep],
                self.ctmqc_env['adPops'][irep], self.ctmqc_env
            )
            if self.ctmqc_env.get('do_SH', False):
                Feh = nucl_prop.calc_CTMQCSH_force(
                    irep, self.ctmqc_env['adFrc'][irep],
                    self.ctmqc_env['adPops'][irep], self.ctmqc_env
                )
            F_eh[irep] = float(Feh)
    
            # QM force (choose active flavor)
            Fqm = 0.0
            if self.ctmqc_env.get('do_QM_F', False):
                if self.ctmqc_env.get('Qlk_type') == 'update':
                    Fqm = nucl_prop.calc_QM_force_update(
                        C=self.ctmqc_env['adPops'][irep],
                        QM=self.ctmqc_env['Qlk_update'][irep],
                        QP=self.ctmqc_env['QP_update'][irep],
                        Gamma=self.ctmqc_env['Gamma'],
                        f=self.ctmqc_env['adMom'][irep],
                        ctmqc_env=self.ctmqc_env
                    )
                elif self.ctmqc_env.get('Qlk_type') == 'DSH':
                    Fqm = nucl_prop.calc_QM_force_DSH(
                        C=self.ctmqc_env['adPops'][irep],
                        QM=self.ctmqc_env['Qlk'][irep, 0, 1],
                        f=self.ctmqc_env['adMom'][irep],
                        ctmqc_env=self.ctmqc_env
                    )
                elif self.ctmqc_env.get('do_EC', False):
                    Fqm = nucl_prop.calc_QM_force(
                        C=self.ctmqc_env['adPops'][irep],
                        QM=self.ctmqc_env['Qlk'][irep, 0, 1],
                        f=self.ctmqc_env['adMom_EC'][irep],
                        ctmqc_env=self.ctmqc_env
                    )
                elif self.ctmqc_env.get('doQM_NACV', False):
                    Fqm = nucl_prop.calc_full_QM_force(
                        C=self.ctmqc_env['adPops'][irep],
                        QM=self.ctmqc_env['Qlk'][irep, 0, 1],
                        f=self.ctmqc_env['adMom'][irep],
                        NACV=self.ctmqc_env['NACV'][irep],
                        ctmqc_env=self.ctmqc_env
                    )
                else:
                    Fqm = nucl_prop.calc_QM_force(
                        C=self.ctmqc_env['adPops'][irep],
                        QM=self.ctmqc_env['Qlk'][irep, 0, 1],
                        f=self.ctmqc_env['adMom'][irep],
                        ctmqc_env=self.ctmqc_env
                    )
            F_qm[irep] = float(Fqm)

        # Make sure Fqm.npy reflects the actual DF_POU replacement force
        if self.ctmqc_env.get('DF_POU_replace_qm', False):
            F_used = self.ctmqc_env.get('F_qm_override')
            if F_used is not None:
                self.ctmqc_env['F_qm'] = np.asarray(F_used, float)
    
        if self.ctmqc_env.get('F_qm_override') is not None:
            F_qm = np.asarray(self.ctmqc_env['F_qm_override'], float)
            # ensure we don't double-count in F_extra:
            self.ctmqc_env['F_qm'] = F_qm.copy()
            F_df = np.zeros_like(F_qm)

        v = np.asarray(self.ctmqc_env['vel'], float)
        F_used = np.asarray(self.ctmqc_env['F_qm'], float)          # the force that actually drives nuclei
        lam_saved = self.ctmqc_env.get('lambda_ct')                 # what you wrote to file (shape (nrep,))
        if lam_saved is not None:
            lam_from_force = F_used * v                             # instantaneous power per replica
            self.ctmqc_env['lambda_from_force'] = lam_from_force    # keep for saving/plotting
            # quick sanity (replica 0):
            if self.ctmqc_env.get('debug_df', False):
                print(f"[λ check] lam_saved[0]={lam_saved[0]:+.3e}  F·v[0]={lam_from_force[0]:+.3e}")
    

        # --- compose total BEFORE HH ---
        F_tot = F_eh + F_qm + F_df
    
        # --- optional Helmholtz–Hodge projection (do once, on vectors) ---
        if bool(self.ctmqc_env.get('HH_enable', False)):
            target = self.ctmqc_env.get('HH_apply_to', 'qm')   # 'qm'|'qm+df'|'total'
            Rvec   = np.asarray(self.ctmqc_env['pos'], float).ravel()
            sigma  = np.asarray(self.ctmqc_env.get('sigma', 1.0), float).ravel()
            bwfac  = float(self.ctmqc_env.get('HH_bw_factor', 1.0))
            alpha  = float(self.ctmqc_env.get('HH_reg_alpha', 1e-8))
            rm_mean = bool(self.ctmqc_env.get('HH_remove_mean', True))
            h = (float(np.median(sigma[sigma > 0])) if np.any(sigma > 0) else 1.0) * bwfac
        
            # choose target field
            if target == 'qm':
                F_target = F_qm
            elif target == 'qm+df':
                F_target = F_qm + F_df
            elif target == 'total':
                F_target = F_tot
            else:
                F_target = None
        
            if F_target is not None:
                F_cons, F_sol, _a = hh_project_conservative_1d(Rvec, F_target, h=h, alpha=alpha)
                diff = np.max(np.abs(F_cons - F_target))
                if self.ctmqc_env.get('debug_df', False):
                    print(f"[HH] target={target:>6s}  max|ΔF|={diff:.3e}  h={h:.3g}  α={alpha:.1e}")

                if rm_mean:
                    F_cons = F_cons - np.mean(F_cons)
        
                # map back to components
                if target == 'qm':
                    F_qm = F_cons
                    F_tot = F_eh + F_qm + F_df
                elif target == 'qm+df':
                    F_qm = F_cons - F_df
                    F_tot = F_eh + F_qm + F_df
                elif target == 'total':
                    F_tot = F_cons
                    F_qm  = F_tot - F_eh - F_df  # bookkeeping
        
                # --- build scalar HH potential φ so that F_cons = -∂φ/∂R ---
                phi_hh = hh_potential_from_force(Rvec, F_cons)
                # store a single scalar per step (mean over reps is a stable choice)
                self.ctmqc_env['U_hh'] = float(np.mean(phi_hh))
        
                # optional: keep diagnostics
                self.ctmqc_env['F_hh_cons'] = F_cons
                self.ctmqc_env['F_hh_sol']  = F_sol
    
        # --- Langevin (after HH) ---
        if self.ctmqc_env.get('do_Langevin_F', False):
            F_lan = np.zeros(nrep, float)
            for irep in range(nrep):
                F_lan[irep] = float(nucl_prop.calc_Langevin_force(
                    vel=self.ctmqc_env['vel'][irep],
                    gamma=self.ctmqc_env['friction_const'],
                    beta=self.ctmqc_env['beta'],
                    delta_t=self.ctmqc_env['dt']
                ))
            F_tot = F_tot + F_lan
            self.ctmqc_env['F_lan'] = F_lan
        else:
            self.ctmqc_env['F_lan'] = np.zeros(nrep, float)
    
        # --- write back & kinematics ---
        self.ctmqc_env['F_eh']    = F_eh
        self.ctmqc_env['F_qm']    = F_qm
        self.ctmqc_env['F_extra'] = F_df
        self.ctmqc_env['frc']     = F_tot
        self.ctmqc_env['acc']     = F_tot / M
    
        # debug print (replica 0)
        if self.ctmqc_env.get('debug_df', False) and nrep > 0:
            i0 = 0
            print(
                f"[step {self.ctmqc_env['iter']:5d}] "
                f"Feh={F_eh[i0]: .3e}  Fqm={F_qm[i0]: .3e}  Fdf={F_df[i0]: .3e}  "
                f"Ftot={F_tot[i0]: .3e}  acc={self.ctmqc_env['acc'][i0]: .3e}"
            )


    def __prop_wf(self):
        """
        Will propagate the wavefunction in the correct basis and transform the
        coefficients.
        """
        # Propagate WF
        t1 = time.time()
        if self.adiab_diab == 'adiab':
            if self.ctmqc_env['Qlk_type'] == 'update':
                e_prop.do_adiab_prop_update(self.ctmqc_env)
            elif self.ctmqc_env['Qlk_type'] == 'DSH':
                e_prop.do_adiab_prop_DSH(self.ctmqc_env)
            else:    
                e_prop.do_adiab_prop(self.ctmqc_env)
        else:
            e_prop.do_diab_prop(self.ctmqc_env)
        t2 = time.time()
        #!!! You can try to fix the population transfer problem by subtracting the average here.
        # Check the norm
        norm = np.sum(self.ctmqc_env['adPops'], axis=1)
        if any(norm > 30):
            print("Error in conserving the norm.")
            print("Norms for all reps [%s]" % (', '.join(norm.astype(str))))
            raise SystemExit("ERROR: Norm Cons")

        # Transform WF
        if self.adiab_diab == 'adiab':
            if self.ctmqc_env['renorm']:
               e_prop.renormalise_all_coeffs(self.ctmqc_env['C'])
            e_prop.trans_adiab_to_diab(self.ctmqc_env)
        else:
            if self.ctmqc_env['renorm']:
               e_prop.renormalise_all_coeffs(self.ctmqc_env['u'])
            e_prop.trans_diab_to_adiab(self.ctmqc_env)
        t3 = time.time()

        # Get adiabatic populations
        #Don't use np.conjugate to calculate populations because if the imaginary part is large then there may be an error when conjugating and multiplying because of how many digits are stored.
        #adPops = np.conjugate(self.ctmqc_env['C']) * self.ctmqc_env['C']
        adPops = abs(self.ctmqc_env['C']) * abs(self.ctmqc_env['C'])
        if np.any(np.abs(adPops.imag) > 0):
            raise SystemExit("Something funny with adiabatic populations")
        self.ctmqc_env['adPops'] = adPops.real
        
        if self.ctmqc_env.get('DF_POU_PHASE_DRIVER', False):
            lam = self.ctmqc_env.get('lambda_ct', None)
            if lam is not None:
                dt = float(self.ctmqc_env['dt'])
                self.ctmqc_env['C'] *= np.exp(-1j * lam * dt)[:, None]

        # if bool(self.ctmqc_env.get('DF_POU_phase_driver', False)):
        #     lam = self.ctmqc_env.get('lambda_ct', None)
        #     if lam is not None:
        #         dt = float(self.ctmqc_env['dt'])
        #         phase = np.exp(-1j * lam * dt)           # (nrep,)
        #         # multiply every state's amplitude for each replica by the same scalar
        #         self.ctmqc_env['C'] *= phase[:, None]
        #         # no need to renormalize: |phase|=1

        t4 = time.time()

        self.allTimes['wf_prop'].append(t2 - t1)
        self.allTimes['transform'].append(t3 - t2)
        self.allTimes['get pops'].append(t4 - t3)

    def __ctmqc_step(self):
        """
        Will carry out a single step in the CTMQC.
        """
        dt = self.ctmqc_env['dt']

        self.ctmqc_env['vel'] += 0.5 * self.ctmqc_env['acc'] * dt  # half dt
        self.ctmqc_env['pos'] += self.ctmqc_env['vel']*dt  # full dt

        t1 = time.time()
        self.__calc_quantities()
        t2 = time.time()
        self.__prop_wf()
        
        # Berry Potential
        C = self.ctmqc_env['C']      # (nrep, M)
        d = self.ctmqc_env['NACV']   # (nrep, M, M) or (nrep, M, M, D)
        
        # After enforcing anti-Hermitian:
        d = 0.5 * (d - np.swapaxes(d, -1, -2).conj())
        self.ctmqc_env['NACV'] = d
        
        # Compute A_NACV once, depending on dimensionality:
        if d.ndim == 3:
            A_NACV = np.real(1j * np.einsum('ri,rj,rij->r', C.conj(), C, d))
        else:  # d.ndim == 4
            A_NACV = np.real(1j * np.einsum('ri,rj,rijd->rd', C.conj(), C, d))

        # Add the diagonal/phase piece and combine
        pops   = (np.abs(self.ctmqc_env['C'])**2).real        # (nrep, nstate)
        f_m    = self.ctmqc_env['adMom']                      # (nrep, nstate) ≈ phase gradients

        A_phase = np.sum(pops * f_m, axis=1)                  # (nrep,)
        A_total = A_phase + A_NACV                            # (nrep,)

        self.ctmqc_env['A'][:] = A_total
            
        # TDPES
        # C_tm  = self.ctmqc_env['C_tm']     # (nrep, nstate) complex
        # E     = self.ctmqc_env['E']        # (nrep, nstate) real
        # vel   = self.ctmqc_env['vel']      # (nrep,) real
        # A     = self.ctmqc_env['A']        # (nrep,) real   # (1D case)

        # Cdot  = (C - C_tm) / dt            # (nrep, nstate) finite difference
        # # finite difference Cdot approximates material derivative not partial t

        # # <phi|H_BO|phi> = sum_m |C_m|^2 E_m  size (nrep,)
        # eps_BO = np.einsum('ri,ri->r', np.abs(C)**2, E)
        
        # eps_td = (-1j * np.einsum('ri,ri->r', C.conj(), Cdot)).real

        # # - i \hbar C* Cdot size (nrep,)
        # # Canonical grouping fix: add + v·A and + A^2/(2M)
        # A2_over_2M = 0.5 * (A**2) / float(self.ctmqc_env['mass'])
        # epsilon = eps_BO + eps_td + (vel * A) + A2_over_2M   # (nrep,)
        # self.ctmqc_env['epsilon'] = epsilon.real
        
        # --- ε with centred, gauge-rotated Cdot -------------------------------
        dt    = float(self.ctmqc_env['dt'])
        C_cur = self.ctmqc_env['C']      # (nrep, M)
        U_cur = self.ctmqc_env['U']      # (nrep, M, M)
        
        # Previous-frame buffers
        C_tm  = self.ctmqc_env['C_tm']   # (nrep, M)
        U_tm  = self.ctmqc_env['U_tm']   # (nrep, M, M)
        
        # Two-steps-back buffers (available from iter >= 1 after the first update)
        C_tm2 = self.ctmqc_env.get('C_tm2', C_tm)
        U_tm2 = self.ctmqc_env.get('U_tm2', U_tm)
        
        # Helper: rotate coeffs from frame U_src into the *current* frame U_cur
        # S = U_src^† U_cur, so C_in_cur = S @ C_src
        def rotate_into_current(C_src, U_src):
            S = np.einsum('rij,rkj->rik', U_src.conj(), U_cur)   # (nrep, M, M)
            return np.einsum('rij,rj->ri', S, C_src)             # (nrep, M)
        
        if self.ctmqc_env['iter'] >= 1:
            # centred finite difference using (n) and (n-2), evaluated at ~ n-1
            C_tm2_in_cur = rotate_into_current(C_tm2, U_tm2)
            Cdot = (C_cur - C_tm2_in_cur) / (2.0 * dt)
        else:
            # first step: forward difference using (n) and (n-1)
            C_tm_in_cur = rotate_into_current(C_tm, U_tm)
            Cdot = (C_cur - C_tm_in_cur) / dt
        
        # Terms for ε
        E      = self.ctmqc_env['E']                          # (nrep, M)
        eps_BO = np.einsum('ri,ri->r', np.abs(C_cur)**2, E)   # Σ|C|² E
        eps_td = (-1j * np.einsum('ri,ri->r', C_cur.conj(), Cdot)).real
        
        A   = self.ctmqc_env['A']                             # (nrep,)
        vel = self.ctmqc_env['vel']                           # (nrep,)
        M   = float(self.ctmqc_env['mass'])
        epsilon = eps_BO + eps_td - (vel * A) - 0.5 * (A**2) / M #I reversed the sign of the last two terms
        self.ctmqc_env['epsilon'] = epsilon.real
        
        eps_pure = eps_BO + eps_td                 # or: epsilon - (vel*A + 0.5*(A**2)/M)
        
        if self.ctmqc_env.get('iter',0) == 1:
            print("[ε parts] max|ε_BO|=", float(np.max(np.abs(eps_BO))),
                  " max|ε_td|=", float(np.max(np.abs(eps_td))))

        # ----------------------------------------------------------------------

        # Quantum potential 
        pos   = self.ctmqc_env['pos']            # (nrep,)

        sigma = np.asarray(self.ctmqc_env['sigma'], dtype=float)  # (nrep,)
        S_arr = self.ctmqc_env['S']              # (nrep,)
        A_arr = self.ctmqc_env['A']              # (nrep,)
        eps   = self.ctmqc_env['epsilon']        # (nrep,)
        M     = float(np.asarray(self.ctmqc_env['mass']).ravel()[0])  # enforced scalar
        P     = M * vel                            # (nrep,)

        # Pairwise offsets (equivalent to 2 loops over nrep in i and alpha) shape (nrep, nrep)
        dR = pos[:, None] - pos[None, :]

        sig  = sigma[None, :]                     # (1, nrep)
        Pcol = P[None, :]                          # (1, nrep)
        Scol = S_arr[None, :]                      # (1, nrep)

        norm = (1.0 / pos.shape[0]) * (1.0 / np.sqrt(2.0 * np.pi * sig**2))  # (1, nrep)

        # Envelope and phase
        G     = np.exp(- (dR**2) / (4.0 * sig**2))                          # (nrep, nrep)
        phase = np.exp(1j * ((Pcol * dR + Scol)))                    # (nrep, nrep)
        f     = norm * G * phase                                            # (nrep, nrep)

        # Second derivative of each packet term w.r.t. R (1D closed form)
        f2_factor = (
            - 1.0 / (2.0 * sig**2)
            + (dR**2) / (4.0 * sig**4)
            + 1j * (Pcol * dR) / (sig**2)
            - (Pcol**2)
            )  # (nrep, nrep)
        f2 = f2_factor * f  # (nrep, nrep)

        # Sum over packets for chi, chi''
        chi  = f.sum(axis=1)     # (nrep,)
        chi2 = f2.sum(axis=1)    # (nrep,)

        # Attempt to remove singularities 
        EPS   = 1e-14
        den   = np.where(np.abs(chi) < EPS, EPS + 0j, chi)
        ratio = np.real(chi2 / den)   # (nrep,)

        # Quantum potential Q_i = -(1 / 2M) Re[chi''/chi]
        Qpot = - 0.5 * ratio / M     # (nrep,)
        self.ctmqc_env['Qpot'][:] = Qpot.real

        use_Qpot = bool(self.ctmqc_env.get('use_Qpot', True))
        Q_in = self.ctmqc_env['Qpot'] if use_Qpot else 0.0

        # Phase ODE
        # dot S = (P/M)*(P + A) - [ (P + A)^2/(2M) + epsilon + Q ]
        # -v.A now correctly cancels, canonically in Ham-Jacob
        P_plus_A = P + A_arr
        dS = (vel * P_plus_A) - (0.5 * (P_plus_A**2) / M + eps_pure + Q_in)
        self.ctmqc_env['S'][:] = (S_arr + dS * dt).astype(float) # Euler step for solving

        # Pdot
        A_arr = self.ctmqc_env['A']          # (nrep,)
        Q_arr = Q_in          # (nrep,)

        # f = (P\cdot A)/M + A^2/(2M) + epsilon = v*A + A^2/(2M) + epsilon
        # in the non-canonical frame. f contains these velocity components 
        # implicitly in the current canonical frame
        f = eps_pure   # (nrep,)

        # Don't have continuous R for f, so use a kernel-weighted local slope estimator
        sigma = np.asarray(self.ctmqc_env['sigma'], dtype=float)  # (nrep,)
        sigma_grad = float(np.median(sigma)) if sigma.size else 1.0
        sigma_grad = max(sigma_grad, 1e-8)


        w  = np.exp(- (dR**2) / (2.0 * sigma_grad**2))
        np.fill_diagonal(w, 0.0)                     # exclude self-term

        # Helper to get kernel slope for any scalar field y (shape (nrep,))
        def kernel_slope(y):
            num = np.sum(w * (y[None, :] - y[:, None]) * dR, axis=1)         # sum w_ij (y_j - y_i)(R_j - R_i)
            den = np.sum(w * (dR**2), axis=1) + 1e-14                        # sum w_ij (R_j - R_i)^2
            return num / den

        df_dR  = kernel_slope(f)        # d/dR f at each replica
        dQ_dR = kernel_slope(self.ctmqc_env['Qpot']) if use_Qpot else 0.0 # d/dR Q at each replica

        dP_dt = - (df_dR + dQ_dR)       # (nrep,)
        self.ctmqc_env['dP_dt'] = dP_dt
        
        # DEBUG check that redefining epsilon without vA/A^2 terms doesn't break the cancellations
        eps_alt = eps_BO + eps_td  # should differ from canonical 'epsilon' by (vel*A + A^2/(2M))
        res = (epsilon - eps_alt) - (vel*A + 0.5*(A**2)/self.ctmqc_env['mass'])
        if self.ctmqc_env.get('debug_eps', False):
            print("max|res|:", float(np.max(np.abs(res))), "  rms|res|:", float(np.sqrt(np.mean(np.abs(res)**2))))
        
        t3 = time.time()
        self.__calc_F()
        #Aaron EDIT
        #print(self.ctmqc_env['frc'][0])
        #self.ctmqc_env['frc'] = self.ctmqc_env['frc'] - np.mean(self.ctmqc_env['F_qm'])
        #print(np.mean(self.ctmqc_env['F_qm']))        
        #END Aaron EDIT
        
        self.ctmqc_env['vel'] += 0.5 * self.ctmqc_env['acc'] * dt  # full dt
        t4 = time.time()

        self.allTimes['prep'].append(t2 - t1)
        self.allTimes['force'].append(t4 - t3)
        self.__update_vars_step()  # Save old positions
        if self.ctmqc_env.get('debug_df', False) and self.saveIter >= 2:
            # last completed step index is saveIter-1
            dt  = self.ctmqc_env['dt']
            v0  = self.allv[self.saveIter-2, 0]
            v1  = self.allv[self.saveIter-1, 0]
            a_meas = (v1 - v0) / dt

            Fdf0 = self.allFdf[self.saveIter-1, 0]   # DF piece used to form Ftot
            M    = float(np.asarray(self.ctmqc_env['mass']).ravel()[0])

            print(
                f"[acc check] dv/dt={a_meas: .3e}  Fdf/M={Fdf0/M: .3e}  Fdf={Fdf0: .3e}"
                )


    def __update_vars_step(self):
        """
        Will update the time-dependant variables in the ctmqc environment
        """
#        self.ctmqc_env['pos_tm'] = copy.deepcopy(self.ctmqc_env['pos'])
        self.ctmqc_env['H_tm'] = copy.deepcopy(self.ctmqc_env['H'])
        self.ctmqc_env['U_tm'] = copy.deepcopy(self.ctmqc_env['U'])
        
        # shift C history: tm <- current, tm2 <- old tm
        if 'C_tm' in self.ctmqc_env:
            self.ctmqc_env['C_tm2'] = copy.deepcopy(self.ctmqc_env['C_tm'])
        # keep a two-step history of eigenvectors for gauge-rotated diffs
        if 'U_tm' in self.ctmqc_env:
            self.ctmqc_env['U_tm2'] = copy.deepcopy(self.ctmqc_env['U_tm'])
        
        # Berry potential
        self.ctmqc_env['A_tm'] = copy.deepcopy(self.ctmqc_env['A'])
        # Phase 
        self.ctmqc_env['S_tm'] = copy.deepcopy(self.ctmqc_env['S'])

        if self.adiab_diab == "adiab":
            self.ctmqc_env['vel_tm'] = copy.deepcopy(self.ctmqc_env['vel'])
            self.ctmqc_env['NACV_tm'] = copy.deepcopy(self.ctmqc_env['NACV'])
            self.ctmqc_env['E_tm'] = copy.deepcopy(self.ctmqc_env['E'])
            #if self.ctmqc_env['Qlk_type'] == 'GWP_with_correction':
            self.ctmqc_env['C_tm'] = copy.deepcopy(self.ctmqc_env['C'])
        if self.ctmqc_env['do_QM_C']:
            #New keys
            #self.ctmqc_env['Qlk_update_tm'] = copy.deepcopy(self.ctmqc_env['Qlk_update_tm'])
            #self.ctmqc_env['QP_update_tm'] = copy.deepcopy(self.ctmqc_env['QP_update_tm'])
            self.ctmqc_env['Qlk_update_tm'] = copy.deepcopy(self.ctmqc_env['Qlk_update'])
            self.ctmqc_env['QP_update_tm'] = copy.deepcopy(self.ctmqc_env['QP_update'])
            #-------------------------------------------------------------------
            self.ctmqc_env['Qlk_tm'] = copy.deepcopy(self.ctmqc_env['Qlk'])
            self.ctmqc_env['Rlk_tm'] = copy.deepcopy(self.ctmqc_env['Rlk'])
            self.ctmqc_env['adMom_tm'] = copy.deepcopy(self.ctmqc_env['adMom'])
            if self.ctmqc_env['do_EC']:
                self.ctmqc_env['adMom_EC_tm'] = copy.deepcopy(self.ctmqc_env['adMom_EC'])
            self.ctmqc_env['adMom_tm_tilde'] = copy.deepcopy(self.ctmqc_env['adMom_tilde'])
            self.ctmqc_env['sigma_tm'] = np.array(self.ctmqc_env['sigma'])

    def __save_data(self):
        """
        Will save data to RAM (arrays within this class)
        """
        istep = self.saveIter

        self.allR[istep] = self.ctmqc_env['pos']
        self.allNACV[istep] = self.ctmqc_env['NACV']
        self.allF[istep] = self.ctmqc_env['frc']
        self.allFeh[istep] = self.ctmqc_env['F_eh']
        self.allFqm[istep] = self.ctmqc_env['F_qm']
        self.allE[istep] = self.ctmqc_env['E']
        self.allC[istep] = self.ctmqc_env['C']
        self.allu[istep] = self.ctmqc_env['u']
        self.allAdPop[istep] = self.ctmqc_env['adPops']
        self.allH[istep] = self.ctmqc_env['H']
        self.allAdMom[istep] = self.ctmqc_env['adMom']
        # in __save_data()
        Udf = self.ctmqc_env.get('U_density', 0.0)
        self.allUdf[istep] = float(np.mean(Udf))  # store a scalar summary
        self.allFdf[istep] = np.asarray(self.ctmqc_env.get('F_extra', 0.0), float)
        U_hh = self.ctmqc_env.get('U_hh', 0.0)
        self.allUhh[istep] = float(U_hh)
        lam = self.ctmqc_env.get('lambda_ct', np.zeros(self.ctmqc_env['nrep']))
        self.allLambda[istep] = np.asarray(lam, float)
        # store per-step arrays
        if 'lambda_ct' in self.ctmqc_env and self.ctmqc_env['lambda_ct'] is not None:
            if not hasattr(self, 'allLambda'):   self.allLambda = np.zeros((self.saveIter+1, self.ctmqc_env['nrep']))
            if self.allLambda.shape[0] <= istep: self.allLambda = np.vstack([self.allLambda, np.zeros_like(self.allLambda[0])])
            self.allLambda[istep] = np.asarray(self.ctmqc_env['lambda_ct'], float)
        
        if 'lambda_from_force' in self.ctmqc_env:
            if not hasattr(self, 'allLamF'):     self.allLamF = np.zeros((self.saveIter+1, self.ctmqc_env['nrep']))
            if self.allLamF.shape[0] <= istep:   self.allLamF = np.vstack([self.allLamF, np.zeros_like(self.allLamF[0])])
            self.allLamF[istep] = np.asarray(self.ctmqc_env['lambda_from_force'], float)
        
        # Robust shapes for HH outputs (works even if HH disabled)
        frc_like = np.asarray(self.ctmqc_env.get('frc', np.zeros(self.ctmqc_env['nrep'])), float)
        F_hh_cons = np.asarray(self.ctmqc_env.get('F_hh_cons', np.zeros_like(frc_like)), float)
        F_hh_sol  = np.asarray(self.ctmqc_env.get('F_hh_sol',  np.zeros_like(frc_like)), float)
    
        self.allF_hh_cons[istep] = F_hh_cons
        self.allF_hh_sol[istep]  = F_hh_sol

        # Berry potential
        self.allA[istep] = self.ctmqc_env['A']
        # TDPES
        self.allEpsilon[istep] = self.ctmqc_env['epsilon']
        # Phase
        self.allS[istep] = self.ctmqc_env['S']
        # Quantum potential
        self.allQpot[istep] = self.ctmqc_env['Qpot']
        # dP/dt
        self.alldP_dt[istep] = self.ctmqc_env['dP_dt']

        
        if self.ctmqc_env['do_EC']:
            self.allAdMom_EC[istep] = self.ctmqc_env['adMom_EC']        

        self.allAdFrc[istep] = self.ctmqc_env['adFrc']
        self.allv[istep] = self.ctmqc_env['vel']
        #New Saves
        self.allGamma[istep] = self.ctmqc_env['Gamma']
        self.allQlk_update[istep] = self.ctmqc_env['Qlk_update']
        self.allQP_update[istep] = self.ctmqc_env['QP_update']
        #-------------------------------------------------------------
        self.allQlk[istep] = self.ctmqc_env['Qlk']
        self.allRlk[istep] = self.ctmqc_env['Rlk']
        self.allEffR[istep] = self.ctmqc_env['effR']
        self.allSigma[istep] = self.ctmqc_env['sigma']
        self.allSigmal[istep] = self.ctmqc_env['sigmal']
        self.allRl[istep] = self.ctmqc_env['altR']
        self.allAlphal[istep] = self.ctmqc_env['alphal']
        self.allAlpha[istep] = self.ctmqc_env['alpha']
        self.allClusters.append(self.ctmqc_env['clusters'])
        if self.ctmqc_env['Rlk_smooth']=='taylor':
            self.allIsSpiking[istep] = self.ctmqc_env['isSpiking']

        self.allt[istep] = self.ctmqc_env['t']

        self.saveIter += 1

    def __chop_arrays(self):
        """
        Will splice the arrays to the appropriate size (to num steps done)
        """
        self.ctmqc_env['iter'] -= 1
        self.allR = self.allR[:self.saveIter]
        self.allt = self.allt[:self.saveIter]
        self.allNACV = self.allNACV[:self.saveIter]
        self.allF = self.allF[:self.saveIter]
        self.allFeh = self.allFeh[:self.saveIter]
        self.allFqm = self.allFqm[:self.saveIter]
        self.allE = self.allE[:self.saveIter]
        self.allC = self.allC[:self.saveIter]
        self.allu = self.allu[:self.saveIter]
        self.allAdPop = self.allAdPop[:self.saveIter]
        self.allH = self.allH[:self.saveIter]
        self.allAdMom = self.allAdMom[:self.saveIter]
        # in __chop_arrays()
        self.allF_hh_cons = self.allF_hh_cons[:self.saveIter]
        self.allF_hh_sol  = self.allF_hh_sol[:self.saveIter]

        # Berry potential
        self.allA = self.allA[:self.saveIter]
        # TDPES
        self.allEpsilon = self.allEpsilon[:self.saveIter]
        # Phase
        self.allS = self.allS[:self.saveIter]
        # Quantum potential
        self.allQpot = self.allQpot[:self.saveIter]
        # dP/dt
        self.alldP_dt = self.alldP_dt[:self.saveIter]


        if self.ctmqc_env['do_EC']:
            self.allAdMom_EC = self.allAdMom_EC[:self.saveIter]

        self.allAdFrc = self.allAdFrc[:self.saveIter]
        self.allv = self.allv[:self.saveIter]
        #New stuff
        self.allGamma = self.allGamma[:self.saveIter]
        self.allQlk_update = self.allQlk_update[:self.saveIter]
        self.allQP_update = self.allQP_update[:self.saveIter]
        #---------------------------------------------------------------
        self.allQlk = self.allQlk[:self.saveIter]
        self.allRlk = self.allRlk[:self.saveIter]
        self.allEffR = self.allEffR[:self.saveIter]
        self.allSigma = self.allSigma[:self.saveIter]
        self.allSigmal = self.allSigmal[:self.saveIter]
        self.allRl = self.allRl[:self.saveIter]
        self.allAlphal = self.allAlphal[:self.saveIter]
        self.allAlpha = self.allAlpha[:self.saveIter]

    def __checkS26(self):
        """
        Will check the S26 equation hold if a CTMQC run is being performed
        """
        l, k = 0, 1
        Qlk = self.ctmqc_env['Qlk'][:, l, k]
        fl = self.ctmqc_env['adMom'][:, l]
        fk = self.ctmqc_env['adMom'][:, k]
        Cl = self.ctmqc_env['adPops'][:, l]
        Ck = self.ctmqc_env['adPops'][:, k]

        if self.ctmqc_env['do_EC']:
            fl = self.ctmqc_env['adMom_EC'][:, l]
            fk = self.ctmqc_env['adMom_EC'][:, k]
 
        S26 = 2 * Qlk * (fk - fl) * Ck * Cl
        S26 = np.sum(S26, axis=0)
        if S26 > 1e-5:
           print("\nS26 being violated!\n")
           raise SystemExit("S26 Error")

    def store_data(self):
        """
        Will save all the arrays to disc as numpy binary files.
        """
        if not os.path.isdir(self.save_folder):
            os.makedirs(self.save_folder)
    
        names = ["pos", "time", "Ftot", "Feh", "Fqm", "E", "C", "u", "modC_squared",
                 "H", "f", "Fad", "vel", "Qlk", "Rlk", "sigma", "sigmal",
                 "NACV", "RI0", "effR", "alpha"]
        names += ["U_density"]
        names += ["Fdf"]
        names += ["A", "epsilon", "Qpot", "S", "dP_dt", "U_hh"]
        names += ["lambda_ct"]
        # in store_data()
        names += ["F_hh_cons", "F_hh_sol"]

        arrs = [self.allR, self.allt, self.allF, self.allFeh, self.allFqm,
                self.allE, self.allC, self.allu, self.allAdPop, self.allH,
                self.allAdMom, self.allAdFrc, self.allv, self.allQlk,
                self.allRlk, self.allSigma, self.allSigmal,
                self.allNACV, self.allRl, self.allEffR, self.allAlpha]
        arrs  += [self.allUdf]
        arrs  += [self.allFdf]
        arrs  += [self.allA, self.allEpsilon, self.allQpot, self.allS, self.alldP_dt, self.allUhh]
        arrs  += [self.allLambda]
        arrs  += [self.allF_hh_cons, self.allF_hh_sol]
        
        if self.ctmqc_env['do_EC']:
            names.append("f_EC")
            arrs.append(self.allAdMom_EC)
        for name, arr in zip(names, arrs):
            savepath = "%s/%s" % (self.save_folder, name)
        #!!! Can turn off the save below
            np.save(savepath, arr)

        # Save little things like the strs and int vars etc...
        saveTypes = (str, int, float, bool)
        tullyInfo = {i:self.ctmqc_env[i]
                       for i in self.ctmqc_env
                       if isinstance(self.ctmqc_env[i], saveTypes)}
        tullyInfo['propagation_basis'] = BASIS
        
        if hasattr(self, "allLambda"): np.save(os.path.join(self.save_folder, "lambda_ct.npy"), self.allLambda)
        if hasattr(self, "allLamF"):   np.save(os.path.join(self.save_folder, "lambda_from_force.npy"), self.allLamF)

        #np.save("%s/tullyInfo" % self.save_folder, tullyInfo)
        with open("%s/tullyInfo.json" % self.save_folder, 'w') as f:
            json.dump(tullyInfo, f)


    def __checkVV(self):
        """
        Will check the velocity verlet algorithm propagated the dynamics
        correctly by comparing the velocities with the time-derivative
        positions.
        """
        dx_dt = np.gradient(self.allR, self.ctmqc_env['dt'], axis=0)
        diff = np.abs(self.allv - dx_dt)
        worstCase = np.max(diff)
        avgCase = np.mean(diff)
        bestCase = np.min(diff)
        std = np.std(diff)
        if worstCase > 1e-6 and bestCase > 1e-18 or worstCase > 1e-5:
            msg = "ERROR: Velocity Verlet gives bad velocities / positions"
            msg += "\n\t-Time differentiated positions are different to "
            msg += "velocities!"
            msg += "\n\t* Best case: %.2g" % bestCase
            msg += "\n\t* Worst case: %.2g" % worstCase
            msg += "\n\t* Mean case: %.2g +/- %.2g" % (avgCase, std)
            raise SystemExit(msg)

    def __finalise(self):
        """
        Will tidy things up, change types of storage arrays to numpy arrays.
        """
        self.allR = np.array(self.allR)
        self.allt = np.array(self.allt)
        self.__chop_arrays()
        # Small runs are probably tests
        if self.save_folder and not self.para:
            self.store_data()

        # Run tests on data (only after Ehrenfest, CTMQC normally fails!)
        if (self.ctmqc_env['do_QM_F'] or self.ctmqc_env['iter'] < 10) is False:
            if self.tenSteps is False:
               self.__checkVV()

        # Print some useful info
        if not self.para:
            sumTime = np.sum(self.allTimes['step'])
            nstep = self.ctmqc_env['iter']
            msg = "\r                                                             "
            msg += "                                                              "
            msg += "\n\n***\n"
            timeTaken = np.ceil(sumTime)
            timeTaken = str(datetime.timedelta(seconds=timeTaken))
            msg += "Steps = %i   Total Time Taken__prop_wf = %ss" % (nstep, timeTaken)
            msg += "  Avg. Time Per Step = %.2gs" % np.mean(self.allTimes['step'])
            msg += "  All Done!\n***\n"

            msg += "\n\nAverage Times:"
            print(msg)
        if self.save_folder is not False:
            print("Finished. Saving in %s" % self.save_folder)
        if not self.para:
            print_timings(self.allTimes, 1)

    def plot_avg_vel(self):
        """
        Will plot x vs t and fit a linear line through it to get avg velocity
        """
        x = self.allR[:, 0]
        t = self.allt
        fit = np.polyfit(t, x, 1)
        print(fit[0])
        plt.plot(t, x)
        plt.plot(t, np.polyval(fit, t))



def get_norm_drift(runData):
    """
    Will get the norm drift of some run data.
    """
    Ndt = runData.ctmqc_env['dt']
    allNorms = np.sum(runData.allAdPop, axis=2)
    avgNorms = np.mean(allNorms, axis=1)
    fit = np.polyfit(runData.allt, avgNorms, 1)
    return fit[0] * 41341.3745758 * Ndt


def get_ener_drift(runData):
    """
    Will get total energy drift.
    """
    potE = np.sum(runData.allAdPop * runData.allE, axis=2)
    kinE = 0.5 * runData.ctmqc_env['mass'] * (runData.allv**2)
    totE = potE + kinE 
    avgTotE = np.mean(totE, axis=1)
    Ndt = runData.ctmqc_env['dt']
    fit = np.polyfit(runData.allt, avgTotE, 1)
    return fit[0] * Ndt * 41341.3745758


# =============================================================================
def save_vitals(runData):
    normEnerFile = "normEnerDrift.csv"
    firstLine = "Model,CTMQC,NRep,NuclDt,ElecDt,Norm,Ener,GitCommit\n"
    if not os.path.isfile(normEnerFile):
        with open(normEnerFile, "w") as f:
            f.write(firstLine)

    with open(normEnerFile, 'a') as f:
        model = runData.ctmqc_env['tullyModel']

        CTMQC = "CTMQC"
        if not runData.ctmqc_env['do_QM_C'] and runData.ctmqc_env['do_QM_F']:
            CTMQC = "n-CTMQC"
        elif not runData.ctmqc_env['do_QM_F'] and runData.ctmqc_env['do_QM_C']:
            CTMQC = "e-CTMQC"
        elif not runData.ctmqc_env['do_QM_F'] and not runData.ctmqc_env['do_QM_C']:
            CTMQC = "Ehrenfest"
 
        nrep = runData.ctmqc_env['nrep']
        Ndt = runData.ctmqc_env['dt']
        Edt = Ndt / float(runData.ctmqc_env['elec_steps'])
        norm = get_norm_drift(runData)
        ener = get_ener_drift(runData)
        #np.savetxt('Energy_2', ener, delimiter = ',')
#         commit = subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode("utf-8").strip("\n")
 
        line = (str(model), CTMQC, nrep, str(Ndt), str(Edt), norm, ener)
        f.write("%s,%s,%i,%s,%s,%.2g,%.2g" % line)
# 
# =============================================================================

def doSim(iSim, para=False):
    velMultiplier = all_velMultiplier[iSim]
    maxTime = all_maxTime[iSim]
    model = all_model[iSim]
    p_mean = all_p_mean[iSim]
    doCTMQC_C = all_doCTMQC_C[iSim]
    doCTMQC_F = all_doCTMQC_F[iSim]
    nRep = all_nRep[iSim]

    v_mean = 5e-3 * velMultiplier
    pos_std = np.sqrt(2)  # 15. / float(v_mean * mass) DEFAULT VALS
    #pos_std =20. / float(v_mean * mass)   # 15. / float(v_mean * mass) DEFAULT VALS
    #pos_std = 1
    v_std = 1. /(2000. * pos_std)
    s_std = 0


    coeff = [[complex(1, 0), complex(0, 0)]
              for iRep in range(nRep)]
    if BASIS == 'diab':
        if model == 3 or model == 4:
            coeff = [[complex(0, 0), complex(1, 0)]
                        for iRep in range(nRep)]

    if model == 'SB' or model =='ASB':
       print("SB initialization")
       coeff = [[complex(1/np.sqrt(2), 0), complex(1/np.sqrt(2), 0)]
              for iRep in range(nRep)]
       v_std = 1/np.sqrt(beta)
       pos_std = 1/(np.sqrt(beta))


    if model == 'SB_ET':
       v_std = 1/np.sqrt(beta)
       pos_std = 1/(np.sqrt(beta))
       coeff = [[complex(1, 0), complex(0, 0)]
              for iRep in range(nRep)]


    rd.seed(seed_num)
    pos = [rd.gauss(p_mean, pos_std) for I in range(nRep)]
    #vel = [v_mean for I in range(nRep)]
    vel = [abs(rd.gauss(v_mean, v_std)) for I in range(nRep)]
    print(pos)

    corrV = 1
    if np.mean(vel) != 0:
        corrV = v_mean / np.mean(vel)
    vel = np.array(vel) * corrV

    corrP = 1
    if np.mean(pos) != 0:
        corrP = p_mean / np.mean(pos)
    pos = np.array(pos) * corrP

    s_min = all_sig_min[iSim]
    sigma = [rd.gauss(s_min, s_std) for I in range(nRep)]

    elec_steps = 5
    if all_elec_steps:
        elec_steps = all_elec_steps[iSim]

    dt = 0.41341373336565040
    if all_dt:
        dt = all_dt[iSim]

    if model == 'SB' or model =='ASB':
       print("SB initialization")
       vel = [rd.gauss(v_mean, v_std) for I in range(nRep)]

       #Will want to quote out the below if you do not want diabatic initialisation.
       u_init = [[complex(1, 0), complex(0,0)] for iRep in range(nRep)]
       coeff = []

       for iRep in range(nRep):
           if model == 'SB':
              H_i = Ham.create_SB(x=pos[iRep])
           else:
              H_i = Ham.create_SB_ET(x=pos[iRep])
           E, U = np.linalg.eigh(H_i)
           coeff.append(np.matmul(np.array(U.T), np.array(u_init[iRep])))



    # Now run the simulation
    ctmqc_env = setup(pos, vel, coeff, sigma, maxTime, model,
                      doCTMQC_C, doCTMQC_F, dt, elec_steps)
    
    ctmqc_env['df_A'] = df_A
    ctmqc_env['df_gamma'] = df_gamma
    
    runData = CTMQC(ctmqc_env, rootFolder, mfolder_structure, para)
    #save_vitals(runData)
    potE = np.sum(runData.allAdPop * runData.allE, axis=2)
    kinE = 0.5 * runData.ctmqc_env['mass'] * (runData.allv**2)
    #Modified AARON
    #force it to have correct dimensions
    #v_s = np.array([runData.allv]*2).swapaxes(0,-1).swapaxes(0,1)
    #print(np.shape(v_s))
    #exchange_energy = np.sum(runData.allAdPop * np.array([runData.allE[0,:,:]]*len(kinE)), axis=2) 
    #- np.sum(runData.allAdPop * (runData.allAdMom*v_s), axis=2)
    #print(np.shape(exchange_energy), np.shape(kinE))
    #=======================================================

###### BSH Edit
    #U_df = getattr(runData, "allUdf", np.zeros((len(runData.allt),), dtype=float))  # (nstep,)
    #U_hh = getattr(runData, "allUhh", np.zeros_like(runData.allUdf))
    #totE = kinE + potE + U_df[:, None] + U_hh[:, None]

    eps  = runData.allEpsilon            # (Nt, nrep) already saved by your run
    Udf  = runData.allUdf[:, None]       # (Nt, 1)
    UhhS = getattr(runData, "allUhh", None)
    if UhhS is None:
        Uhh = np.zeros_like(Udf)
    else:
        Uhh = UhhS[:, None]              # (Nt, 1)
        
#    if ctmqc_env.get('DF_POU_replace_qm', False):
#        Udf = np.zeros_like(Udf)     # keep (Nt, 1) shape

    Uhh_vec = getattr(runData, "allPhiHH", None)  # (Nt, nrep) if available
    eps_pure_t = eps - (runData.allv * runData.allA) - 0.5*(runData.allA**2)/mass
    if Uhh_vec is not None:
        #totE = kinE + eps + Udf + Uhh_vec
        totE = kinE + eps_pure_t + Udf + Uhh_vec
    else:
        #totE = kinE + eps + Udf + Uhh
        totE = kinE + eps_pure_t + Udf + Uhh

    avgTotE = np.mean(totE, axis=1)

    
    #totE = kinE + potE
    #avgTotE = np.mean(totE, axis=1)
#######
    #plt.plot(np.arange(len(avgTotE)),(avgTotE-avgTotE[0]))
    Ndt = runData.ctmqc_env['dt']
    fit = np.polyfit(runData.allt, avgTotE, 1)
    print(fit[0] * 4000)
    # * 41341.3745758
    #plot.plotPops(runData, False, False,{})
    #!!! Add line plotting norm drift
    print('Norm Drift: '+str(get_norm_drift(runData)))
    os.chdir(rootFolder)
    with open("CTMQC_records_M1_high_"+str(atosec)+"as_"+method_str+".txt", "a") as text_file:
       text_file.write("\n" + "\n" + "Time Step [as]:     " + str(round(Ndt/0.0413413745758)) + "\n" + "Norm Drift:         " + str(get_norm_drift(runData)) + "\n" + "Energy Drift [a.u]: "+str(fit[0]) + "\n")
    #plot.plotNorm(runData, f=False, a=False, params={})
    #plot.plotS26(runData, f=False, a=False, params={})
    return runData


def get_nproc(nSim, maxProcs):
   """
   This will simply find the maximum amount of processes that can
   be used (e.g nproc = nSim or maxProcs) then minimise this by
   keeping the nsim per proc ratio constant but reducing number
   procs.

   N.B. This assumes processes each take the same amount of time,
        which holds due to the way the work is divided into
        blocks.
   """
   if nSim <= maxProcs:
       return nSim

   nProc = min([nSim, maxProcs])
   nProc = min([nProc, mp.cpu_count()])
   sims_to_procs = np.ceil(nSim / nProc)
   for i in range(nProc+1, 1, -1):
       if np.ceil(nSim / i) == sims_to_procs:
           nProc = i
       else:
           break

   if nProc > 1 and nSim % (nProc-1) == 0:
       nProc -= 1

   return nProc


def para_doSim(iSim):
    """
    A wrapper for the do_sim function in order to pass more args from map to it
    """
    print("Starting Simulation %i" % iSim)
    runData = doSim(iSim, para=True)
    print("Completed Simulation %i\n" % iSim)
    return runData

if nSim > 1 and do_parallel:
    import multiprocessing as mp


    nProc = get_nproc(nSim, 12)
    print("Using %i processes" % (nProc))
    pool = mp.Pool(nProc)
#    print("Doing %i sims with %i processes" % (nSim, nProc))

    # This divides the runs into blocks of nProc simulations. Once the block is
    #  complete then the data is saved and the code moves onto the next block.
    # This means that often all the data isn't lost if the code crashes in an
    #  unsafe way.
    order_dict = get_time_taken_ordering_dict(all_nRep, all_maxTime,
                                              all_dt, all_elec_steps)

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
    #import test
    for iSim in range(nSim):
        runData = doSim(iSim)

#        test.vel_is_diff_x(runData)

if nSim == 1 and runData.ctmqc_env['iter'] > 50:
#    plot.plotRlk_gradRlk(runData)
##    plotPaper.params['tullyModel'] = runData.ctmqc_env['tullyModel']
##    plotPaper.params['momentum'] = (runData.allv[0, 0] / 0.0005) > 20
##    plotPaper.params['whichSimType'] = ['CTMQC']
##    plotPaper.params['whichQuantity'] = 'pops'
##    f, a = plotPaper.plot_data(plotPaper.params)
    #plot.plotPops(runData)
    #plot.plotPos(runData)
    #plot.plotNACV(runData)
#    plot.plotNorm(runData)
#    #plot.plotRabi(runData)
#    plot.plotDeco(runData)
#    plot.plotSigma(runData)
    #plot.plotRlk_Rl(runData)
    #plot.plotNorm(runData)
#    plot.plotEcons(runData)
#    #plot.plotSigmal(runData)
    #plot.plotQlk(runData)
#    #plot.plotS26(runData)
##    plot.plotEpotTime(runData, range(0, runData.ctmqc_env['iter']),
##                      saveFolder='/scratch/mellis/Pics')
    pass



#plt.show()


