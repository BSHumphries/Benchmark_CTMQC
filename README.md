# UCL_CTMQC

**The Blumberger Group CTMQC Suite – v1**  

### Contributors
- **Dr. M. Ellis** (ME)  
- **Mr. A. Dines** (AD)  
- **Dr. B. S. Humphries** (BSH)  
- **Mr. P.(C.N) Ng** (PN)  

_Last modified: 28 November 2025_

---

## Overview

This repository contains the **benchmarked CTMQC implementations** developed in the Blumberger Group, including:

- **Min17**
- **DI-E**
- **DI-E\***

The entire workflow is controlled via two main scripts:

- `benchmark_run_non_adiabatic.py` — run new non-adiabatic dynamics  
- `plot_benchmark_non_adiabatic.py` — generate diagnostic plots from results

---

## Getting Started

### Clone the repository

Ensure you have the benchmark scripts:

```
benchmark_run_non_adiabatic.py  
plot_benchmark_non_adiabatic.py  
benchmark_hamiltonian.py
```

These allow you to immediately launch new non-adiabatic dynamics simulations.

---

## Running a Simulation

### 1. Choose the CTMQC variant  
Set on **line 99** of `benchmark_run_non_adiabatic.py`.

### 2. Select the model Hamiltonian  
Choose a model index in `benchmark_hamiltonian.py` (e.g. `1` for **Tully Model 1**).  
Set on **line 35** of `benchmark_run_non_adiabatic.py`.  
The Hamiltonian loads automatically.

### 3. Set initial conditions  
Most models only require specifying the initial momentum `kinit`.  
Configured on **line 38** of `benchmark_run_non_adiabatic.py`.

### 4. Run the simulation  
Typical console output:

```
Nuclear Timestep = 0.4134 au (0.01 fs | 10 as)
Electronic Timestep = 0.4134 au (0.0100 fs | 10 as)
Basis: adiab, coeff symbol: C

***
Steps = 4836   Total Time Taken__prop_wf = 0:02:01s  
Avg. Time Per Step = 0.025s  
All Done!
***

Average Times:
    * step:           0.025 s
    * force:          0.001 s
    * wf_prop:        0.010 s
    * transform:      0.000 s
    * calcQM:         0.000 s
    * prep:           0.014 s
    * get pops:       0.000 s

Norm Drift: -2.6176942491441544e-14
```

Diagnostics update throughout the dynamics.

---

## Output Structure

### Result saving  
Outputs are saved to the directory set on **line 32** of `benchmark_run_non_adiabatic.py`.

Repeated runs automatically generate:

```
RootFolder/
   Repeat_1/
   Repeat_2/
   Repeat_3/
   ...
```

---

## Plotting & Diagnostics

### Generate plots

Run:

```
python plot_benchmark_non_adiabatic.py
```

Inside this script:

- Set the results directory on **line 603**  
- Enable/disable individual plots via `.set_defaults(show=True)` (≈ **line 517**)  

Provided plots include:

- Total energy and drift  
- Population dynamics  
- Coherence decay  
- CTMQC ansatz diagnostics  
- Nuclear ensemble trajectories  

---

## Notes

- Electronic and nuclear time steps are printed automatically.  
- All CTMQC methods share the same data format.  
- Norm drift is monitored as a consistency check.

  Queries can be sent to b.humphries@ucl.ac.uk 

