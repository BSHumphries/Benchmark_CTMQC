# UCL_CTMQC
The Blumberger Group CTMQC suite - v1 
--------------------------------------------------
Contributors: Dr. M. Ellis (ME), Mr. A. Dines (AD), 
Dr. B.S. Humphries (BSH), Mr. P(CN). Ng (PN)
Date last modified: 28.11.2025
--------------------------------------------------
Usage: Most details can be controlled from the master script
       'benchmark_run_non_adiabatic.py', or the plotting sub-
       script 'plot_benchmark_non_adiabatic.py'. 

1. Upon successful cloning/branching of the benchmark files named
   'benchmark... .py' and 'plot_benchmark... .py' you will be able
   to start running new non-adiabatic dyanmics.
2. The suite contains Min17, DI-E, and DI-E*, CTMQC variants which
   are set on line 99 of 'benchmark_run_non_adiabatic.py'.
3. The type of model system is chosen from the named options within
   'benchmark_hamiltonian.py' for example '1' would give Tully 1.
   This is set on line 35 of 'benchmark_run_non_adiabatic.py' and
   automatically loaded from the Hamiltonian script.
4. Specify the necessary initial conditions (often just kinit), on
   line 38 of 'benchmark_run_non_adiabatic.py'.
5. Click run, success will be followed by the following in the kernel/
   command line:
"
Nuclear Timestep = 0.4134 au (0.01 fs | 10 as)
Electronic Timestep = 0.4134 au (0.0100 fs | 10 as))
Basis: adiab, coeff symbol: C
                                                                                                                           

***
Steps = 4836   Total Time Taken__prop_wf = 0:02:01s  Avg. Time Per Step = 0.025s  All Done!
***


Average Times:
Finished. Saving in [Name of Location]
    * step:           0.025 s                     
    * force:          0.001 s                     
    * wf_prop:        0.010 s                     
    * transform:      0.000 s                     
    * calcQM:         0.000 s                     
    * prep:           0.014 s                     
    * get pops:       0.000 s                     
7.272583088544174e-05
Norm Drift: -2.6176942491441544e-14
"
Diagonistics will update during the course of the dynamics. 

7. The output data will be saved within the specified folder structure
   on line 32 of 'benchmark_run_non_adiabatic.py'. Repeatedly pressing
   run will generate 'Repeat_X' folders associated with the root folder
   named on line 32.
8. Plots of standard quantities such as the energy and coherence can
   can be generated directly from the saved results through running
   'plot_benchmark_non_adiabatic.py'. The results folder needs to be
   specified within 'plot_benchmark_non_adiabatic.py' on line 603, and
   the plots which are to be shown/saved are controlled by the keys,
   such as on line 517: .set_defaults(show=True)
