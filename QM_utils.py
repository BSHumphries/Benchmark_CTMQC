from __future__ import print_function

import numpy as np
import time
import elec_prop
import copy
import clustering as clust
import random
#from scipy.interpolate import lagrange
#import scipy.integrate as integrate
#import random as rd


def calc_ad_frc(pos, ctmqc_env):
    """
    Will calculate the forces from each adiabatic state (the grad E term)
    """
    dx = ctmqc_env['dx']
    H_x = ctmqc_env['Hfunc'](pos)
    H_xp = ctmqc_env['Hfunc'](pos + dx)
    E_xp = np.linalg.eigh(H_xp)[0]
    E_x = np.linalg.eigh(H_x)[0]
    gradE = -np.array(E_xp - E_x) / dx

    return gradE

def calc_ad_frc_derivative(pos, ctmqc_env):
    dx = ctmqc_env['dx']
    return (calc_ad_frc(pos+dx, ctmqc_env) - calc_ad_frc(pos, ctmqc_env))/dx


def calc_ad_mom(ctmqc_env, irep, ad_frc=False):
    """
    Will calculate the adiabatic momenta (time-integrated adiab force)
    """
    if ad_frc is False:
        pos = ctmqc_env['pos'][irep]
        ad_frc = calc_ad_frc(pos, ctmqc_env)

    ad_mom = ctmqc_env['adMom'][irep]
    dt = ctmqc_env['dt']
    

    tolerance = 0.001
    reg_inverse = ctmqc_env['vel'][irep]/(ctmqc_env['vel'][irep]**2+(0.005*(5e-3))**2)

    ad_mom += dt * (ad_frc)

    return ad_mom

def calc_ad_mom_EC(ctmqc_env, irep):
    """
    Gives CTMQC-E corrected BO momentum
    """
    C = ctmqc_env['C']
    denom_EC = ctmqc_env['mass']*(ctmqc_env['vel'][irep])**2
    #print(denom_EC/ctmqc_env['denom_thresh'])
    I = irep
    if abs(C[I,0])**2>0.005 and abs(C[I,1])**2>0.005:
        #if abs(denom_EC)>0.001:
        if abs(denom_EC)>ctmqc_env['denom_thresh']:
            ctmqc_env['adMom_EC'][I,0] = (-ctmqc_env['E'][I,0])*ctmqc_env['mass']*ctmqc_env['vel'][I]/denom_EC
            ctmqc_env['adMom_EC'][I,1] = (-ctmqc_env['E'][I,1])*ctmqc_env['mass']*ctmqc_env['vel'][I]/denom_EC
            #ctmqc_env['adMom_EC'][I,0] += ((ctmqc_env['vel'][(abs(C[:,0])**2>0.005) & (abs(C[:,1])**2>0.005)]*ctmqc_env['adMom'][:,0][(abs(C[:,0])**2>0.005) & (abs(C[:,1])**2>0.005)] + ctmqc_env['E'][:,0][(abs(C[:,0])**2>0.005) & (abs(C[:,1])**2>0.005)])*(ctmqc_env['mass']*ctmqc_env['vel'][I])/(denom_EC)).mean()
            #ctmqc_env['adMom_EC'][I,1] += ((ctmqc_env['vel'][(abs(C[:,0])**2>0.005) & (abs(C[:,1])**2>0.005)]*ctmqc_env['adMom'][:,1][(abs(C[:,0])**2>0.005) & (abs(C[:,1])**2>0.005)] + ctmqc_env['E'][:,1][(abs(C[:,0])**2>0.005) & (abs(C[:,1])**2>0.005)])*(ctmqc_env['mass']*ctmqc_env['vel'][I])/(denom_EC)).mean()    
        else:
            #ctmqc_env['adMom_EC'][I] = ctmqc_env['adMom'][I]
            ctmqc_env['adMom_EC'][I] = 0
            ctmqc_env['vel'][I] = ctmqc_env['vel'][I]
    else:
        ctmqc_env['adMom_EC'][I,0] = 0
        ctmqc_env['adMom_EC'][I,1] = 0    
        ctmqc_env['adMom'][I,0] = 0 
        ctmqc_env['adMom'][I,1] = 0 
    ad_mom_EC = ctmqc_env['adMom_EC']


    if ctmqc_env['rescale_vels']:
       if abs(denom_EC)<ctmqc_env['denom_thresh'] and abs(ctmqc_env['Qlk'][I,1,0]*((ctmqc_env['E'][I,0]-ctmqc_env['E'][I,1])*ctmqc_env['mass']*ctmqc_env['vel'][I]/denom_EC)*abs(ctmqc_env['C'][I,1])**2*abs(ctmqc_env['C'][I,0])**2*ctmqc_env['dt'])>2:
          print(abs(ctmqc_env['Qlk'][I,1,0]*((ctmqc_env['E'][I,0]-ctmqc_env['E'][I,1])*ctmqc_env['mass']*ctmqc_env['vel'][I]/denom_EC)*abs(ctmqc_env['C'][I,1])**2*abs(ctmqc_env['C'][I,0])**2*ctmqc_env['dt']))
          ctmqc_env['vel'][I] = np.sign(ctmqc_env['vel'][I])*np.sqrt((1/2*ctmqc_env['mass']*ctmqc_env['vel'][I]**2+abs(C[I,0])**2*ctmqc_env['E'][I,0]+abs(C[I,1])**2*ctmqc_env['E'][I,1]-ctmqc_env['E'][I,0])*2/ctmqc_env['mass'])
          ctmqc_env['C'][I,0] = 1
          ctmqc_env['C'][I,1] = 0
       elif abs(denom_EC)<ctmqc_env['denom_thresh']:
          ctmqc_env['adMom_EC'][I,0] = 0
          ctmqc_env['adMom_EC'][I,1] = 0
          ctmqc_env['adMom'][I,0] = 0
          ctmqc_env['adMom'][I,1] = 0

    return ad_mom_EC
 

def calc_topological_phase(ctmqc_env, irep):
    dt = ctmqc_env['dt']
    topological_phase = ctmqc_env['topological_phase'][irep]
    E = ctmqc_env['E'][irep]
    return topological_phase + dt*E


def calc_ad_mom_derivative(runData, irep):
    """
    Will calculate the gradient of the adiabatic force for the Taylor expansion; this relies on calculating the derivative of the force along the whole trajectory in time and accumulating it.
    """
    ad_mom = runData.all
    

def calc_rho_12_dot(runData, irep):
    'Will calculate the derivative of the decoherence'
    #deepcopying the decoherence to numerically calulate the derivative
    ctmqc_env = runData.ctmqc_env
    dt = ctmqc_env['dt']
    #Chooses values from t-deltaT to find derivatives
    C_previous = runData.allC[-2][irep]
    rho_12_previous = abs(C_previous[0])**2*abs(C_previous[1])**2
    
    #Updating coefficients
    #elec_prop.do_adiab_prop(ctmqc_env)
    
    C_now = ctmqc_env['C'][irep]
    rho_12_now = abs(C_now[0])**2*abs(C_now[1])**2
    rho_12_dot = (rho_12_now-rho_12_previous)/dt
    return rho_12_dot, rho_12_now

def calc_Taylor_coefficients(runData, l, k):
    'Will calculate the Taylor coefficients for the Taylor extrapolation method.'
    #The following variables follow from differentiating and rearranging the equation AY_{j,ml}+B = 0.
    #B needn't be calculated as it does not appear in the expression for the gradient of the intercept.
    A_dot = 0
    A = 0
    B_dot = 0
    #Will ensure that the update has the correct sign depending on which index came first
    ctmqc_env = runData.ctmqc_env
    sgn = 1
    nrep = ctmqc_env['nrep']
    for irep in range(ctmqc_env['nrep']):
        v_i = ctmqc_env['vel'][irep]
        R_i = ctmqc_env['pos'][irep]
        rho_12_dot_i = calc_rho_12_dot(runData, irep)[0] 
        rho_12_now = calc_rho_12_dot(runData, irep)[1]
        adfrc_il_adfrc_ik = sgn*(ctmqc_env['adFrc'][irep, 0] - ctmqc_env['adFrc'][irep, 1])
        fil_fik =  sgn*(ctmqc_env['adMom'][irep, 0] - ctmqc_env['adMom'][irep, 1])
        
        A_dot += 1/nrep*(adfrc_il_adfrc_ik*rho_12_now - fil_fik*rho_12_dot_i)
        A -= 1/nrep*(fil_fik*rho_12_now)
        B_dot += 1/nrep*(v_i*fil_fik*rho_12_now - R_i*adfrc_il_adfrc_ik*rho_12_now + R_i*fil_fik*rho_12_dot_i)

    return A_dot/A, B_dot/A    

def smoothingFunc(x, ctmqc_env):
    """
    Will do the smoothing between points
    """
    dt = ctmqc_env['dt']
    pos = ctmqc_env['smoothInitT']
    finalPos = pos + (dt * ctmqc_env['nSmoothStep'])
    midPoint = (finalPos + pos) / 2.

    D = 0.5 * (ctmqc_env['currGoodPoint'] - ctmqc_env['lastGoodPoint'])
    #print(D)
    W = ctmqc_env['nSmoothStep'] * dt * 0.3

    return ctmqc_env['lastGoodPoint'] + (np.tanh((x - midPoint) / W) + 1) * D


def do_Rlk_smoothing(effR, ctmqc_env):
    """
    Will carry out the smoothing between the Rlk and the R0 intercepts.
    """
    # Do the smoothing between Rl and Rlk
    ctmqc_env['currGoodPoint'] = effR
    # Boundary conditions
    #   Start spiking
    if ctmqc_env['isSpiking'] != ctmqc_env['prevSpike']:
        ctmqc_env['iSmoothStep']  = 1
        ctmqc_env['lastGoodPoint'] = np.mean(ctmqc_env['effR'], axis=2)
        #ctmqc_env['lastGoodPoint'] = ctmqc_env['effR']
        ctmqc_env['smoothInitT'] = ctmqc_env['dt'] * (ctmqc_env['iter'] - 1)
        effR = smoothingFunc(ctmqc_env['t'], ctmqc_env)
    #   End Spiking
    elif ctmqc_env['iSmoothStep'] == ctmqc_env['nSmoothStep']:
        ctmqc_env['iSmoothStep'] = -1

    # Smoothing between boundaries
    elif 0 < ctmqc_env['iSmoothStep'] and ctmqc_env['iSmoothStep'] < ctmqc_env['nSmoothStep']:
        effR = smoothingFunc(ctmqc_env['t'], ctmqc_env)
        ctmqc_env['iSmoothStep'] += 1

    return effR


def Lagrange_Extrapolation(arrayX, arrayY, x):
    """
    Will use Lagrange polynomials to extrapolate the data to estimate the Rlk
    after N steps (N depends on how big the Rlk array is).
    """
    result = 0.0
    k = len(arrayY) - 1
    for j, yj in enumerate(arrayY):
        lj = 1.0
        for m in range(k+1):
            if m == j: continue
            xm = arrayX[m]
            xj = arrayX[j]
            lj *= float(x - xm)/float(xj - xm)

        result += yj * lj

    return result


def Rlk_is_spiking(Rlk, runData):
    """
    Will determine whether the Rlk intercept term is spiking and if it is return True,
    else return False. Currently all this does is check that the Rlk isn't too far away
    from the Rl intercept.
    """
    ctmqc_env = runData.ctmqc_env
    if ctmqc_env['iter'] == 0 and not ctmqc_env['Rlk_smooth']: return False

    # Check whether the gradient of the Rlk is too high
    Rlk = Rlk[0, 1]
    Rlk_tm = ctmqc_env['Rlk_tm'][0, 1]
    gradRlk = abs((Rlk - Rlk_tm) / ctmqc_env['dt'])
    denom = abs(ctmqc_env['RlkDenom'][0, 1])
    if (gradRlk > ctmqc_env['gradTol'] and denom < 0.1) or gradRlk > 100:
       return True
    return False


def get_goodR_RIO(ctmqc_env, reps_to_do):
    """
    Will return the 'goodR' term. That is the intercept that has the
    spikes removed. This will use the RI0 as a value to anchor the smoothing.
    """
    # Get alternative R
    if ctmqc_env['do_sigma_calc'].lower() == 'no':
         ctmqc_env['WIJ'] = calc_WIJ(ctmqc_env, reps_to_do)

    ctmqc_env['RI0'] = np.sum(ctmqc_env['WIJ'] * ctmqc_env['pos'], axis=1)

    # If it is spiking interpolate between the Rlk and RI0
    goodR = np.zeros((ctmqc_env['nstate'], ctmqc_env['nstate']))
    for l in range(ctmqc_env['nstate']):
        for k in range(l):
            goodR[l, k] = np.mean(ctmqc_env['altR'])
            goodR[k, l] = goodR[l, k]

    return goodR


def get_goodR_extrapolation(runData, Rlk):
    """
    Will return the 'goodR' term. That is the intercept that has the
    spikes removed. This will use the extrapolated Rlk to anchor the smoothing.
    """
    ctmqc_env = runData.ctmqc_env
    if ctmqc_env['isSpiking']:
        ctmqc_env['extrapCount'] += 1
    else:
        ctmqc_env['extrapCount'] = 0

    order = ctmqc_env['polynomial_order']
    backStep = int(10 // ctmqc_env['dt'])
    indS = ctmqc_env['iter'] - order + 1 - ctmqc_env['extrapCount'] - backStep
    indE = ctmqc_env['iter']  + 1 - ctmqc_env['extrapCount'] - backStep

    # Create the alternative R
    if ctmqc_env['iter'] < order: return False
    effR = Lagrange_Extrapolation(runData.allt[indS:indE],
                                  runData.allRlk[indS:indE],
                                  ctmqc_env['t'] + ctmqc_env['dt'])

    return effR


def get_goodR_LGP(runData):
    """
    Will return the 'goodR' term. That is the intercept that has the
    spikes removed. This will use the last good Rlk as a value to anchor the
    smoothing.
    """
    # Get alternative R
    ctmqc_env = runData.ctmqc_env
    if ctmqc_env['prevSpike'] != ctmqc_env['isSpiking']:
        ctmqc_env['lgp'] = runData.allRlk[ctmqc_env['iter'] - 3]

    # If it is spiking interpolate between the Rlk and RI0
    goodR = ctmqc_env['lgp']

    return goodR


def get_effective_R(runData, Rlk, reps_to_do):
    """
    Will get the effective R using one of the alternative R
    """
    ctmqc_env = runData.ctmqc_env

    ctmqc_env['intercept_type'] = 'Rlk'

    if ctmqc_env['Rlk_smooth'] == '':
       return Rlk
    ctmqc_env['isSpiking'] = Rlk_is_spiking(Rlk, runData)

#    ctmqc_env['isSpiking'] = False
    effR = Rlk
#    oldEffR = ctmqc_env['effR']
    if ctmqc_env['isSpiking']:
        if ctmqc_env['Rlk_smooth'] == '<RI0>':
            effR = get_goodR_RIO(ctmqc_env, reps_to_do)

        elif ctmqc_env['Rlk_smooth'] == 'RI0':
            # Get alternative R
            if ctmqc_env['do_sigma_calc'].lower() == 'no':
                ctmqc_env['WIJ'] = calc_WIJ(ctmqc_env, reps_to_do)
            ctmqc_env['RI0'] = np.sum(ctmqc_env['WIJ'] * ctmqc_env['pos'], axis=1)
        
            ctmqc_env['intercept_type'] = 'RI0'

        elif 'extrapolation' in ctmqc_env['Rlk_smooth']:
            effR = get_goodR_extrapolation(runData, Rlk)

        elif ctmqc_env['Rlk_smooth'] == 'ehrenfest':
            ctmqc_env['intercept_type'] = "ehrenfest"
            
        elif ctmqc_env['Rlk_smooth'] == 'taylor':
            ctmqc_env['intercept_type'] = "taylor"

        elif ctmqc_env['Rlk_smooth'].lower() == 'lgp':
            effR = get_goodR_LGP(runData)

        elif ctmqc_env['Rlk_smooth'].strip() == '':
            effR = Rlk

        else:
            print("I don't recognise the Rlk smoothing method chosen.")
            print("If no smoothing is required set the 'nSmoothStep' = 0.")
            print("and the 'Rlk_smooth' = '%s'." % ctmqc_env['Rlk_smooth'])
            raise SystemExit("No Rlk Smooth Method Inputted")

#    if ((effR[0, 1] - oldEffR[0, 1]) / ctmqc_env['dt']) > 40:
#        effR = oldEffR
    if ctmqc_env['nSmoothStep'] > 0 and ctmqc_env['isSpiking']:  
        effR = do_Rlk_smoothing(effR, ctmqc_env)
        #print('I got here')

    ctmqc_env['prevSpike'] = ctmqc_env['isSpiking']
    return effR


def calc_Qlk_2state(ctmqc_env):
    """
    Will calculate the quantum momentum for 2 states exactly as given in
    Frederica's paper.
    """
    nState, nRep = ctmqc_env['nstate'], ctmqc_env['nrep']
    pops = ctmqc_env['adPops']
    ctmqc_env['QM_reps'] = np.arange(nRep)# [irep for irep, rep_pops in enumerate(pops)
                           #if all(state_pop < 0.995 for state_pop in rep_pops)]
    calc_sigmal(ctmqc_env)
    #ctmqc_env['sigmal'][:] = 0.25

    alpha = np.nan_to_num(np.sum(ctmqc_env['adPops'][0] / ctmqc_env['sigmal']))
    ctmqc_env['alphal'] = alpha

    rho11 = pops[:, 0]
    rho22 = pops[:, 1]
    f1 = ctmqc_env['adMom'][:, 0]
    f2 = ctmqc_env['adMom'][:, 1]
    allBottomRlk = rho11 * rho22 * (f1 - f2)
    Rlk = np.sum(ctmqc_env['pos'] * (allBottomRlk / np.sum(allBottomRlk)))
    ctmqc_env['Rlk'][0, 1] = Rlk
    ctmqc_env['Rlk'][1, 0] = Rlk
    
# =============================================================================
#     New code to try and fix error
        # Get which reps to calculate alpha for
    threshold = ctmqc_env['threshold']
    mask = [not any(i) for i in ctmqc_env['adPops'] > threshold]
    reps_to_do = np.arange(ctmqc_env['nrep'])[mask]
# =============================================================================
    effR = get_goodR_RIO(ctmqc_env, reps_to_do)

    Qlk = np.zeros((nRep, nState, nState))
    for I in range(nRep):
        Qlk[I, 0, 1] = ctmqc_env['pos'][I] - effR[0, 1]
        Qlk[I, 1, 0] = ctmqc_env['pos'][I] - effR[1, 0]
    Qlk = np.nan_to_num(Qlk)
    Qlk = alpha * Qlk / ctmqc_env['mass']

    return Qlk


def calc_sigmal(ctmqc_env):
    """
    Will calculate the state dependant sigma l term.
    """
    nState = ctmqc_env['nstate']
    nRep = ctmqc_env['nrep']
    pops = ctmqc_env['adPops']
    sumPops = np.sum(ctmqc_env['adPops'], axis=0)

    # First  get R_l
    sumInvPops = np.nan_to_num(1. / sumPops)
    Rl = np.zeros(nState)
    for irep in range(nRep):
        # implicit iteration over l
        Rl += ctmqc_env['pos'][irep] * pops[irep] * sumInvPops

    # Now get sigma_l
    sigmal = np.zeros(nState)
    for irep in range(nRep):
        # implicit iteration over l
        squaredDist = (ctmqc_env['pos'][irep] - Rl)**2
        sigmal += squaredDist * pops[irep] * sumInvPops

    ctmqc_env['sigmal'] = sigmal
    ctmqc_env['Rl'] = Rl

    return sigmal


def calc_all_prod_gauss(ctmqc_env, reps_to_do):
    """
    Will calculate the product of the gaussians in a more efficient way than
    simply brute forcing it.
    """
    nRep = ctmqc_env['nrep']

    # We don't need the prefactor of (1/(2 pi))^{3/2} as it always cancels out
    prefact = ctmqc_env['sigma']**(-1)  # -1 as it is 1D (will be -3 for 3D)

    # Calculate the exponent
    exponent = np.zeros((nRep, nRep))
    sig = ctmqc_env['sigma'] ** 2
    pos = ctmqc_env['pos']
    for I, RIv in enumerate(pos[reps_to_do]):
        exponent[I, :] = -(RIv - pos)**2 / sig

    return np.exp(exponent * 0.5) * prefact


def calc_WIJ(ctmqc_env, reps_to_complete):
    """
    Will calculate alpha for all replicas and atoms
    """
    #t0 = time.time()
    nRep = ctmqc_env['nrep']
    WIJ = np.zeros((nRep, nRep))
    #t1 = time.time()
    allProdGauss_IJ = calc_all_prod_gauss(ctmqc_env, reps_to_complete)
    #t2 = time.time()
    sigma2 = 2 * ctmqc_env['sigma']**2
    for I in reps_to_complete:
        # Calc WIJ
        WIJ[I, :] = allProdGauss_IJ[I, :] \
                        / (sigma2 * np.sum(allProdGauss_IJ[I, :]))
    #t3 = time.time()
    #totTime = t3-t0
    #print("\t* allocate: %.2g%% %.2g" % (100.*(t1-t0)/totTime, t1-t0))
    #print("\t* calc gauss prod: %.2g%% %.2g" % (100.*(t2-t1)/totTime, t2-t1))
    #print("\t* calc WIJ: %.2g%% %.2g" % (100.*(t3-t2)/totTime, t3-t2))

    return WIJ


def calc_Ylk(ctmqc_env):
    """
    Will calculate the Ylk value that appears in the Rlk quantity
    """
    Ylk = np.zeros((ctmqc_env['nrep'],
                    ctmqc_env['nstate'],
                    ctmqc_env['nstate']))

    Clk = ctmqc_env['adPops'][:, 1] * ctmqc_env['adPops'][:, 0]
    fl_fk =  ctmqc_env['adMom'][:, 0] - ctmqc_env['adMom'][:, 1]
    Ylk[:, 0, 1] = Clk * fl_fk
    Ylk[:, 1, 0] = -Ylk[:, 0, 1]
    return Ylk


def calc_Rlk(ctmqc_env, reps_to_do=False):
    """
    Will calculate the pair-wise state dependence intercept used in the
    calculation of Qlk
    """
    Ylk = calc_Ylk(ctmqc_env)
    ctmqc_env['RlkDenom'] = np.sum(Ylk, axis=0)

    Rlk = np.zeros((ctmqc_env['nstate'], ctmqc_env['nstate']))
    if ctmqc_env['RlkDenom'][0, 1] != 0:
        Rlk[0, 1] = np.sum(ctmqc_env['pos'][reps_to_do]
                            * ctmqc_env['alpha'][reps_to_do]
                            * Ylk[reps_to_do, 0, 1],
                           axis=0) / ctmqc_env['RlkDenom'][0, 1]
        Rlk[1, 0] = Rlk[0,1]
    return Rlk


def calc_Gossel_sigma(ctmqc_env):
    """
    Will calculate the sigma parameter as laid out in Gossell, 18.
    """
    minSig = 0.3  # np.min(ctmqc_env['sigma'])

    #minSig = 0.05

    for I in range(ctmqc_env['nrep']):
        distances = np.abs(ctmqc_env['pos'][I] - ctmqc_env['pos'])
        multiplier = float(ctmqc_env['const']) / float(len(distances))
        cutoffR = 2 * np.std(ctmqc_env['pos'])
        # Main difference with my script is the above. This makes much more sense frankly;
        # any nuclei 2 sigma away should not be counted
        distances = distances[distances < cutoffR]

        avgD = np.mean(distances)
        Dsquared = np.mean(distances**2)
        ctmqc_env['sigma'][I] = np.sqrt(Dsquared - (avgD**2)) * multiplier

#        ctmqc_env['sigma'][I] = np.std(stdPos) * multiplier

    mask = ctmqc_env['sigma'] < minSig
    if sum(mask):
        ctmqc_env['sigma'][mask] = minSig

def calc_Gossel_sigma_2(ctmqc_env):
    """
    Will calculate the sigma parameter as laid out in Gossell, 18. I think the original
    implementation might be wrong, so I have done it myself.
    """
    #absolute_cut_off = 0.02
    absolute_cut_off = 0.1
    max_absolute_cut_off = 0.5*10000000
    #absolute_cut_off = 0.001   
    #minSig = max((ctmqc_env['const']/ctmqc_env['nrep'])*np.min(ctmqc_env['sigma']), absolute_cut_off)

    cut_off_radii = ctmqc_env['const']*ctmqc_env['sigma']
    #cut_off_radii = ctmqc_env['const']*np.std(ctmqc_env['pos'])*np.ones(len(ctmqc_env['pos']))


    R = ctmqc_env['pos']        


    #print(ctmqc_env['sigma'])

    for I in range(ctmqc_env['nrep']):
        #calc all distances
        distances = R-R[I]
        #filter based on cut-off
        distances = distances[(abs(distances)<cut_off_radii[I])]       

        minSig = max((ctmqc_env['const']/len(distances))*np.min(ctmqc_env['sigma']), absolute_cut_off)


  
        ctmqc_env['sigma'][I] = max(np.std(distances), minSig)
        ctmqc_env['sigma'][I] = min(max_absolute_cut_off, ctmqc_env['sigma'][I])


def calc_Gossel_sigma_with_clusters(ctmqc_env):
    """
    Will calculate the sigma parameter as laid out in Gossell, 18.
    """
    minSig = 0.1  # np.min(ctmqc_env['sigma'])

    clusterPos, clusterInds = clust.getClusters(ctmqc_env['pos'], 0.7, 4)
    ctmqc_env['clusters'] = clusterInds

    for I in range(ctmqc_env['nrep']):
        clustID = clust.getClustID(clusterInds, I)
        distances = np.abs(ctmqc_env['pos'][I] - clusterPos[clustID])
        multiplier = float(ctmqc_env['const']) / float(len(distances))

#        avgD = np.mean(distances)
#        Dsquared = np.mean(distances**2)
#        ctmqc_env['sigma'][I] = np.sqrt(Dsquared - (avgD**2)) * multiplier

        ctmqc_env['sigma'][I] = np.std(distances) * multiplier

    mask = ctmqc_env['sigma'] < minSig
    if sum(mask):
        ctmqc_env['sigma'][mask] = minSig


def calc_deBroglie_sigma(ctmqc_env):
    """
    Will calculate sigma from 50 * the De-Broglie wavelength.
    """
    ctmqc_env['sigma'] = 60 / (2 * np.pi * ctmqc_env['mass'] * abs(ctmqc_env['vel']))

def calc_momentum_conserving_sigma(ctmqc_env):
    """Will calculate the sigma that will conserve the momentum given the quantum potential contribution to the force."""
    nstates = 2
    #reassign shape
    ctmqc_env['sigma'] = np.ones([nstates, nstates])
    rho_10 = abs(ctmqc_env['C'][:,0])**2*abs(ctmqc_env['C'][:,1])**2 
    pos = ctmqc_env['pos']
    f = ctmqc_env['adMom']
    #can choose whatever value for the diagonals.
    ctmqc_env['sigma'][0,0] = 0.2
    weighted_pos = np.mean((pos*(f[:,0]-f[:,1])*rho_10)/((f[:,0]-f[:,1])*rho_10), axis = 0)
    ctmqc_env['sigma'][1,0] = 1/2*np.mean((pos - weighted_pos)*rho_10/((pos-weighted_pos)*f[:,1]*(f[:,0]-f[:,1])*rho_10), axis = 0)
    ctmqc_env['sigma'][0,1] = 1/2*np.mean((pos - weighted_pos)*rho_10/((pos-weighted_pos)*f[:,0]*(f[:,1]-f[:,0])*rho_10), axis = 0)
    
def calc_Qlk_Min17_opt(runData):
    """
    Will calculate the quantum momentum as written in Min, 17.
    """
    ctmqc_env = runData.ctmqc_env
    Qlk = np.zeros((ctmqc_env['nrep'],
                    ctmqc_env['nstate'],
                    ctmqc_env['nstate']))


    # Get which reps to calculate alpha for
    threshold = ctmqc_env['threshold']
    mask = [not any(i) for i in ctmqc_env['adPops'] > threshold]
    reps_to_do = np.arange(ctmqc_env['nrep'])[mask]

    if len(reps_to_do) == 0: return Qlk


    # Calculate Sigma
    calcAlpha = True
    if ctmqc_env['do_sigma_calc'].lower() == 'gossel':
        calc_Gossel_sigma(ctmqc_env)
    elif ctmqc_env['do_sigma_calc'].lower() == 'de-broglie':
        calc_deBroglie_sigma(ctmqc_env)
    elif ctmqc_env['do_sigma_calc'].lower() == 'gossel_cluster':
        calc_Gossel_sigma_with_clusters(ctmqc_env)
    elif ctmqc_env['do_sigma_calc'].lower() == 'no':
        calcAlpha = False
        pass
    else:
        print("I don't know how to treat the sigma parameter")
        print("Options are:\n\t* 'Gossel'\n\t* 'De-Broglie'\n\t* 'No'")
        raise SystemExit("Unkown Input")

    # Calculate slope
    if calcAlpha:
       ctmqc_env['WIJ'] = calc_WIJ(ctmqc_env, reps_to_do)
       ctmqc_env['alpha'] = np.sum(ctmqc_env['WIJ'], axis=1)

    # Now calculate intercept
    Rlk = calc_Rlk(ctmqc_env, reps_to_do)
    ctmqc_env['Rlk'] = Rlk

    # Smooth out the intercept
    effR = get_effective_R(runData, Rlk, reps_to_do)

    if ctmqc_env['intercept_type'] == 'Rlk':
        for l in range(ctmqc_env['nstate']):
            for k in range(ctmqc_env['nstate']):
                ctmqc_env['effR'][l, k, :] = effR[l, k]

        for I in reps_to_do:
            Qlk[I, :, :] = (ctmqc_env['alpha'][I] * ctmqc_env['pos'][I]) - Rlk

    elif ctmqc_env['intercept_type'] == 'RI0':

        for I in reps_to_do:
            ctmqc_env['effR'][:, :, I] = ctmqc_env['RI0'][I]
            Qlk[I, :, :] = (ctmqc_env['alpha'][I] * ctmqc_env['pos'][I]) - ctmqc_env['RI0'][I]
            #Qlk[I, :, :] = (ctmqc_env['alpha'][I] * ctmqc_env['pos'][I]) - RI0??
            #print(ctmqc_env['RI0'][I])
    elif ctmqc_env['intercept_type'] == 'ehrenfest':
       Qlk = np.zeros((ctmqc_env['nrep'],
                       ctmqc_env['nstate'],
                       ctmqc_env['nstate']))

    elif ctmqc_env['intercept_type'] == "taylor":

        #Before the intercept was spiking
        l, k = 1, 0
        index = np.where(runData.allIsSpiking==False)[0][-1]
        Rlk = runData.allRlk[index,l,k]
        #Rkl = runData.allRlk[-1,k,l]
        #belongs outside the loop since it is independent of the trajectory index
        Rlk += Rlk*(1 - ctmqc_env['dt']*calc_Taylor_coefficients(runData,l,k)[0])-calc_Taylor_coefficients(runData, l, k)[1]*ctmqc_env['dt'] 
        for I in reps_to_do:
            Qlk[I, l, k] = (ctmqc_env['alpha'][I] * ctmqc_env['pos'][I]) - Rlk 
            #we update the same way because we want it to be symmetric
            Qlk[I, k, l] = (ctmqc_env['alpha'][I] * ctmqc_env['pos'][I]) - Rlk
            Qlk[I, 0, 0] = (ctmqc_env['alpha'][I] * ctmqc_env['pos'][I])
        #print(ctmqc_env['dt']*calc_Taylor_coefficients(runData,l,k)[1])
    # Only for 2 states
    if np.any(Qlk[:, 0, 1] != Qlk[:, 1, 0]):
        print(Qlk)
        raise SystemExit("Qlk not symmetric!")


    Qlk /= ctmqc_env['mass']
    return Qlk

def calc_accumulated_QP(runData, irep):
    """Will calculate the accumulated quantum potential"""
    dt = runData.ctmqc_env['dt']
    return np.sum(runData.allQlk_update[:,irep,:,:]*runData.allGamma*dt, axis = 0)

def calc_gradient_Q_potential(runData, state_1, state_2):
    """Will calculate the proportionality function between the quantum potential gradient and the quantum momentum such that it kills the constant term in the quadratic update rule: c=0."""
    ctmqc_env = runData.ctmqc_env
    positions = ctmqc_env['pos']
    adiab_mom = ctmqc_env['adMom']
    accumulated_QP = []
    for i in range(ctmqc_env['nrep']):
        accumulated_QP.append(calc_accumulated_QP(runData, i))
    accumulated_QP = np.array(accumulated_QP)
    #first sum goes over the replicas and the second sum goes over the states.
    #Cauchy normalisation in the denominator should work given that the denominator is > or equal to 0.
    epsilon = 1e-100
    numerator = 0
    denominator = epsilon
    sigma = ctmqc_env['sigma'][0]
    for j in range(ctmqc_env['nrep']):
        numerator -= positions[j]*(adiab_mom[j,state_2]-adiab_mom[j,state_1]+accumulated_QP[j,state_1, state_2])*abs(ctmqc_env['C'][j,state_1]**2*ctmqc_env['C'][j,state_2]**2)
        denominator += 1/sigma*(abs(positions[j])**2*abs(ctmqc_env['C'][j,state_1]**2*ctmqc_env['C'][j,state_2]**2))
    #updated gradient

    ctmqc_env['Gamma'][state_1, state_2] = numerator/(denominator)
    return ctmqc_env['Gamma'][state_1, state_2]
    
def calc_Ql_Update(runData):
    'Will calculate the quantum momentum according to the update rule when the quantum potential is calculated. Will also return the accumulated quantum potential.'
    ctmqc_env = runData.ctmqc_env
    #First updates Gammas
    Gamma_01 = calc_gradient_Q_potential(runData, 0, 1)
    Gamma_10 = -Gamma_01
    ctmqc_env['Gamma'][1,0] = Gamma_10
    #Gamma = [Gamma_01, Gamma_10]
    #------------------------------------------------------
    dt = ctmqc_env['dt']
    sigma = ctmqc_env['sigma'][0]
    positions = ctmqc_env['pos']
    adiab_mom = ctmqc_env['adMom']
    accumulated_QP = []
    for i in range(ctmqc_env['nrep']):
        accumulated_QP.append(calc_accumulated_QP(runData, i))
    accumulated_QP = np.array(accumulated_QP)
    #Update QP
    ctmqc_env['QP_update'] = accumulated_QP
    #----------------------------------
    # linear coefficient in quadratic update
    b_01 = 0
    #Cauchy normalisation in the denominator which is > or equal to 0
    epsilon = 0.0
    a_01 = 0
    if abs(Gamma_01)>epsilon:
        for j in range(ctmqc_env['nrep']):
            b_01 -= (adiab_mom[j,1]-adiab_mom[j,0]+accumulated_QP[j,0,1] + 2/sigma*Gamma_01*positions[j]*dt)*abs(ctmqc_env['C'][j,0]**2*ctmqc_env['C'][j,1]**2)
            a_01 += Gamma_01*dt*abs(ctmqc_env['C'][j,0]**2*ctmqc_env['C'][j,1]**2)
    #Updated y-intercepts
    #Y_01 = -b_01/a_01
        Y_01 = -b_01/a_01
        Y_10 = Y_01
    #print(Y_1)
        Qlk_update = ctmqc_env['Qlk_update']    
        for I in range(ctmqc_env['nrep']):
            Qlk_update[I, 0, 1] = 1/sigma*positions[I] - Y_01
            Qlk_update[I, 1, 0] = 1/sigma*positions[I] - Y_10
            Qlk_update[I, 0, 0] = 1/sigma*positions[I]
            Qlk_update[I, 1, 1] = 1/sigma*positions[I]
        

    #Qlk = ctmqc_env['Qlk']
    #Qlk[I,0,1] = Ql[I,0]
    #Qlk[I,1,0] = Ql[I,0,0]
    else:
        #not updating it.
        Qlk_update = ctmqc_env['Qlk_update']
# =============================================================================
#         Qlk_update = ctmqc_env['Qlk_update'] 
#         for I in range(ctmqc_env['nrep']):
#             Qlk_update[I, 0, 1] = 0
#             Qlk_update[I, 1, 0] = 0
#             Qlk_update[I, 0, 0] = 1/sigma*positions[I]
#             Qlk_update[I, 1, 1] = 1/sigma*positions[I]
# =============================================================================
    

    Qlk_update /= ctmqc_env['mass']
    #We're justified in doing this since we expect the quantum momentum to approach zero as the denominator approaches zero.
    #Ql[np.where(np.isnan(Ql))] = 0
        
    return Qlk_update

def Taylor_expand_regularised_function(n, x, epsilon):
    """
    Returns the nth order polynomial approximation to the function x/(x^2+epsilon), valid for x<epsilon
    """
    f = 0
    for k in range(n):
        f += (-1)**(k)*(x/epsilon)**(2*k+1)
    return f/epsilon

# =============================================================================
# def Taylor_expand_regularised_function(n, x, epsilon):
#     """
#     Returns the nth order polynomial approximation to the function x/(x^2+epsilon), valid for x>epsilon
#     """
#     f = 0
#     return f
# =============================================================================

def Find_Idx_GWP(GWP_list_indices, idx):
    """
    Given an index for a particular trajectory, it will tell you which subset of GWPs this belongs to
    """
    return_index = None
    for I in range(len(GWP_list_indices)):
        try: 
            #If not in the list it returns a value error and goes to exception which tells it to continue the search
            GWP_list_indices[I].index(idx)
            return_index = I
            break 
        except:
            continue
    return return_index

def NACV_Qlk(ctmqc_env):
    """
    Will calculate off-diagonal elements of the quantum momentum in proportion to the NACV^2, thus preserving norm and preventing spurious population transfer entirely.
    """

    #We can easily implement the time-dependent sigma here. This should fix the decoherence in model 2, and your regularisation procedure should be better. We can also absorb our decoherence term into it
    sigma = ctmqc_env['sigma']
    beta = ctmqc_env['alpha']
    Qlk = np.zeros((ctmqc_env['nrep'], ctmqc_env['nstate'], ctmqc_env['nstate']))
    #NACV = ctmqc_env['NACV']
    C = ctmqc_env['C']
    #We vary sigma_2 as the square of the denominator by dimensional analysis, and propose that it differs by a proportionality constant which is dimensionless (in units where hbar=1) 
    #sigma_2 = (1/(25*1.25*ctmqc_env['nrep']**2))
    sigma_2 = sigma
    #I can find a mapping between the original parameter and this one by matching the decoherence curves for model 3, since there are no divergences in either theory.
    numerator = 0
    #!!!! Make sure to divide by the number of trajectories! Thats's why sensible results come in at order 10^4
    denom_gauss = 0
    R = ctmqc_env['pos']
    
    #CTMQC-E paper:
    #ctmqc_env['adMom'][:,0] = (-ctmqc_env['E'][:,0] + np.mean(ctmqc_env['vel']*ctmqc_env['adMom'][:,0]+ctmqc_env['E'][:,0]))*ctmqc_env['vel']/(ctmqc_env['vel']**2+(0.005*(5e-3))**2)
    #ctmqc_env['adMom'][:,1] = (-ctmqc_env['E'][:,1] + np.mean(ctmqc_env['vel']*ctmqc_env['adMom'][:,1]+ctmqc_env['E'][:,1]))*ctmqc_env['vel']/(ctmqc_env['vel']**2+(0.005*(5e-3))**2)
    #==================

    if ctmqc_env['do_EC']:
        f = ctmqc_env['adMom_EC']
    else:
        f = ctmqc_env['adMom'] 
    #print(np.mean((f[:,1]-f[:,0])*ctmqc_env['vel']+ctmqc_env['E'][:,1]-ctmqc_env['E'][:,0]))
    C = ctmqc_env['C']
    avg_R = np.mean(R)
    numerator_gauss = 0

    denom = np.sum((f[:,0]-f[:,1])*abs(C[:,1]*C[:,0])**2)
    numer = np.sum(R*(f[:,0]-f[:,1])*abs(C[:,1]*C[:,0])**2) 
    
    
    for I in range(ctmqc_env['nrep']):
        if abs(C[I,0])**2<0.005 or abs(C[I,1])**2<0.005:
            f[I,1] = 0
            f[I,0] = 0
    
    
    if ctmqc_env['QM_method']=='mean':
#=======END GWP SPLIT PROCEDURE==================================================================    
#==============RCTMQC

        #epsilon = 0.05
        mu = np.mean(R)
        for I in range(ctmqc_env['nrep']):
            Qlk[I,1,0] = 1/(2*sigma[I]**2)*(R[I]-mu)
            Qlk[I,0,1] = Qlk[I,1,0]
            Qlk[I,0,0] = 0
            Qlk[I,1,1] = 0




    if ctmqc_env['QM_method']=='RCTMQC':    
#=======END GWP SPLIT PROCEDURE==================================================================    
#==============RCTMQC
    
        epsilon = 0.05
        for I in range(ctmqc_env['nrep']):
            numer_I = np.sum((R[I]-R)*(f[:,0]-f[:,1])*abs(C[:,1]*C[:,0])**2)
            if abs(numer_I)>0:
                x = (np.sqrt(sigma[I])*denom)/numer_I
            else:
                x = 0
            P_I = x/(x**2+epsilon**2)
    
    #for I in range(ctmqc_env['nrep']):    
            Qlk[I,1,0] = 1/(np.sqrt(sigma[I]))*P_I
            Qlk[I,0,1] = Qlk[I,1,0]
            Qlk[I,0,0] = 0
            Qlk[I,1,1] = 0
    

    #print(np.max(abs(ctmqc_env['vel']/(ctmqc_env['vel']**2+(0.005*(5e-3))**2))))
    

    elif ctmqc_env['QM_method']=='CTMQC_DI':    
#===========DICTMQC
        #calc_Gossel_sigma_2(ctmqc_env)

        denom_plus = 0
        denom_minus = 0
        numer_plus = 0
        numer_minus = 0

        for I in range(ctmqc_env['nrep']):
            if (f[I,0] - f[I, 1])>0:
                denom_plus += (f[I,0] - f[I, 1])*abs(C[I,1]*C[I,0])**2
                numer_plus += 1/(sigma[I])*R[I]*(f[I,0] - f[I, 1])*abs(C[I,1]*C[I,0])**2
            elif (f[I,0] - f[I, 1])<0:
                denom_minus += (f[I,0] - f[I, 1])*abs(C[I,1]*C[I,0])**2
                numer_minus += 1/(sigma[I])*R[I]*(f[I,0] - f[I, 1])*abs(C[I,1]*C[I,0])**2
    
    
        for I in range(ctmqc_env['nrep']):
            if (f[I,0] - f[I, 1])>0 and denom_plus>0:
                #Qlk[I,1,0] = 1/(sigma[I])*(R[I]) - numer_plus[I]/denom_plus[I]
                Qlk[I,1,0] = 1/(sigma[I])*(R[I]) - numer_plus/denom_plus
                #Qlk[I,1,0] = beta[I]*(R[I]) - numer_plus/denom_plus
                Qlk[I,0,1] = Qlk[I,1,0]
                Qlk[I,0,0] = 0
                Qlk[I,1,1] = 0
            elif (f[I,0] - f[I, 1])<0 and abs(denom_minus)>0:
                #Qlk[I,1,0] = 1/(sigma[I])*(R[I]) - numer_minus[I]/denom_minus[I]
                #beta[I]*(R[I]) - numer_minus/denom_minus
                Qlk[I,1,0] = 1/(sigma[I])*(R[I]) - numer_minus/denom_minus
                Qlk[I,0,1] = Qlk[I,1,0]
                Qlk[I,0,0] = 0
                Qlk[I,1,1] = 0
            else:
                Qlk[I,1,0] = 0
                Qlk[I,0,1] = 0
                Qlk[I,0,0] = 0
                Qlk[I,1,1] = 0

    elif ctmqc_env['QM_method']=='CTMQC_DI_2':    
#===========DICTMQC
        if ctmqc_env['TD_sigma']:
           calc_Gossel_sigma_2(ctmqc_env)
           #calc_Gossel_sigma(ctmqc_env)
 
        denom_plus = 0
        denom_minus = 0
        numer_plus = 0
        numer_minus = 0

        for I in range(ctmqc_env['nrep']):
            if (f[I,0] - f[I, 1])>0:
                denom_plus += (f[I,0] - f[I, 1])*abs(C[I,1]*C[I,0])**2
                numer_plus += 1/(2*sigma[I]**2)*R[I]*(f[I,0] - f[I, 1])*abs(C[I,1]*C[I,0])**2
            elif (f[I,0] - f[I, 1])<0:
                denom_minus += (f[I,0] - f[I, 1])*abs(C[I,1]*C[I,0])**2
                numer_minus += 1/(2*sigma[I]**2)*R[I]*(f[I,0] - f[I, 1])*abs(C[I,1]*C[I,0])**2
    
    
        for I in range(ctmqc_env['nrep']):
            if (f[I,0] - f[I, 1])>0 and denom_plus>0:
                #Qlk[I,1,0] = 1/(sigma[I])*(R[I]) - numer_plus[I]/denom_plus[I]
                Qlk[I,1,0] = 1/(2*sigma[I]**2)*(R[I]) - numer_plus/denom_plus
                #Qlk[I,1,0] = beta[I]*(R[I]) - numer_plus/denom_plus
                Qlk[I,0,1] = Qlk[I,1,0]
                Qlk[I,0,0] = 0
                Qlk[I,1,1] = 0
            elif (f[I,0] - f[I, 1])<0 and abs(denom_minus)>0:
                #Qlk[I,1,0] = 1/(sigma[I])*(R[I]) - numer_minus[I]/denom_minus[I]
                #beta[I]*(R[I]) - numer_minus/denom_minus
                Qlk[I,1,0] = 1/(2*sigma[I]**2)*(R[I]) - numer_minus/denom_minus
                Qlk[I,0,1] = Qlk[I,1,0]
                Qlk[I,0,0] = 0
                Qlk[I,1,1] = 0
            else:
                Qlk[I,1,0] = 0
                Qlk[I,0,1] = 0
                Qlk[I,0,0] = 0
                Qlk[I,1,1] = 0

        #print(Qlk[0,1,0]*(f[0,0]-f[0,1]))

    elif ctmqc_env['QM_method']=='G_CTMQC':
        M_param = 100
        #Misnomer in GCTMQC had me confused about whether they meant variance or SD. They used SD which is sqrt in my definition
        #Their cut-off represents trajectory 0.1*100SD= 10SD from imaginary centre of gaussian
        threshold = 0.1*np.sqrt(sigma[0])
        #print(threshold)
        gauss_intercepts = []   
        for I in range(ctmqc_env['nrep']):
            #gauss_intercepts.append(np.sum(R*(1/(np.sqrt(2*np.pi*sigma)))*np.exp(-(R-R[I])**2/(2*sigma)))/np.sum(np.exp(-(R-R[I])**2/(2*sigma))))
            gauss_intercepts.append(np.sum(R*np.exp(-(R-R[I])**2/(2*sigma)))/np.sum(np.exp(-(R-R[I])**2/(2*sigma))))
 
        #calc_gauss_intercept
        for I in range(ctmqc_env['nrep']):
            if abs(denom)>1e-8:
                distance = abs(R[I]-numer/denom)  
                if distance>M_param*threshold:
                    distance = abs(gauss_intercepts[I]-R[I])
                    if distance>M_param*threshold:
                        Qlk[I,1,0] = 0
                        Qlk[I,0,1] = 0
                        Qlk[I,0,0] = 0
                        Qlk[I,1,1] = 0
                    else:
                        Qlk[I,1,0] =  1/(sigma[I])*(R[I]-gauss_intercepts[I])
                        Qlk[I,0,1] =  Qlk[I,1,0]
                        Qlk[I,0,0] = 0
                        Qlk[I,1,1] = 0
                else:
                    Qlk[I,1,0] = 1/(sigma[I])*(R[I] - numer/denom)
                    #Qlk[I,1,0] = beta[I]*(R[I]) - numer_plus/denom_plus
                    Qlk[I,0,1] = Qlk[I,1,0]
                    Qlk[I,0,0] = 0
                    Qlk[I,0,0] = 0    
            else:
                distance = abs(gauss_intercepts[I]-R[I])
                if distance>M_param*threshold:
                    Qlk[I,1,0] = 0
                    Qlk[I,0,1] = 0
                    Qlk[I,0,0] = 0
                    Qlk[I,1,1] = 0
                else:
                    Qlk[I,1,0] =  1/(sigma[I])*(R[I]-gauss_intercepts[I])
                    Qlk[I,0,1] =  Qlk[I,1,0]
                    Qlk[I,0,0] = 0
                    Qlk[I,1,1] = 0
                   #Qlk[I,0,0] = 0            



    elif ctmqc_env['QM_method']=='Grp_CTMQC_DI':
        bundles = create_bundles(R, threshold = np.sqrt(2*ctmqc_env['sigma'][0])) 

        denom_plus = 0
        denom_minus = 0
        numer_plus = 0
        numer_minus = 0


        for G, group in enumerate(bundles):
            # Perform operations on each group

            if len(group)==1:
               #The traj is independent, so should collapse to a pure state
               idx = group[0]
               Qlk[idx,1,0] = 0
               Qlk[idx,0,1] = 0
               Qlk[idx,0,0] = 0
               Qlk[idx,1,1] = 0
               
               instant_collapse(idx, ctmqc_env)






            else:
               #Trajs are locally coupled so perform QM calculation
 

               for J in group:
                  #J and I indices refer to original indexing (we have just grouped them)
                  #Create DI's  
                  if (f[I,0] - f[I, 1])>0:
                      denom_plus += (f[I,0] - f[I, 1])*abs(C[I,1]*C[I,0])**2
                      numer_plus += 1/(sigma[I])*R[I]*(f[I,0] - f[I, 1])*abs(C[I,1]*C[I,0])**2
                  elif (f[I,0] - f[I, 1])<0:
                      denom_minus += (f[I,0] - f[I, 1])*abs(C[I,1]*C[I,0])**2
                      numer_minus += 1/(sigma[I])*R[I]*(f[I,0] - f[I, 1])*abs(C[I,1]*C[I,0])**2



               for I in group:
                   if (f[I,0] - f[I, 1])>0 and denom_plus>0:
                       #Qlk[I,1,0] = 1/(sigma[I])*(R[I]) - numer_plus[I]/denom_plus[I]
                       Qlk[I,1,0] = 1/(sigma[I])*(R[I]) - numer_plus/denom_plus
                       #Qlk[I,1,0] = beta[I]*(R[I]) - numer_plus/denom_plus
                       Qlk[I,0,1] = Qlk[I,1,0]
                       Qlk[I,0,0] = 0
                       Qlk[I,1,1] = 0
                   elif (f[I,0] - f[I, 1])<0 and abs(denom_minus)>0:
                       #Qlk[I,1,0] = 1/(sigma[I])*(R[I]) - numer_minus[I]/denom_minus[I]
                       #beta[I]*(R[I]) - numer_minus/denom_minus
                       Qlk[I,1,0] = 1/(sigma[I])*(R[I]) - numer_minus/denom_minus
                       Qlk[I,0,1] = Qlk[I,1,0]
                       Qlk[I,0,0] = 0
                       Qlk[I,1,1] = 0
                   else:
                       Qlk[I,1,0] = 0
                       Qlk[I,0,1] = 0
                       Qlk[I,0,0] = 0
                       Qlk[I,1,1] = 0







    elif ctmqc_env['QM_method']=='Gossel_QM':
         #Gossel 2018 calculation, but no spurious population transfer condition. This
         #is because we clearly have more than one intercept term that needs to be defined.
         #We should at least qualitatively get the right profile this way
         calc_Gossel_sigma_2(ctmqc_env)

         sigma = ctmqc_env['sigma']
         numer_1 = np.zeros(np.size(R))
         numer_2 = np.zeros(np.size(R))
         denom = np.zeros(np.size(R))




         coeff = 1 / (np.sqrt(2 * np.pi) * sigma)
         
         # Precompute pairwise differences and Gaussian terms
         diff = R[:, np.newaxis] - R[np.newaxis, :]  # Pairwise differences, shape (nrep, nrep)
         gaussian = coeff[np.newaxis, :] * np.exp(-(diff**2) / (2 * sigma[np.newaxis, :]**2))  # Gaussian terms, shape (nrep, nrep)
         
         # Compute numerators and denominator
         numer_1 = np.sum(gaussian / sigma**2, axis=1)
         numer_2 = np.sum((R[np.newaxis, :] * gaussian) / sigma**2, axis=1)
         denom = np.sum(gaussian, axis=1)
         

         # Calculate Qlk
         Qlk[:, 1, 0] = 0.5 * R * numer_1 / denom - 0.5 * numer_2 / denom
         Qlk[:, 0, 1] = Qlk[:, 1, 0]
         Qlk[:, 0, 0] = 0
         Qlk[:, 1, 1] = 0


    elif ctmqc_env['QM_method'] == "random_QM":
         Qlk[:,1,0] = np.random.normal(0, 1, size = ctmqc_env['nrep'])*0.8
         Qlk[:,0,1] = Qlk[:,1,0]
         Qlk[:,0,0] = 0
         Qlk[:,1,1] = 0 


    elif ctmqc_env["QM_method"] == "thermal":
         #If I naively try to compute a quantum momentum from the equilibrium density matrix, this is what I get. 
         beta = ctmqc_env["beta"]
         F_ad = np.array([calc_ad_frc(R_rep, ctmqc_env) for R_rep in R])
         E = ctmqc_env["E"]

         QM = -1/2*np.sum(beta*F_ad*np.exp(-beta*E), axis = 1)/np.sum(np.exp(-beta*E), axis = 1)
         #print(QM)
         #raise SystemExit
         Qlk[:,1,0] = QM
         Qlk[:,0,1] = Qlk[:,1,0]
         Qlk[:,0,0] = 0
         Qlk[:,1,1] = 0

###  BSH edit
    elif ctmqc_env['QM_method'] == 'DF_SPH':
        # === Density-functional conservative mode ===
        F_df, U_df = df_sph_force_and_energy_1d(ctmqc_env, A=1.0, gamma=2.0)
        ctmqc_env['F_extra'] = F_df          # store the additional conservative force
        ctmqc_env['U_density'] = U_df        # store the scalar energy functional
        # Qlk itself unused (zero) to disable non-conservative CT force
        Qlk = np.zeros((ctmqc_env['nrep'], ctmqc_env['nstate'], ctmqc_env['nstate']))


          
    Qlk /=ctmqc_env['mass']
    return Qlk
        
def Analytical_QM(ctmqc_env, R):
    """
    R must be an array with dimensions of the number of replicas.
    """
    sigma = ctmqc_env['sigma'][0]
    pos = ctmqc_env['pos']
    nuclear_density = np.zeros(len(R))
    QM = np.zeros(len(R))
    for i in range(len(R)):
        nuclear_density += np.exp(-(R-pos[i])**2/sigma)
    
    for i in range(len(R)):
        if all(nuclear_density>0):
            QM[i] = np.gradient(nuclear_density)[i]/(2*nuclear_density[i])
        else: 
            QM[i] = 0
    return QM

def GWP_with_correction_Qlk(ctmqc_env):
    """
    Will calculate Qlk such that we subtract a term which prevents spurious population transfer.
    """
    sigma = ctmqc_env['sigma'][0]
    epsilon = 0
    threshold = epsilon/ctmqc_env['nrep']
    #f = ctmqc_env['adMom']
    #C = ctmqc_env['C']
    R = ctmqc_env['pos']
    f = ctmqc_env['adMom']
    C = ctmqc_env['C']
    Qlk = np.zeros((ctmqc_env['nrep'], ctmqc_env['nstate'], ctmqc_env['nstate']))
    denominator = []
    numerator = []
    average_pos = np.mean(R)
    kurtosis = []
    variance = []
    
    for i in range(len(R)):
        denominator.append((1/3*R[i]-5/3*average_pos)*(f[i,1]-f[i,0])*abs(C[i,1]*C[i,0])**2)
    
    spurious_correction_numerator = 0
    denom_for_threshold = 0
    threshold_2 = 1e-2
    denominator_val = np.mean(denominator)
    for I in range(ctmqc_env['nrep']):
            Qlk[I, 0, 1] = 1/sigma*(R[I]-np.mean(R))
            Qlk[I, 1, 0] = Qlk[I, 0, 1]
            Qlk[I, 0, 0] = 0
            Qlk[I, 1, 1] = 0
    Qlk = Qlk/ctmqc_env['mass']
    return Qlk



def DSH_Qlk(ctmqc_env):
    """
    Will calculate Qlk such that we subtract a term which prevents spurious population transfer.
    """
    sigma = ctmqc_env['sigma'][0]
    epsilon = 0
    threshold = epsilon/ctmqc_env['nrep']
    #f = ctmqc_env['adMom']
    #C = ctmqc_env['C']
    R = ctmqc_env['pos']
    f = ctmqc_env['adMom']
    C = ctmqc_env['C']
    Qlk = np.zeros((ctmqc_env['nrep'], ctmqc_env['nstate'], ctmqc_env['nstate']))

    
    for I in range(len(R)):
        Qlk[I, 0, 1] = 1/sigma*(R[I]-np.mean(R))
        Qlk[I, 1, 0] = Qlk[I, 0, 1]
        Qlk[I, 0, 0] = 0
        Qlk[I, 1, 1] = 0           
    Qlk = Qlk/ctmqc_env['mass']
    return Qlk


def create_bundles(arr, threshold):
    """
    Will group trajectories into bundles of trajectories 
    """
    sorted_indices = np.argsort(arr)  # Sort indices based on the values in arr
    sorted_arr = arr[sorted_indices]  # Sort the array

    groups = [[sorted_indices[0]]]  # Initialize the first group with the first index

    for idx in sorted_indices[1:]:
        if arr[idx] - arr[groups[-1][-1]] <= threshold:
            groups[-1].append(idx)  # Add index to the current group
        else:
            groups.append([idx])  # Start a new group

    return groups


def instant_collapse(idx, ctmqc_env):
    """
    For the group CTMQC method, I will instantly collapse any isolated trajectories, subject to energy
    conservation. This means their velocity must also be rescaled. 
    """
    mass = ctmqc_env['mass']
    E = ctmqc_env['E'][idx]
    kinetic_energy = 1/2*mass*ctmqc_env['vel'][idx]**2 
    Pot_avg = abs(ctmqc_env['C'][idx,1])**2 * E[1] + abs(ctmqc_env['C'][idx,0])**2 * E[0]
    E_tot = kinetic_energy + Pot_avg
    energy_gap = abs(E[1] - Pot_avg)
    #energy_gap = abs(E[1]-E[0])

    kinetic_check_passed = (kinetic_energy>energy_gap)

    if abs(ctmqc_env['C'][idx,1])**2<=0.5:
       #You are below equator so round down and rescale velocity
       ctmqc_env['C'][idx,0] = 1.0
       ctmqc_env['C'][idx,1] = 0.0
       ctmqc_env['C_tm'][idx,0] = 1.0
       ctmqc_env['C_tm'][idx,1] = 0.0


       #E_tot = kinetic_energy + E[0]
       ctmqc_env['vel'][idx] = np.sign(ctmqc_env['vel'][idx])*np.sqrt(2*abs(E_tot-E[0])/mass)
       ctmqc_env['vel_tm'][idx] = ctmqc_env['vel_tm'][idx]


    elif kinetic_check_passed:
       #You are above equator and you have enough energy to round up,
       #so round up and rescale velocity
       ctmqc_env['C'][idx,0] = 0.0
       ctmqc_env['C'][idx,1] = 1.0
       ctmqc_env['C_tm'][idx,0] = 0.0
       ctmqc_env['C_tm'][idx,1] = 1.0


       #E_tot = kinetic_energy + E[1]
       ctmqc_env['vel'][idx] = np.sign(ctmqc_env['vel'][idx])*np.sqrt(2*abs(E_tot-E[1])/mass) 
       ctmqc_env['vel_tm'][idx] = ctmqc_env['vel'][idx]

    else:
       #You are above the equator but do not have enough energy so the hop is rejected, and velocity is rescaled 
       # and reversed
       print("frustrated hop!")
       ctmqc_env['C'][idx,0] = 1.0
       ctmqc_env['C'][idx,1] = 0.0
       ctmqc_env['C_tm'][idx,0] = 1.0
       ctmqc_env['C_tm'][idx,1] = 0.0

       #E_tot = kinetic_energy + E[1]
       ctmqc_env['vel'][idx] = -np.sign(ctmqc_env['vel'][idx])*np.sqrt(2*abs(E_tot-E[0])/mass)
       ctmqc_env['vel_tm'][idx] = ctmqc_env['vel'][idx]

#### BSH edit

def Qlk_from_density_ratio(ctmqc_env):
    """
    Intensive Qlk from KDE: Q_{01,i} = -0.5 * grad_R ln rho(R)|_{R_i}.
    Assumes 1D positions.
    """
    R   = ctmqc_env['pos']            # (nrep,)
    sig = np.asarray(ctmqc_env['sigma'], dtype=float)  # (nrep,) or scalar
    if sig.ndim != 1:
        # if sigma is stored per-replica or per-state, pick a scalar/median
        sig = np.median(sig) if sig.size else 1.0
    sigma = float(sig) if np.isscalar(sig) else float(np.median(sig))
    sigma = max(sigma, 1e-6)  # avoid zero

    nrep  = ctmqc_env['nrep']
    dR    = R[:, None] - R[None, :]                  # (nrep, nrep)
    w     = np.exp(-0.5 * (dR**2) / (sigma**2))      # (nrep, nrep)
    np.fill_diagonal(w, 0.0)                         # leave-one-out

    # numerator and denominator (intensive ratio)
    num = np.sum(w * (dR / (sigma**2)), axis=1)      # (nrep,)
    den = np.sum(w, axis=1) + 1e-14                  # (nrep,)
    g   = num / den                                  # grad ln rho at R_i

    # Map to Qlk (2-state, symmetric off-diagonal), divide by mass as elsewhere
    Qlk = np.zeros((nrep, ctmqc_env['nstate'], ctmqc_env['nstate']))
    Q = -0.5 * g
    Qlk[:, 0, 1] = Q
    Qlk[:, 1, 0] = Q
    Qlk /= float(ctmqc_env['mass'])
    return Qlk

# ==============================================================
# === Density-functional conservative force (SPH-style) ========
# ==============================================================

def df_sph_density_and_grad_1d(ctmqc_env):
    """Return ρ_i and ∂ρ/∂x|_i using same Gaussian kernel and sigmas as your KDE."""
    R    = ctmqc_env['pos']              # (nrep,)
    sig  = np.asarray(ctmqc_env['sigma'], float)
    if sig.ndim: sigma = float(np.median(sig))
    else:        sigma = float(sig)
    sigma = max(sigma, 1e-6)

    dR   = R[:,None] - R[None,:]
    W    = np.exp(-0.5*(dR**2)/sigma**2)     # Gaussian kernel (no prefactor)
    np.fill_diagonal(W, 0.0)                 # leave-one-out → intensive

    rho  = np.sum(W, axis=1) + 1e-14
    drho = -np.sum((dR/(sigma**2)) * W, axis=1)
    return rho, drho, W, dR, sigma


# def df_sph_force_and_energy_1d(ctmqc_env, A=1.0, gamma=2.0):
#     """
#     Conservative DF force (SPH-style) and matching U[ρ].
#     P(ρ) = A ρ^γ,  u(ρ)=A ρ^γ/(γ-1),
#     F_i = -Σ_j (P_i/ρ_i^2 + P_j/ρ_j^2) ∂W_ij/∂x_i.
#     """
#     R = ctmqc_env['pos']
#     rho, drho, W, dR, sigma = df_sph_density_and_grad_1d(ctmqc_env)
#     P  = A * rho**gamma
#     u  = A * rho**gamma / (gamma - 1.0)
#     dWij_dx = -(dR/(sigma**2)) * W

#     coeff = (P[:,None]/(rho[:,None]**2 + 1e-14) + P[None,:]/(rho[None,:]**2 + 1e-14))
#     F_df = -np.sum(coeff * dWij_dx, axis=1)        # conservative pairwise sum
#     # right after computing F_df
#     F_df = np.asarray(F_df, float)
#     F_df -= F_df.mean()          # remove net translation
#     U_df = float(np.sum(u))                        # scalar DF energy
#     return F_df, U_df

import numpy as np

def df_sph_force_and_energy_1d(env, A=1.0, gamma=2.0):
    R = np.asarray(env['pos'], float)                 # (nrep,)
    sigma = np.asarray(env['sigma'], float)           # (nrep,)

    # bandwidth floor/cap so nothing goes singular
    sig_med   = float(np.median(sigma)) if sigma.size else 1.0
    sig_floor = max(0.5, 0.25*sig_med)
    sig_cap   = 4.0*sig_med
    sigma_eff = np.clip(sigma, sig_floor, sig_cap)

    # pairwise distances + Gaussian kernel
    dR = R[:, None] - R[None, :]
    sigj = sigma_eff[None, :]
    W    = np.exp(-(dR**2) / (2.0 * sigj**2)) / (np.sqrt(2.0*np.pi) * sigj)   # (i,j)
    dWdx = -(dR / (sigj**2)) * W                                              # ∂W_ij/∂x_i

    # compact support and no self-terms (symmetric)
    rc   = 3.0 * sig_med
    mask = (np.abs(dR) < rc)
    np.fill_diagonal(mask, False)
    W    = np.where(mask, W,   0.0)
    dWdx = np.where(mask, dWdx, 0.0)

    # density and pressure
    rho = W.sum(axis=1)                                # ρ_i = Σ_j W_ij
    P   = A * rho**gamma                               # P(ρ) = A ρ^γ
    u = (A / (gamma - 1.0)) * rho**(gamma - 1.0)


    # SPH symmetric pressure force (conservative)
    denom_i = (rho**2 + 1e-14)
    denom_j = (rho[None, :]**2 + 1e-14)
    coeff   = (P[:, None]/denom_i[:, None]) + (P[None, :]/denom_j)
    F_df    = -np.sum(coeff * dWdx, axis=1)           # (nrep,)  <-- **no mean subtraction**

    #U_df = float(np.sum(u))                            # scalar energy, consistent with force
    U_df = float(np.sum(u) / len(u))
    return F_df, U_df

def hh_project_conservative_1d(R, F, *, h=None, alpha=1e-8):
    """
    Project a sampled 1D force F(R_i) to the closest conservative field
    of the form F_cons(R_i) = -d/dR Phi(R)|_{R=R_i}, with
    Phi(R) = sum_j a_j K(R-R_j), K Gaussian with bandwidth h.
    """
    R = np.asarray(R, float).ravel()
    F = np.asarray(F, float).ravel()
    n = R.size
    if n == 0:
        return F.copy(), np.zeros_like(F), np.zeros(0)

    # choose bandwidth
    if h is None:
        # robust default: median nearest-neighbour distance
        d = np.sort(np.abs(R[:, None] - R[None, :]) + np.eye(n)*1e9, axis=1)[:, 0]
        h = np.median(d) if np.isfinite(np.median(d)) and np.median(d) > 0 else 1.0

    # Gaussian kernel and its derivative
    # K(x) = exp(-x^2/(2h^2)),  K'(x) = -(x/h^2) K(x)
    dR = R[:, None] - R[None, :]
    K  = np.exp(-0.5 * (dR / h)**2)
    Kp = -(dR / (h**2)) * K

    # We want F_cons = B a, where B = -K'(R_i - R_j) = + (dR/h^2) K
    B = -Kp  # shape (n, n)
    # Solve min ||B a - F||^2 + alpha ||a||^2  => (B^T B + αI) a = B^T F
    BTB = B.T @ B
    rhs = B.T @ F
    if alpha > 0:
        BTB.flat[:: n+1] += alpha  # add α to the diagonal
    a = np.linalg.solve(BTB, rhs)

    F_cons = B @ a
    F_sol  = F - F_cons
    return F_cons, F_sol, a

def hh_potential_from_force(R, F_cons):
    """
    Reconstruct scalar potential phi (⟨phi⟩=0) from a 1D conservative force F_cons.
    """
    R = np.asarray(R, float).ravel()
    F = np.asarray(F_cons, float).ravel()
    idx = np.argsort(R)
    Rs, Fs = R[idx], F[idx]

    phi_s = np.zeros_like(Rs)
    for k in range(1, len(Rs)):
        dR = Rs[k] - Rs[k-1]
        phi_s[k] = phi_s[k-1] - 0.5 * (Fs[k] + Fs[k-1]) * dR  # dphi = -F·dR

    phi = np.zeros_like(phi_s)
    phi[idx] = phi_s
    return phi - np.mean(phi)

# ==== CTMQC-DF (PoU + pairwise work) =========================================
import numpy as _np

def _cubic_spline_W_1d(r, h):
    """
    Monaghan cubic-spline kernel in 1D and its gradient wrt R_i (scalar).
    Inputs:
        r : |R_i - R_j|  (array, >=0)
        h : support radius (scalar > 0)
    Returns:
        W    : W_ij
        dWdr : dW/dr (>=0); NOTE: grad wrt R_i = dWdr * (R_i - R_j)/r
    """
    q = _np.asarray(r, dtype=float) / float(h)
    W = _np.zeros_like(q)
    dWdq = _np.zeros_like(q)

    # Normalization (Monaghan) in 1D: alpha = 2/3
    alpha = 2.0/3.0

    m1 = (q >= 0.0) & (q < 1.0)
    m2 = (q >= 1.0) & (q < 2.0)

    # W(q)
    W[m1] = alpha * (1 - 1.5*q[m1]**2 + 0.75*q[m1]**3)
    W[m2] = alpha * (0.25 * (2 - q[m2])**3)

    # dW/dq
    dWdq[m1] = alpha * (-3.0*q[m1] + 2.25*q[m1]**2)
    dWdq[m2] = alpha * (-0.75 * (2 - q[m2])**2)

    # scale by h
    W    = W / float(h)
    dWdr = dWdq / (float(h)**2)  # chain rule: dW/dr = (1/h) * dW/dq * (1/h) = dWdq / h^2
    return W, dWdr


def _sph_density_grad_1d(R, h, p=None):
    """
    Unnormalized SPH density and its gradient at each particle/replica i.
    Intensive because global scaling of p cancels in ∇lnρ.
    Inputs:
        R : (nrep,) positions
        h : scalar kernel radius
        p : (nrep,) nonnegative weights (defaults to uniform 1)
    Returns:
        rho   : (nrep,)   rho_i = sum_j p_j W_ij
        grho  : (nrep,)   ∂ρ/∂R_i = sum_j p_j ∂W_ij/∂R_i
        W     : (nrep,nrep)   W_ij
        gWij  : (nrep,nrep)   grad wrt R_i : ∂W_ij/∂R_i  (note: ∂W_ji/∂R_j = -gWij.T)
    """
    R = _np.asarray(R, float).ravel()
    n = R.size
    if p is None: p = _np.ones(n, float)
    p = _np.asarray(p, float).ravel()

    dR  = R[:, None] - R[None, :]           # (n,n)
    r   = _np.abs(dR)                       # |R_i - R_j|
    W, dWdr = _cubic_spline_W_1d(r, h)      # (n,n), (n,n)

    # grad wrt R_i is ± dW/dr * unit_vector; in 1D scalar sign = sign(R_i - R_j)
    with _np.errstate(divide='ignore', invalid='ignore'):
        sign = _np.where(r > 0.0, dR / r, 0.0)   # (n,n)
    gWij = dWdr * sign                            # (n,n) gradient wrt R_i

    rho  = (W * p[None, :]).sum(axis=1)          # sum_j p_j W_ij
    grho = (gWij * p[None, :]).sum(axis=1)       # sum_j p_j ∂W_ij/∂R_i
    return rho, grho, W, gWij


def df_pou_force_and_energy_1d(ctmqc_env, h=None, use_energy_driver=True):
    """
    Partition-of-Unity (SPH) gradient for 'quantum momentum' surrogate and
    pairwise antisymmetric CT force. Returns a CONSERVATIVE internal work
    ledger by updating a scalar U_density that balances nuclear power.

    Inputs:
        ctmqc_env   : your big dict (must contain pos, vel, mass, E, adPops)
        h           : kernel radius (float). If None, use median(sigma)
        use_energy_driver : if True, update ctmqc_env['U_density_tm'->'U_density']

    Returns:
        F_df : (nrep,)   pairwise-antisymmetric density-functional force
        U_df : scalar    cumulative “DF potential” (for energy closure) if use_energy_driver
    """
    R   = _np.asarray(ctmqc_env['pos'], float).ravel()       # (nrep,)
    V   = _np.asarray(ctmqc_env['vel'], float).ravel()       # (nrep,)
    M   = float(_np.asarray(ctmqc_env['mass']).ravel()[0])
    E   = _np.asarray(ctmqc_env['E'], float)                 # (nrep, nstate)
    w   = _np.asarray(ctmqc_env['adPops'], float)            # (nrep, nstate)
    nrep = R.size

    # bandwidth (default = median sigma)
    if h is None:
        sigma = _np.asarray(ctmqc_env.get('sigma', 1.0), float).ravel()
        h = float(_np.median(sigma[sigma > 0])) if _np.any(sigma > 0) else 1.0
    h = max(h, 1e-8)

    # 1) SPH density gradient → q_i = ∇ ln ρ_i
    p = _np.ones(nrep, float)  # uniform particle weights
    rho, grho, W, gWij = _sph_density_grad_1d(R, h, p=p)
    rho = _np.where(rho > 1e-14, rho, 1e-14)
    q = grho / rho                       # (nrep,)

    # 2) Local energy-variance scale  ΔE_i  (non-zero, intensive)
    Ebar = (w * E).sum(axis=1)           # (nrep,)
    dE   = E - Ebar[:, None]             # (nrep, nstate)
    DeltaE = (w * (dE**2)).sum(axis=1)   # (nrep,)

    # 3) Antisymmetric pairwise force that reproduces F_i = -ΔE_i * q_i
    #    Write F_i = - (ΔE_i / rho_i) * sum_j p_j * gW_ij
    #    Split into pairs with action-reaction symmetry:
    #       F_ij = -0.5 * [ (p_j ΔE_i / rho_i) gW_ij  - (p_i ΔE_j / rho_j) gW_ji ]
    #    In 1D, gW_ji = - gW_ij  (grad wrt R_j)
    a_i = (DeltaE / rho)                 # (nrep,)
    A   = (p[None, :] * a_i[:, None])    # (nrep,nrep) = p_j * ΔE_i / rho_i
    # grad wrt R_i:
    F_pair = -0.5 * (A * gWij - A.T * (-gWij))   # (nrep,nrep)
    F_df = F_pair.sum(axis=1)                    # sum over j

    # 4) Conservative energy closure (optional)
    if use_energy_driver:
        dt = float(ctmqc_env['dt'])
        Pnuc = _np.dot(F_df, V)                 # instantaneous nuclear power (scalar)
        U_prev = float(ctmqc_env.get('U_density_tm', 0.0))
        U_now  = U_prev - Pnuc * dt             # dU = - sum_i F_i·v_i dt
        ctmqc_env['U_density_tm'] = U_now       # store back for next step
        return F_df, U_now
    else:
        return F_df, float(ctmqc_env.get('U_density_tm', 0.0))

def df_pou_ct_force_and_power_1d(ctmqc_env, h=None):
    """
    Full CT replacement: returns F_ct (to be used as F_qm) and power P_i=-F_ct·v_i.
    """
    # reuse the guts from df_pou_force_and_energy_1d but DO NOT touch U_density here
    R   = np.asarray(ctmqc_env['pos'], float).ravel()
    V   = np.asarray(ctmqc_env['vel'], float).ravel()
    if h is None:
        sigma = np.asarray(ctmqc_env.get('sigma', 1.0), float).ravel()
        h = (float(np.median(sigma[sigma > 0])) if np.any(sigma > 0) else 1.0)
    h = max(float(h), 1e-8)

    # PoU pieces
    nrep = R.size
    p = np.ones(nrep, float)
    rho, grho, W, gWij = _sph_density_grad_1d(R, h, p=p)
    rho = np.where(rho > 1e-14, rho, 1e-14)
    q = grho / rho

    E = np.asarray(ctmqc_env['E'], float)           # (nrep, 2)
    w = np.asarray(ctmqc_env['adPops'], float)      # (nrep, 2)
    Ebar = (w * E).sum(axis=1)
    dE   = E - Ebar[:, None]
    DeltaE = (w * (dE**2)).sum(axis=1)              # (nrep,)

    a_i = (DeltaE / rho)                            # (nrep,)
    A   = (p[None, :] * a_i[:, None])               # (nrep,nrep)
    F_pair = -0.5 * (A * gWij - A.T * (-gWij))      # antisymmetric
    F_ct = F_pair.sum(axis=1)                       # (nrep,)
    P_i  = - F_ct * V                               # (nrep,)
    return F_ct, P_i

# ==== end CTMQC-DF ============================================================



