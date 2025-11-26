from __future__ import print_function

import numpy as np

# ---------------------------------------------------------------------------
# Nuclear propogation utilities script for the Blumberger Group CTMQC - v1
# Contributors: M. Ellis, A. Dines, B.S. Humphries, P(CN). Ng
# Date last edited: 25.11.25, by BSH
# ---------------------------------------------------------------------------

def calc_ehren_adiab_force(irep, adFrc, adPops, ctmqc_env):
    """
    Calculate the ehrenfest force in the adiabatic basis
    """
    nstate = ctmqc_env["nstate"]
    E = ctmqc_env["E"][irep]
    NACV = ctmqc_env["NACV"][irep]

    # Population Weighted Sum
    F = np.sum(adPops * adFrc)

    # NACV bit
    for k in range(nstate):
        for l in range(k):
            if l == k:
                continue
            Cl = np.conjugate(ctmqc_env["C"][irep, l])
            Ck = ctmqc_env["C"][irep, k]
            Clk = Cl * Ck
            Ekl = E[k] - E[l]
            F -= 2 * (Clk * Ekl * NACV[l, k]).real
    return F


def calc_QM_force(C, QM, f, ctmqc_env):
    """
    Calculate the force due to the quantum momentum term for 1 replica and
    1 atom.

    NB: Doesn't work for multiple atoms at the moment!
    """
    F = 0.0
    for l in range(ctmqc_env["nstate"]):
        for k in range(ctmqc_env["nstate"]):
            if l == k:
                continue
            F += f[l] * (f[k] - f[l]) * C[k] * C[l]

    F *= -2 * QM
    # new contribution below.
    # F -= QM/(ctmqc_env['mass']*ctmqc_env['sigma'][0])
    return F


def calc_full_QM_force(C, QM, f, NACV, ctmqc_env):
    """
    Systematically calculate the full quantum force expression, including
    the NACVs. We still neglect spatial gradients of populations and
    second-order NACs.
    """
    F = 0.0

    A = (
        abs(C[0]) ** 2 * f[0]
        + abs(C[1]) ** 2 * f[1]
        + 2 * np.imag(np.conjugate(C[0]) * C[1]) * NACV[0, 1]
    )
    Re_term = (
        f[0] ** 2 * abs(C[0]) ** 2
        + f[1] ** 2 * abs(C[1]) ** 2
        + 2 * (f[0] + f[1]) * np.imag(np.conjugate(C[0]) * C[1]) * NACV[0, 1]
    )

    F_kernel = A**2 - Re_term

    F = -2 * QM * F_kernel

    return np.real(F)


def calc_QM_force_update(C, QM, f, QP, Gamma, ctmqc_env):
    """
    Calculate the force due to the quantum momentum term for 1 replica and
    1 atom.

    NB: Doesn't work for multiple atoms at the moment!
    """
    F = 0.0
    quantum_force = 0.0
    for l in range(ctmqc_env["nstate"]):
        for k in range(ctmqc_env["nstate"]):
            if l == k:
                continue
            F -= QM[l, k] * f[l] * (f[k] - f[l] + QP[l, k]) * C[k] * C[l]
        # quantum_force += Gamma[l]*QM[l]
    F += quantum_force
    # F *= -2 * QM
    # new contribution below.
    # F -= QM/(ctmqc_env['mass']*ctmqc_env['sigma'][0])
    return F


def calc_QM_force_DSH(C, QM, f, ctmqc_env):
    """
    Calculate the force due to the quantum momentum term for 1 replica and
    1 atom.

    NB: Doesn't work for multiple atoms at the moment!
    """
    F = 0.0
    for l in range(ctmqc_env["nstate"]):
        for k in range(ctmqc_env["nstate"]):
            if l == k:
                continue
            F += f[l] * (f[k] - f[l]) * C[k] * C[l]

    F *= -2 * QM
    # new contribution below.
    # F -= QM/(ctmqc_env['mass']*ctmqc_env['sigma'][0])
    return F


def calc_Langevin_force(vel, gamma, beta, delta_t):
    """
    If Langevin dynamics is active, we calculate the friction and random
    force contributions here.
    """
    F = 0.0

    F_fric = -gamma * vel

    # F_rand = np.random.normal(0, np.sqrt(2*gamma*(1/beta)))
    F_rand = np.random.normal(0, 1) * np.sqrt(
        2 * gamma * (1 / beta) * 1 / delta_t
    )
    # the delta function is proportional to 1/delta_t

    F = F_fric + F_rand

    return F


def calc_CTMQCSH_force(irep, adFrc, adPops, ctmqc_env, alpha=100):
    """
    Implements a prelimit version of the CTMQC-SH force (so that we do not
    need to directly perform velocity rescaling and frustrated hops).
    
    BSH NB: Contains a number of unused objects which are left as legacy elements
    """
    S_z = adPops[1] - adPops[0]
    # S_z = adPops[0]-np.mean(abs(ctmqc_env['C'][:,0]**2))
    C_tm = ctmqc_env["C_tm"] if "C_tm" in ctmqc_env else ctmqc_env["C"]
    S_z_t = abs(C_tm[irep, 1]) ** 2 - abs(C_tm[irep, 0]) ** 2
    # S_z_t = abs(C_tm[irep,0])**2-np.mean(abs(C_tm[:,0])**2)
    NACV = ctmqc_env["NACV"][irep]
    C_1_star = np.conjugate(ctmqc_env["C"][irep, 1])
    C_0 = ctmqc_env["C"][irep, 0]
    rho_10 = C_1_star * C_0
    E = ctmqc_env["E"][irep]
    Q10 = ctmqc_env["Qlk"][irep, 1, 0]
    delta_f10 = ctmqc_env["adMom"][irep, 1] - ctmqc_env["adMom"][irep, 0]
    mass = ctmqc_env["mass"]

    ## Component of frc added by other portions based on AD edits. 
    # F = 1/2*(np.sum(adFrc)) + 1/2*np.tanh(alpha*S_z)*(adFrc[1]-adFrc[0]) \
    #     + (4*alpha/np.sqrt(np.pi))*np.exp(-alpha**2*S_z**2) \
    #       * NACV[1,0]*np.real(rho_10)*(E[1]-E[0])

    SH_energy = (
        1 / 2 * mass * abs(ctmqc_env["vel"][irep]) ** 2
        + 1 / 2 * (E[1] + E[0])
        + 1 / 2 * np.sign(S_z) * (E[1] - E[0])
    )

    # if irep == 0:
    #     print(SH_energy)

    # First calculate the force naively from SH
    F = 1 / 2 * (np.sum(adFrc)) + 1 / 2 * np.sign(S_z) * (adFrc[1] - adFrc[0])
    hop_attempt = False
    # frustrated_hop_condition = ((1/2*2000*abs(ctmqc_env['vel'][irep])**2)
    #                             > abs(E[1]+E[0]) and ...)
    # Now check if a hop is being attempted and replace force if necessary
    if np.sign(S_z) != np.sign(S_z_t):
        hop_attempt = True
        # Check the kinetic energy is larger than the energy gap
        kinetic_check_passed = (
            1 / 2 * mass * abs(ctmqc_env["vel"][irep]) ** 2
        ) > abs(E[0] - E[1])

    if hop_attempt:
        if kinetic_check_passed:
            # Accepted Hop, velocity rescaled
            ctmqc_env["vel"][irep] = np.sign(ctmqc_env["vel"][irep]) * np.sqrt(
                2
                * (
                    (1 / 2 * mass * abs(ctmqc_env["vel"][irep]) ** 2)
                    - np.sign(S_z) * abs(E[1] - E[0])
                )
                / mass
            )
            # We compute absolute value of the velocity, then match it to the
            # direction of motion it was previously in
        elif np.sign(S_z) < 0:
            ctmqc_env["vel"][irep] = np.sign(ctmqc_env["vel"][irep]) * np.sqrt(
                2
                * (
                    (1 / 2 * mass * abs(ctmqc_env["vel"][irep]) ** 2)
                    - np.sign(S_z) * abs(E[1] - E[0])
                )
                / mass
            )
        else:
            # frustrated hop, reverse velocity
            print("frustrated hop!", ctmqc_env["vel"][irep])
            ctmqc_env["vel"][irep] *= -1

            # if ctmqc_env['do_QM_C']:
            #     ctmqc_env['Qlk'][irep,1,0] *= -1
            #     ctmqc_env['Qlk'][irep,0,1] *= -1

            # print(ctmqc_env['vel'][irep])
            # Check that the trajectory is decohering towards the state we
            # got rejected to
            # if np.sign(S_z_t) != np.sign(Q10*delta_f10):
            #     ctmqc_env['adMom'] *= -1
            # Force taken opposite way now
            F = (
                1 / 2 * (np.sum(adFrc))
                - 1 / 2 * np.sign(S_z) * (adFrc[1] - adFrc[0])
            )
            
    return F.real
