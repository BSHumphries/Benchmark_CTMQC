from __future__ import print_function

import copy
import random
import time

import numpy as np

import benchmark_elec_prop
import benchmark_clustering as clust

# from scipy.interpolate import lagrange
# import scipy.integrate as integrate
# import random as rd

# ---------------------------------------------------------------------------
# QM utilities script for the Blumberger Group CTMQC - v1
# Contributors: M. Ellis, A. Dines, B.S. Humphries, P(CN). Ng
# Date last edited: 25.11.25, by BSH
# ---------------------------------------------------------------------------
# Basic adiabatic forces / momenta
# ---------------------------------------------------------------------------


def calc_ad_frc(pos, ctmqc_env):
    """
    Calculate adiabatic forces from each adiabatic state (the −\nabla E term).
    """
    dx = ctmqc_env["dx"]
    H_x = ctmqc_env["Hfunc"](pos)
    H_xp = ctmqc_env["Hfunc"](pos + dx)
    E_xp = np.linalg.eigh(H_xp)[0]
    E_x = np.linalg.eigh(H_x)[0]
    gradE = -np.array(E_xp - E_x) / dx
    return gradE


def calc_ad_frc_derivative(pos, ctmqc_env):
    """
    Finite-difference derivative of the adiabatic force.
    """
    dx = ctmqc_env["dx"]
    return (calc_ad_frc(pos + dx, ctmqc_env) - calc_ad_frc(pos, ctmqc_env)) / dx


def calc_ad_mom(ctmqc_env, irep, ad_frc=False):
    """
    Update adiabatic momentum (time-integrated adiabatic force) for replica irep.
    """
    if ad_frc is False:
        pos = ctmqc_env["pos"][irep]
        ad_frc = calc_ad_frc(pos, ctmqc_env)

    ad_mom = ctmqc_env["adMom"][irep]
    dt = ctmqc_env["dt"]

    tolerance = 0.001  # unused but left for compatibility
    reg_inverse = ctmqc_env["vel"][irep] / (
        ctmqc_env["vel"][irep] ** 2 + (0.005 * (5e-3)) ** 2
    )

    ad_mom += dt * ad_frc
    return ad_mom


def calc_ad_mom_EC(ctmqc_env, irep):
    """
    CTMQC-E corrected BO momentum for replica irep.
    """
    C = ctmqc_env["C"]
    denom_EC = ctmqc_env["mass"] * (ctmqc_env["vel"][irep]) ** 2
    I = irep

    if abs(C[I, 0]) ** 2 > 0.005 and abs(C[I, 1]) ** 2 > 0.005:
        if abs(denom_EC) > ctmqc_env["denom_thresh"]:
            ctmqc_env["adMom_EC"][I, 0] = (
                -ctmqc_env["E"][I, 0]
            ) * ctmqc_env["mass"] * ctmqc_env["vel"][I] / denom_EC
            ctmqc_env["adMom_EC"][I, 1] = (
                -ctmqc_env["E"][I, 1]
            ) * ctmqc_env["mass"] * ctmqc_env["vel"][I] / denom_EC
        else:
            ctmqc_env["adMom_EC"][I] = 0
            ctmqc_env["vel"][I] = ctmqc_env["vel"][I]
    else:
        ctmqc_env["adMom_EC"][I, 0] = 0
        ctmqc_env["adMom_EC"][I, 1] = 0
        ctmqc_env["adMom"][I, 0] = 0
        ctmqc_env["adMom"][I, 1] = 0

    ad_mom_EC = ctmqc_env["adMom_EC"]

    if ctmqc_env["rescale_vels"]:
        if (
            abs(denom_EC) < ctmqc_env["denom_thresh"]
            and abs(
                ctmqc_env["Qlk"][I, 1, 0]
                * (
                    (ctmqc_env["E"][I, 0] - ctmqc_env["E"][I, 1])
                    * ctmqc_env["mass"]
                    * ctmqc_env["vel"][I]
                    / denom_EC
                )
                * abs(ctmqc_env["C"][I, 1]) ** 2
                * abs(ctmqc_env["C"][I, 0]) ** 2
                * ctmqc_env["dt"]
            )
            > 2
        ):
            print(
                abs(
                    ctmqc_env["Qlk"][I, 1, 0]
                    * (
                        (ctmqc_env["E"][I, 0] - ctmqc_env["E"][I, 1])
                        * ctmqc_env["mass"]
                        * ctmqc_env["vel"][I]
                        / denom_EC
                    )
                    * abs(ctmqc_env["C"][I, 1]) ** 2
                    * abs(ctmqc_env["C"][I, 0]) ** 2
                    * ctmqc_env["dt"]
                )
            )
            ctmqc_env["vel"][I] = np.sign(ctmqc_env["vel"][I]) * np.sqrt(
                (
                    1
                    / 2
                    * ctmqc_env["mass"]
                    * ctmqc_env["vel"][I] ** 2
                    + abs(C[I, 0]) ** 2 * ctmqc_env["E"][I, 0]
                    + abs(C[I, 1]) ** 2 * ctmqc_env["E"][I, 1]
                    - ctmqc_env["E"][I, 0]
                )
                * 2
                / ctmqc_env["mass"]
            )
            ctmqc_env["C"][I, 0] = 1
            ctmqc_env["C"][I, 1] = 0
        elif abs(denom_EC) < ctmqc_env["denom_thresh"]:
            ctmqc_env["adMom_EC"][I, 0] = 0
            ctmqc_env["adMom_EC"][I, 1] = 0
            ctmqc_env["adMom"][I, 0] = 0
            ctmqc_env["adMom"][I, 1] = 0

    return ad_mom_EC


def calc_topological_phase(ctmqc_env, irep):
    """
    Simple accumulation of a 'topological_phase' term using energies.
    """
    dt = ctmqc_env["dt"]
    topological_phase = ctmqc_env["topological_phase"][irep]
    E = ctmqc_env["E"][irep]
    return topological_phase + dt * E


def calc_ad_mom_derivative(runData, irep):
    """
    Placeholder for gradient of adiabatic force along a trajectory (unused).
    """
    ad_mom = runData.all  # incomplete in original; left unchanged
    # Intentionally left as-is to preserve behaviour (no-op)
    return ad_mom


# ---------------------------------------------------------------------------
# Taylor extrapolation helpers (for Rlk)
# ---------------------------------------------------------------------------


def calc_rho_12_dot(runData, irep):
    """
    Calculate time derivative of coherence-like quantity |C_0|^2 |C_1|^2.
    """
    ctmqc_env = runData.ctmqc_env
    dt = ctmqc_env["dt"]

    # t − Δt coefficients
    C_previous = runData.allC[-2][irep]
    rho_12_previous = abs(C_previous[0]) ** 2 * abs(C_previous[1]) ** 2

    C_now = ctmqc_env["C"][irep]
    rho_12_now = abs(C_now[0]) ** 2 * abs(C_now[1]) ** 2

    rho_12_dot = (rho_12_now - rho_12_previous) / dt
    return rho_12_dot, rho_12_now


def calc_Taylor_coefficients(runData, l, k):
    """
    Calculate Taylor coefficients for the Taylor extrapolation of Rlk.
    """
    A_dot = 0
    A = 0
    B_dot = 0

    ctmqc_env = runData.ctmqc_env
    sgn = 1
    nrep = ctmqc_env["nrep"]

    for irep in range(nrep):
        v_i = ctmqc_env["vel"][irep]
        R_i = ctmqc_env["pos"][irep]
        rho_12_dot_i = calc_rho_12_dot(runData, irep)[0]
        rho_12_now = calc_rho_12_dot(runData, irep)[1]
        adfrc_il_adfrc_ik = sgn * (
            ctmqc_env["adFrc"][irep, 0] - ctmqc_env["adFrc"][irep, 1]
        )
        fil_fik = sgn * (ctmqc_env["adMom"][irep, 0] - ctmqc_env["adMom"][irep, 1])

        A_dot += 1 / nrep * (adfrc_il_adfrc_ik * rho_12_now - fil_fik * rho_12_dot_i)
        A -= 1 / nrep * (fil_fik * rho_12_now)
        B_dot += 1 / nrep * (
            v_i * fil_fik * rho_12_now
            - R_i * adfrc_il_adfrc_ik * rho_12_now
            + R_i * fil_fik * rho_12_dot_i
        )

    return A_dot / A, B_dot / A


# ---------------------------------------------------------------------------
# Smoothing of Rlk
# ---------------------------------------------------------------------------


def smoothingFunc(x, ctmqc_env):
    """
    Tanh smoothing between 'lastGoodPoint' and 'currGoodPoint' over nSmoothStep steps.
    """
    dt = ctmqc_env["dt"]
    pos = ctmqc_env["smoothInitT"]
    finalPos = pos + (dt * ctmqc_env["nSmoothStep"])
    midPoint = (finalPos + pos) / 2.0

    D = 0.5 * (ctmqc_env["currGoodPoint"] - ctmqc_env["lastGoodPoint"])
    W = ctmqc_env["nSmoothStep"] * dt * 0.3

    return ctmqc_env["lastGoodPoint"] + (np.tanh((x - midPoint) / W) + 1) * D


def do_Rlk_smoothing(effR, ctmqc_env):
    """
    Perform smoothing between Rlk and R0 intercepts when spiking is detected.
    """
    ctmqc_env["currGoodPoint"] = effR

    # start spiking
    if ctmqc_env["isSpiking"] != ctmqc_env["prevSpike"]:
        ctmqc_env["iSmoothStep"] = 1
        ctmqc_env["lastGoodPoint"] = np.mean(ctmqc_env["effR"], axis=2)
        ctmqc_env["smoothInitT"] = ctmqc_env["dt"] * (ctmqc_env["iter"] - 1)
        effR = smoothingFunc(ctmqc_env["t"], ctmqc_env)

    # end spiking
    elif ctmqc_env["iSmoothStep"] == ctmqc_env["nSmoothStep"]:
        ctmqc_env["iSmoothStep"] = -1

    # smoothing between boundaries
    elif 0 < ctmqc_env["iSmoothStep"] < ctmqc_env["nSmoothStep"]:
        effR = smoothingFunc(ctmqc_env["t"], ctmqc_env)
        ctmqc_env["iSmoothStep"] += 1

    return effR


def Lagrange_Extrapolation(arrayX, arrayY, x):
    """
    Lagrange polynomial extrapolation (or interpolation) at point x.
    """
    result = 0.0
    k = len(arrayY) - 1
    for j, yj in enumerate(arrayY):
        lj = 1.0
        for m in range(k + 1):
            if m == j:
                continue
            xm = arrayX[m]
            xj = arrayX[j]
            lj *= float(x - xm) / float(xj - xm)
        result += yj * lj
    return result


def Rlk_is_spiking(Rlk, runData):
    """
    Determine whether the Rlk intercept term is 'spiking' by comparing its time gradient.
    """
    ctmqc_env = runData.ctmqc_env
    if ctmqc_env["iter"] == 0 and not ctmqc_env["Rlk_smooth"]:
        return False

    Rlk = Rlk[0, 1]
    Rlk_tm = ctmqc_env["Rlk_tm"][0, 1]
    gradRlk = abs((Rlk - Rlk_tm) / ctmqc_env["dt"])
    denom = abs(ctmqc_env["RlkDenom"][0, 1])

    if (gradRlk > ctmqc_env["gradTol"] and denom < 0.1) or gradRlk > 100:
        return True
    return False


def get_goodR_RIO(ctmqc_env, reps_to_do):
    """
    'Good' intercept using RI0 (weighted by WIJ) as anchor for smoothing.
    """
    if ctmqc_env["do_sigma_calc"].lower() == "no":
        ctmqc_env["WIJ"] = calc_WIJ(ctmqc_env, reps_to_do)

    ctmqc_env["RI0"] = np.sum(ctmqc_env["WIJ"] * ctmqc_env["pos"], axis=1)

    goodR = np.zeros((ctmqc_env["nstate"], ctmqc_env["nstate"]))
    for l in range(ctmqc_env["nstate"]):
        for k in range(l):
            goodR[l, k] = np.mean(ctmqc_env["altR"])
            goodR[k, l] = goodR[l, k]
    return goodR


def get_goodR_extrapolation(runData, Rlk):
    """
    'Good' intercept using extrapolated Rlk as anchor for smoothing.
    """
    ctmqc_env = runData.ctmqc_env
    if ctmqc_env["isSpiking"]:
        ctmqc_env["extrapCount"] += 1
    else:
        ctmqc_env["extrapCount"] = 0

    order = ctmqc_env["polynomial_order"]
    backStep = int(10 // ctmqc_env["dt"])
    indS = ctmqc_env["iter"] - order + 1 - ctmqc_env["extrapCount"] - backStep
    indE = ctmqc_env["iter"] + 1 - ctmqc_env["extrapCount"] - backStep

    if ctmqc_env["iter"] < order:
        return False

    effR = Lagrange_Extrapolation(
        runData.allt[indS:indE], runData.allRlk[indS:indE], ctmqc_env["t"] + ctmqc_env["dt"]
    )
    return effR


def get_goodR_LGP(runData):
    """
    'Good' intercept using the last good Rlk (LGP) as anchor for smoothing.
    """
    ctmqc_env = runData.ctmqc_env
    if ctmqc_env["prevSpike"] != ctmqc_env["isSpiking"]:
        ctmqc_env["lgp"] = runData.allRlk[ctmqc_env["iter"] - 3]
    return ctmqc_env["lgp"]


def get_effective_R(runData, Rlk, reps_to_do):
    """
    Get effective intercept R (Rlk, RI0, extrapolated, etc.) including smoothing.
    """
    ctmqc_env = runData.ctmqc_env
    ctmqc_env["intercept_type"] = "Rlk"

    if ctmqc_env["Rlk_smooth"] == "":
        return Rlk

    ctmqc_env["isSpiking"] = Rlk_is_spiking(Rlk, runData)
    effR = Rlk

    if ctmqc_env["isSpiking"]:
        if ctmqc_env["Rlk_smooth"] == "<RI0>":
            effR = get_goodR_RIO(ctmqc_env, reps_to_do)

        elif ctmqc_env["Rlk_smooth"] == "RI0":
            if ctmqc_env["do_sigma_calc"].lower() == "no":
                ctmqc_env["WIJ"] = calc_WIJ(ctmqc_env, reps_to_do)
            ctmqc_env["RI0"] = np.sum(ctmqc_env["WIJ"] * ctmqc_env["pos"], axis=1)
            ctmqc_env["intercept_type"] = "RI0"

        elif "extrapolation" in ctmqc_env["Rlk_smooth"]:
            effR = get_goodR_extrapolation(runData, Rlk)

        elif ctmqc_env["Rlk_smooth"] == "ehrenfest":
            ctmqc_env["intercept_type"] = "ehrenfest"

        elif ctmqc_env["Rlk_smooth"] == "taylor":
            ctmqc_env["intercept_type"] = "taylor"

        elif ctmqc_env["Rlk_smooth"].lower() == "lgp":
            effR = get_goodR_LGP(runData)

        elif ctmqc_env["Rlk_smooth"].strip() == "":
            effR = Rlk

        else:
            print("I don't recognise the Rlk smoothing method chosen.")
            print("If no smoothing is required set the 'nSmoothStep' = 0.")
            print("and the 'Rlk_smooth' = '%s'." % ctmqc_env["Rlk_smooth"])
            raise SystemExit("No Rlk Smooth Method Inputted")

    if ctmqc_env["nSmoothStep"] > 0 and ctmqc_env["isSpiking"]:
        effR = do_Rlk_smoothing(effR, ctmqc_env)

    ctmqc_env["prevSpike"] = ctmqc_env["isSpiking"]
    return effR


# ---------------------------------------------------------------------------
# Standard 2-state CTMQC Qlk construction (Min 2017 style)
# ---------------------------------------------------------------------------


def calc_Qlk_2state(ctmqc_env):
    """
    Exact 2-state quantum momentum (Qlk) as in Frederica's paper.
    """
    nState, nRep = ctmqc_env["nstate"], ctmqc_env["nrep"]
    pops = ctmqc_env["adPops"]
    ctmqc_env["QM_reps"] = np.arange(nRep)

    calc_sigmal(ctmqc_env)
    alpha = np.nan_to_num(np.sum(ctmqc_env["adPops"][0] / ctmqc_env["sigmal"]))
    ctmqc_env["alphal"] = alpha

    rho11 = pops[:, 0]
    rho22 = pops[:, 1]
    f1 = ctmqc_env["adMom"][:, 0]
    f2 = ctmqc_env["adMom"][:, 1]
    allBottomRlk = rho11 * rho22 * (f1 - f2)

    Rlk = np.sum(ctmqc_env["pos"] * (allBottomRlk / np.sum(allBottomRlk)))
    ctmqc_env["Rlk"][0, 1] = Rlk
    ctmqc_env["Rlk"][1, 0] = Rlk

    threshold = ctmqc_env["threshold"]
    mask = [not any(i) for i in ctmqc_env["adPops"] > threshold]
    reps_to_do = np.arange(ctmqc_env["nrep"])[mask]

    effR = get_goodR_RIO(ctmqc_env, reps_to_do)

    Qlk = np.zeros((nRep, nState, nState))
    for I in range(nRep):
        Qlk[I, 0, 1] = ctmqc_env["pos"][I] - effR[0, 1]
        Qlk[I, 1, 0] = ctmqc_env["pos"][I] - effR[1, 0]

    Qlk = np.nan_to_num(Qlk)
    Qlk = alpha * Qlk / ctmqc_env["mass"]
    return Qlk


def calc_sigmal(ctmqc_env):
    """
    Calculate state-dependent sigma_l terms (variance-like widths per state).
    """
    nState = ctmqc_env["nstate"]
    nRep = ctmqc_env["nrep"]
    pops = ctmqc_env["adPops"]
    sumPops = np.sum(ctmqc_env["adPops"], axis=0)

    sumInvPops = np.nan_to_num(1.0 / sumPops)
    Rl = np.zeros(nState)
    for irep in range(nRep):
        Rl += ctmqc_env["pos"][irep] * pops[irep] * sumInvPops

    sigmal = np.zeros(nState)
    for irep in range(nRep):
        squaredDist = (ctmqc_env["pos"][irep] - Rl) ** 2
        sigmal += squaredDist * pops[irep] * sumInvPops

    ctmqc_env["sigmal"] = sigmal
    ctmqc_env["Rl"] = Rl
    return sigmal


# ---------------------------------------------------------------------------
# Gaussian weights WIJ and helper Gaussians
# ---------------------------------------------------------------------------


def calc_all_prod_gauss(ctmqc_env, reps_to_do):
    """
    Product of Gaussians between replicas I and J (ignoring overall prefactor).
    """
    nRep = ctmqc_env["nrep"]
    prefact = ctmqc_env["sigma"] ** (-1)

    exponent = np.zeros((nRep, nRep))
    sig = ctmqc_env["sigma"] ** 2
    pos = ctmqc_env["pos"]

    for I, RIv in enumerate(pos[reps_to_do]):
        exponent[I, :] = -(RIv - pos) ** 2 / sig

    return np.exp(exponent * 0.5) * prefact


def calc_WIJ(ctmqc_env, reps_to_complete):
    """
    Calculate WIJ (Gaussian weights between trajectories).
    """
    nRep = ctmqc_env["nrep"]
    WIJ = np.zeros((nRep, nRep))
    allProdGauss_IJ = calc_all_prod_gauss(ctmqc_env, reps_to_complete)
    sigma2 = 2 * ctmqc_env["sigma"] ** 2

    for I in reps_to_complete:
        WIJ[I, :] = allProdGauss_IJ[I, :] / (
            sigma2 * np.sum(allProdGauss_IJ[I, :])
        )
    return WIJ


def calc_Ylk(ctmqc_env):
    """
    Calculate Ylk that appears in the Rlk definition (2-state).
    """
    Ylk = np.zeros((ctmqc_env["nrep"], ctmqc_env["nstate"], ctmqc_env["nstate"]))
    Clk = ctmqc_env["adPops"][:, 1] * ctmqc_env["adPops"][:, 0]
    fl_fk = ctmqc_env["adMom"][:, 0] - ctmqc_env["adMom"][:, 1]
    Ylk[:, 0, 1] = Clk * fl_fk
    Ylk[:, 1, 0] = -Ylk[:, 0, 1]
    return Ylk


def calc_Rlk(ctmqc_env, reps_to_do=False):
    """
    Calculate pair-wise intercept Rlk used in Qlk.
    """
    Ylk = calc_Ylk(ctmqc_env)
    ctmqc_env["RlkDenom"] = np.sum(Ylk, axis=0)

    Rlk = np.zeros((ctmqc_env["nstate"], ctmqc_env["nstate"]))
    if ctmqc_env["RlkDenom"][0, 1] != 0:
        Rlk[0, 1] = np.sum(
            ctmqc_env["pos"][reps_to_do]
            * ctmqc_env["alpha"][reps_to_do]
            * Ylk[reps_to_do, 0, 1],
            axis=0,
        ) / ctmqc_env["RlkDenom"][0, 1]
        Rlk[1, 0] = Rlk[0, 1]
    return Rlk


# ---------------------------------------------------------------------------
# Gossel sigma prescriptions
# ---------------------------------------------------------------------------


def calc_Gossel_sigma(ctmqc_env):
    """
    Sigma prescription following Gossel (2018) using all positions.
    """
    minSig = 0.3

    for I in range(ctmqc_env["nrep"]):
        distances = np.abs(ctmqc_env["pos"][I] - ctmqc_env["pos"])
        multiplier = float(ctmqc_env["const"]) / float(len(distances))
        cutoffR = 2 * np.std(ctmqc_env["pos"])
        distances = distances[distances < cutoffR]

        avgD = np.mean(distances)
        Dsquared = np.mean(distances ** 2)
        ctmqc_env["sigma"][I] = np.sqrt(Dsquared - (avgD ** 2)) * multiplier

    mask = ctmqc_env["sigma"] < minSig
    if np.sum(mask):
        ctmqc_env["sigma"][mask] = minSig


def calc_Gossel_sigma_2(ctmqc_env):
    """
    Alternative Gossel-style sigma (BSH variant).
    """
    absolute_cut_off = 0.1
    max_absolute_cut_off = 0.5 * 10000000

    cut_off_radii = ctmqc_env["const"] * ctmqc_env["sigma"]
    R = ctmqc_env["pos"]

    for I in range(ctmqc_env["nrep"]):
        distances = R - R[I]
        distances = distances[(abs(distances) < cut_off_radii[I])]

        minSig = max(
            (ctmqc_env["const"] / len(distances)) * np.min(ctmqc_env["sigma"]),
            absolute_cut_off,
        )
        ctmqc_env["sigma"][I] = max(np.std(distances), minSig)
        ctmqc_env["sigma"][I] = min(max_absolute_cut_off, ctmqc_env["sigma"][I])


def calc_Gossel_sigma_with_clusters(ctmqc_env):
    """
    Gossel sigma but based on cluster-wise distances rather than all replicas.
    """
    minSig = 0.1

    clusterPos, clusterInds = clust.getClusters(ctmqc_env["pos"], 0.7, 4)
    ctmqc_env["clusters"] = clusterInds

    for I in range(ctmqc_env["nrep"]):
        clustID = clust.getClustID(clusterInds, I)
        distances = np.abs(ctmqc_env["pos"][I] - clusterPos[clustID])
        multiplier = float(ctmqc_env["const"]) / float(len(distances))
        ctmqc_env["sigma"][I] = np.std(distances) * multiplier

    mask = ctmqc_env["sigma"] < minSig
    if np.sum(mask):
        ctmqc_env["sigma"][mask] = minSig


def calc_deBroglie_sigma(ctmqc_env):
    """
    Sigma from a de Broglie wavelength estimate.
    """
    ctmqc_env["sigma"] = 60 / (2 * np.pi * ctmqc_env["mass"] * abs(ctmqc_env["vel"]))


def calc_momentum_conserving_sigma(ctmqc_env):
    """
    Sigma chosen to conserve momentum given a quantum potential contribution.
    """
    nstates = 2
    ctmqc_env["sigma"] = np.ones([nstates, nstates])
    rho_10 = abs(ctmqc_env["C"][:, 0]) ** 2 * abs(ctmqc_env["C"][:, 1]) ** 2
    pos = ctmqc_env["pos"]
    f = ctmqc_env["adMom"]

    ctmqc_env["sigma"][0, 0] = 0.2
    weighted_pos = np.mean(
        (pos * (f[:, 0] - f[:, 1]) * rho_10)
        / ((f[:, 0] - f[:, 1]) * rho_10),
        axis=0,
    )
    ctmqc_env["sigma"][1, 0] = 0.5 * np.mean(
        (pos - weighted_pos)
        * rho_10
        / ((pos - weighted_pos) * f[:, 1] * (f[:, 0] - f[:, 1]) * rho_10),
        axis=0,
    )
    ctmqc_env["sigma"][0, 1] = 0.5 * np.mean(
        (pos - weighted_pos)
        * rho_10
        / ((pos - weighted_pos) * f[:, 0] * (f[:, 1] - f[:, 0]) * rho_10),
        axis=0,
    )


# ---------------------------------------------------------------------------
# Main 2-state Min17 Qlk variant (and smoothing)
# ---------------------------------------------------------------------------


def calc_Qlk_Min17_opt(runData):
    """
    Quantum momentum Qlk as in Min (2017), with several smoothing /
    variant options controlled by QM_method and related flags.
    """
    ctmqc_env = runData.ctmqc_env
    Qlk = np.zeros((ctmqc_env["nrep"], ctmqc_env["nstate"], ctmqc_env["nstate"]))

    threshold = ctmqc_env["threshold"]
    mask = [not any(i) for i in ctmqc_env["adPops"] > threshold]
    reps_to_do = np.arange(ctmqc_env["nrep"])[mask]

    if len(reps_to_do) == 0:
        return Qlk

    calcAlpha = True
    if ctmqc_env["do_sigma_calc"].lower() == "gossel":
        calc_Gossel_sigma(ctmqc_env)
    elif ctmqc_env["do_sigma_calc"].lower() == "de-broglie":
        calc_deBroglie_sigma(ctmqc_env)
    elif ctmqc_env["do_sigma_calc"].lower() == "gossel_cluster":
        calc_Gossel_sigma_with_clusters(ctmqc_env)
    elif ctmqc_env["do_sigma_calc"].lower() == "no":
        calcAlpha = False
    else:
        print("I don't know how to treat the sigma parameter")
        print("Options are:\n\t* 'Gossel'\n\t* 'De-Broglie'\n\t* 'No'")
        raise SystemExit("Unknown Input")

    if calcAlpha:
        ctmqc_env["WIJ"] = calc_WIJ(ctmqc_env, reps_to_do)
        ctmqc_env["alpha"] = np.sum(ctmqc_env["WIJ"], axis=1)

    Rlk = calc_Rlk(ctmqc_env, reps_to_do)
    ctmqc_env["Rlk"] = Rlk
    effR = get_effective_R(runData, Rlk, reps_to_do)

    if ctmqc_env["intercept_type"] == "Rlk":
        for l in range(ctmqc_env["nstate"]):
            for k in range(ctmqc_env["nstate"]):
                ctmqc_env["effR"][l, k, :] = effR[l, k]
        for I in reps_to_do:
            Qlk[I, :, :] = (ctmqc_env["alpha"][I] * ctmqc_env["pos"][I]) - Rlk

    elif ctmqc_env["intercept_type"] == "RI0":
        for I in reps_to_do:
            ctmqc_env["effR"][:, :, I] = ctmqc_env["RI0"][I]
            Qlk[I, :, :] = (ctmqc_env["alpha"][I] * ctmqc_env["pos"][I]) - ctmqc_env[
                "RI0"
            ][I]

    elif ctmqc_env["intercept_type"] == "ehrenfest":
        Qlk = np.zeros((ctmqc_env["nrep"], ctmqc_env["nstate"], ctmqc_env["nstate"]))

    elif ctmqc_env["intercept_type"] == "taylor":
        l, k = 1, 0
        index = np.where(runData.allIsSpiking == False)[0][-1]
        Rlk_val = runData.allRlk[index, l, k]
        dA, dB = calc_Taylor_coefficients(runData, l, k)
        Rlk_val += Rlk_val * (1 - ctmqc_env["dt"] * dA) - dB * ctmqc_env["dt"]

        for I in reps_to_do:
            Qlk[I, l, k] = (ctmqc_env["alpha"][I] * ctmqc_env["pos"][I]) - Rlk_val
            Qlk[I, k, l] = (ctmqc_env["alpha"][I] * ctmqc_env["pos"][I]) - Rlk_val
            Qlk[I, 0, 0] = ctmqc_env["alpha"][I] * ctmqc_env["pos"][I]

    if np.any(Qlk[:, 0, 1] != Qlk[:, 1, 0]):
        print(Qlk)
        raise SystemExit("Qlk not symmetric!")

    Qlk /= ctmqc_env["mass"]
    return Qlk


# ---------------------------------------------------------------------------
# Quantum potential accumulation and update rule
# ---------------------------------------------------------------------------


def calc_accumulated_QP(runData, irep):
    """
    Accumulate quantum potential contribution Γ*Qlk over time for a given replica.
    """
    dt = runData.ctmqc_env["dt"]
    return np.sum(runData.allQlk_update[:, irep, :, :] * runData.allGamma * dt, axis=0)


def calc_gradient_Q_potential(runData, state_1, state_2):
    """
    Compute the Gamma factor linking \nabla Q_potential and Qlk (killing constant term).
    """
    ctmqc_env = runData.ctmqc_env
    positions = ctmqc_env["pos"]
    adiab_mom = ctmqc_env["adMom"]

    accumulated_QP = []
    for i in range(ctmqc_env["nrep"]):
        accumulated_QP.append(calc_accumulated_QP(runData, i))
    accumulated_QP = np.array(accumulated_QP)

    epsilon = 1e-100
    numerator = 0
    denominator = epsilon
    sigma = ctmqc_env["sigma"][0]

    for j in range(ctmqc_env["nrep"]):
        numerator -= positions[j] * (
            adiab_mom[j, state_2]
            - adiab_mom[j, state_1]
            + accumulated_QP[j, state_1, state_2]
        ) * abs(ctmqc_env["C"][j, state_1] ** 2 * ctmqc_env["C"][j, state_2] ** 2)
        denominator += 1 / sigma * (
            abs(positions[j]) ** 2
            * abs(ctmqc_env["C"][j, state_1] ** 2 * ctmqc_env["C"][j, state_2] ** 2)
        )

    ctmqc_env["Gamma"][state_1, state_2] = numerator / denominator
    return ctmqc_env["Gamma"][state_1, state_2]


def calc_Ql_Update(runData):
    """
    Quantum momentum via the quadratic update rule including accumulated QP.
    """
    ctmqc_env = runData.ctmqc_env

    Gamma_01 = calc_gradient_Q_potential(runData, 0, 1)
    Gamma_10 = -Gamma_01
    ctmqc_env["Gamma"][1, 0] = Gamma_10

    dt = ctmqc_env["dt"]
    sigma = ctmqc_env["sigma"][0]
    positions = ctmqc_env["pos"]
    adiab_mom = ctmqc_env["adMom"]

    accumulated_QP = []
    for i in range(ctmqc_env["nrep"]):
        accumulated_QP.append(calc_accumulated_QP(runData, i))
    accumulated_QP = np.array(accumulated_QP)

    ctmqc_env["QP_update"] = accumulated_QP

    b_01 = 0
    epsilon = 0.0
    a_01 = 0

    if abs(Gamma_01) > epsilon:
        for j in range(ctmqc_env["nrep"]):
            b_01 -= (
                adiab_mom[j, 1]
                - adiab_mom[j, 0]
                + accumulated_QP[j, 0, 1]
                + 2 / sigma * Gamma_01 * positions[j] * dt
            ) * abs(ctmqc_env["C"][j, 0] ** 2 * ctmqc_env["C"][j, 1] ** 2)
            a_01 += Gamma_01 * dt * abs(
                ctmqc_env["C"][j, 0] ** 2 * ctmqc_env["C"][j, 1] ** 2
            )

        Y_01 = -b_01 / a_01
        Y_10 = Y_01

        Qlk_update = ctmqc_env["Qlk_update"]
        for I in range(ctmqc_env["nrep"]):
            Qlk_update[I, 0, 1] = 1 / sigma * positions[I] - Y_01
            Qlk_update[I, 1, 0] = 1 / sigma * positions[I] - Y_10
            Qlk_update[I, 0, 0] = 1 / sigma * positions[I]
            Qlk_update[I, 1, 1] = 1 / sigma * positions[I]

    else:
        Qlk_update = ctmqc_env["Qlk_update"]

    Qlk_update /= ctmqc_env["mass"]
    return Qlk_update


# ---------------------------------------------------------------------------
# Other helpers: regularised function, GWPs, DI, etc.
# ---------------------------------------------------------------------------


def Taylor_expand_regularised_function(n, x, epsilon):
    """
    nth order polynomial approximation to x/(x^2+epsilon), valid for x < epsilon.
    """
    f = 0
    for k in range(n):
        f += (-1) ** k * (x / epsilon) ** (2 * k + 1)
    return f / epsilon


def Find_Idx_GWP(GWP_list_indices, idx):
    """
    Given a trajectory index, find which GWP subset it belongs to.
    """
    return_index = None
    for I in range(len(GWP_list_indices)):
        try:
            GWP_list_indices[I].index(idx)
            return_index = I
            break
        except ValueError:
            continue
    return return_index


# ---------------------------------------------------------------------------
# NACV-based Qlk variants, DI schemes, group CTMQC, etc.
# ---------------------------------------------------------------------------


def NACV_Qlk(ctmqc_env):
    """
    Qlk proportional to NACV^2 / sigma etc. with multiple QM_method options.
    """
    sigma = ctmqc_env["sigma"]
    beta = ctmqc_env["alpha"]
    Qlk = np.zeros((ctmqc_env["nrep"], ctmqc_env["nstate"], ctmqc_env["nstate"]))
    C = ctmqc_env["C"]
    R = ctmqc_env["pos"]

    if ctmqc_env["do_EC"]:
        f = ctmqc_env["adMom_EC"]
    else:
        f = ctmqc_env["adMom"]

    avg_R = np.mean(R)   # Unused variables left for legacy consistency
    numerator_gauss = 0

    denom = np.sum((f[:, 0] - f[:, 1]) * abs(C[:, 1] * C[:, 0]) ** 2)
    numer = np.sum(R * (f[:, 0] - f[:, 1]) * abs(C[:, 1] * C[:, 0]) ** 2)

    for I in range(ctmqc_env["nrep"]):
        if abs(C[I, 0]) ** 2 < 0.005 or abs(C[I, 1]) ** 2 < 0.005:
            f[I, 1] = 0
            f[I, 0] = 0

    # === QM_method == 'mean' ==========================================
    if ctmqc_env["QM_method"] == "mean":
        mu = np.mean(R)
        for I in range(ctmqc_env["nrep"]):
            Qlk[I, 1, 0] = 1 / (2 * sigma[I] ** 2) * (R[I] - mu)
            Qlk[I, 0, 1] = Qlk[I, 1, 0]
            Qlk[I, 0, 0] = 0
            Qlk[I, 1, 1] = 0

    # === 'RCTMQC' =====================================================
    if ctmqc_env["QM_method"] == "RCTMQC":
        epsilon = 0.05
        for I in range(ctmqc_env["nrep"]):
            numer_I = np.sum((R[I] - R) * (f[:, 0] - f[:, 1]) * abs(C[:, 1] * C[:, 0]) ** 2)
            if abs(numer_I) > 0:
                x = (np.sqrt(sigma[I]) * denom) / numer_I
            else:
                x = 0
            P_I = x / (x ** 2 + epsilon ** 2)

            Qlk[I, 1, 0] = 1 / np.sqrt(sigma[I]) * P_I
            Qlk[I, 0, 1] = Qlk[I, 1, 0]
            Qlk[I, 0, 0] = 0
            Qlk[I, 1, 1] = 0

    # === 'CTMQC_DI' ===================================================
    elif ctmqc_env["QM_method"] == "CTMQC_DI":
        denom_plus = 0
        denom_minus = 0
        numer_plus = 0
        numer_minus = 0

        for I in range(ctmqc_env["nrep"]):
            if (f[I, 0] - f[I, 1]) > 0:
                denom_plus += (f[I, 0] - f[I, 1]) * abs(C[I, 1] * C[I, 0]) ** 2
                numer_plus += (
                    1
                    / sigma[I]
                    * R[I]
                    * (f[I, 0] - f[I, 1])
                    * abs(C[I, 1] * C[I, 0]) ** 2
                )
            elif (f[I, 0] - f[I, 1]) < 0:
                denom_minus += (f[I, 0] - f[I, 1]) * abs(C[I, 1] * C[I, 0]) ** 2
                numer_minus += (
                    1
                    / sigma[I]
                    * R[I]
                    * (f[I, 0] - f[I, 1])
                    * abs(C[I, 1] * C[I, 0]) ** 2
                )

        for I in range(ctmqc_env["nrep"]):
            if (f[I, 0] - f[I, 1]) > 0 and denom_plus > 0:
                Qlk[I, 1, 0] = 1 / sigma[I] * (R[I]) - numer_plus / denom_plus
                Qlk[I, 0, 1] = Qlk[I, 1, 0]
                Qlk[I, 0, 0] = 0
                Qlk[I, 1, 1] = 0
            elif (f[I, 0] - f[I, 1]) < 0 and abs(denom_minus) > 0:
                Qlk[I, 1, 0] = 1 / sigma[I] * (R[I]) - numer_minus / denom_minus
                Qlk[I, 0, 1] = Qlk[I, 1, 0]
                Qlk[I, 0, 0] = 0
                Qlk[I, 1, 1] = 0
            else:
                Qlk[I, 1, 0] = 0
                Qlk[I, 0, 1] = 0
                Qlk[I, 0, 0] = 0
                Qlk[I, 1, 1] = 0

    # === 'CTMQC_DI_2' =================================================
    elif ctmqc_env["QM_method"] == "CTMQC_DI_2":
        if ctmqc_env["TD_sigma"]:
            calc_Gossel_sigma_2(ctmqc_env)

        denom_plus = 0
        denom_minus = 0
        numer_plus = 0
        numer_minus = 0

        for I in range(ctmqc_env["nrep"]):
            if (f[I, 0] - f[I, 1]) > 0:
                denom_plus += (f[I, 0] - f[I, 1]) * abs(C[I, 1] * C[I, 0]) ** 2
                numer_plus += (
                    1
                    / (2 * sigma[I] ** 2)
                    * R[I]
                    * (f[I, 0] - f[I, 1])
                    * abs(C[I, 1] * C[I, 0]) ** 2
                )
            elif (f[I, 0] - f[I, 1]) < 0:
                denom_minus += (f[I, 0] - f[I, 1]) * abs(C[I, 1] * C[I, 0]) ** 2
                numer_minus += (
                    1
                    / (2 * sigma[I] ** 2)
                    * R[I]
                    * (f[I, 0] - f[I, 1])
                    * abs(C[I, 1] * C[I, 0]) ** 2
                )

        for I in range(ctmqc_env["nrep"]):
            if (f[I, 0] - f[I, 1]) > 0 and denom_plus > 0:
                Qlk[I, 1, 0] = 1 / (2 * sigma[I] ** 2) * (R[I]) - numer_plus / denom_plus
                Qlk[I, 0, 1] = Qlk[I, 1, 0]
                Qlk[I, 0, 0] = 0
                Qlk[I, 1, 1] = 0
            elif (f[I, 0] - f[I, 1]) < 0 and abs(denom_minus) > 0:
                Qlk[I, 1, 0] = 1 / (2 * sigma[I] ** 2) * (R[I]) - numer_minus / denom_minus
                Qlk[I, 0, 1] = Qlk[I, 1, 0]
                Qlk[I, 0, 0] = 0
                Qlk[I, 1, 1] = 0
            else:
                Qlk[I, 1, 0] = 0
                Qlk[I, 0, 1] = 0
                Qlk[I, 0, 0] = 0
                Qlk[I, 1, 1] = 0

    # === 'G_CTMQC' (Gaussian-based DI) =================================
    elif ctmqc_env["QM_method"] == "G_CTMQC":
        M_param = 100
        threshold = 0.1 * np.sqrt(sigma[0])

        gauss_intercepts = []
        for I in range(ctmqc_env["nrep"]):
            gauss_intercepts.append(
                np.sum(R * np.exp(-(R - R[I]) ** 2 / (2 * sigma)))
                / np.sum(np.exp(-(R - R[I]) ** 2 / (2 * sigma)))
            )

        for I in range(ctmqc_env["nrep"]):
            if abs(denom) > 1e-8:
                distance = abs(R[I] - numer / denom)
                if distance > M_param * threshold:
                    distance = abs(gauss_intercepts[I] - R[I])
                    if distance > M_param * threshold:
                        Qlk[I, 1, 0] = 0
                        Qlk[I, 0, 1] = 0
                        Qlk[I, 0, 0] = 0
                        Qlk[I, 1, 1] = 0
                    else:
                        Qlk[I, 1, 0] = 1 / sigma[I] * (R[I] - gauss_intercepts[I])
                        Qlk[I, 0, 1] = Qlk[I, 1, 0]
                        Qlk[I, 0, 0] = 0
                        Qlk[I, 1, 1] = 0
                else:
                    Qlk[I, 1, 0] = 1 / sigma[I] * (R[I] - numer / denom)
                    Qlk[I, 0, 1] = Qlk[I, 1, 0]
                    Qlk[I, 0, 0] = 0
                    Qlk[I, 0, 0] = 0
            else:
                distance = abs(gauss_intercepts[I] - R[I])
                if distance > M_param * threshold:
                    Qlk[I, 1, 0] = 0
                    Qlk[I, 0, 1] = 0
                    Qlk[I, 0, 0] = 0
                    Qlk[I, 1, 1] = 0
                else:
                    Qlk[I, 1, 0] = 1 / sigma[I] * (R[I] - gauss_intercepts[I])
                    Qlk[I, 0, 1] = Qlk[I, 1, 0]
                    Qlk[I, 0, 0] = 0
                    Qlk[I, 1, 1] = 0

    # === 'Grp_CTMQC_DI' (group-based DI) ===============================
    elif ctmqc_env["QM_method"] == "Grp_CTMQC_DI":
        bundles = create_bundles(R, threshold=np.sqrt(2 * ctmqc_env["sigma"][0]))

        denom_plus = 0
        denom_minus = 0
        numer_plus = 0
        numer_minus = 0

        for G, group in enumerate(bundles):
            if len(group) == 1:
                idx = group[0]
                Qlk[idx, 1, 0] = 0
                Qlk[idx, 0, 1] = 0
                Qlk[idx, 0, 0] = 0
                Qlk[idx, 1, 1] = 0
                instant_collapse(idx, ctmqc_env)
            else:
                for J in group:
                    if (f[J, 0] - f[J, 1]) > 0:
                        denom_plus += (f[J, 0] - f[J, 1]) * abs(
                            C[J, 1] * C[J, 0]
                        ) ** 2
                        numer_plus += (
                            1
                            / sigma[J]
                            * R[J]
                            * (f[J, 0] - f[J, 1])
                            * abs(C[J, 1] * C[J, 0]) ** 2
                        )
                    elif (f[J, 0] - f[J, 1]) < 0:
                        denom_minus += (f[J, 0] - f[J, 1]) * abs(
                            C[J, 1] * C[J, 0]
                        ) ** 2
                        numer_minus += (
                            1
                            / sigma[J]
                            * R[J]
                            * (f[J, 0] - f[J, 1])
                            * abs(C[J, 1] * C[J, 0]) ** 2
                        )

                for I in group:
                    if (f[I, 0] - f[I, 1]) > 0 and denom_plus > 0:
                        Qlk[I, 1, 0] = 1 / sigma[I] * (R[I]) - numer_plus / denom_plus
                        Qlk[I, 0, 1] = Qlk[I, 1, 0]
                        Qlk[I, 0, 0] = 0
                        Qlk[I, 1, 1] = 0
                    elif (f[I, 0] - f[I, 1]) < 0 and abs(denom_minus) > 0:
                        Qlk[I, 1, 0] = 1 / sigma[I] * (R[I]) - numer_minus / denom_minus
                        Qlk[I, 0, 1] = Qlk[I, 1, 0]
                        Qlk[I, 0, 0] = 0
                        Qlk[I, 1, 1] = 0
                    else:
                        Qlk[I, 1, 0] = 0
                        Qlk[I, 0, 1] = 0
                        Qlk[I, 0, 0] = 0
                        Qlk[I, 1, 1] = 0

    # === 'Gossel_QM' ==================================================
    elif ctmqc_env["QM_method"] == "Gossel_QM":
        calc_Gossel_sigma_2(ctmqc_env)
        sigma = ctmqc_env["sigma"]

        numer_1 = np.zeros(np.size(R))
        numer_2 = np.zeros(np.size(R))
        denom_arr = np.zeros(np.size(R))

        coeff = 1 / (np.sqrt(2 * np.pi) * sigma)
        diff = R[:, np.newaxis] - R[np.newaxis, :]
        gaussian = coeff[np.newaxis, :] * np.exp(
            -(diff ** 2) / (2 * sigma[np.newaxis, :] ** 2)
        )

        numer_1 = np.sum(gaussian / sigma ** 2, axis=1)
        numer_2 = np.sum((R[np.newaxis, :] * gaussian) / sigma ** 2, axis=1)
        denom_arr = np.sum(gaussian, axis=1)

        Qlk[:, 1, 0] = 0.5 * R * numer_1 / denom_arr - 0.5 * numer_2 / denom_arr
        Qlk[:, 0, 1] = Qlk[:, 1, 0]
        Qlk[:, 0, 0] = 0
        Qlk[:, 1, 1] = 0

    # === 'random_QM' ==================================================
    elif ctmqc_env["QM_method"] == "random_QM":
        Qlk[:, 1, 0] = np.random.normal(0, 1, size=ctmqc_env["nrep"]) * 0.8
        Qlk[:, 0, 1] = Qlk[:, 1, 0]
        Qlk[:, 0, 0] = 0
        Qlk[:, 1, 1] = 0

    # === 'thermal' ====================================================
    elif ctmqc_env["QM_method"] == "thermal":
        beta = ctmqc_env["beta"]
        F_ad = np.array([calc_ad_frc(R_rep, ctmqc_env) for R_rep in R])
        E = ctmqc_env["E"]

        QM = (
            -0.5
            * np.sum(beta * F_ad * np.exp(-beta * E), axis=1)
            / np.sum(np.exp(-beta * E), axis=1)
        )

        Qlk[:, 1, 0] = QM
        Qlk[:, 0, 1] = Qlk[:, 1, 0]
        Qlk[:, 0, 0] = 0
        Qlk[:, 1, 1] = 0

    # === DF_SPH (BSH) =================================================
    elif ctmqc_env["QM_method"] == "DF_SPH":
        F_df, U_df = df_sph_force_and_energy_1d(ctmqc_env, A=1.0, gamma=2.0)
        ctmqc_env["F_extra"] = F_df
        ctmqc_env["U_density"] = U_df
        Qlk = np.zeros((ctmqc_env["nrep"], ctmqc_env["nstate"], ctmqc_env["nstate"]))

    Qlk /= ctmqc_env["mass"]
    return Qlk


# ---------------------------------------------------------------------------
# Analytic QM from density, alternative Qlk variants
# ---------------------------------------------------------------------------


def Analytical_QM(ctmqc_env, R):
    """
    Analytical quantum momentum from a Gaussian KDE of nuclear density.
    """
    sigma = ctmqc_env["sigma"][0]
    pos = ctmqc_env["pos"]
    nuclear_density = np.zeros(len(R))
    QM = np.zeros(len(R))

    for i in range(len(R)):
        nuclear_density += np.exp(-(R - pos[i]) ** 2 / sigma)

    for i in range(len(R)):
        if all(nuclear_density > 0):
            QM[i] = np.gradient(nuclear_density)[i] / (2 * nuclear_density[i])
        else:
            QM[i] = 0
    return QM


def GWP_with_correction_Qlk(ctmqc_env):
    """
    Qlk from a GWP ansatz with an extra correction term to prevent spurious transfer.
    
    BSH NB: Function contains a number of unused quantities, this seems to be a 
    started but unfinished method from one of the main contributors. Left as legacy. 
    """
    sigma = ctmqc_env["sigma"][0]
    epsilon = 0
    threshold = epsilon / ctmqc_env["nrep"]  # Unused variables left for legacy consistency

    R = ctmqc_env["pos"]
    f = ctmqc_env["adMom"]
    C = ctmqc_env["C"]
    Qlk = np.zeros((ctmqc_env["nrep"], ctmqc_env["nstate"], ctmqc_env["nstate"]))

    denominator = []
    numerator = []   # Unused variables left for legacy consistency
    average_pos = np.mean(R)
    kurtosis = []
    variance = []

    for i in range(len(R)):
        denominator.append(
            (1 / 3 * R[i] - 5 / 3 * average_pos)
            * (f[i, 1] - f[i, 0])
            * abs(C[i, 1] * C[i, 0]) ** 2
        )

    spurious_correction_numerator = 0   # Unused variables left for legacy consistency
    denom_for_threshold = 0
    threshold_2 = 1e-2
    denominator_val = np.mean(denominator)

    for I in range(ctmqc_env["nrep"]):
        Qlk[I, 0, 1] = 1 / sigma * (R[I] - np.mean(R))
        Qlk[I, 1, 0] = Qlk[I, 0, 1]
        Qlk[I, 0, 0] = 0
        Qlk[I, 1, 1] = 0

    Qlk = Qlk / ctmqc_env["mass"]
    return Qlk


def DSH_Qlk(ctmqc_env):
    """
    Simple double-state Qlk proportional to (R - mean(R))/sigma.
    """
    sigma = ctmqc_env["sigma"][0]
    R = ctmqc_env["pos"]
    Qlk = np.zeros((ctmqc_env["nrep"], ctmqc_env["nstate"], ctmqc_env["nstate"]))

    for I in range(len(R)):
        Qlk[I, 0, 1] = 1 / sigma * (R[I] - np.mean(R))
        Qlk[I, 1, 0] = Qlk[I, 0, 1]
        Qlk[I, 0, 0] = 0
        Qlk[I, 1, 1] = 0

    Qlk = Qlk / ctmqc_env["mass"]
    return Qlk


# ---------------------------------------------------------------------------
# Grouping / collapse utilities for Grp_CTMQC_DI
# ---------------------------------------------------------------------------


def create_bundles(arr, threshold):
    """
    Group trajectories into bundles based on proximity in arr (1D positions).
    """
    sorted_indices = np.argsort(arr)
    sorted_arr = arr[sorted_indices] #  Unused variables left for legacy consistency

    groups = [[sorted_indices[0]]]
    for idx in sorted_indices[1:]:
        if arr[idx] - arr[groups[-1][-1]] <= threshold:
            groups[-1].append(idx)
        else:
            groups.append([idx])
    return groups


def instant_collapse(idx, ctmqc_env):
    """
    Instantaneous collapse of an isolated trajectory, with velocity rescaling
    to conserve total energy (surface hopping style).
    """
    mass = ctmqc_env["mass"]
    E = ctmqc_env["E"][idx]
    kinetic_energy = 0.5 * mass * ctmqc_env["vel"][idx] ** 2
    Pot_avg = (
        abs(ctmqc_env["C"][idx, 1]) ** 2 * E[1]
        + abs(ctmqc_env["C"][idx, 0]) ** 2 * E[0]
    )
    E_tot = kinetic_energy + Pot_avg
    energy_gap = abs(E[1] - Pot_avg)

    kinetic_check_passed = kinetic_energy > energy_gap

    if abs(ctmqc_env["C"][idx, 1]) ** 2 <= 0.5:
        ctmqc_env["C"][idx, 0] = 1.0
        ctmqc_env["C"][idx, 1] = 0.0
        ctmqc_env["C_tm"][idx, 0] = 1.0
        ctmqc_env["C_tm"][idx, 1] = 0.0

        ctmqc_env["vel"][idx] = np.sign(ctmqc_env["vel"][idx]) * np.sqrt(
            2 * abs(E_tot - E[0]) / mass
        )
        ctmqc_env["vel_tm"][idx] = ctmqc_env["vel_tm"][idx]

    elif kinetic_check_passed:
        ctmqc_env["C"][idx, 0] = 0.0
        ctmqc_env["C"][idx, 1] = 1.0
        ctmqc_env["C_tm"][idx, 0] = 0.0
        ctmqc_env["C_tm"][idx, 1] = 1.0

        ctmqc_env["vel"][idx] = np.sign(ctmqc_env["vel"][idx]) * np.sqrt(
            2 * abs(E_tot - E[1]) / mass
        )
        ctmqc_env["vel_tm"][idx] = ctmqc_env["vel"][idx]

    else:
        print("frustrated hop!")
        ctmqc_env["C"][idx, 0] = 1.0
        ctmqc_env["C"][idx, 1] = 0.0
        ctmqc_env["C_tm"][idx, 0] = 1.0
        ctmqc_env["C_tm"][idx, 1] = 0.0

        ctmqc_env["vel"][idx] = -np.sign(ctmqc_env["vel"][idx]) * np.sqrt(
            2 * abs(E_tot - E[0]) / mass
        )
        ctmqc_env["vel_tm"][idx] = ctmqc_env["vel"][idx]


# ---------------------------------------------------------------------------
# Qlk from density ratios (KDE)
# ---------------------------------------------------------------------------


def Qlk_from_density_ratio(ctmqc_env):
    """
    Intensive Qlk from KDE: Q_{01,i} = -0.5 * grad_R ln rho(R)|_{R_i}.
    Assumes 1D positions.
    """
    R = ctmqc_env["pos"]
    sig = np.asarray(ctmqc_env["sigma"], dtype=float)
    if sig.ndim != 1:
        sig = np.median(sig) if sig.size else 1.0
    sigma = float(sig) if np.isscalar(sig) else float(np.median(sig))
    sigma = max(sigma, 1e-6)

    nrep = ctmqc_env["nrep"]
    dR = R[:, None] - R[None, :]
    w = np.exp(-0.5 * (dR ** 2) / (sigma ** 2))
    np.fill_diagonal(w, 0.0)

    num = np.sum(w * (dR / (sigma ** 2)), axis=1)
    den = np.sum(w, axis=1) + 1e-14
    g = num / den

    Qlk = np.zeros((nrep, ctmqc_env["nstate"], ctmqc_env["nstate"]))
    Q = -0.5 * g
    Qlk[:, 0, 1] = Q
    Qlk[:, 1, 0] = Q
    Qlk /= float(ctmqc_env["mass"])
    return Qlk


# ---------------------------------------------------------------------------
# Density-functional / SPH-like conservative force (1D)
# ---------------------------------------------------------------------------


def df_sph_density_and_grad_1d(ctmqc_env):
    """
    Return rho_i and d rho/dx_i given Gaussian kernel and sigmas as in KDE.
    """
    R = ctmqc_env["pos"]
    sig = np.asarray(ctmqc_env["sigma"], float)
    if sig.ndim:
        sigma = float(np.median(sig))
    else:
        sigma = float(sig)
    sigma = max(sigma, 1e-6)

    dR = R[:, None] - R[None, :]
    W = np.exp(-0.5 * (dR ** 2) / sigma ** 2)
    np.fill_diagonal(W, 0.0)

    rho = np.sum(W, axis=1) + 1e-14
    drho = -np.sum((dR / (sigma ** 2)) * W, axis=1)
    return rho, drho, W, dR, sigma


def df_sph_force_and_energy_1d(env, A=1.0, gamma=2.0):
    """
    SPH-style pressure force in 1D plus a scalar energy functional U_df.
    """
    R = np.asarray(env["pos"], float)
    sigma = np.asarray(env["sigma"], float)

    sig_med = float(np.median(sigma)) if sigma.size else 1.0
    sig_floor = max(0.5, 0.25 * sig_med)
    sig_cap = 4.0 * sig_med
    sigma_eff = np.clip(sigma, sig_floor, sig_cap)

    dR = R[:, None] - R[None, :]
    sigj = sigma_eff[None, :]
    W = np.exp(-(dR ** 2) / (2.0 * sigj ** 2)) / (np.sqrt(2.0 * np.pi) * sigj)
    dWdx = -(dR / (sigj ** 2)) * W

    rc = 3.0 * sig_med
    mask = np.abs(dR) < rc
    np.fill_diagonal(mask, False)
    W = np.where(mask, W, 0.0)
    dWdx = np.where(mask, dWdx, 0.0)

    rho = W.sum(axis=1)
    P = A * rho ** gamma
    u = (A / (gamma - 1.0)) * rho ** (gamma - 1.0)

    denom_i = rho ** 2 + 1e-14
    denom_j = rho[None, :] ** 2 + 1e-14
    coeff = (P[:, None] / denom_i[:, None]) + (P[None, :] / denom_j)
    F_df = -np.sum(coeff * dWdx, axis=1)

    U_df = float(np.sum(u) / len(u))
    return F_df, U_df


# ---------------------------------------------------------------------------
# Helmholtz-Hodge style projection of 1D force to conservative field
# ---------------------------------------------------------------------------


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

    if h is None:
        d = np.sort(np.abs(R[:, None] - R[None, :]) + np.eye(n) * 1e9, axis=1)[:, 0]
        h_val = np.median(d)
        if not (np.isfinite(h_val) and h_val > 0):
            h_val = 1.0
        h = h_val

    dR = R[:, None] - R[None, :]
    K = np.exp(-0.5 * (dR / h) ** 2)
    Kp = -(dR / (h ** 2)) * K
    B = -Kp

    BTB = B.T @ B
    rhs = B.T @ F
    if alpha > 0:
        BTB.flat[:: n + 1] += alpha
    a = np.linalg.solve(BTB, rhs)

    F_cons = B @ a
    F_sol = F - F_cons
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
        dR = Rs[k] - Rs[k - 1]
        phi_s[k] = phi_s[k - 1] - 0.5 * (Fs[k] + Fs[k - 1]) * dR

    phi = np.zeros_like(phi_s)
    phi[idx] = phi_s
    return phi - np.mean(phi)


# ---------------------------------------------------------------------------
# PoU DF CTMQC force and energy (1D)
# ---------------------------------------------------------------------------


import numpy as _np  # used in the PoU routines below


def _cubic_spline_W_1d(r, h):
    """
    Monaghan cubic-spline kernel in 1D and its gradient wrt R_i (scalar).
    """
    q = _np.asarray(r, dtype=float) / float(h)
    W = _np.zeros_like(q)
    dWdq = _np.zeros_like(q)

    alpha = 2.0 / 3.0

    m1 = (q >= 0.0) & (q < 1.0)
    m2 = (q >= 1.0) & (q < 2.0)

    W[m1] = alpha * (1 - 1.5 * q[m1] ** 2 + 0.75 * q[m1] ** 3)
    W[m2] = alpha * (0.25 * (2 - q[m2]) ** 3)

    dWdq[m1] = alpha * (-3.0 * q[m1] + 2.25 * q[m1] ** 2)
    dWdq[m2] = alpha * (-0.75 * (2 - q[m2]) ** 2)

    W = W / float(h)
    dWdr = dWdq / (float(h) ** 2)
    return W, dWdr


def _sph_density_grad_1d(R, h, p=None):
    """
    SPH-like density and gradient using cubic spline kernel (1D).
    """
    R = _np.asarray(R, float).ravel()
    n = R.size
    if p is None:
        p = _np.ones(n, float)
    p = _np.asarray(p, float).ravel()

    dR = R[:, None] - R[None, :]
    r = _np.abs(dR)
    W, dWdr = _cubic_spline_W_1d(r, h)

    with _np.errstate(divide="ignore", invalid="ignore"):
        sign = _np.where(r > 0.0, dR / r, 0.0)
    gWij = dWdr * sign

    rho = (W * p[None, :]).sum(axis=1)
    grho = (gWij * p[None, :]).sum(axis=1)
    return rho, grho, W, gWij


def df_pou_force_and_energy_1d(ctmqc_env, h=None, use_energy_driver=True):
    """
    PoU (SPH) 'quantum momentum' surrogate and pairwise antisymmetric CT force,
    giving a conservative internal energy U_density.
    """
    R = _np.asarray(ctmqc_env["pos"], float).ravel()
    V = _np.asarray(ctmqc_env["vel"], float).ravel()
    M = float(_np.asarray(ctmqc_env["mass"]).ravel()[0])
    E = _np.asarray(ctmqc_env["E"], float)
    w = _np.asarray(ctmqc_env["adPops"], float)
    nrep = R.size

    if h is None:
        sigma = _np.asarray(ctmqc_env.get("sigma", 1.0), float).ravel()
        if _np.any(sigma > 0):
            h = float(_np.median(sigma[sigma > 0]))
        else:
            h = 1.0
    h = max(h, 1e-8)

    p = _np.ones(nrep, float)
    rho, grho, W, gWij = _sph_density_grad_1d(R, h, p=p)
    rho = _np.where(rho > 1e-14, rho, 1e-14)
    q = grho / rho

    Ebar = (w * E).sum(axis=1)
    dE = E - Ebar[:, None]
    DeltaE = (w * (dE ** 2)).sum(axis=1)

    a_i = DeltaE / rho
    A = p[None, :] * a_i[:, None]
    F_pair = -0.5 * (A * gWij - A.T * (-gWij))
    F_df = F_pair.sum(axis=1)

    if use_energy_driver:
        dt = float(ctmqc_env["dt"])
        Pnuc = _np.dot(F_df, V)
        U_prev = float(ctmqc_env.get("U_density_tm", 0.0))
        U_now = U_prev - Pnuc * dt
        ctmqc_env["U_density_tm"] = U_now
        return F_df, U_now
    else:
        return F_df, float(ctmqc_env.get("U_density_tm", 0.0))


def df_pou_ct_force_and_power_1d(ctmqc_env, h=None):
    """
    Full CT replacement force F_ct (treated as F_qm) and its local power P_i.
    """
    R = np.asarray(ctmqc_env["pos"], float).ravel()
    V = np.asarray(ctmqc_env["vel"], float).ravel()
    if h is None:
        sigma = np.asarray(ctmqc_env.get("sigma", 1.0), float).ravel()
        if np.any(sigma > 0):
            h = float(np.median(sigma[sigma > 0]))
        else:
            h = 1.0
    h = max(float(h), 1e-8)

    nrep = R.size
    p = np.ones(nrep, float)
    rho, grho, W, gWij = _sph_density_grad_1d(R, h, p=p)
    rho = np.where(rho > 1e-14, rho, 1e-14)
    q = grho / rho     #  Unused variables left for legacy consistency

    E = np.asarray(ctmqc_env["E"], float)
    w = np.asarray(ctmqc_env["adPops"], float)
    Ebar = (w * E).sum(axis=1)
    dE = E - Ebar[:, None]
    DeltaE = (w * (dE ** 2)).sum(axis=1)

    a_i = DeltaE / rho
    A = p[None, :] * a_i[:, None]
    F_pair = -0.5 * (A * gWij - A.T * (-gWij))
    F_ct = F_pair.sum(axis=1)
    P_i = -F_ct * V
    return F_ct, P_i
