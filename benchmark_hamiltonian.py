from __future__ import print_function

import numpy as np

# ---------------------------------------------------------------------------
# Hamiltonian building script for the Blumberger Group CTMQC - v1
# Contributors: M. Ellis, A. Dines, B.S. Humphries, P(CN). Ng
# Date last edited: 25.11.25, by BSH
# ---------------------------------------------------------------------------

# BSH NB: THe functions in this script use np.matrix in place of np.array in many
# places. This is essentially an old form of an array in numpy but which is enforced
# as a 2D object. This is currently left as np.matrix, but it might be good to move
# to consistent use of np.array at some point in the future. 

def create_H1(x, A=0.03, B=0.4, C=0.005, D=0.3):
    """
    Create the Hamiltonian in Tully Model 1
    """
    V11 = A * np.tanh(B * x)
    V22 = -V11
    V12 = C * np.exp(-D * (x**2))

    return np.matrix([[V11, V12], [V12, V22]])


def create_H2(x, A=0.1, B=0.28, C=0.015, D=0.06, E0=0.05):
    """
    Create the Hamiltonian in Tully Model 2
    """
    V11 = 0
    V22 = -A * np.exp(-B * (x**2)) + E0
    V12 = C * np.exp(-D * (x**2))

    return np.matrix([[V11, V12], [V12, V22]])


def create_H3(x, A=6e-4, B=0.1, C=0.9):
    """
    Create the Hamiltonian in Tully Model 3
    """
    V11 = A
    if x <= 0:
        V12 = B * np.exp(C * x)
    else:
        V12 = B * (2 - np.exp(-C * x))
    V22 = -V11

    return np.matrix([[V11, V12], [V12, V22]])


def create_H4(x, A=6e-4, B=0.1, C=0.9, D=4):
    """
    Create the Hamiltonian in Tully Model 3
    """
    V11 = A
    V22 = -V11
    if x <= -D:
        V12 = B * (-np.exp(C * (x - D)) + np.exp(C * (x + D)))
    elif x >= D:
        V12 = B * (np.exp(-C * (x - D)) - np.exp(-C * (x + D)))
    else:
        V12 = B * (2 - np.exp(C * (x - D)) - np.exp(-C * (x + D)))
    V21 = V12 # BSH updated to include V21.

    return np.matrix([[V11, V12], [V21, V22]]) #np.matrix([[V11, V12], [V12, V22]]) # BSH updated to include V21.


def create_SB(x, Omega=1, Delta=0.1, alpha=1, epsilon=0):
    """
    Create parabolic PESs for the spin-boson model
    """
    V11 = 1 / 2 * (Omega * x) ** 2 + alpha * x + epsilon
    V22 = 1 / 2 * (Omega * x) ** 2 - alpha * x - epsilon
    V12 = Delta
    V21 = Delta

    return np.matrix([[V11, V12], [V21, V22]]) #np.matrix([[V11, V12], [V12, V22]]) # BSH updated to include V21.


def create_SB_inverted(x, Omega=1 / 4, Delta=10 ** (-7 / 5),
                       Lambda=12, epsilon=-14.4):
    """
    Creates the spin-boson model in the appropriate form for comparison to the
    MASH vs. Marcus theory results. Be careful to use the correct mass, since the
    ET rates are in mass-weighted coordinates
    """
    V11 = 1 / 2 * Omega**2 * (x + np.sqrt(Lambda / (2 * Omega**2)))**2 + epsilon / 2
    V22 = 1 / 2 * Omega**2 * (x - np.sqrt(Lambda / (2 * Omega**2)))**2 - epsilon / 2
    V12 = Delta
    V21 = Delta

    return np.matrix([[V11, V12], [V21, V22]]) #np.matrix([[V11, V12], [V12, V22]]) # BSH updated to include V21.


def create_SB_ELM(
    x,
    M=1 / ((0.0077464) ** 2 * 2 * 0.0036749308136649),
    Omega=0.0077464,
    Delta=50 / 8 * 0.000293994465093192,
    Lambda=0.0036749308136649,
    epsilon=0,
):
    """
    Creates the spin-boson model in the appropriate form to compare to the ELM
    dimer. I treat the energy gap as the reaction coordinate so there is no mass
    weighting.
    """
    # DeltaE = 2*M*Omega**2*Lambda*x*np.sqrt(Lambda/(2*M*Omega**2))
    # DeltaE = x
    V11 = 1 / (4 * Lambda) * (x - (Lambda + epsilon))**2
    V22 = 1 / (4 * Lambda) * (x - (-Lambda + epsilon))**2 + epsilon
    V12 = Delta
    V21 = Delta

    return np.matrix([[V11, V12], [V21, V22]]) #np.matrix([[V11, V12], [V12, V22]]) # BSH updated to include V21.


def create_SB_ET(
    x,
    Omega=(1 / np.sqrt(2)) * np.sqrt(0.0036749308136649),
    Delta=0.000293994465093192,
    Lambda=0.0036749308136649,
    epsilon=0,
):
    """
    Creates the spin-boson model in the appropriate form for comparison to the
    MASH vs. Marcus theory results. Be careful to use the correct mass, since the
    ET rates are in mass-weighted coordinates
    """
    V11 = 1 / 2 * Omega**2 * (x + np.sqrt(Lambda / (2 * Omega**2)))**2 + epsilon / 2
    V22 = 1 / 2 * Omega**2 * (x - np.sqrt(Lambda / (2 * Omega**2)))**2 - epsilon / 2
    V12 = Delta
    V21 = Delta

    return np.matrix([[V11, V12], [V21, V22]]) #np.matrix([[V11, V12], [V12, V22]]) # BSH updated to include V21.


def create_SB_for_NQE(x, Omega=1, Delta=1.26, alpha=3.5, epsilon=0):
    """
    Spin boson model to compare with CTMQC-NQE paper
    """
    V11 = 1 / 2 * (Omega * x) ** 2 + alpha * x + epsilon
    V22 = 1 / 2 * (Omega * x) ** 2 - alpha * x - epsilon
    V12 = Delta
    V21 = Delta

    return np.matrix([[V11, V12], [V21, V22]]) #np.matrix([[V11, V12], [V12, V22]]) # BSH updated to include V21.


def create_ASB(x, x_bar=5, Omega=1, Delta=1, alpha=0.5, epsilon=0):
    """
    Create the anharmonic spin-boson model form the MASH paper
    """
    V11 = 1 / 2 * (
        1 / 2 * (Omega * x) ** 2 + np.exp(-Omega * (x - x_bar))
    ) + alpha / 2 * (
        1 / 2 * (Omega * x) ** 2 - np.exp(-Omega * (x - x_bar))
    )
    V22 = 1 / 2 * (
        1 / 2 * (Omega * x) ** 2 + np.exp(-Omega * (x - x_bar))
    ) - alpha / 2 * (
        1 / 2 * (Omega * x) ** 2 - np.exp(-Omega * (x - x_bar))
    )
    V12 = Delta
    V21 = Delta

    return np.matrix([[V11, V12], [V21, V22]]) #np.matrix([[V11, V12], [V12, V22]]) # BSH updated to include V21. 


def create_H_custom(x, A=0.03, B=0.4, C=0.005, D=0.3):
    """
    Create custom Hamiltonian. (could use this to compare with Agostini's
    papers directly)
    """
    V11 = A * np.tanh(B * x)
    V22 = -V11
    V12 = C * np.exp(-D * (x**2))

    return np.matrix([[V11, V12], [V12, V22]])


def create_Hlin(x, slope=-0.01, Start=-15, Egap=0.05):
    """
    Create a linearly decreasing Hamiltonian with 0 coupling
    """
    V11 = slope * (x - Start)
    V22 = Egap + (slope * (x - Start))
    return np.matrix([[V11, 0], [0, V22]])


def constantHighCouplings(x):
    return np.matrix([[0.03, 0.03], [0.03, -0.03]])


def createManyCross(x):
    """
    Create repeated avoided crossings
    """
    if x > 100:
        x %= 100

    if x < 20:
        return create_H1(x)
    elif 20 <= x < 40:
        return -create_H1(x - 40)
    elif 40 <= x < 80:
        return -create_H1(x - 40)
    else:
        return create_H1(x - 100)


def createBigHam(x):
    if x < 20:
        return create_H1(x)
    elif 20 <= x < 60:
        return create_H4(x - 40, A=0.03, D=5)
    elif 60 <= x:
        H = create_H2(x - 80, E0=0.06)
        H[0, 0] += 0.03
        H[1, 1] = -H[1, 1] + 0.03
        H[1, 1], H[0, 0] = H[0, 0], H[1, 1]
        return -H


def new_M3(x):
    """Creates Model 3 from the CT-TSH paper"""
    a = 3
    k = 0.02
    R_1 = 6
    R_2 = 2
    b = 0.01
    R_3 = 3.875
    Delta = 0
    E_r = 0.16
    V11 = (1 / 2) * k * (x - R_1) ** 2
    V12 = b * np.exp(-a * (x - R_3) ** 2)
    V21 = V12
    V22 = (1 / 2) * k * (x - R_2) ** 2 + Delta
    H = [[V11, V12], [V21, V22]]
    return H


def getEigProps(H, ctmqc_env):
    """
    Wrapper function, fairly defunct, but kept for legacy consistency. 
    """
    return np.linalg.eigh(H)


def calcNACVgradPhi(pos, ctmqc_env):
    """
    Will use a different method to calculate the NACV. This function will
    simply use:
        d = <phil | grad phik>

    This is slightly more unstable because sometimes the eigen solver sometimes
    mixes up the order of the eigenvectors/eigenvalues which causes large
    differences in phi for different pos.
    """
    dx = ctmqc_env["dx"]
    H_x = ctmqc_env["Hfunc"](pos)
    H_xp = ctmqc_env["Hfunc"](pos + dx)

    allU = [np.linalg.eigh(H)[1] for H in (H_xp, H_x)]
    gradU = (allU[1] - allU[0]) / dx

    NACV = np.zeros((2, 2))
    for l in range(2):
        for k in range(l):
            NACV[l, k] = np.dot(allU[1].A[l], gradU.A[k])
            NACV[k, l] = -NACV[l, k]

    # Check the anti-symettry of the NACV
    badNACV = False
    for l in range(len(NACV)):
        for k in range(l + 1, len(NACV)):
            if np.abs(NACV[l, k] + np.conjugate(NACV[k, l])) > 1e-10:
                badNACV = True

    if badNACV:
        print("gradPhi NACV bad switching to gradH")
        NACV = calcNACVgradH(pos, ctmqc_env)
        NACV = 0.5 * (NACV - NACV.T)

    return NACV


def calcNACV(irep, ctmqc_env):
    """
    If we are using model 2 low momentum then use the gradPhi NACV
    """
    pos = ctmqc_env["pos"][irep]

    # !!! change back ==============================
    # return calcNACVgradPhi(pos, ctmqc_env)
    # ================================================
    # if ctmqc_env['tullyModel'] == 2 and ctmqc_env['velInit'] < 0.01:
    # else:
    return calcNACVgradH(pos, ctmqc_env)


def calcNACVgradH(pos, ctmqc_env):
    """
    Will calculate the adiabatic NACV for replica irep
    """
    dx = ctmqc_env["dx"]
    nState = ctmqc_env["nstate"]

    H_xm = ctmqc_env["Hfunc"](pos - dx)
    H_x = ctmqc_env["Hfunc"](pos)
    H_xp = ctmqc_env["Hfunc"](pos + dx)

    allH = [H_xm, H_x, H_xp]
    gradH = np.gradient(allH, dx, axis=0)[1]
    E, U = getEigProps(H_x, ctmqc_env)
    NACV = np.zeros((nState, nState), dtype=complex)
    for l in range(nState):
        for k in range(nState):
            if l != k:
                phil = np.array(U)[l]
                phik = np.array(U)[k]
                NACV[l, k] = np.dot(phil, np.dot(gradH, phik))
                NACV[l, k] /= E[k] - E[l]

    for l in range(len(NACV)):
        for k in range(l + 1, len(NACV)):
            if np.abs(NACV[l, k] + np.conjugate(NACV[k, l])) > 1e-10:
                print("NACV:")
                print(NACV)
                print("NACV[%i, %i]: " % (l, k), NACV[l, k])
                print("NACV[%i, %i]*: " % (l, k), np.conjugate(NACV[k, l]))
                raise SystemExit("NACV not antisymetric!")

    NACV = 0.5 * (NACV - NACV.T)
    return NACV


def test_Hfunc(Hfunc, minX=-15, maxX=15, stride=0.01):
    import matplotlib.pyplot as plt

    allR = np.arange(minX, maxX, stride)
    allH = [Hfunc({}, x) for x in allR]
    allE = [np.linalg.eigh(H)[0] for H in allH]
    allE = np.array(allE)
    plt.plot(allR, allE[:, 0], "g", label=r"E$_{1}^{ad}$")
    plt.plot(allR, allE[:, 1], "b", label=r"E$_{1}^{ad}$")
    plt.show()
    return allH, allE


def test_NACV(Hfunc):
    nrep = 4000
    randomNums = (np.random.random(nrep) * 30) - 15
    ctmqc_env = {
        "dx": 1e-5,
        "nstate": 2,
        "pos": list(sorted(randomNums)),
        "Hfunc": Hfunc,
    }

    allNACV1 = [calcNACV(irep, ctmqc_env) for irep in range(nrep)]
    allNACV2 = [calcNACVgradH(irep, ctmqc_env) for irep in range(nrep)]

    allNACV1 = np.array(allNACV1)
    allNACV2 = np.array(allNACV2)
    diff = np.abs(allNACV1 - allNACV2)

    worstCase = np.max(diff)
    bestCase = np.min(diff)
    avgCase = np.mean(diff)
    std = np.std(diff)

    # import matplotlib.pyplot as plt # Plotting disabled in all scripts that are 
    # not 'plot_benchmark_non_adiabatic.py' 

    print("Worst Case: {0}".format(worstCase))
    print("Best Case: {0}".format(bestCase))
    print("Mean Case: {0} +/- {1}".format(avgCase, std))

    # plt.plot(ctmqc_env['pos'], allNACV1[:, 0, 1], 'k.',
    #          label="calcNACV")
    # plt.plot(ctmqc_env['pos'], allNACV2[:, 0, 1], 'y.',
    #          label="calcNACVgradPhi")
    # plt.legend()
    # plt.show()


# test_Hfunc(create_Hlin)
# test_NACV(create_Hlin)
# test_NACV(create_H1)
# test_NACV(create_H2)
# test_NACV(create_H3)
# test_NACV(create_H4)

