from __future__ import print_function

import numpy as np
from QM_utils import calc_ad_frc


def trans_diab_to_adiab(ctmqc_env):
    """
    Will transform the diabatic coefficients to adiabatic ones
    """
    nrep = ctmqc_env['nrep']

    for irep in range(nrep):
        u = ctmqc_env['u'][irep]
        U = ctmqc_env['U'][irep]
        ctmqc_env['C'][irep] = np.matmul(np.array(U.T),
                                         np.array(u))


def trans_adiab_to_diab(ctmqc_env):
    """
    Will transform the adiabatic coefficients to diabatic ones
    """
    nrep = ctmqc_env['nrep']

    for irep in range(nrep):
        C = ctmqc_env['C'][irep]
        U = ctmqc_env['U'][irep]

        ctmqc_env['u'][irep] = np.matmul(np.array(U),
                                         np.array(C))


def renormalise_all_coeffs(coeff):
    """
    Will renormalise all the coefficients for replica I, atom v.
    """
    nrep, _ = np.shape(coeff)
    norms = np.linalg.norm(coeff, axis=1)
    for I in range(nrep):
        coeff[I, :] = coeff[I, :] / norms[I]

    return coeff


def calc_ad_pops(C, ctmqc_env=False):
    """
    Will calculate the adiabatic populations of 1 replica given the coefficient
    C
    """
    if ctmqc_env is not False:
        nstate = ctmqc_env['nstate']
        if len(C) != nstate or len(np.shape(C)) != 1:
            raise SystemExit("Incorrect Shape for adiab coeff in calc_ad_pops")
    else:
        nstate = len(C)
    pops = np.zeros(nstate)
    for istate in range(nstate):
        pops[istate] = np.linalg.norm(C[istate])
    return pops**2


def get_diffVal(var, var_tm, ctmqc_env):
    """
    Will get the necessary variables to do the linear interpolation.
    """
    dvar_E = (var - var_tm) / float(ctmqc_env['elec_steps'])
    return dvar_E


def makeX_diab_ehren(H):
    """
    Will make the diabatic X matrix
    """
    return -1j * H

def NACV_QM_contribution(Qlk, C, NACV):
    #def NACV_QM_contribution(ad_frcs, NACV, QM, E, sigma):
    """
    Will add on the NACV*quantum momentum terms to XF contributions
    To ensure I have done it right, I will assume two states.
    """
    #pos = ctmqc_env['pos'][irep]

    #ad_frcs = calc_ad_frc(pos, ctmqc_env)
    #E = ctmqc_env['E'][irep]
    #sigma = ctmqc_env['sigma'][irep]
    #QM = ctmqc_env['Qlk'][irep]
    #NACV = ctmqc_env['NACV'][irep]

    #nstates = len(C)
    nstates= 2
    Xqm = np.zeros((nstates, nstates), dtype = complex)
   
    #Xqm[0,0] = 1j*sigma*ad_frcs[0]*QM[0,1]
    #Xqm[0,0] = 1j*sigma*ad_frcs[1]*QM[0,1]

    #Xqm[0,1] = -(E[0]-E[1])*NACV[0,1]*sigma*QM[0,1]
    #Xqm[1,0] = -(E[1]-E[0])*NACV[1,0]*sigma*QM[0,1]



    Xqm[0,0] = 2 * np.imag(np.conjugate(C[0]) * C[1]) * NACV[0,1] * Qlk[0,1]
    Xqm[1,1] = 2 * np.imag(np.conjugate(C[0]) * C[1]) * NACV[0,1] * Qlk[0,1] 

    Xqm[0,1] = 1j * (Qlk[0,1] * NACV[0,1])
    Xqm[1,0] = 1j * (Qlk[1,0] * NACV[1,0])

    #Xqm

    #print(abs(Xqm[1,0]))
    return Xqm


def do_diab_prop(ctmqc_env):
    """
    Will propagate the coefficients in the diabatic basis (without the
    diabatic NACE)

    N.B. Is just Ehrenfest at the moment
    """
    for irep in range(ctmqc_env['nrep']):
        H = np.matrix(ctmqc_env['H_tm'][irep])
        dH_E = get_diffVal(ctmqc_env['H'][irep], H, ctmqc_env)

        U = np.matrix(ctmqc_env['U_tm'][irep])
        dU_E = get_diffVal(ctmqc_env['U'][irep], U, ctmqc_env)

        QM = ctmqc_env['Qlk_tm'][irep]
        dQM_E = get_diffVal(ctmqc_env['Qlk'][irep], QM, ctmqc_env)

        f = ctmqc_env['adMom_tm'][irep]
        df_E = get_diffVal(ctmqc_env['adMom'][irep], f, ctmqc_env)

        adPops = np.conjugate(ctmqc_env['C'][irep]) * ctmqc_env['C'][irep]
        doQM = abs(QM[0, 1]) > 1e-10

        X1 = makeX_diab_ehren(H)
        if doQM: X1 -= makeX_diab_QM(QM, f, U, adPops)
        for Estep in range(ctmqc_env['elec_steps']):
            H += 0.5 * dH_E
            U += 0.5 * dU_E
            QM += 0.5 * dQM_E
            f += 0.5 * df_E
            X12 = makeX_diab_ehren(H)
            if doQM: X12 -= makeX_diab_QM(QM, f, U, adPops)

            X2 = makeX_diab_ehren(H)
            if doQM: X2 -= makeX_diab_QM(QM, f, U, adPops)

            H += 0.5 * dH_E
            U += 0.5 * dU_E
            QM += 0.5 * dQM_E
            f += 0.5 * df_E
            ctmqc_env['u'][irep] = __RK4(ctmqc_env['u'][irep], X1.A, X12.A,
                                         X2.A, ctmqc_env)

            C = np.matmul(np.array(U.T), ctmqc_env['u'][irep])
            adPops = np.conjugate(C) * C

            X1 = X2[:]

        lin_interp_check(ctmqc_env['H'][irep], H, "Hamiltonian")
        lin_interp_check(ctmqc_env['adMom'][irep], f, "Adiabatic Momentum")
        lin_interp_check(ctmqc_env['Qlk'][irep], QM, "Quantum Momentum")
#        lin_interp_check(ctmqc_env['U'][irep], U, "Quantum Momentum")


def makeX_diab_QM(Qlk, f, U, adPops):
    """
    Will make the diabatic X matrix for the full quantum momentum propagation.

    N.B. only give Ehrenfest atm
    """
    nstates = len(adPops)
    Xqm = np.zeros((nstates, nstates), dtype=complex)

    # make X
    for l in range(nstates):

        for k in range(nstates):
            Xqm[l, l] += Qlk[l, k] * (f[k] - f[l]) * adPops[k]

    # Check the Xqm term (using norm conservation)
    if np.sum(Xqm * adPops) > 1e-10:
        print("\n\nQM: ", Qlk, "\n")
        print("f: ", f, "\n")
        print("adPops: ", adPops, "\n")
        print("Xqm: ", Xqm, "\n")
        print("Xqm * adPops: ", Xqm * adPops, "\n")
        raise SystemExit("ERROR: MakeX, sum Xqm != 0")

    Xqm = np.matmul(U, np.matmul(Xqm, U.T))

    return Xqm


def lin_interp_check(oldVal, interpVal, name):
    """
    Will check if the linear interpolation went well for the named variable
    """
    if np.max(oldVal) > 1e-9:
        if abs(np.max(oldVal - interpVal)/np.max(oldVal)) > 1e-3:
            print("\n\nOld Value = ", oldVal)
            print("\n\nInterpolated Value = ", interpVal)
            print("\n\nDifference = ", oldVal - interpVal)
            print("Quantity = %s" % name)
            raise SystemExit("Something went wrong with the linear " +
                                 "interpolation of the %s" % name)



def makeX_adiab_ehren(NACV, vel, E):
    """
    Will make the adiabatic X matrix
    """
    X = (-1j * np.identity(2) * E) - (NACV * vel)
    return X


def do_adiab_prop_DSH(ctmqc_env):
    #Calculate the averages of the transition matrix over trajectories 
    QM_list = []
    dQM_E_list = []
    f_list = []
    df_E_list = []
    adPops_list = []
    for irep in range(ctmqc_env['nrep']):
        QM_list.append(ctmqc_env['Qlk_tm'][irep])
        dQM_E_list.append(get_diffVal(ctmqc_env['Qlk'][irep], ctmqc_env['Qlk_tm'][irep], ctmqc_env))
        
        f_list.append(ctmqc_env['adMom_tm'][irep])
        df_E_list.append(get_diffVal(ctmqc_env['adMom'][irep], ctmqc_env['adMom_tm'][irep], ctmqc_env))
    
        adPops_list.append(abs(ctmqc_env['C'][irep]) * abs(ctmqc_env['C'][irep]))
    
    QM_list = np.array(QM_list)
    dQM_E_list = np.array(dQM_E_list)
    f_list = np.array(f_list)
    df_E_list = np.array(df_E_list)
    adPops_list = np.array(adPops_list)
    
    
    for irep in range(ctmqc_env['nrep']):
        v = ctmqc_env['vel_tm'][irep]
        dv_E = get_diffVal(ctmqc_env['vel'][irep], v, ctmqc_env)

        E = ctmqc_env['E_tm'][irep]
        dE_E = get_diffVal(ctmqc_env['E'][irep], E, ctmqc_env)

        NACV = ctmqc_env['NACV_tm'][irep]
        dNACV_E = get_diffVal(ctmqc_env['NACV'][irep], NACV, ctmqc_env)

        QM = ctmqc_env['Qlk_tm'][irep]
        dQM_E = get_diffVal(ctmqc_env['Qlk'][irep], QM, ctmqc_env)

        f = ctmqc_env['adMom_tm'][irep]
        df_E = get_diffVal(ctmqc_env['adMom'][irep], f, ctmqc_env)

        
        #adPops = np.conjugate(ctmqc_env['C'][irep]) * ctmqc_env['C'][irep]
        adPops = abs(ctmqc_env['C'][irep]) * abs(ctmqc_env['C'][irep])
        #!!! With the other method this might be why you just get Ehrenfest.
        doQM = abs(QM[0,1])>1e-20
        #abs(QM[0, 1]) > 1e-10
        #threshold = 0.1
        
        
        
        X1 = makeX_adiab_ehren(NACV, v, E)
        if doQM: X1 -= makeX_adiab_Qlk(QM, f, adPops) - QM*makeX_avg_adiab_Qlk(QM_list, f_list, adPops_list)*adPops 
        for Estep in range(ctmqc_env['elec_steps']):
            E += 0.5 * dE_E
            NACV += 0.5 * dNACV_E
            v += 0.5 * dv_E
            X12 = makeX_adiab_ehren(NACV, v, E)

            E = E + 0.5 * dE_E
            NACV = NACV + 0.5 * dNACV_E
            v = v + 0.5 * dv_E
            X2 = makeX_adiab_ehren(NACV, v, E)
            #This block needs to be calculated first so that it doesn't use the updated values for the adiabatic momentum and mess up the interpolation check.       
            #----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
            if doQM:
                QM += 0.5 * dQM_E
                f += 0.5 * df_E
                QM_list += 0.5 * dQM_E_list
                f_list += 0.5 * df_E_list
                X12 -= makeX_adiab_Qlk(QM, f, adPops) - QM*makeX_avg_adiab_Qlk(QM_list, f_list, adPops_list)*adPops 
 
                QM += 0.5 * dQM_E
                f += 0.5 * df_E
                QM_list += 0.5 * dQM_E_list
                f_list += 0.5 * df_E_list
                X2 -= makeX_adiab_Qlk(QM, f, adPops) - QM*makeX_avg_adiab_Qlk(QM_list, f_list, adPops_list)*adPops 
            #print(abs(X1.flatten()))
# =============================================================================
#             if any([abs(X1.flatten()),abs(X12.flatten()),abs(X2.flatten())][0]>threshold):
#                 #sgn = X1[0,0]+X12[0,0]+X2[0,0]-X1[1,1]-X12[1,1]-X2[1,1]
#                 print('Surface Hopping')
#                 ctmqc_env['C'][irep][0] = np.round(ctmqc_env['C'][irep][0])
#                 ctmqc_env['C'][irep][1] = np.round(ctmqc_env['C'][irep][1])
# =============================================================================
                #if sgn>0:
                #    ctmqc_env['C'][irep][0] = 1
                #    ctmqc_env['C'][irep][1] = 0
                #else:
                #    ctmqc_env['C'][irep][1] = 1
                #    ctmqc_env['C'][irep][0] = 0                    
                #print('the')
                
                
        #if ctmqc_env['Qlk_type'] == 'GWP_with_correction':
            #if any(ctmqc_env['C_tm'][irep]) !=0:
                #Subtracting mean of the same matrix, which should occur at each stage of the RK4 method
# =============================================================================
#                 X1 += 1/(2*ctmqc_env['nrep']*np.conj(ctmqc_env['C_tm'][irep])+1e-90j)*g1
#                 #Subtracting mean of the same matrix, which should occur at each stage of the RK4 method
#                 X12 += 1/(2*ctmqc_env['nrep']*np.conj(ctmqc_env['C_tm'][irep])+1e-90j)*g12
#                 #Subtracting mean of the same matrix, which should occur at each stage of the RK4 method
#                 X2 += 1/(2*ctmqc_env['nrep']*np.conj(ctmqc_env['C_tm'][irep])+1e-90j)*g2    
# =============================================================================
            
            #else:
            coeff = __RK4(ctmqc_env['C'][irep], X1, X12, X2,
                          ctmqc_env)
            ctmqc_env['C'][irep] = coeff
        
            X1 = X2[:]

#        lin_interp_check(ctmqc_env['H'][irep], H, "Hamiltonian")

        lin_interp_check(ctmqc_env['NACV'][irep], NACV, "NACV")
        lin_interp_check(ctmqc_env['E'][irep], E, "Energy")
        lin_interp_check(ctmqc_env['vel'][irep], v, "Velocity")
        if doQM:
           lin_interp_check(ctmqc_env['adMom'][irep], f, "Adiabatic Momentum")
           lin_interp_check(ctmqc_env['Qlk'][irep], QM, "Quantum Momentum")


def do_adiab_prop(ctmqc_env):
    """
    Will actually carry out the propagation of the coefficients
    """       
            
    for irep in range(ctmqc_env['nrep']):
        v = ctmqc_env['vel_tm'][irep]
        dv_E = get_diffVal(ctmqc_env['vel'][irep], v, ctmqc_env)

        E = ctmqc_env['E_tm'][irep]
        dE_E = get_diffVal(ctmqc_env['E'][irep], E, ctmqc_env)


        NACV = ctmqc_env['NACV_tm'][irep]
        dNACV_E = get_diffVal(ctmqc_env['NACV'][irep], NACV, ctmqc_env)

        QM = ctmqc_env['Qlk_tm'][irep]
        dQM_E = get_diffVal(ctmqc_env['Qlk'][irep], QM, ctmqc_env)
        
        if ctmqc_env['do_EC']:
           f = ctmqc_env['adMom_EC_tm'][irep]
           df_E = get_diffVal(ctmqc_env['adMom_EC'][irep], f, ctmqc_env)
        else:
           f = ctmqc_env['adMom_tm'][irep]
           df_E = get_diffVal(ctmqc_env['adMom'][irep], f, ctmqc_env)

        
        #adPops = np.conjugate(ctmqc_env['C'][irep]) * ctmqc_env['C'][irep]
        adPops = abs(ctmqc_env['C'][irep]) * abs(ctmqc_env['C'][irep])
        #!!! With the other method this might be why you just get Ehrenfest.
        doQM = abs(QM[0,1])>1e-20
        #doQM = False
        doQM_NACV = ctmqc_env['doQM_NACV']
        #NACV *=1/3
        #abs(QM[0, 1]) > 1e-10


        # #!!! Gradient switch method 
        # if ctmqc_env['do_EC']:
        #    if ctmqc_env['grad_switch'] and ctmqc_env['mass']*(ctmqc_env['vel'][irep])**2>ctmqc_env['denom_thresh'] and ctmqc_env['mass']*(ctmqc_env['vel_tm'][irep])**2>ctmqc_env['denom_thresh']:
        #       f = ctmqc_env['adMom_EC_tm'][irep]
        #       df_E = get_diffVal(ctmqc_env['adMom_EC'][irep], f, ctmqc_env)
        #    else:
        #       f = np.array([0.0, 0.0])
        #       df_E = np.array([0.0, 0.0])
             
        #!!! Gradient switch method 
        if ctmqc_env['do_EC']:
            if ctmqc_env['grad_switch']:
                if ctmqc_env['mass']*(ctmqc_env['vel'][irep])**2>ctmqc_env['denom_thresh'] and ctmqc_env['mass']*(ctmqc_env['vel_tm'][irep])**2>ctmqc_env['denom_thresh']:
                    f = ctmqc_env['adMom_EC_tm'][irep]
                    df_E = get_diffVal(ctmqc_env['adMom_EC'][irep], f, ctmqc_env)    
                else:
                    f = np.array([0.0, 0.0])
                    df_E = np.array([0.0, 0.0])
            else:
                f = ctmqc_env['adMom_EC_tm'][irep]
                df_E = get_diffVal(ctmqc_env['adMom_EC'][irep], f, ctmqc_env)        
            
        #!!!

         
        X1 = makeX_adiab_ehren(NACV, v, E)
        
        if doQM: 
           X1 -= makeX_adiab_Qlk(QM, f, adPops)
           
           if doQM_NACV: 
              X1 += NACV_QM_contribution(QM, ctmqc_env['C'][irep], NACV)  
              #X1 += NACV_QM_contribution(df_E/ctmqc_env['dt'], NACV, QM, E, ctmqc_env['sigma'][irep])  

        for Estep in range(ctmqc_env['elec_steps']):
            E += 0.5 * dE_E
            NACV += 0.5 * dNACV_E
            v += 0.5 * dv_E
            X12 = makeX_adiab_ehren(NACV, v, E)


            E = E + 0.5 * dE_E
            NACV = NACV + 0.5 * dNACV_E
            v = v + 0.5 * dv_E
            X2 = makeX_adiab_ehren(NACV, v, E)

            #This block needs to be calculated first so that it doesn't use the updated values for the adiabatic momentum and mess up the interpolation check.       
            #----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
            if doQM:
                QM += 0.5 * dQM_E
                f += 0.5 * df_E
                X12 -= makeX_adiab_Qlk(QM, f, adPops) 

                if doQM_NACV:
                   NACV = NACV - 0.5 * dNACV_E
                   E = E - 0.5 * dE_E
                   X12 += NACV_QM_contribution(QM, ctmqc_env['C'][irep], NACV)
                   #X12 += NACV_QM_contribution(df_E/ctmqc_env['dt'], NACV, QM, E, ctmqc_env['sigma'][irep])  


 
                QM += 0.5 * dQM_E
                f += 0.5 * df_E
                X2 -= makeX_adiab_Qlk(QM, f, adPops)

                if doQM_NACV:
                   NACV = NACV + 0.5 * dNACV_E
                   E = E + 0.5 * dE_E
                   X2 += NACV_QM_contribution(QM, ctmqc_env['C'][irep], NACV)
                   #X2 += NACV_QM_contribution(df_E/ctmqc_env['dt'], NACV, QM, E, ctmqc_env['sigma'][irep])  

                   

        
        #if ctmqc_env['Qlk_type'] == 'GWP_with_correction':
            #if any(ctmqc_env['C_tm'][irep]) !=0:
                #Subtracting mean of the same matrix, which should occur at each stage of the RK4 method
# =============================================================================
#                 X1 += 1/(2*ctmqc_env['nrep']*np.conj(ctmqc_env['C_tm'][irep])+1e-90j)*g1
#                 #Subtracting mean of the same matrix, which should occur at each stage of the RK4 method
#                 X12 += 1/(2*ctmqc_env['nrep']*np.conj(ctmqc_env['C_tm'][irep])+1e-90j)*g12
#                 #Subtracting mean of the same matrix, which should occur at each stage of the RK4 method
#                 X2 += 1/(2*ctmqc_env['nrep']*np.conj(ctmqc_env['C_tm'][irep])+1e-90j)*g2    
# =============================================================================
            
            ctmqc_env['C'][irep]
            coeff = __RK4(ctmqc_env['C'][irep], X1, X12, X2,
                          ctmqc_env)
    
            if np.sum(abs(coeff)**2)>5:
                print(NACV, dNACV_E)
            ctmqc_env['C'][irep] = coeff

            X1 = X2[:]

#        lin_interp_check(ctmqc_env['H'][irep], H, "Hamiltonian")

        lin_interp_check(ctmqc_env['NACV'][irep], NACV, "NACV")
        lin_interp_check(ctmqc_env['E'][irep], E, "Energy")
        lin_interp_check(ctmqc_env['vel'][irep], v, "Velocity")
        if doQM:
           #lin_interp_check(ctmqc_env['adMom'][irep], f, "Adiabatic Momentum")
           lin_interp_check(ctmqc_env['Qlk'][irep], QM, "Quantum Momentum")

#        print("VARS")
#        print("----")
#        print("iter = ", ctmqc_env['iter'])
#        print("----")
#        print("Vel = ", v)
#        print("dv = ", dv_E)
#        print("----")
#        print("E = ", E)
#        print("dE = ", dE_E)
#        print("----")
#        print("dlk = ", NACV)
#        print("d_dlk = ", dNACV_E)
#        print("----")
#        print("H = ", ctmqc_env['H'][irep])
#        print("----")
#        print("|C|^2 = ", np.conjugate(ctmqc_env['C'][irep]) * ctmqc_env['C'][irep])
#        print("----")
#        print("Qlk_t = ", QM[0, 1])
#        print("Qlk_tp = ", ctmqc_env['Qlk'][irep][0, 1])
#        print("dQlk = ", dQM_E)
#        print("----")
#        print("f_t = ", f)
#        print("f_tp = ", ctmqc_env['adMom'][irep])
#        print("df = ", df_E)
#        print("END VARS")
#        raise SystemExit("BREAK")
#    raise SystemExit("BREAK")

def makeX_avg_adiab_Qlk(Qlk_list, f_list, adPops_list):
    """
    Will calculate the average transitin matrix across trajectories which is subtracted off during the propogation of the coefficients to prevent spurious charge trasfer.
    """
    nstates = len(adPops_list[0])
    Xqm = np.zeros((nstates, nstates), dtype=complex)
    nrep = len(Qlk_list[:,0,0])
    # make X
    if abs(np.sum(adPops_list[:,0]*adPops_list[:,1]*(Qlk_list[:,0,1])**2))>1e-3:
        for i in range(nrep):
            for l in range(nstates):
                
                for k in range(nstates):
                    Xqm[l, l] += Qlk_list[i,l, k] * (f_list[i,k] - f_list[i,l]) * adPops_list[i,k]*adPops_list[i,l]     
            Xqm /= np.sum(adPops_list[:,0]*adPops_list[:,1]*(Qlk_list[:,0,1])**2)
    else:
        pass
    return Xqm

def makeX_adiab_Qlk(Qlk, f, adPops):
    """
    Will make the adiabatic X matrix with Qlk
    """
    nstates = len(adPops)
    Xqm = np.zeros((nstates, nstates), dtype=complex)

    # make X
    for l in range(nstates):

        for k in range(nstates):
            Xqm[l, l] += Qlk[l, k] * (f[k] - f[l]) * adPops[k]

     #Check the Xqm term (using norm conservation)
    #if np.sum(Xqm * adPops) > 1e-10:
        #print("\n\nQM: ", Qlk, "\n")
        #print("f: ", f, "\n")
        #print("adPops: ", adPops, "\n")
        #print("Xqm: ", Xqm, "\n")
        #print("Xqm * adPops: ", Xqm * adPops, "\n")
        #raise SystemExit("ERROR: MakeX, sum Xqm != 0")

    return Xqm

def makeX_adiab_Qlk_update(Qlk_update, f, QP_update, adPops):
    """
    Will make the adiabatic X vector with Ql
    """
    nstates = len(adPops)
    Xqm = np.zeros((nstates, nstates), dtype=complex)

    # make X
    for l in range(nstates):
        for k in range(nstates):
            Xqm[l, l]+= Qlk_update[l, k] * (f[k] - f[l] + QP_update[l, k]) * adPops[k]
    #print(np.sum(Xqm*adPops))
    # Check the Xqm term (using norm conservation)
# =============================================================================
#     if np.sum(Xqm * adPops) > 1e-10:
#         print("\n\nQM: ", Qlk, "\n")
#         print("f: ", f, "\n")
#         print("adPops: ", adPops, "\n")
#         print("Xqm: ", Xqm, "\n")
#         print("Xqm * adPops: ", Xqm * adPops, "\n")
#         raise SystemExit("ERROR: MakeX, sum Xqm != 0")
# =============================================================================

    return Xqm

def do_adiab_prop_update(ctmqc_env):
    """
    Will actually carry out the propagation of the coefficients using update rule.
    """
    for irep in range(ctmqc_env['nrep']):
        v = ctmqc_env['vel_tm'][irep]
        dv_E = get_diffVal(ctmqc_env['vel'][irep], v, ctmqc_env)

        E = ctmqc_env['E_tm'][irep]
        dE_E = get_diffVal(ctmqc_env['E'][irep], E, ctmqc_env)

        NACV = ctmqc_env['NACV_tm'][irep]
        dNACV_E = get_diffVal(ctmqc_env['NACV'][irep], NACV, ctmqc_env)

        QM = ctmqc_env['Qlk_update_tm'][irep]
        dQM_E = get_diffVal(ctmqc_env['Qlk_update'][irep], QM, ctmqc_env)
        
        QP = ctmqc_env['QP_update_tm'][irep] 
        dQP_E = get_diffVal(ctmqc_env['QP_update'][irep], QP, ctmqc_env)

        f = ctmqc_env['adMom_tm'][irep]
        df_E = get_diffVal(ctmqc_env['adMom'][irep], f, ctmqc_env)


        adPops = np.conjugate(ctmqc_env['C'][irep]) * ctmqc_env['C'][irep]
        doQM = True
        #abs(QM[0, 1]) > 1e-10

        X1 = makeX_adiab_ehren(NACV, v, E)
        if doQM: X1 -= makeX_adiab_Qlk_update(QM, f, QP, adPops)
        for Estep in range(ctmqc_env['elec_steps']):
            E += 0.5 * dE_E
            NACV += 0.5 * dNACV_E
            v += 0.5 * dv_E
            X12 = makeX_adiab_ehren(NACV, v, E)

            E = E + 0.5 * dE_E
            NACV = NACV + 0.5 * dNACV_E
            v = v + 0.5 * dv_E
            X2 = makeX_adiab_ehren(NACV, v, E)
            if doQM:
                QM += 0.5 * dQM_E
                QP += 0.5 * dQP_E
                f += 0.5 * df_E
                X12 -= makeX_adiab_Qlk_update(QM, f, QP, adPops)

                QM += 0.5 * dQM_E
                QP += 0.5 * dQP_E
                f += 0.5 * df_E
                X2 -= makeX_adiab_Qlk_update(QM, f, QP, adPops)

            coeff = __RK4(ctmqc_env['C'][irep], X1, X12, X2,
                          ctmqc_env)
            ctmqc_env['C'][irep] = coeff

            X1 = X2[:]
# =============================================================================
# #        lin_interp_check(ctmqc_env['H'][irep], H, "Hamiltonian")
#         lin_interp_check(ctmqc_env['NACV'][irep], NACV, "NACV")
#         lin_interp_check(ctmqc_env['E'][irep], E, "Energy")
#         lin_interp_check(ctmqc_env['vel'][irep], v, "Velocity")
#         if doQM:
#            lin_interp_check(ctmqc_env['adMom'][irep], f, "Adiabatic Momentum")
#            lin_interp_check(ctmqc_env['Qlk'][irep], QM, "Quantum Momentum")
# =============================================================================

def __RK4(coeff, X1, X12, X2, ctmqc_env):
    """
    Will carry out the RK4 algorithm to propagate the coefficients
    """
    dTe = ctmqc_env['dt'] / float(ctmqc_env['elec_steps'])
    coeff = np.array(coeff)

    K1 = np.array(dTe * np.matmul(X1, coeff))
    K2 = np.array(dTe * np.matmul(X12, coeff + K1/2.))
    K3 = np.array(dTe * np.matmul(X12, coeff + K2/2.))
    K4 = np.array(dTe * np.matmul(X2, coeff + K3))

    Ktot = (1./6.) * (K1 + (2.*K2) + (2.*K3) + K4)
#    print(Ktot, "\n")
    coeff = coeff + Ktot

    return coeff


