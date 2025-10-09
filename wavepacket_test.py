#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Oct  6 14:37:54 2025

@author: benhumphries
"""

import matplotlib.pyplot as plt
import numpy as np

mu = 0
sig = 1
mu_p = 40#1
sig_p = 1#0.5#0.5
N_rep = 100

R = np.random.normal(mu,sig,N_rep)
P = np.random.normal(mu_p,sig_p,N_rep)

wav_pac = lambda x, mu_a, p_a, sig_a = 0.895: 1/N_rep*1/((2*np.pi*sig_a**2)**(1/4)) * np.exp(-(x-mu_a)**2/(4*sig_a**2)+1j*p_a*(x-mu_a))
mix_pac = lambda x, mu_a, sig_a = 0.895: 1/N_rep*1/((2*np.pi*sig_a**2)**(1/2)) * np.exp(-(x-mu_a)**2/(2*sig_a**2))


X = np.linspace(-5, 5, 1000)

mix = np.zeros(X.shape[0])
coh = np.zeros(X.shape[0],dtype='complex')

for i in range(len(X)):
    mix[i] = np.sum([mix_pac(X[i],Ri) for Ri in R])
    coh[i] = np.sum([wav_pac(X[i],Ri,Pi) for Ri, Pi in zip(R,P)])
Z = np.trapezoid(abs(coh)**2,X)
coh_sq = abs(coh)**2/Z

coh_norm = (coh)/Z

plt.figure()
plt.plot(X,mix,color='k')
plt.plot(X,coh_sq,color='r')
plt.plot(X, 1/((2*np.pi*sig**2)**(1/2))*np.exp(-(X-mu)**2/(2*sig**2)),color='b')
# plt.plot(X, np.real(coh_norm)**2)
# plt.plot(X, np.imag(coh_norm)**2)
plt.xlabel('X')
plt.ylabel('mix/coh')
plt.show()







