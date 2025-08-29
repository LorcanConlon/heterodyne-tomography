#!/usr/bin/env python
# coding: utf-8

# In[1]:

import numpy as np
import time
from scipy.linalg import qr
import matplotlib.pyplot as plt

from scipy.linalg import expm
from scipy.special import factorial

from utils import *
# %% ML functions
def z2rho(zR, zI, D):
    G = (zR[:D**2, 0] + 1j * zI[:D**2, 0]).reshape(D, D)
    Z = (zR[D**2:, 0] + 1j * zI[D**2:, 0]).reshape(D, D)
    Q, Rm = qr(Z)
    Rd = np.diag(Rm)
    ph = Rd / np.abs(Rd)
    U = Q @ np.diag(ph)
    Id = np.eye(D)
    rho = (Id + U) @ G @ G.conj().T @ (Id + U.conj().T)
    norm = np.trace(rho)
    rho = rho / norm
    return G, U, norm, rho

from scipy.special import factorial
def coh(alpha, D):
    vec = np.arange(D).reshape(-1, 1)  # column vector
    psi = (alpha ** vec) / np.sqrt(np.math.factorial(vec)) * np.exp(-(np.abs(alpha) ** 2) / 2)
    return psi

def coh(alpha, D):
    vec = np.arange(D).reshape(-1, 1)  # column vector
    # factorial from scipy is element-wise and works with arrays
    psi = (alpha ** vec) / np.sqrt(factorial(vec)) * np.exp(-(np.abs(alpha) ** 2) / 2)
    return psi
    
def coh_state(alpha, D):
    """Column vector for coherent state |alpha> in Fock basis size D."""
    vec = np.arange(D)
    return (alpha ** vec) / np.sqrt(factorial(vec)) * np.exp(-np.abs(alpha)**2 / 2)

def coh_state(alpha, D):
    """Column vector for coherent state |alpha> in Fock basis size D."""
    from scipy.special import factorial
    vec = np.arange(D)
    return (alpha ** vec) / np.sqrt(factorial(vec)) * np.exp(-np.abs(alpha)**2 / 2)

def heterodyne_sample(rho, N_samples=10000, alpha_max=5.0):
    """Simulate heterodyne measurement results from density matrix rho."""
    D = rho.shape[0]
    samples = []
    
    while len(samples) < N_samples:
        # propose a random alpha in a square region
        re = np.random.uniform(-alpha_max, alpha_max)
        im = np.random.uniform(-alpha_max, alpha_max)
        alpha = re + 1j * im
        
        # compute Q-function at alpha
        ket = coh_state(alpha, D)
        Q_val = (ket.conj().T @ rho @ ket).real / np.pi
        
        # max possible Q ~ 1/pi for pure coherent state, use for rejection
        if np.random.rand() < Q_val * np.pi:
            samples.append(alpha)
    
    return np.array(samples)
    
#gaussian functions:
#for manipulating the state at the end we require


def annihilation_operator(dim):
    """Construct the annihilation operator a in a Hilbert space of size dim."""
    a = np.zeros((dim, dim), dtype=complex)
    for n in range(1, dim):
        a[n-1, n] = np.sqrt(n)
    return a

def displacement_operator(alpha, dim):
    """
    Construct the displacement operator D(alpha).
    
    Parameters:
    -----------
    alpha : complex
        Displacement parameter.
    dim : int
        Hilbert space dimension.
    """
    a = annihilation_operator(dim)
    adag = a.conj().T
    return expm(alpha * adag - np.conj(alpha) * a)

def squeezing_operator(zeta, dim):
    """
    Construct the squeezing operator S(zeta).
    
    Parameters:
    -----------
    zeta : complex
        Squeezing parameter (r e^{i phi}).
    dim : int
        Hilbert space dimension.
    """
    a = annihilation_operator(dim)
    adag = a.conj().T
    return expm(0.5 * (np.conj(zeta) * a @ a - zeta * adag @ adag))


def pad_density_matrix(rho, d):
    """
    Embed a density matrix rho into a larger Hilbert space of dim d by zero padding.
    
    Parameters:
    -----------
    rho : np.ndarray
        Original density matrix (n x n).
    d : int
        Target Hilbert space dimension, must be >= n.
    
    Returns:
    --------
    rho_padded : np.ndarray
        d x d matrix with rho in the top-left block, zeros elsewhere.
    """
    n = rho.shape[0]
    if d < n:
        raise ValueError(f"Target dim d={d} must be >= rho dim n={n}")
    
    rho_padded = np.zeros((d, d), dtype=complex)
    rho_padded[:n, :n] = rho
    return rho_padded


# In[ ]:




