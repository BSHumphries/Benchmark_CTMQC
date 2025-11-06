#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CTMQC / EF diagnostics & plots (populations, energies, dP/dt, ansatz snapshot/movie)
Adds:
  --no-coherent / --no-mixture       (toggle coherent/mixture curves)
  explicit energy-conservation checks (total energy & DF work vs ΔU_df)
  ε_pure-based identities and per-replica force normalization
"""
import os, json, argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.rcParams['text.usetex'] = False      # force MathText instead of TeX
mpl.rcParams['axes.unicode_minus'] = False

# --------- small utils ----------
LW = 3
AU_TO_FS = 0.02418884254

def npy(dirpath, name):
    return np.load(os.path.join(dirpath, name))

def maybe_npy(dirpath, name):
    p = os.path.join(dirpath, name)
    return np.load(p) if os.path.isfile(p) else None

def ensure_dir(p): os.makedirs(p, exist_ok=True)

def safe_abs2(z): return (np.abs(z)**2).real

def avg_over_reps(x): return np.mean(x, axis=1)  # time axis 0

def drift_slope(t, y):
    if len(t) < 2: return 0.0
    return float(np.polyfit(t, y, 1)[0])

def load_mass_dt(d, default_mass=2000.0, default_dt=None):
    info = os.path.join(d, "tullyInfo.json")
    if os.path.isfile(info):
        try:
            with open(info, "r") as f: meta = json.load(f)
            m = float(meta.get("mass", default_mass))
            dt = meta.get("dt", default_dt)
            dt = float(dt) if dt is not None else default_dt
            return m, dt
        except Exception:
            pass
    return default_mass, default_dt

def per_rep(F):
    """Identity; keep raw per-replica forces."""
    return F

def power_per_rep(F, vel):
    """
    Per-replica instantaneous power F·v.
    Supports shapes (T,R) or (T,R,d) (sum on last axis if present).
    Returns (T,R).
    """
    if F is None: return None
    if F.ndim == 3:   # (T,R,d)
        return np.sum(F * vel, axis=-1)
    elif F.ndim == 2: # (T,R)
        return F * vel
    else:
        raise ValueError(f"Unexpected force shape {F.shape}")

def cumtrapz_by_time(t, yTR):
    """
    Vectorised cumulative trapezoid along time for (T,R) arrays.
    Returns same shape (T,R).
    """
    t = np.asarray(t, float)
    Y = np.asarray(yTR, float)
    if t.size < 2:
        return np.zeros_like(Y)
    dt  = np.diff(t)[:, None]                    # (T-1,1)
    mid = 0.5 * (Y[1:, :] + Y[:-1, :])          # (T-1,R)
    csum = np.cumsum(mid * dt, axis=0)          # (T-1,R)
    return np.vstack([np.zeros((1, Y.shape[1])), csum])


# --------- energy builders ----------
def ctmqc_energy(d, mass):
    t   = npy(d, "time.npy")              # (T,)
    E   = npy(d, "E.npy")                 # (T,R,2)
    vel = npy(d, "vel.npy")               # (T,R)
    pops = maybe_npy(d, "modC_squared.npy")
    if pops is None:
        C = npy(d, "C.npy")
        pops = safe_abs2(C)               # (T,R,2)
    potE = np.sum(pops * E, axis=2)       # (T,R)
    kinE = 0.5 * mass * vel**2            # (T,R)
    
    Udf = maybe_npy(d, "U_density.npy")   # (T,)
    Uhh = maybe_npy(d, "U_hh.npy")        # (T,)

    if Udf is None: Udf = np.zeros_like(t)
    if Uhh is None: Uhh = np.zeros_like(t)

    Etot = potE + kinE + Udf[:, None] + Uhh[:, None]
    return t, potE, kinE, Udf, Etot, avg_over_reps(Etot)

def ctmqc_energy_eps(d, mass):
    """Total energy with EF kinetic, using ε_pure = ε − (v·A + A²/2M)."""
    t    = npy(d, "time.npy")            # (T,)
    vel  = npy(d, "vel.npy")             # (T,R)
    A    = npy(d, "A.npy")               # (T,R)
    epsf = npy(d, "epsilon.npy")         # (T,R) includes v·A + A^2/(2M)

    P     = mass * vel
    K_EF  = 0.5 * ((P + A)**2) / mass                 # (T,R)
    eps_pure = epsf - 2* (vel * A + 0.5 * (A**2) / mass) # remove gauge pieces

    Udf = maybe_npy(d, "U_density.npy")
    if Udf is None: Udf = np.zeros_like(t, dtype=float)

    UhhS = maybe_npy(d, "U_hh.npy")
    if UhhS is None: UhhS = np.zeros_like(t, dtype=float)

    # Try to reconstruct U_df from forces if file is missing or nearly flat
    t_df, Wdf_avg, Wdf_rep = df_work_from_forces(d)
    if t_df is not None and np.allclose(t_df, t):
        # U_df should be - ∫ F_df·v dt (average over reps)
        Udf_from_forces = -Wdf_avg
    else:
        Udf_from_forces = None

    # If provided Udf is missing or essentially constant, replace it
    use_force_Udf = (Udf_from_forces is not None) and \
                    (Udf is None or np.nanmax(np.abs(Udf - Udf[0])) < 1e-12)
    if use_force_Udf:
        Udf = Udf_from_forces

    Uhh_vec = maybe_npy(d, "PhiHH.npy")
    if Uhh_vec is None:
        Uhh_vec = maybe_npy(d, "allPhiHH.npy")

    if Uhh_vec is not None:
        Etot = K_EF + eps_pure + Udf[:, None] + Uhh_vec
    else:
        Etot = K_EF + eps_pure + Udf[:, None] + UhhS[:, None]

    Eavg_temp = np.mean(Etot, axis=1)
    
    Ftot = maybe_npy(d, "Ftot.npy")
    if Ftot is not None:
        P_tot_rep = power_per_rep(Ftot, vel)        # (T,R)
        W_tot_avg = np.mean(cumtrapz_by_time(t, P_tot_rep), axis=1)  # ∫⟨F·v⟩dt
        dE   = Eavg_temp - Eavg_temp[0]
        print("[consistency] max|ΔE − ∫⟨F_tot·v⟩dt| =",
              float(np.max(np.abs(dE - W_tot_avg))))

    # --- quick sanity prints (one line) ---
    print("[energy builder] using K_EF + eps_pure (+Udf,+Uhh). "
          f"max|A|={np.max(np.abs(A)):.2e}, max|v·A|={np.max(np.abs(vel*A)):.2e}, "
          f"max|A^2/(2M)|={np.max(np.abs(0.5*(A**2)/mass)):.2e}, "
          f"max|eps_pure|={np.max(np.abs(eps_pure)):.2e}")

    return t, K_EF, eps_pure, Udf, UhhS, Etot, np.mean(Etot, axis=1)

def ef_energy(d, mass, no_Qpot=False):
    t    = maybe_npy(d, "time.npy")
    A    = maybe_npy(d, "A.npy")
    eps  = maybe_npy(d, "epsilon.npy")
    Q    = maybe_npy(d, "Qpot.npy")
    vel  = maybe_npy(d, "vel.npy")

    if any(x is None for x in (t, A, eps, Q, vel)):
        return None

    if no_Qpot:
        Q = np.zeros_like(Q)

    P     = mass * vel                        # (T, R)
    K_EF  = 0.5 * ((P + A)**2) / mass         # (T, R)
    E_EF  = K_EF + eps + Q                    # (T, R)
    avgEF = avg_over_reps(E_EF)               # (T,)
    return t, K_EF, eps, Q, E_EF, avgEF

# --------- energy diagnostics ----------
def conservative_df_check(d, mass, dt_hint):
    t    = npy(d, "time.npy")
    vel  = npy(d, "vel.npy")
    Udf  = maybe_npy(d, "U_density.npy")          # scalar per step
    Ftot = maybe_npy(d, "Ftot.npy")               # (T, R)
    Feh  = maybe_npy(d, "Feh.npy")
    Fqm  = maybe_npy(d, "Fqm.npy")

    if any(x is None for x in (Ftot, Feh, Fqm)):
        return {"ok": False, "reason": "Need Ftot, Feh, Fqm to isolate DF force."}


    # --- per-rep forces ---
    Ftot = per_rep(Ftot); Feh = per_rep(Feh); Fqm = per_rep(Fqm)
    Fdf = Ftot - Feh - Fqm

    # per-rep power and work
    P_df_rep = power_per_rep(Fdf, vel)               # (T,R)
    W_df_rep = cumtrapz_by_time(t, P_df_rep)         # (T,R)
    W_df_avg = np.mean(W_df_rep, axis=1)             # (T,)

    if Udf is None:
        return {"ok": False, "reason": "U_density.npy missing."}

    minus_dU = -(Udf - Udf[0])                       # (T,)
    mismatch = W_df_avg - minus_dU

    rel_err = float(
        np.nanmax(np.abs(mismatch)) / (np.nanmax(np.abs(minus_dU)) + 1e-30)
    )
    return {
        "ok": True, "t": t,
        "work_df": W_df_avg,          # avg_r ∫ F_df·v dt
        "minus_dU": minus_dU,
        "mismatch": mismatch, "rel_err": rel_err
    }


# --------- dP/dt diagnostics ----------
def dpdt_numeric(d, mass, dt_hint):
    t   = npy(d, "time.npy")
    vel = npy(d, "vel.npy")
    if dt_hint is None and len(t) > 1: dt = float(np.mean(np.diff(t)))
    else: dt = float(dt_hint) if dt_hint is not None else 1.0
    dvdt = np.gradient(vel, dt, axis=0)
    return t, mass * avg_over_reps(dvdt)

def dpdt_analytic(d):
    arr = maybe_npy(d, "dP_dt.npy")
    t   = maybe_npy(d, "time.npy")
    if arr is None or t is None: return None
    return t, avg_over_reps(arr)

# --------- plotting: populations ----------
def plot_populations(d, outpng):
    C = npy(d, "C.npy"); t = npy(d, "time.npy")
    pop0 = safe_abs2(C[:, :, 0])
    pop1 = safe_abs2(C[:, :, 1]) if C.shape[2] > 1 else None
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(t, pop0, color="grey", alpha=0.3)
    ax.plot(t, np.mean(pop0, axis=1), color="k", lw=LW, label="⟨|C₀|²⟩")
    if pop1 is not None:
        ax.plot(t, np.mean(pop0 * pop1, axis=1), color="k", lw=LW, ls="--",
                label="⟨|C₀|²·|C₁|²⟩")
    ax.set_xlabel(r"$t$ / a.u."); ax.set_ylabel("Population"); ax.grid(alpha=0.3)
    ax.legend(); fig.savefig(outpng, dpi=150, bbox_inches="tight"); plt.close(fig)

# --------- plotting: energies ----------
def plot_energies(d, mass, outpng, include_ef=True, no_Qpot=False, also_print=True):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    t, K_EF, eps_pure, Udf, UhhS, Etot, Eavg = ctmqc_energy_eps(d, mass)
    ax.plot(t, Eavg, lw=LW, label=r"⟨E⟩ = ⟨K_EF + ε$_{\rm pure}$⟩ + U_df + U_hh")
    ax.plot(t, np.mean(K_EF, axis=1), lw=LW, label=r"⟨K_EF⟩")
    ax.plot(t, np.mean(eps_pure, axis=1), lw=LW, label=r"⟨ε$_{\rm pure}$⟩")
    drift_ct = drift_slope(t, Eavg)

    if include_ef:
        ef = ef_energy(d, mass, no_Qpot=no_Qpot)
        if ef is not None:
            t2, _, _, _, Eef, Eef_avg = ef
            tag = " (no Qpot)" if no_Qpot else ""
            ax.plot(t2, Eef_avg, lw=LW, label=f"⟨E_EF⟩{tag}")
            drift_ef = drift_slope(t2, Eef_avg)
        else:
            drift_ef = None
    else:
        drift_ef = None

    ax.set_xlabel("time (a.u.)"); ax.set_ylabel("energy (a.u.)"); ax.grid(alpha=0.3)
    ax.legend(); fig.savefig(outpng, dpi=150, bbox_inches="tight"); plt.close(fig)

    span = max(t[-1] - t[0], 1.0)
    rel_ct = drift_ct * span / (np.max(np.abs(Eavg)) + 1e-30)
    if also_print:
        if drift_ef is None:
            print(f"[energy] drift ⟨E⟩: {drift_ct:.3e} a.u./au  (rel over run: {rel_ct:.3e})")
        else:
            rel_ef = drift_ef * (t2[-1]-t2[0]) / (np.max(np.abs(Eef_avg)) + 1e-30)
            print(f"[energy] drift ⟨E⟩: {drift_ct:.3e}  (rel {rel_ct:.3e});   "
                  f"drift ⟨E_EF⟩: {drift_ef:.3e}  (rel {rel_ef:.3e})")

# --------- ansatz (with toggles) ----------
def make_global_grid(allR, allSigma, n_grid=2400):
    Rmin = float(np.min(allR)); Rmax = float(np.max(allR))
    sigs = allSigma[allSigma > 0]
    pad = 4.0 * (np.median(sigs) if sigs.size else 1.0)
    Rmin -= pad; Rmax += pad
    if Rmin == Rmax: Rmin -= 1.0; Rmax += 1.0
    return np.linspace(Rmin, Rmax, n_grid)

def rho_mixture(Rg, R, sig):
    rho = np.zeros_like(Rg, float)
    for Ri, si in zip(R, sig):
        if si <= 0: continue
        rho += (1.0/(np.sqrt(2*np.pi)*si))*np.exp(-(Rg-Ri)**2/(2*si**2))
    return rho

def rho_coherent(Rg, R, P, S, sig):
    chi = np.zeros_like(Rg, complex)
    for Ri, Pi, Si, si in zip(R, P, S, sig):
        if si <= 0: continue
        env = np.exp(-(Rg-Ri)**2/(4*si**2))
        amp = (1.0/(np.sqrt(2*np.pi)*si))**0.5 * env
        chi += amp * np.exp(1j*(Pi*(Rg-Ri)+Si))
    return np.abs(chi)**2

def plot_ansatz_snapshot(d, mass, k=-1, n_grid=2400, outpng=None, show=True,
                         show_coherent=False, show_mixture=True):
    allR = npy(d, "pos.npy"); allv = npy(d, "vel.npy"); allS = npy(d, "S.npy")
    t    = npy(d, "time.npy"); allSig = npy(d, "sigma.npy")
    k = (allR.shape[0]-1) if k is None or k < 0 else min(k, allR.shape[0]-1)
    R, v, S, sig = allR[k], allv[k], allS[k], allSig[k]
    P = mass * v
    Rg = make_global_grid(allR, allSig, n_grid=n_grid)
    rhoA = rho_mixture(Rg, R, sig) if show_mixture else None
    rhoB = rho_coherent(Rg, R, P, S, sig) if show_coherent else None

    fig, axs = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax = axs[0]
    if show_mixture:
        ax.plot(Rg, rhoA, lw=LW, label="Ansatz A — mixture (no phase)")
    if show_coherent:
        ax.plot(Rg, rhoB, lw=LW, ls="--", label="Ansatz B — coherent (with phase)")
    if show_mixture:
        ax.scatter(R, np.interp(R, Rg, rhoA), s=12, alpha=0.7, label="replicas")

    ymax = 1e-6
    if show_mixture and rhoA is not None: ymax = max(ymax, float(rhoA.max()))
    if show_coherent and rhoB is not None: ymax = max(ymax, float(rhoB.max()))
    ax.set_ylim(0, ymax*1.2)

    ax.set_ylabel(r"$\rho(R)$")
    ax.set_title(f"t = {t[k]*AU_TO_FS:.3f} fs  (index {k})")
    ax.legend(loc="best"); ax.grid(alpha=0.3)

    ax2 = axs[1]
    if show_mixture and show_coherent:
        ax2.plot(Rg, rhoB - rhoA, lw=LW-1)
    else:
        ax2.plot(Rg, np.zeros_like(Rg), lw=LW-1)
    ax2.axhline(0, lw=1, ls=":")
    ax2.set_ylabel(r"$\rho_{\rm coh}-\rho_{\rm mix}$"); ax2.set_xlabel("R (bohr)"); ax2.grid(alpha=0.3)

    plt.tight_layout()
    if outpng: fig.savefig(outpng, dpi=150, bbox_inches="tight")
    if show: plt.show()
    else: plt.close(fig)

def animate_ansatz(d, mass, outbase="ctmqc_ansatz", *, fps=25, frame_stride=3, n_grid=1200,
                   max_frames=None, dpi=120, show=True, show_coherent=False, show_mixture=True):
    from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter

    allR = npy(d, "pos.npy"); allv = npy(d, "vel.npy"); allS = npy(d, "S.npy")
    t    = npy(d, "time.npy"); allSig = npy(d, "sigma.npy")
    try:
        allE = npy(d, "E.npy")
    except Exception:
        allE = None
        print("[movie] WARNING: E.npy missing; PES overlay skipped.")

    Tfull = allR.shape[0]
    idx = list(range(0, Tfull, max(1, int(frame_stride))))
    if max_frames is not None: idx = idx[:int(max_frames)]
    print(f"[movie] frames used: {len(idx)} / {Tfull} (stride={frame_stride})")

    Rg = make_global_grid(allR[idx], allSig[idx], n_grid=n_grid)

    def kernel_smooth(x, y, xgrid, bw):
        if bw <= 0: bw = (xgrid[1]-xgrid[0])*2.0
        W = np.exp(- (xgrid[:,None]-x[None,:])**2 / (2*bw**2))
        num = W @ y; den = W.sum(axis=1)+1e-300
        return num/den

    fig, ax = plt.subplots(figsize=(8, 4.5))
    lineA,  = ax.plot([], [], lw=LW, label="Mixture (no phase)" if show_mixture else None)
    lineB,  = ax.plot([], [], lw=LW, ls="--", label="Coherent (phase)" if show_coherent else None)
    scat    = ax.scatter([], [], s=10, alpha=0.7)
    pes0,   = ax.plot([], [], lw=LW-1, ls=":",  alpha=0.5, label="PES S0 (norm.)")
    pes1,   = ax.plot([], [], lw=LW-1, ls="-.", alpha=0.5, label="PES S1 (norm.)")

    ax.set_xlim(Rg[0], Rg[-1]); ax.set_ylim(0, 1)
    ax.set_xlabel("R (bohr)"); ax.set_ylabel(r"$\rho(R)$"); ax.grid(alpha=0.3)
    if show_mixture or show_coherent: ax.legend(loc="best")
    title = ax.set_title("")

    def init():
        lineA.set_data([], []); lineB.set_data([], [])
        pes0.set_data([], []);  pes1.set_data([], [])
        scat.set_offsets(np.c_[[], []]); title.set_text("")
        return lineA, lineB, pes0, pes1, scat, title

    def update(j):
        k = idx[j]
        R, v, S, sig = allR[k], allv[k], allS[k], allSig[k]
        P = mass * v
        rhoA = rho_mixture(Rg, R, sig) if show_mixture else None
        rhoB = rho_coherent(Rg, R, P, S, sig) if show_coherent else None

        if show_mixture: lineA.set_data(Rg, rhoA)
        else: lineA.set_data([], [])
        if show_coherent: lineB.set_data(Rg, rhoB)
        else: lineB.set_data([], [])

        if show_mixture and rhoA is not None and R.size:
            ycent = np.interp(R, Rg, rhoA)
            scat.set_offsets(np.c_[R, ycent])
        else:
            scat.set_offsets(np.zeros((0,2)))

        ymax = 1e-6
        if show_mixture and rhoA is not None: ymax = max(ymax, float(rhoA.max()))
        if show_coherent and rhoB is not None: ymax = max(ymax, float(rhoB.max()))
        ax.set_ylim(0, ymax*1.2)

        if allE is not None:
            E_t = allE[k]
            bw = float(np.median(sig[sig > 0])) if np.any(sig > 0) else (Rg[1]-Rg[0])*2.0
            E0g = kernel_smooth(R, E_t[:,0], Rg, bw)
            E1g = kernel_smooth(R, E_t[:,1], Rg, bw)
            Emin, Emax = float(min(E0g.min(), E1g.min())), float(max(E0g.max(), E1g.max()))
            span = Emax - Emin if Emax > Emin else 1.0
            height = ymax * 0.95
            pes0.set_data(Rg, (E0g - Emin)/span * height)
            pes1.set_data(Rg, (E1g - Emin)/span * height)

        title.set_text(f"t = {t[k]*AU_TO_FS:.3f} fs  (frame {j+1}/{len(idx)})")
        return lineA, lineB, pes0, pes1, scat, title

    anim = FuncAnimation(fig, update, frames=len(idx), init_func=init, blit=False, interval=1000/fps)

    outbase = os.path.abspath(outbase)
    mp4 = f"{outbase}.mp4"; gif = f"{outbase}.gif"
    try:
        from matplotlib.animation import FFMpegWriter
        if FFMpegWriter.isAvailable():
            writer = FFMpegWriter(fps=fps, codec="libx264",
                                  extra_args=["-pix_fmt","yuv420p","-vf","scale=trunc(iw/2)*2:trunc(ih/2)*2",
                                              "-crf","28","-preset","veryfast","-movflags","faststart"])
            anim.save(mp4, writer=writer, dpi=dpi)
            print(f"[movie] saved MP4: {mp4}")
        else:
            raise RuntimeError("ffmpeg unavailable")
    except Exception as e:
        print(f"[movie] MP4 failed ({e}); trying GIF…")
        try:
            from matplotlib.animation import PillowWriter
            anim.save(gif, writer=PillowWriter(fps=fps), dpi=dpi)
            print(f"[movie] saved GIF: {gif}")
        except Exception as e2:
            print(f"[movie] GIF failed: {e2}")

    if show: plt.show()
    else: plt.close(fig)
    
def plot_etot_components(d, mass, outpng, save_arrays=True, also_print=True):
    """
    Plot ⟨E_tot⟩(t) = ⟨K_EF + ε_pure⟩ + U_df(+U_hh), plus components.
    """
    t, K_EF, eps_pure, Udf, UhhS, Etot, Eavg = ctmqc_energy_eps(d, mass)
    
    fig, ax = plt.subplots(figsize=(8, 4.5))
    eps_raw = np.load(os.path.join(d, "epsilon.npy"))          # (T,R)
    ax.plot(t, np.mean(eps_raw, axis=1), lw=LW-1, alpha=0.5, ls=":",
            label=r"⟨ε (raw)⟩")  # purely diagnostic

    kin_avg = np.mean(K_EF, axis=1)
    eps_avg = np.mean(eps_pure, axis=1)
    tot_avg = Eavg
    Uhhtxt  = " + U_hh" if np.any(UhhS) else ""

    drift = drift_slope(t, tot_avg)
    span  = max(t[-1] - t[0], 1.0)
    rel_over_run = drift * span / (np.max(np.abs(tot_avg)) + 1e-30)

    #fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(t, kin_avg, lw=LW, label=r"⟨K_EF⟩")
    ax.plot(t, eps_avg, lw=LW, label=r"⟨ε$_{\rm pure}$⟩")
    ax.plot(t, Udf,  linestyle='--',   lw=LW, label=r"$U_{\rm df}$")
    if np.any(UhhS): ax.plot(t, UhhS, lw=LW, label=r"$U_{\rm hh}$")
    ax.plot(t, tot_avg, lw=LW,  linestyle='--', color="k", label=fr"⟨E_tot⟩ = ⟨K_EF+ε$_{{\rm pure}}$⟩ + U_df{Uhhtxt}")
    ax.set_xlabel("time (a.u.)"); ax.set_ylabel("energy (a.u.)"); ax.grid(alpha=0.3); ax.legend()
    fig.savefig(outpng, dpi=150, bbox_inches="tight"); plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(8, 3.2))
    ax2.plot(t, tot_avg - tot_avg[0], lw=LW, color="k",
             label=r"⟨E$_{\rm tot}$⟩ − ⟨E$_{\rm tot}$⟩$_{t_0}$")
    ax2.axhline(0.0, ls=":", lw=1); ax2.set_xlabel("time (a.u.)"); ax2.set_ylabel("Δ energy (a.u.)")
    ax2.grid(alpha=0.3); ax2.legend()
    fig2.savefig(os.path.join(d, "E_total_delta.png"), dpi=150, bbox_inches="tight"); plt.close(fig2)

    if save_arrays:
        np.save(os.path.join(d, "E_total_avg.npy"), tot_avg)
        np.save(os.path.join(d, "E_kin_avg.npy"),   kin_avg)
        np.save(os.path.join(d, "E_eps_avg.npy"),   eps_avg)
        np.save(os.path.join(d, "E_total_per_rep.npy"), Etot)

    if also_print:
        print(f"[E_tot] drift: {drift:.3e} a.u./au  (rel over run: {rel_over_run:.3e})")
        print(f"[E_tot] saved plot: {outpng}  and Δ-plot: {os.path.join(d, 'E_total_delta.png')}")

# --------- work / power helpers ----------
def _cumtrapz(t, y):
    """Cumulative trapezoidal integral, same length as t (starts at 0)."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    if t.size < 2:
        return np.zeros_like(t)
    dt  = np.diff(t)
    mid = 0.5 * (y[1:] + y[:-1])
    csum = np.cumsum(mid * dt)
    return np.concatenate([[0.0], csum])

def component_works(d, dt_hint=None):
    """
    Returns time series of cumulative work for each component:
      W_eh(t), W_qm(t), W_df(t), W_tot(t)
    where W_X(t) = ∫_0^t ⟨F_X · v⟩ dt' (replica average).
    Also returns -ΔU_df(t) and -ΔU_hh(t) if saved.
    """
    t    = npy(d, "time.npy")               # (T,)
    vel  = npy(d, "vel.npy")                # (T, R)
    Feh  = maybe_npy(d, "Feh.npy")          # (T, R)
    Fqm  = maybe_npy(d, "Fqm.npy")          # (T, R)
    Fdf  = maybe_npy(d, "Fdf.npy")          # (T, R) if saved; else infer
    Ftot = maybe_npy(d, "Ftot.npy")         # (T, R) total, if present

    if Feh is None or Fqm is None:
        raise SystemExit("[work] Need Feh.npy and Fqm.npy to decompose components.")

    # If Fdf wasn't saved, infer DF as residual from total (if available)
    if Fdf is None and Ftot is not None:
        Fdf = Ftot - Feh - Fqm

    Feh  = per_rep(Feh)
    Fqm  = per_rep(Fqm)
    Fdf  = per_rep(Fdf)  if Fdf  is not None else None
    Ftot = per_rep(Ftot) if Ftot is not None else None

    # --- per-rep powers ---
    P_eh_rep  = power_per_rep(Feh,  vel) if Feh  is not None else None
    P_qm_rep  = power_per_rep(Fqm,  vel) if Fqm  is not None else None
    P_df_rep  = power_per_rep(Fdf,  vel) if Fdf  is not None else None
    P_tot_rep = (power_per_rep(Ftot, vel) if Ftot is not None else
                 sum([x for x in (P_eh_rep, P_qm_rep, P_df_rep) if x is not None]))

    # --- per-rep cumulative works ---
    W_eh_rep  = cumtrapz_by_time(t, P_eh_rep)  if P_eh_rep  is not None else None
    W_qm_rep  = cumtrapz_by_time(t, P_qm_rep)  if P_qm_rep  is not None else None
    W_df_rep  = cumtrapz_by_time(t, P_df_rep)  if P_df_rep  is not None else None
    W_tot_rep = cumtrapz_by_time(t, P_tot_rep) if P_tot_rep is not None else None

    # --- averaged works (what we plot) ---
    W_eh  = np.mean(W_eh_rep,  axis=1) if W_eh_rep  is not None else None
    W_qm  = np.mean(W_qm_rep,  axis=1) if W_qm_rep  is not None else None
    W_df  = np.mean(W_df_rep,  axis=1) if W_df_rep  is not None else None
    W_tot = np.mean(W_tot_rep, axis=1) if W_tot_rep is not None else None

    # Conservative references (if saved)
    Udf = maybe_npy(d, "U_density.npy")     # (T,)
    Uhh = maybe_npy(d, "U_hh.npy")          # (T,)
    minus_dUdf = (-(Udf - Udf[0])) if Udf is not None else None
    minus_dUhh = (-(Uhh - Uhh[0])) if Uhh is not None else None

    return {"t": t, "W_eh": W_eh, "W_qm": W_qm, "W_df": W_df, "W_tot": W_tot,
            "-dU_df": minus_dUdf, "-dU_hh": minus_dUhh}

def plot_component_work(d, outpng, also_print=True):
    res = component_works(d)
    t = res["t"]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    if res["W_eh"] is not None:
        ax.plot(t, res["W_eh"], lw=LW, label="Work_EH = ∫⟨F_eh·v⟩dt")
    if res["W_qm"] is not None:
        ax.plot(t, res["W_qm"], lw=LW, label="Work_QM = ∫⟨F_qm·v⟩dt")
    if res["W_df"] is not None:
        ax.plot(t, res["W_df"], lw=LW, label="Work_DF = ∫⟨F_df·v⟩dt")
    if res["W_tot"] is not None:
        ax.plot(t, res["W_tot"], lw=LW, color="k", label="Work_TOT = ∫⟨F_tot·v⟩dt")

    if res["-dU_df"] is not None:
        ax.plot(t, res["-dU_df"], lw=LW-1, ls="--", label="−ΔU_df (if conservative)")
    if res["-dU_hh"] is not None:
        ax.plot(t, res["-dU_hh"], lw=LW-1, ls="--", label="−ΔU_hh (HH projection)")

    ax.set_xlabel("time (a.u.)"); ax.set_ylabel("work / energy (a.u.)")
    ax.grid(alpha=0.3); ax.legend(loc="best")
    fig.savefig(outpng, dpi=150, bbox_inches="tight"); plt.close(fig)

    if also_print:
        final = {k: (float(v[-1]) if isinstance(v, np.ndarray) else None)
                 for k, v in res.items() if k.startswith("W_") or k.startswith("-dU_")}
        pretty = ", ".join([f"{k}={v:.3e}" for k, v in final.items() if v is not None])
        print(f"[work] final values: {pretty}")
        print(f"[work] saved: {outpng}")
        
def finite_derivative(t, y):
    """Centered finite diff for interior, forward/backward on ends."""
    t = np.asarray(t, float); y = np.asarray(y, float)
    dy = np.zeros_like(y)
    if t.size < 2: return dy
    dt = np.diff(t)
    dy[1:-1] = (y[2:] - y[:-2]) / (t[2:] - t[:-2])
    dy[0]    = (y[1]  - y[0])   / dt[0]
    dy[-1]   = (y[-1] - y[-2])  / dt[-1]
    return dy

def get_eps_pure_avg(d, mass):
    """
    Return (t, eps_pure_avg, v) where eps_pure = epsilon - (v·A + A^2/(2M)).
    Falls back to raw epsilon if A is missing.
    """
    t    = npy(d, "time.npy")         # (T,)
    vel  = npy(d, "vel.npy")          # (T,R)
    eps  = npy(d, "epsilon.npy")      # (T,R)
    A    = maybe_npy(d, "A.npy")      # (T,R) or None

    if A is None:
        return t, avg_over_reps(eps), vel

    eps_pure = eps - (vel * A + 0.5 * (A**2) / float(mass))
    return t, avg_over_reps(eps_pure), vel

def phase_power_check(d):
    """
    d/dt ⟨ε_pure⟩ + ⟨F_qm·v⟩ ≈ 0  (auto-select F_qm scaling)
    """
    Fqm = maybe_npy(d, "Fqm.npy")
    if Fqm is None:
        return {"ok": False, "reason": "Fqm.npy missing"}

    # mass for gauge removal
    info = os.path.join(d, "tullyInfo.json")
    mass = 2000.0
    if os.path.isfile(info):
        try:
            with open(info, "r") as f: mass = float(json.load(f).get("mass", mass))
        except Exception:
            pass

    t, eps_pure_avg, vel = get_eps_pure_avg(d, mass)
    deps_dt = finite_derivative(t, eps_pure_avg)

    # choose best scaling of F_qm against the reference rate deps_dt
    Fqm_scaled, tag = choose_force_scaling(Fqm, vel, deps_dt, label="F_qm")
    P_qm = avg_over_reps(Fqm_scaled * vel)

    resid = deps_dt + P_qm
    rms   = float(np.sqrt(np.mean(resid**2)))
    bias  = float(np.mean(resid))
    print(f"[phase-power] using F_qm scaling: {tag};  rms={rms:.3e}, bias={bias:.3e}")
    return {"ok": True, "t": t, "deps_dt": deps_dt, "P_qm": P_qm,
            "resid": resid, "rms": rms, "bias": bias}

def total_energy_balance_check(d, mass):
    """
    Test Δ⟨K_EF+ε_pure⟩  ?=  − average over reps of ∫ F_tot·v dt.
    """
    # energies from the consistent builder
    t, K_EF, eps_pure, _, _, _, _ = ctmqc_energy_eps(d, mass)
    Eavg  = np.mean(K_EF + eps_pure, axis=1)       # ⟨K_EF+ε_pure⟩
    dE_dt = finite_derivative(t, Eavg)

    vel  = npy(d, "vel.npy")
    Ftot = maybe_npy(d, "Ftot.npy")
    Feh  = maybe_npy(d, "Feh.npy")
    Fqm  = maybe_npy(d, "Fqm.npy")
    Fdf  = maybe_npy(d, "Fdf.npy")

    if Ftot is None:
        if Feh is None or Fqm is None:
            return {"ok": False, "reason": "Need Ftot.npy or (Feh.npy & Fqm.npy)."}
        Ftot = Feh + Fqm + (Fdf if Fdf is not None else 0.0)

    # per-rep work then average
    P_tot_rep = power_per_rep(Ftot, vel)           # (T,R)
    W_tot_rep = cumtrapz_by_time(t, -P_tot_rep)    # (T,R)
    W_tot     = np.mean(W_tot_rep, axis=1)         # (T,)

    P_tot = np.mean(P_tot_rep, axis=1)             # for the differential residual
    resid = dE_dt + P_tot

    dE    = Eavg - Eavg[0]
    rms   = float(np.sqrt(np.mean(resid**2)))
    bias  = float(np.mean(resid))
    return {"ok": True, "t": t, "Eavg": Eavg, "dE_dt": dE_dt,
            "P_tot": P_tot, "resid": resid, "W_tot": W_tot, "dE": dE,
            "rms": rms, "bias": bias}

def kinetic_work_check(d, mass):
    t   = npy(d, "time.npy")
    vel = npy(d, "vel.npy")                 # (T,R)
    K   = 0.5 * mass * vel**2               # (T,R)

    Ftot = maybe_npy(d, "Ftot.npy")
    Feh  = maybe_npy(d, "Feh.npy")
    Fqm  = maybe_npy(d, "Fqm.npy")
    Fdf  = maybe_npy(d, "Fdf.npy")

    if Ftot is None:
        if Feh is None or Fqm is None:
            return {"ok": False, "reason": "Need Ftot.npy or (Feh.npy & Fqm.npy)."}
        Ftot = Feh + Fqm + (Fdf if Fdf is not None else 0.0)

    Ptot_rep = power_per_rep(Ftot, vel)
    Wtot_rep = cumtrapz_by_time(t, Ptot_rep)
    Wtot     = np.mean(Wtot_rep, axis=1)

    K_avg = np.mean(K, axis=1)
    dK    = K_avg - K_avg[0]

    err   = dK - Wtot
    rms   = float(np.sqrt(np.mean(err**2)))
    bias  = float(np.mean(err))
    return {"ok": True, "t": t, "dK": dK, "Wtot": Wtot, "err": err, "rms": rms, "bias": bias}

def epsilon_vs_df_work(d):
    """
    Test Δ⟨ε_pure⟩  ?=  − avg_r ∫ F_df · v dt   (PoU DF-CTMQC identity).
    """
    info = os.path.join(d, "tullyInfo.json"); mass = 2000.0
    if os.path.isfile(info):
        try:
            with open(info, "r") as f: mass = float(json.load(f).get("mass", mass))
        except Exception:
            pass

    t, eps_pure_avg, vel = get_eps_pure_avg(d, mass)
    t_df, W_df_avg, _ = df_work_from_forces(d)
    if W_df_avg is None or not np.allclose(t, t_df):
        return {"ok": False, "reason": "DF forces unavailable (need Fdf.npy or Ftot,Feh,Fqm)."}

    d_eps = eps_pure_avg - eps_pure_avg[0]
    W_df  = -W_df_avg                 # minus sign: −∫ F_df·v dt
    resid = d_eps - W_df
    return {"ok": True, "t": t, "d_eps": d_eps, "W_df": W_df,
            "rms": float(np.sqrt(np.mean(resid**2))), "bias": float(np.mean(resid))}

def plot_epsilon_df_identity(d, outpng):
    res = epsilon_vs_df_work(d)
    t_eps, d_eps, W_df = None, None, None
    have_df = False
    if res["ok"]:
        t_eps, d_eps, W_df = res["t"], res["d_eps"], res["W_df"]
        have_df = True
    else:
        print(f"[ε-vs-DF] skipped DF overlay: {res['reason']}")

    # Try phase term
    t_lam, W_lam = lambda_cum_from_file(d)
    have_lam = (t_lam is not None)

    if d_eps is None:
        # still need Δ⟨ε_pure⟩ even if DF missing
        info = os.path.join(d, "tullyInfo.json"); mass = 2000.0
        if os.path.isfile(info):
            try:
                with open(info, "r") as f: mass = float(json.load(f).get("mass", mass))
            except Exception:
                pass
        t, eps_pure_avg, _ = get_eps_pure_avg(d, mass)
        t_eps, d_eps = t, eps_pure_avg - eps_pure_avg[0]

    fig, ax = plt.subplots(figsize=(8,3.2))
    ax.plot(t_eps, d_eps, lw=LW, label=r"Δ⟨ε$_{\rm pure}$⟩")
    if have_df:
        ax.plot(t_eps, W_df,  lw=LW, ls="--", label=r"− avg$_r$ ∫ F$_{\rm df}\!\cdot\!v$ dt")
    if have_lam and np.allclose(t_lam, t_eps):
        ax.plot(t_lam, W_lam, lw=LW, ls=":", label=r"−∫⟨λ⟩ dt  (phase driver)")
    elif have_lam:
        print("[ε-vs-λ] WARNING: time grids differ; skipping λ overlay.")

    ax.set_xlabel("time (a.u.)"); ax.set_ylabel("energy (a.u.)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.savefig(outpng, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"[ε-vs-identity] saved {outpng}")


# ---------- ε storage/consistency checker ----------
def verify_epsilon_storage(d, mass_default=2000.0, outpng_suffix="eps_consistency.png"):
    """
    Cross-check ε against independent reconstructions and compare their rates to −⟨F_qm·v⟩.
    Auto-selects /R scaling for F_qm if needed.
    """
    import numpy as _np
    import matplotlib.pyplot as _plt

    t    = npy(d, "time.npy")
    vel  = npy(d, "vel.npy")           # (T,R)
    eps  = npy(d, "epsilon.npy")       # (T,R)
    A    = maybe_npy(d, "A.npy")       # (T,R) or None
    C    = maybe_npy(d, "C.npy")       # (T,R,S) optional
    Epes = maybe_npy(d, "E.npy")       # (T,R,S) optional
    Fqm  = maybe_npy(d, "Fqm.npy")     # (T,R)

    mass = mass_default
    info = os.path.join(d, "tullyInfo.json")
    if os.path.isfile(info):
        try:
            with open(info, "r") as f:
                mass = float(json.load(f).get("mass", mass))
        except Exception:
            pass

    if A is not None:
        g = (vel * A + 0.5 * (A**2) / mass)
        eps_pure_A = avg_over_reps(eps - g)
    else:
        eps_pure_A = avg_over_reps(eps)

    if (C is not None) and (Epes is not None) and (Epes.shape[-1] == C.shape[-1]):
        pops = safe_abs2(C)
        eps_EF = avg_over_reps(_np.sum(pops * Epes, axis=2))
    else:
        eps_EF = None

    t2, K_EF, eps_pure_tmp, Udf, UhhS, Etot, Etot_avg = ctmqc_energy_eps(d, mass)
    assert _np.allclose(t, t2)
    eps_pure_from_tot = Etot_avg - _np.mean(K_EF, axis=1) - Udf - (UhhS if _np.any(UhhS) else 0.0)

    def ddt(x): return finite_derivative(t, x)
    deps_A   = ddt(eps_pure_A)
    deps_tot = ddt(eps_pure_from_tot)
    deps_EF  = ddt(eps_EF) if eps_EF is not None else None

    if Fqm is None:
        print("[check ε] Fqm.npy missing → skip power comparison.")
        P_qm = None; which = "N/A"
    else:
        R = vel.shape[1]
        P_asis = avg_over_reps(Fqm * vel)
        P_divR = avg_over_reps((Fqm / float(R)) * vel)
        def rms(a, b):
            z = (a - b); return float(_np.sqrt(_np.mean(z*z)))
        r_asis = rms(deps_tot, -P_asis)
        r_divR = rms(deps_tot, -P_divR)
        use_divR = r_divR < r_asis
        P_qm = P_divR if use_divR else P_asis
        which = "/R" if use_divR else "as-is"
        if _np.nanmax(_np.abs(P_asis)) > 10*_np.nanmax(_np.abs(deps_tot)):
            print(f"[check ε] WARNING: |⟨F_qm·v⟩| >> |d⟨ε⟩/dt| (as-is). Selected {which} by RMS.")

    def pr(label, dep, ref):
        if dep is None or ref is None:
            print(f"[check ε] {label}: (n/a)"); return
        r = dep + ref
        print(f"[check ε] RMS({label} + ⟨F_qm·v⟩) = {float(_np.sqrt(_np.mean(r*r))):.3e}, "
              f"bias = {float(_np.mean(r)):.3e}")

    print(f"[check ε] Using QM power normalisation: {which}")
    pr("d⟨ε_pure⟩/dt (from epsilon.npy − gauge)", deps_A, P_qm)
    pr("d⟨ε_pure⟩/dt (from energy closure)",       deps_tot, P_qm)
    if deps_EF is not None:
        pr("d⟨ε_EF⟩/dt (Σ|C|²E)",                   deps_EF, P_qm)

    fig, ax = _plt.subplots(figsize=(8,3.0))
    ax.plot(t, deps_A,   lw=LW, label="d⟨ε_pure⟩/dt  (epsilon.npy − gauge)")
    ax.plot(t, deps_tot, lw=LW, ls="--", label="d⟨ε_pure⟩/dt  (energy closure)")
    if deps_EF is not None:
        ax.plot(t, deps_EF, lw=LW, ls=":", label="d⟨ε_EF⟩/dt  (Σ|C|²E)")
    if Fqm is not None:
        ax.plot(t, -P_qm, lw=LW, color="k", alpha=0.6, label="−⟨F_qm·v⟩")
    ax.set_xlabel("time (a.u.)"); ax.set_ylabel("rate (a.u.)"); ax.grid(alpha=0.3); ax.legend()
    outpng = os.path.join(d, outpng_suffix)
    fig.savefig(outpng, dpi=150, bbox_inches="tight"); _plt.close(fig)
    print(f"[check ε] saved: {outpng}")

def choose_force_scaling(F, vel, ref_rate, label="F"):
    """
    Pick the scaling of F that best matches 'ref_rate' through the identity:
        ref_rate ≈ - avg_over_reps( (scaled F) · v )
    We test: as-is, /R, and *R (just in case the array was pre-normalised oddly).
    Returns (F_scaled, tag).
    """
    if F is None: return None, "none"
    R = vel.shape[1]
    cand = [
        (F,               "as-is"),
        (F/float(R),      "/R"),
        (F*float(R),      "*R"),
    ]
    best = None
    best_tag = "as-is"
    best_rms = float("inf")
    for Fc, tag in cand:
        P = avg_over_reps(Fc * vel)
        rms = float(np.sqrt(np.mean((ref_rate + P)**2)))
        if rms < best_rms:
            best_rms, best, best_tag = rms, Fc, tag
    # loud hint if magnitudes are wildly off
    P_as_is = avg_over_reps(F * vel)
    if np.nanmax(np.abs(P_as_is)) < 1e-12 and np.nanmax(np.abs(ref_rate)) > 0:
        print(f"[scale {label}] WARNING: ⟨{label}·v⟩ is near zero as-saved.")
    print(f"[scale {label}] chose '{best_tag}'  (RMS={best_rms:.3e})")
    return best, best_tag

def plot_c0_and_coherence(d, outpng):
    """
    Plots ⟨|C0|^2⟩ and ⟨|C0 C1*|⟩ (magnitude of coherence) vs time.
    """
    C = npy(d, "C.npy")          # (T, R, 2), complex
    t = npy(d, "time.npy")
    pop0_avg = np.mean(np.abs(C[:, :, 0])**2, axis=1)
    # magnitude of coherence per replica, then average over replicas
    coh_avg  = np.mean(np.abs(C[:, :, 0] * np.conj(C[:, :, 1])), axis=1)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(t, pop0_avg, lw=LW, label=r"$\langle |C_0|^2 \rangle$")
    ax.plot(t, coh_avg,  lw=LW, ls="--", label=r"$\langle |C_0 C_1^*| \rangle$")
    ax.set_xlabel("time (a.u.)"); ax.set_ylabel("value (a.u.)")
    ax.grid(alpha=0.3); ax.legend()
    fig.savefig(outpng, dpi=150, bbox_inches="tight"); plt.close(fig)

def df_work_from_forces(d):
    """
    Returns (t, W_df_avg, W_df_rep). Uses Fdf.npy if present, else Ftot-Feh-Fqm.
    """
    t    = npy(d, "time.npy")
    vel  = npy(d, "vel.npy")
    Fdf  = maybe_npy(d, "Fdf.npy")
    if Fdf is None:
        Ftot = maybe_npy(d, "Ftot.npy")
        Feh  = maybe_npy(d, "Feh.npy")
        Fqm  = maybe_npy(d, "Fqm.npy")
        if Ftot is None or Feh is None or Fqm is None:
            return None, None, None
        Fdf = Ftot - Feh - Fqm

    P_df_rep = power_per_rep(Fdf, vel)          # (T,R)
    W_df_rep = cumtrapz_by_time(t, P_df_rep)    # (T,R)
    W_df_avg = np.mean(W_df_rep, axis=1)        # (T,)
    return t, W_df_avg, W_df_rep

def lambda_cum_from_file(d):
    """Return (t, -∫⟨λ⟩dt). Uses lambda_ct.npy if present."""
    lam = maybe_npy(d, "lambda_ct.npy")    # (T,R) or (T,)
    if lam is None: 
        return None, None
    t = npy(d, "time.npy")
    lam = lam[:, None] if lam.ndim == 1 else lam          # (T,R)
    Lam_cum_rep = cumtrapz_by_time(t, lam)                # (T,R)
    Lam_avg = np.mean(Lam_cum_rep, axis=1)                # (T,)
    return t, -Lam_avg

def plot_phase_identity_per_rep(d, outpng):
    t = np.load(os.path.join(d, "time.npy"))
    eps = np.load(os.path.join(d, "epsilon.npy"))
    A   = maybe_npy(d, "A.npy")
    vel = np.load(os.path.join(d, "vel.npy"))
    mass = 2000.0
    info = os.path.join(d, "tullyInfo.json")
    if os.path.isfile(info):
        with open(info,"r") as f:
            mass = float(json.load(f).get("mass", mass))

    # ε_pure per replica
    if A is None:
        eps_pure = eps
    else:
        eps_pure = eps - (vel*A + 0.5*(A**2)/mass)

    Lam = maybe_npy(d, "lambda_ct.npy")
    if Lam is None:
        print("[phase-id] lambda_ct.npy missing"); return
    # cumulative −∫λ dt per replica
    Lam_cum = cumtrapz_by_time(t, Lam)             # (T,R)
    minus_int_lam = -Lam_cum

    # choose a few reps for clarity
    R = eps_pure.shape[1]
    idx = np.linspace(0, max(R-1,0), num=min(6, R), dtype=int)

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8,3.3))
    for i in idx:
        de = eps_pure[:,i] - eps_pure[0,i]
        ax.plot(t, de, lw=2, alpha=0.7)
        ax.plot(t, minus_int_lam[:,i], lw=2, ls="--", alpha=0.7)
    ax.set_xlabel("time (a.u.)"); ax.set_ylabel("energy (a.u.)")
    ax.set_title("per-rep Δε_pure (solid)  vs  −∫λ dt (dashed)")
    ax.grid(alpha=0.3)
    fig.savefig(outpng, dpi=150, bbox_inches="tight"); plt.close(fig)
    
def plot_lambda_average_identity(d, outpng):
    import numpy as np, os
    t   = np.load(os.path.join(d, "time.npy"))
    vel = np.load(os.path.join(d, "vel.npy"))          # (T,R)
    # pull lambda per-rep if you saved it; else reconstruct from PoU helper and save it
    lam = np.load(os.path.join(d, "lambda_ct.npy"))     # (T,R)

    eps  = np.load(os.path.join(d, "epsilon.npy"))      # (T,R)
    A    = np.load(os.path.join(d, "A.npy"))            # (T,R)
    M    = 2000.0
    # ε_pure per-rep
    eps_pure = eps - (vel*A + 0.5*(A**2)/M)
    d_eps_avg = np.mean(eps_pure, axis=1) - np.mean(eps_pure, axis=1)[0]

    # average −∫λ dt
    dt  = np.diff(t); mid = 0.5*(lam[1:]+lam[:-1])      # (T-1,R)
    int_lam = np.vstack([np.zeros((1,lam.shape[1])), np.cumsum(mid*dt[:,None], axis=0)])
    minus_int_lam_avg = -np.mean(int_lam, axis=1)

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8,3.2))
    ax.plot(t, d_eps_avg, lw=3, label=r"$\Delta\langle\varepsilon_{\rm pure}\rangle$")
    ax.plot(t, minus_int_lam_avg, lw=3, ls="--", label=r"$-\langle\!\int\lambda\,dt\rangle$")
    ax.set_xlabel("time (a.u.)"); ax.set_ylabel("energy (a.u.)"); ax.grid(alpha=0.3); ax.legend()
    fig.savefig(outpng, dpi=150, bbox_inches="tight"); plt.close(fig)

    # zero-sum diagnostic
    zsum = np.sum(lam, axis=1)
    print("[λ] max |sum_i λ_i(t)| =", float(np.max(np.abs(zsum))))

def plot_lambda_identity_per_rep(d, outpng, n_show=6):
    """
    Per-replica identity check:

        Δε_pure,i(t)  ?=  − ∫_0^t λ_i(t') dt'

    where ε_pure = ε − (v·A + A²/2M) (if A.npy exists; else ε is used).
    Expects a per-replica lambda time series saved as one of:
        lambda.npy  |  lambda_ct.npy  |  P_lambda.npy
    with shape (T, R).

    Parameters
    ----------
    d : str
        Run directory.
    outpng : str
        Path to save the figure.
    n_show : int
        Number of representative replicas to draw (to keep the plot readable).
    """
    # ---- load core time series ----
    t   = npy(d, "time.npy")         # (T,)
    vel = npy(d, "vel.npy")          # (T, R)
    eps = npy(d, "epsilon.npy")      # (T, R)

    # mass for gauge removal
    m_default = 2000.0
    mass, _ = load_mass_dt(d, default_mass=m_default, default_dt=None)

    # gauge-remove v·A + A^2/(2M) if A saved
    A = maybe_npy(d, "A.npy")        # (T, R) or None
    if A is not None:
        eps_pure = eps - (vel * A + 0.5 * (A**2) / float(mass))
    else:
        eps_pure = eps.copy()

    # ---- find lambda time series (per replica) ----
    lam = maybe_npy(d, "lambda.npy")
    if lam is None: lam = maybe_npy(d, "lambda_ct.npy")
    if lam is None: lam = maybe_npy(d, "P_lambda.npy")
    if lam is None:
        raise SystemExit(
            "[lambda per-rep] couldn't find lambda time series. "
            "Save one of: lambda.npy, lambda_ct.npy or P_lambda.npy (shape (T,R))."
        )
    if lam.ndim != 2 or lam.shape != eps_pure.shape:
        raise SystemExit(
            f"[lambda per-rep] unexpected shape {lam.shape}; expected {eps_pure.shape} (T,R)."
        )

    # ---- build the two sides for each replica ----
    d_eps = eps_pure - eps_pure[0:1, :]             # (T, R)
    Lint  = cumtrapz_by_time(t, lam)                # (T, R)
    minus_int_lambda = -Lint                        # (T, R)

    # ---- plotting ----
    T, R = d_eps.shape
    reps_to_show = list(range(min(n_show, R)))

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    for r in reps_to_show:
        ax.plot(t, d_eps[:, r], lw=LW-0.5)                    # solid
        ax.plot(t, minus_int_lambda[:, r], lw=LW-0.5, ls="--")# dashed

    if R > n_show:
        ax.plot([], [], lw=LW-0.5, color="k", label=f"showing {n_show}/{R} reps")

    ax.set_title(r"per-rep $\Delta \varepsilon_{\rm pure}$ (solid)  vs  $-\!\int \lambda\,dt$ (dashed)")
    ax.set_xlabel("time (a.u.)")
    ax.set_ylabel("energy (a.u.)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", framealpha=0.8)
    fig.savefig(outpng, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[lambda per-rep] saved: {outpng}")

def plot_nc_work(d, outpng):
    t    = np.load(os.path.join(d,"time.npy"))
    vel  = np.load(os.path.join(d,"vel.npy"))            # (T,R)
    Ftot = np.load(os.path.join(d,"Ftot.npy"))           # (T,R)
    Fcon = maybe_npy(d, "F_hh_cons.npy")                 # (T,R) if you saved it
    Uhh  = maybe_npy(d, "U_hh.npy")                      # (T,)

    if Fcon is None:
        raise SystemExit("[nc] Need F_hh_cons.npy (enable HH and saving).")

    Fnc   = Ftot - Fcon                                  # (T,R)
    Pnc   = Fnc * vel                                    # per-rep power
    Wnc   = cumtrapz_by_time(t, Pnc).mean(axis=1)        # avg over reps

    # energy built from your consistent builder:
    _, K_EF, eps_pure, Udf, UhhS, Etot, Eavg = ctmqc_energy_eps(d, load_mass_dt(d)[0])
    # drift not captured by U_hh:
    dE_core = (Eavg - Eavg[0]) - (UhhS - UhhS[0]) - (Udf - Udf[0])

    fig, ax = plt.subplots(figsize=(8,3.2))
    ax.plot(t, dE_core, lw=LW, label=r"Δ⟨K$_{EF}$+ε$_{pure}$⟩ − ΔU$_{hh}$ (−ΔU$_{df}$ if any)")
    ax.plot(t, Wnc,     lw=LW, ls="--", label=r"W$_{nc}$ = ∫ ⟨(F−F$_{cons}$)·v⟩ dt")
    ax.set_xlabel("time (a.u.)"); ax.set_ylabel("energy (a.u.)")
    ax.grid(alpha=0.3); ax.legend(loc="best")
    fig.savefig(outpng, dpi=150, bbox_inches="tight"); plt.close(fig)

    print(f"[nc] final mismatch = {float((dE_core - Wnc)[-1]):.3e}; saved {outpng}")
    
def plot_nonconservative_work_with_gauge(d, mass=None, outpng="nonconservative_work_with_gauge.png"):
    """
    Reproduces your W_nc figure and overlays the gauge pieces:
        Δ⟨v·A⟩, Δ⟨A²/(2M)⟩, and their sum.
    Blue:   Δ⟨K_EF+ε_pure⟩ − ΔU_hh (−ΔU_df if present)
    Orange: W_nc = ∫ ⟨(F − F_cons)·v⟩ dt
    Grey(s): gauge pieces
    """
    import os, numpy as np, matplotlib.pyplot as plt

    # --- load basics ---
    t   = npy(d, "time.npy")          # (T,)
    vel = npy(d, "vel.npy")           # (T,R)
    A   = npy(d, "A.npy")             # (T,R)
    eps = npy(d, "epsilon.npy")       # (T,R)  (includes gauge pieces)
    F   = maybe_npy(d, "Ftot.npy")    # (T,R)
    Fcons = maybe_npy(d, "F_hh_cons.npy")  # (T,R) conservative projection (saved by HH)
    Udf = maybe_npy(d, "U_density.npy")    # (T,)
    Uhh = maybe_npy(d, "U_hh.npy")         # (T,)

    if mass is None:
        mass, _ = load_mass_dt(d, default_mass=2000.0, default_dt=None)

    # --- energy side (blue curve) ---
    P     = mass * vel
    K_EF  = 0.5 * ((P + A)**2) / mass                  # (T,R)
    vA    = vel * A                                    # (T,R)
    A2    = 0.5 * (A**2) / mass                        # (T,R)
    eps_pure = eps - (vA + A2)                         # (T,R) remove gauge pieces
    Eavg   = np.mean(K_EF + eps_pure, axis=1)          # (T,)
    dEavg  = Eavg - Eavg[0]
    if Udf is None: Udf = np.zeros_like(t)
    if Uhh is None: Uhh = np.zeros_like(t)
    blue = dEavg - (Uhh - Uhh[0]) - (Udf - Udf[0])     # (T,)

    # --- non-conservative work (orange) ---
    if F is None or Fcons is None:
        raise SystemExit("[plot_nc+gauge] Need Ftot.npy and F_hh_cons.npy to form W_nc.")
    P_nc_rep = (F - Fcons) * vel                       # (T,R)
    # cumulative trapezoid along time
    dt   = np.diff(t)[:, None]
    mid  = 0.5 * (P_nc_rep[1:] + P_nc_rep[:-1])
    W_c  = np.vstack([np.zeros((1, P_nc_rep.shape[1])), np.cumsum(mid*dt, axis=0)])   # (T,R)
    W_nc = np.mean(W_c, axis=1)                        # (T,)

    # --- gauge overlays (replica-averaged deltas) ---
    vA_avg   = np.mean(vA, axis=1)
    A2_avg   = np.mean(A2, axis=1)
    gsum_avg = vA_avg + A2_avg

    # --- plot ---
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(t, blue,   lw=3, label=r"$\Delta\langle K_{\rm EF}+\varepsilon_{\rm pure}\rangle - \Delta U_{\rm hh}\;(-\Delta U_{\rm df})$")
    ax.plot(t, W_nc,   lw=3, ls="--", label=r"$W_{\rm nc}=\int\langle(F-F_{\rm cons})\cdot v\rangle\,dt$")

    # overlay gauge pieces (as Δ from t0, to match scale)
    ax.plot(t, (gsum_avg - gsum_avg[0]), lw=2, color="gray",
            label=r"$\Delta\langle v\!\cdot\!A + A^2/(2M)\rangle$")
    ax.plot(t, (vA_avg - vA_avg[0]), lw=1.6, ls=":",  color="gray",
            label=r"$\Delta\langle v\!\cdot\!A\rangle$")
    ax.plot(t, (A2_avg - A2_avg[0]), lw=1.6, ls="--", color="gray",
            label=r"$\Delta\langle A^2/(2M)\rangle$")

    ax.set_xlabel("time (a.u.)"); ax.set_ylabel("energy (a.u.)"); ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=10)
    fig.savefig(os.path.join(d, outpng), dpi=150, bbox_inches="tight")
    plt.close(fig)
    
def plot_epsilons_and_gauge(d, mass=None, outpng="epsilons_and_gauge.png", show_deltas=True):
    """
    Plots replica-averaged curves for:
      - ε_raw                 (from epsilon.npy)
      - ε_pure                (ε_raw − ⟨v·A + A²/(2M)⟩)
      - ε_BO                  (Σ |C|^2 E)
      - ε_td                  (− Im ⟨C|Ċ⟩) using centered finite difference
      - gauge pieces          (⟨v·A⟩, ⟨A²/(2M)⟩, sum)
    If show_deltas=True, everything is offset so curves start at 0.
    Also prints a closure check: ε_raw ≈ ε_BO + ε_td + gaugeSum.
    """
    import os, numpy as np, matplotlib.pyplot as plt

    # --- load arrays ---
    t   = npy(d, "time.npy")               # (T,)
    vel = npy(d, "vel.npy")                # (T,R)
    A   = npy(d, "A.npy")                  # (T,R)
    eps = npy(d, "epsilon.npy")            # (T,R)
    C   = maybe_npy(d, "C.npy")            # (T,R,S)
    E   = maybe_npy(d, "E.npy")            # (T,R,S)

    if C is None or E is None:
        raise SystemExit("[plot_eps] Need C.npy and E.npy (and epsilon.npy, A.npy, vel.npy).")

    if mass is None:
        mass, _ = load_mass_dt(d, default_mass=2000.0, default_dt=None)

    # --- gauge & pure ---
    vA     = vel * A                              # (T,R)
    A2     = 0.5 * (A**2) / float(mass)          # (T,R)
    eps_pure = eps - (vA + A2)                    # (T,R)
     

    # --- BO part: Σ|C|² E (replica-wise, then average) ---
    pops   = (np.abs(C)**2).real                  # (T,R,S)
    eps_BO = np.sum(pops * E, axis=2)             # (T,R)

    # --- time-derivative part: −Im ⟨C|Ċ⟩ (finite-diff in time) ---
    dt = np.diff(t)
    if t.size < 3:
        # simple forward/back for short runs
        Cdot = np.zeros_like(C, complex)
        Cdot[:-1] = (C[1:] - C[:-1]) / (dt[:, None, None])
        Cdot[-1]  = Cdot[-2]
    else:
        # centered finite difference for interior
        Cdot = np.zeros_like(C, complex)
        Cdot[1:-1] = (C[2:] - C[:-2]) / ((t[2:, None, None] - t[:-2, None, None]))
        # ends: one-sided
        Cdot[0]  = (C[1]  - C[0])  / (t[1]  - t[0])
        Cdot[-1] = (C[-1] - C[-2]) / (t[-1] - t[-2])

    inner   = np.einsum("trs,trs->tr", C.conj(), Cdot)     # (T,R)
    eps_td  = (-1j * inner).real                            # (T,R)
    eps_alt = eps_BO+eps_td -np.sum(vA,axis=1)
    # --- replica averages ---
    def avg(x): return np.mean(x, axis=1)
    eps_raw_avg  = avg(eps)
    eps_pure_avg = avg(eps_pure)
    eps_BO_avg   = avg(eps_BO)
    eps_td_avg   = avg(eps_td)
    vA_avg       = avg(vA)
    A2_avg       = avg(A2)
    gauge_sum    = vA_avg + A2_avg

    # --- optional convert to Δ (start at zero) for visual comparability ---
    def delta(y): return y - y[0]
    if show_deltas:
        eps_raw_avg, eps_pure_avg = delta(eps_raw_avg), delta(eps_pure_avg)
        eps_BO_avg,  eps_td_avg   = delta(eps_BO_avg),  delta(eps_td_avg)
        vA_avg, A2_avg, gauge_sum = delta(vA_avg), delta(A2_avg), delta(gauge_sum)

    # --- closure check: ε_raw ≟ ε_BO + ε_td + gauge ---
    closure = eps_BO_avg + eps_td_avg + gauge_sum
    resid   = eps_raw_avg - closure
    print("[eps-closure] max|ε_raw − (ε_BO+ε_td+gauge)| =",
          float(np.max(np.abs(resid))))

    # --- plot ---
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    # ax.plot(t, eps_raw_avg,  lw=3,               label=r"$\langle \varepsilon_{\rm raw}\rangle$")
    # ax.plot(t, eps_pure_avg, lw=3,  alpha=0.9,   label=r"$\langle \varepsilon_{\rm pure}\rangle$")
    ax.plot(t, eps_BO_avg,   lw=2.2, ls=":",    label=r"$\langle \varepsilon_{\rm BO}\rangle$")
    ax.plot(t, eps_td_avg,   lw=2.2, ls=":",    label=r"$\langle \varepsilon_{\rm td}\rangle$")

    # ax.plot(t, gauge_sum,    lw=2.0, color="gray",
    #         label=r"$\langle v\!\cdot\!A + A^2/(2M)\rangle$")
    # ax.plot(t, vA_avg,       lw=1.6, ls=":",  color="gray",
    #         label=r"$\langle v\!\cdot\!A\rangle$")
    # ax.plot(t, A2_avg,       lw=1.6, ls="--", color="gray",
    #         label=r"$\langle A^2/(2M)\rangle$")
    ax.plot(t, eps_raw_avg+gauge_sum,  lw=3,          label=r"$\langle \varepsilon_{\rm raw}+v\!\cdot\!A + A^2/(2M)\rangle$")
    ax.plot(t, eps_raw_avg,  lw=3, ls = '--',         label=r"$\langle \varepsilon_{\rm raw}\rangle$")
    ax.plot(t, gauge_sum,  lw=3, ls = '-.' ,           label=r"$\langle v\!\cdot\!A + A^2/(2M)\rangle$")
    ax.plot(t, A2_avg,  lw=3, ls = ':' ,           label=r"$\langle A^2/(2M)\rangle$")
    ax.plot(t, eps_BO_avg+eps_td_avg,   lw=2.2, ls=":",    label=r"$\langle \varepsilon_{\rm BO}+\varepsilon_{\rm td}\rangle$")

    ax.set_xlabel("time (a.u.)"); ax.set_ylabel("energy (a.u.)"); ax.grid(alpha=0.3)
    ax.legend(loc="best", ncol=2, fontsize=10)
    fig.savefig(os.path.join(d, outpng), dpi=150, bbox_inches="tight")
    plt.close(fig)

# --- canonical total energy plotter ---------------------------------------
def plot_new_total_energy(d=".", mass=2000.0, outpng="E_total_new.png",
                          also_show_old=False):
    """
    Plots the 'new' total energy:
        E_new(t) = < 0.5*M*v^2 + eps_pure > + U_df(t) + U_hh(t)
    where eps_pure = eps_raw - (v·A + A^2/(2M)).
    If also_show_old=True, overlays the older EF+raw form for reference.
    """
    # load required arrays
    t    = npy(d, "time.npy")                     # (T,)
    v    = npy(d, "vel.npy")                      # (T,R)
    A    = npy(d, "A.npy")                        # (T,R)
    epsr = npy(d, "epsilon.npy")                  # (T,R)  (raw = includes gauge)
    Udf  = npy(d, "U_density.npy")#, default=np.zeros_like(t))    # (T,)
    Uhh  = npy(d, "U_hh.npy")#,      default=np.zeros_like(t))    # (T,)

    # gauge term G = v·A + A^2/(2M)
    G = (v * A) + 0.5 * (A**2) / float(mass)      # (T,R)

    # eps_pure and canonical kinetic energy
    eps_pure = epsr - G                           # (T,R)
    K_can    = 0.5 * float(mass) * (v**2)        # (T,R)

    # ensemble averages
    E_new = np.mean(K_can + eps_pure, axis=1) + Udf + Uhh     # (T,)

    # optionally: the “old” gauge-mixed total (for visual comparison)
    if also_show_old:
        K_EF   = 0.5 * ((float(mass)*v + A)**2) / float(mass) # (T,R)
        E_old  = np.mean(K_EF + (epsr - G), axis=1) + Udf + Uhh

    # plot
    fig, ax = plt.subplots(figsize=(9,4))
    ax.plot(t, E_new, lw=2.5, label=r"$E_{\rm new}=\langle K_{\rm can}+\varepsilon_{\rm pure}\rangle+U_{\rm df}+U_{\rm HH}$")
    if also_show_old:
        ax.plot(t, E_old, lw=2.0, ls="--", label=r"old: $\langle K_{\rm EF}+\varepsilon_{\rm raw}-G\rangle+U_{\rm df}+U_{\rm HH}$")

    # show drifts relative to initial value
    ax.plot(t, E_new - E_new[0], alpha=0.15, lw=8, label=None)  # faint band for drift visual
    ax.set_xlabel("time (a.u.)")
    ax.set_ylabel("energy (a.u.)")
    ax.legend(loc="best", framealpha=0.9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outpng, dpi=170)
    print(f"[saved] {outpng}")

def plot_U_df(d, outpng="U_df.png", also_print=True):
    """
    Plot the DF potential energy U_df(t) saved in U_density.npy.
    If missing, a diagnostic message is printed.
    """
    import os, numpy as np, matplotlib.pyplot as plt

    t   = maybe_npy(d, "time.npy")
    Udf = maybe_npy(d, "U_density.npy")

    if Udf is None or t is None:
        print(f"[U_df] missing time.npy or U_density.npy in {d}")
        return

    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(t, Udf, lw=3, label=r"$U_{\rm DF}(t)$")
    ax.plot(t, Udf - Udf[0], lw=2, ls="--", color="k", alpha=0.7,
            label=r"$U_{\rm DF}(t) - U_{\rm DF}(t_0)$")
    ax.axhline(Udf[0], ls=":", color="gray", lw=1)
    ax.set_xlabel("time (a.u.)")
    ax.set_ylabel("energy (a.u.)")
    ax.grid(alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(d, outpng), dpi=150, bbox_inches="tight")
    plt.close(fig)

    if also_print:
        drift = float(Udf[-1] - Udf[0])
        print(f"[U_df] saved {outpng}  (ΔU_df = {drift:+.3e} a.u.)")


if __name__ == "__main__":
    import sys
    ap = argparse.ArgumentParser(description="CTMQC/EF diagnostics (toggleable)")

    # --- required inputs & basic options ---
    ap.add_argument("-d","--dir", dest="direct", type=str, default=None,
                    help="Run directory containing *.npy outputs.")
    ap.add_argument("--no-Qpot", action="store_true",
                    help="Exclude Qpot from EF energy in EF-only plots.")
    ap.add_argument("--show", action="store_true",
                    help="Display figures interactively where applicable.")
    ap.add_argument("--frame", type=int, default=-1,
                    help="Snapshot frame index if snapshot enabled.")
    ap.add_argument("--maxframes", type=int, default=None,
                    help="Cap frames in the movie.")
    ap.add_argument("--fps", type=int, default=25, help="Movie FPS.")
    ap.add_argument("--stride", type=int, default=3, help="Movie frame stride.")
    ap.add_argument("--coherent", dest="coherent", action="store_true", help="Show coherent curve in ansatz.")
    ap.add_argument("--no-coherent", dest="coherent", action="store_false")
    ap.set_defaults(coherent=False) # Show the coherent (phase) ansatz
    ap.add_argument("--mixture", dest="mixture", action="store_true", help="Show mixture curve in ansatz.")
    ap.add_argument("--no-mixture", dest="mixture", action="store_false")
    ap.set_defaults(mixture=True) # Show the standard CTMQC mix of Gauss ansatz

    # --- feature toggles (defaults: what you asked for) ---
    ap.add_argument("--do-c0coh",      dest="DO_C0_COH",      action="store_true")
    ap.add_argument("--no-c0coh",      dest="DO_C0_COH",      action="store_false")
    ap.set_defaults(DO_C0_COH=False)

    ap.add_argument("--do-etot",       dest="DO_ETOT",        action="store_true")
    ap.add_argument("--no-etot",       dest="DO_ETOT",        action="store_false")
    ap.set_defaults(DO_ETOT=True)

    ap.add_argument("--do-eps",        dest="DO_EPS",         action="store_true",
                    help="Run epsilon checks (ε_vs_QM + storage check).")
    ap.add_argument("--no-eps",        dest="DO_EPS",         action="store_false")
    ap.set_defaults(DO_EPS=True)

    ap.add_argument("--do-ebal",       dest="DO_EBAL",        action="store_true",
                    help="Run total energy balance (Δ⟨K+ε⟩ vs −∫⟨F_tot·v⟩dt).")
    ap.add_argument("--no-ebal",       dest="DO_EBAL",        action="store_false")
    ap.set_defaults(DO_EBAL=True)

    ap.add_argument("--do-movie",      dest="DO_MOVIE",       action="store_true")
    ap.add_argument("--no-movie",      dest="DO_MOVIE",       action="store_false")
    ap.set_defaults(DO_MOVIE=True)

    # ---- extra (kept available but OFF by default) ----
    ap.add_argument("--do-pop",        dest="DO_POP",         action="store_true",
                    help="Old populations plot.")
    ap.add_argument("--no-pop",        dest="DO_POP",         action="store_false")
    ap.set_defaults(DO_POP=True)

    ap.add_argument("--do-efplot",     dest="DO_EF_PLOT",     action="store_true",
                    help="EF vs CT energy comparison plot.")
    ap.add_argument("--no-efplot",     dest="DO_EF_PLOT",     action="store_false")
    ap.set_defaults(DO_EF_PLOT=False)

    ap.add_argument("--do-compwork",   dest="DO_COMPWORK",    action="store_true",
                    help="Component work integrals plot.")
    ap.add_argument("--no-compwork",   dest="DO_COMPWORK",    action="store_false")
    ap.set_defaults(DO_COMPWORK=False)

    ap.add_argument("--do-kinwork",    dest="DO_KINWORK",     action="store_true",
                    help="Δ⟨K⟩ vs ∫⟨F⋅v⟩dt check.")
    ap.add_argument("--no-kinwork",    dest="DO_KINWORK",     action="store_false")
    ap.set_defaults(DO_KINWORK=False)

    ap.add_argument("--do-dpdt",       dest="DO_DPDT",        action="store_true",
                    help="dP/dt diagnostic plots.")
    ap.add_argument("--no-dpdt",       dest="DO_DPDT",        action="store_false")
    ap.set_defaults(DO_DPDT=False)

    ap.add_argument("--do-snapshot",   dest="DO_SNAPSHOT",    action="store_true",
                    help="Single-frame ansatz snapshot.")
    ap.add_argument("--no-snapshot",   dest="DO_SNAPSHOT",    action="store_false")
    ap.set_defaults(DO_SNAPSHOT=False)
    
    ap.add_argument("--do-lambda-id", dest="DO_LAMBDA_ID", action="store_true",
                help="Per-rep Δε_pure vs −∫λ dt check.")
    ap.add_argument("--no-lambda-id", dest="DO_LAMBDA_ID", action="store_false")
    ap.set_defaults(DO_LAMBDA_ID=True)

    # lambda-phase driver checks
    ap.add_argument("--do-lambda",        dest="DO_LAMBDA",        action="store_true",
                    help="Plot ⟨Δε_pure⟩ vs −⟨∫λ dt⟩ (ensemble identity).")
    ap.add_argument("--no-lambda",        dest="DO_LAMBDA",        action="store_false")
    ap.set_defaults(DO_LAMBDA=True)
    
    ap.add_argument("--do-lambda-perrep", dest="DO_LAMBDA_PERREP", action="store_true",
                    help="Per-rep Δε_pure vs −∫λ dt curves.")
    ap.add_argument("--no-lambda-perrep", dest="DO_LAMBDA_PERREP", action="store_false")
    ap.set_defaults(DO_LAMBDA_PERREP=False)

    ap.add_argument("--do-nc", dest="DO_NC", action="store_true")
    ap.set_defaults(DO_NC=False)
    
    ap.add_argument("--nc-gauge", dest="DO_gauge", action="store_true",
                   help="Plot Δ⟨K_EF+ε_pure⟩−ΔU_hh (−ΔU_df) vs W_nc and overlay gauge pieces.")
    ap.add_argument("--eps-all", dest="DO_EPS_ALL", action="store_true",
                   help="Plot ε_raw, ε_pure, ε_BO, ε_td and the gauge pieces.")
    ap.set_defaults(DO_gauge=True)
    ap.set_defaults(DO_EPS_ALL=True)
    
    ap.add_argument("--do-Udf", dest="DO_UDF", action="store_true",
                    help="Plot U_df(t) from U_density.npy")
    ap.set_defaults(DO_UDF=True)

    # common options
    ap.add_argument("--data", type=str, default=".",
                   help="Path to a single run directory (where the .npy files live). Default: current dir.")
    ap.add_argument("--mass", type=float, default=None,
                   help="Override nuclear mass (a.u.). If not set, loader tries tullyInfo.json or falls back.")
    ap.add_argument("--out", type=str, default=None,
                   help="Optional output filename. If omitted, a sensible default is used.")
    ap.add_argument("--no-deltas", dest="show_deltas", action="store_false",
                   help="For --eps-all: plot absolute energies instead of Δ from t0.")

    ap.add_argument("--DO_E_NEW", dest="DO_E_NEW", action="store_true",
        help="Plot canonical total energy E_new = <0.5*M*v^2 + eps_pure> + U_df + U_hh")
    ap.add_argument("--also_old", action="store_true",
        help="Overlay the old EF+raw total for comparison")
    ap.set_defaults(DO_E_NEW=True)

    args = ap.parse_args()

    # ---- Resolve directory & metadata ----
    #direct = (args.data or args.direct or "/Users/benhumphries/Desktop/SB_model_send/Aaron_replica/CTMQC/Model_4/Kinit_40/Repeat_14/")
    #if not os.path.isdir(direct):
    #    raise SystemExit(f"Directory not found: {direct}")
    DEFAULT_RUN = "/Users/benhumphries/Desktop/SB_model_send/Aaron_replica/CTMQC/Model_4/Kinit_40/Repeat_15/"
    
    def _resolve_run_dir(args):
        # Prefer --direct/--dir, then --data (only if not "."), then DEFAULT_RUN
        cand = (
            args.direct,
            (None if args.data in (None, "", ".") else args.data),
            DEFAULT_RUN,
        )
        for c in cand:
            if c:
                p = os.path.abspath(os.path.expanduser(c))
                if os.path.isdir(p):
                    return p
        raise SystemExit(f"[error] None of the candidate run directories exist: {cand}")
    
    direct = _resolve_run_dir(args)
    print(f"[using run directory] {direct}")
    mass, dt_info = load_mass_dt(direct, default_mass=2000.0, default_dt=None)
    ensure_dir(direct)

    # ====== ENABLED BY DEFAULT ======

    # (1) C0 + coherence plot
    if args.DO_C0_COH:
        plot_c0_and_coherence(direct, os.path.join(direct, "c0_and_coherence.png"))

    # (2) Total energy components + Δ plot
    if args.DO_ETOT:
        plot_etot_components(direct, mass, os.path.join(direct, "E_total_components.png"),
                             save_arrays=True, also_print=True)

    if args.DO_EPS:
       plot_epsilon_df_identity(direct, os.path.join(direct, "epsilon_vs_df_work.png"))
       verify_epsilon_storage(direct)
    
    if args.DO_LAMBDA_ID:
        plot_phase_identity_per_rep(direct, os.path.join(direct, "lambda_phase_identity_per_rep.png"))

    # Lambda (phase-driver) identities
    if args.DO_LAMBDA:
        plot_lambda_average_identity(direct, os.path.join(direct, "lambda_phase_identity_avg.png"))
    
    if args.DO_LAMBDA_PERREP:
        plot_lambda_identity_per_rep(direct, os.path.join(direct, "lambda_phase_identity_per_rep.png"))

    if args.DO_NC:
        plot_nc_work(direct, os.path.join(direct, "nonconservative_work.png"))
        
    if args.DO_gauge:
        out = args.out or os.path.join(direct, "nonconservative_work_with_gauge.png")
        plot_nonconservative_work_with_gauge(d=direct, mass=mass, outpng=out)
    
    if args.DO_EPS_ALL:
        out = args.out or os.path.join(direct, "epsilons_and_gauge.png")
        plot_epsilons_and_gauge(d=direct, mass=mass, outpng=out, show_deltas=True)
    
    if args.DO_E_NEW:
        out = args.out or "E_total_new.png"
        plot_new_total_energy(d=direct, mass=mass, outpng=out)
        
    if args.DO_UDF:
        plot_U_df(direct, os.path.join(direct, "U_df.png"))

    # (4) Total energy balance (Δ⟨K+ε⟩ vs −∫⟨F_tot·v⟩dt)
    if args.DO_EBAL:
        tb = total_energy_balance_check(direct, mass)
        if tb["ok"]:
            print(f"[E-balance] rms(d⟨K+ε⟩/dt + ⟨F_tot·v⟩) = {tb['rms']:.3e}, bias = {tb['bias']:.3e}")
            fig, ax = plt.subplots(figsize=(8,3.2))
            ax.plot(tb["t"], tb["dE"],    lw=LW, label="Δ⟨K+ε⟩")
            ax.plot(tb["t"], tb["W_tot"], lw=LW, ls="--",
                    label=r"− avg$_r$ ∫ F$_{\rm tot}\!\cdot\!v$ dt")
            ax.set_xlabel("time (a.u.)"); ax.set_ylabel("energy (a.u.)")
            ax.legend(); ax.grid(alpha=0.3)
            fig.savefig(os.path.join(direct, "E_vs_work_total.png"), dpi=150, bbox_inches="tight")
            plt.close(fig)

            fig2, ax2 = plt.subplots(figsize=(8,3.0))
            ax2.plot(tb["t"], tb["resid"], lw=LW, color="k", label="d⟨K+ε⟩/dt + ⟨F_tot·v⟩")
            ax2.axhline(0, ls=":", lw=1); ax2.grid(alpha=0.3); ax2.legend()
            ax2.set_xlabel("time (a.u.)"); ax2.set_ylabel("rate (a.u.)")
            fig2.savefig(os.path.join(direct, "E_balance_residual.png"), dpi=150, bbox_inches="tight")
            plt.close(fig2)
        else:
            print(f"[E-balance] skipped: {tb['reason']}")

    # (5) Movie
    if args.DO_MOVIE:
        animate_ansatz(direct, mass,
                       outbase=os.path.join(direct, "ctmqc_ansatz"),
                       fps=args.fps, frame_stride=args.stride, n_grid=2400,
                       max_frames=args.maxframes, dpi=120, show=args.show,
                       show_coherent=bool(args.coherent), show_mixture=bool(args.mixture))

    # ====== OPTIONAL (OFF BY DEFAULT) ======

    if args.DO_POP:
        plot_populations(direct, os.path.join(direct, "populations.png"))

    if args.DO_EF_PLOT:
        plot_energies(direct, mass, os.path.join(direct, "energy_comparison.png"),
                      include_ef=True, no_Qpot=args.no_Qpot, also_print=True)

    if args.DO_COMPWORK:
        plot_component_work(direct, os.path.join(direct, "work_components.png"), also_print=True)

    if args.DO_KINWORK:
        kc = kinetic_work_check(direct, mass)
        if kc["ok"]:
            print(f"[K-work] rms(Δ⟨K⟩ − ∫⟨F·v⟩dt) = {kc['rms']:.3e}, bias = {kc['bias']:.3e}")
            fig, ax = plt.subplots(figsize=(8,3.2))
            ax.plot(kc["t"], kc["dK"],   lw=LW, label="Δ⟨K⟩")
            ax.plot(kc["t"], kc["Wtot"], lw=LW, ls="--", label=r"− avg$_r$ ∫ F$_{\rm tot}\!\cdot\!v$ dt")
            ax.set_xlabel("time (a.u.)"); ax.set_ylabel("energy (a.u.)")
            ax.legend(); ax.grid(alpha=0.3)
            fig.savefig(os.path.join(direct, "K_vs_work_total.png"), dpi=150, bbox_inches="tight")
            plt.close(fig)
        else:
            print(f"[K-work] skipped: {kc['reason']}")

    if args.DO_DPDT:
        t_num, dP_num = dpdt_numeric(direct, mass, dt_info)
        ana = dpdt_analytic(direct)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(t_num, dP_num, lw=LW, ls="--", label="⟨dP/dt⟩ numeric (M·dv/dt)")
        if ana is not None:
            t_ana, dP_ana = ana
            ax.plot(t_ana, dP_ana, lw=LW, label="⟨dP/dt⟩ analytic (fields)")
        else:
            print("[dP/dt] analytic dP_dt.npy not found; numeric only.")
        ax.set_xlabel("time (a.u.)"); ax.set_ylabel("momentum rate / force (a.u.)")
        ax.legend(); ax.grid(alpha=0.3)
        fig.savefig(os.path.join(direct, "dpdt_diagnostic.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

    if args.DO_SNAPSHOT:
        out_png = os.path.join(direct, "ansatz_snapshot.png")
        plot_ansatz_snapshot(direct, mass, k=args.frame, outpng=out_png,
                             show=args.show, show_coherent=bool(args.coherent), show_mixture=bool(args.mixture))
        print(f"[snapshot] saved {os.path.abspath(out_png)}")



