# ---------------------------------------------------------------------------
# Selfcontained plotting script for the Blumberger Group CTMQC - v1
# Contributors: B.S. Humphries
# Date last edited: 25.11.25, by BSH
# ---------------------------------------------------------------------------

# BSH NB: To effectively use this script, set the default loading directory for 
# the runs you wish to plot near the bottom (DEFAULT_RUN).

"""
Includes:
  - Total energy components (⟨K⟩, ⟨V⟩, ⟨E_tot⟩) and energy-drift print
  - Coherence plot: ⟨|C0|^2⟩ and ⟨|C0 C1*|⟩
  - Nuclear ansatz snapshot and movie (mixture / coherent options)

Assumes a CTMQC run directory containing:
  time.npy         (T,)
  vel.npy          (T, R)
  C.npy            (T, R, S)
  E.npy            (T, R, S)
  pos.npy          (T, R)
  sigma.npy        (T, R)
  S.npy            (T, R)
  tullyInfo.json   (optional: {"mass": ..., "dt": ...})
"""

import os
import json
import argparse

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams['text.usetex'] = False
mpl.rcParams['axes.unicode_minus'] = False

# --------- small utils ----------
LW = 3
AU_TO_FS = 0.02418884254

def load_or_default(path, filename, default=None):
    f = os.path.join(path, filename)
    if os.path.isfile(f):
        return np.load(f)
    return default

def npy(dirpath, name):
    """Convenience loader for .npy files."""
    return np.load(os.path.join(dirpath, name))

def maybe_npy(dirpath, name):
    """Load .npy if present, else return None."""
    p = os.path.join(dirpath, name)
    return np.load(p) if os.path.isfile(p) else None

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def safe_abs2(z):
    """Squared magnitude, safely forced to real."""
    return (np.abs(z) ** 2).real

def avg_over_reps(x):
    """Average over replica axis (axis=1), assuming time axis 0."""
    return np.mean(x, axis=1)

def drift_slope(t, y):
    """Linear-fit slope dy/dt; used as a simple energy-drift proxy."""
    if len(t) < 2:
        return 0.0
    return float(np.polyfit(t, y, 1)[0])

def load_mass_dt(d, default_mass=2000.0, default_dt=None):
    """Read mass and dt from tullyInfo.json if available."""
    info = os.path.join(d, "tullyInfo.json")
    if os.path.isfile(info):
        try:
            with open(info, "r") as f:
                meta = json.load(f)
            m = float(meta.get("mass", default_mass))
            dt = meta.get("dt", default_dt)
            dt = float(dt) if dt is not None else default_dt
            return m, dt
        except Exception:
            pass
    return default_mass, default_dt

# --------- energy builder & plot ----------
def ctmqc_energy_basic(d, mass):
    """
    Basic CTMQC energy:
        K(t,R) = 0.5 * M * v^2
        V(t,R) = Σ_s |C_s|^2 E_s
        E_tot  = K + V

    Returns:
        t, K, V, E_tot, E_avg
    """
    t = npy(d, "time.npy")          # (T,)
    vel = npy(d, "vel.npy")         # (T, R)
    E_pes = npy(d, "E.npy")         # (T, R, S)

    pops = maybe_npy(d, "modC_squared.npy")
    if pops is None:
        C = npy(d, "C.npy")         # (T, R, S)
        pops = safe_abs2(C)

    if E_pes.shape != pops.shape:
        raise SystemExit(
            f"[energy] Shape mismatch: pops {pops.shape} vs E {E_pes.shape}"
        )

    V = np.sum(pops * E_pes, axis=2)      # (T, R)
    K = 0.5 * mass * vel ** 2             # (T, R)
    E_tot = K + V                         # (T, R)
    E_avg = avg_over_reps(E_tot)          # (T,)

    return t, K, V, E_tot, E_avg

def plot_energies(d, mass, outpng, also_print=True, save_arrays=True, show=False):
    """
    Plot ⟨K⟩, ⟨V⟩ and ⟨E_tot⟩ vs time and print a simple drift estimate.
    """
    t, K, V, E_tot, E_avg = ctmqc_energy_basic(d, mass)

    kin_avg = avg_over_reps(K)
    pot_avg = avg_over_reps(V)
    tot_avg = E_avg

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(t, kin_avg, lw=LW, label=r"⟨K⟩")
    ax.plot(t, pot_avg, lw=LW, label=r"⟨V⟩")
    ax.plot(t, tot_avg, lw=LW, ls="--", color="k", label=r"⟨E_{\rm tot}⟩")
    ax.set_xlabel("time (a.u.)")
    ax.set_ylabel("energy (a.u.)")
    ax.grid(alpha=0.3)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(outpng, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    if save_arrays:
        np.save(os.path.join(d, "E_kin_avg.npy"), kin_avg)
        np.save(os.path.join(d, "E_pot_avg.npy"), pot_avg)
        np.save(os.path.join(d, "E_tot_avg.npy"), tot_avg)
        np.save(os.path.join(d, "E_tot_per_rep.npy"), E_tot)

    # drift print
    drift = drift_slope(t, tot_avg)
    span = max(t[-1] - t[0], 1.0)
    rel_over_run = drift * span / (np.max(np.abs(tot_avg)) + 1e-30)
    if also_print:
        print(f"[E_tot] drift: {drift:.3e} a.u./au  (rel over run: {rel_over_run:.3e})")
        print(f"[E_tot] saved plot: {outpng}")

# --------- populations & coherence ----------
def plot_populations(d, outpng, show=False):
    """
    Old population plot (optional, off by default in CLI).
    """
    C = npy(d, "C.npy")       # (T, R, S)
    t = npy(d, "time.npy")

    pop0 = safe_abs2(C[:, :, 0])
    pop1 = safe_abs2(C[:, :, 1]) if C.shape[2] > 1 else None

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(t, pop0, color="grey", alpha=0.25)
    ax.plot(t, np.mean(pop0, axis=1), color="k", lw=LW, label="⟨|C₀|²⟩")
    if pop1 is not None:
        ax.plot(t, np.mean(pop1, axis=1), color="C1", lw=LW, label="⟨|C₁|²⟩")

    ax.set_xlabel(r"$t$ / a.u.")
    ax.set_ylabel("Population")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outpng, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

def plot_c0_and_coherence(d, outpng, show=False):
    """
    Plots ⟨|C0|^2⟩ and ⟨|C0 C1*|⟩ (magnitude of coherence) vs time.
    """
    C = npy(d, "C.npy")          # (T, R, S), complex
    t = npy(d, "time.npy")

    if C.shape[2] < 2:
        raise SystemExit("[coherence] Need at least 2 electronic states in C.npy.")

    pop0_avg = np.mean(np.abs(C[:, :, 0]) ** 2, axis=1)
    coh_avg = np.mean(np.abs(C[:, :, 0] * np.conj(C[:, :, 1])), axis=1)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(t, pop0_avg, lw=LW, label=r"$\langle |C_0|^2 \rangle$")
    ax.plot(t, coh_avg,  lw=LW, ls="--", label=r"$\langle |C_0 C_1^*| \rangle$")
    ax.set_xlabel("time (a.u.)")
    ax.set_ylabel("value")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outpng, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    print(f"[coherence] saved {outpng}")

# --------- ansatz (snapshot + movie) ----------
def make_global_grid(allR, allSigma, n_grid=2400):
    Rmin = float(np.min(allR))
    Rmax = float(np.max(allR))
    sigs = allSigma[allSigma > 0]
    pad = 4.0 * (np.median(sigs) if sigs.size else 1.0)
    Rmin -= pad
    Rmax += pad
    if Rmin == Rmax:
        Rmin -= 1.0
        Rmax += 1.0
    return np.linspace(Rmin, Rmax, n_grid)

def rho_mixture(Rg, R, sig):
    """Mixture (no phase) ansatz density."""
    rho = np.zeros_like(Rg, float)
    for Ri, si in zip(R, sig):
        if si <= 0:
            continue
        rho += (1.0 / (np.sqrt(2 * np.pi) * si)) * np.exp(-(Rg - Ri) ** 2 / (2 * si ** 2))
    return rho

def rho_coherent(Rg, R, P, S, sig):
    """Coherent (with phase) ansatz density."""
    chi = np.zeros_like(Rg, complex)
    for Ri, Pi, Si, si in zip(R, P, S, sig):
        if si <= 0:
            continue
        env = np.exp(-(Rg - Ri) ** 2 / (4 * si ** 2))
        amp = (1.0 / (np.sqrt(2 * np.pi) * si)) ** 0.5 * env
        chi += amp * np.exp(1j * (Pi * (Rg - Ri) + Si))
    return np.abs(chi) ** 2

def plot_ansatz_snapshot(
    d,
    mass,
    k=-1,
    n_grid=2400,
    outpng=None,
    show=True,
    show_coherent=False,
    show_mixture=True,
):
    """
    Single-time snapshot of nuclear ansatz density:
      - mixture (no phase)
      - coherent (with phase) if requested
    """
    allR = npy(d, "pos.npy")
    allv = npy(d, "vel.npy")
    allS = npy(d, "S.npy")
    allSig = npy(d, "sigma.npy")
    t = npy(d, "time.npy")

    k = (allR.shape[0] - 1) if k is None or k < 0 else min(k, allR.shape[0] - 1)
    R, v, S, sig = allR[k], allv[k], allS[k], allSig[k]
    P = mass * v

    Rg = make_global_grid(allR, allSig, n_grid=n_grid)
    rhoA = rho_mixture(Rg, R, sig) if show_mixture else None
    rhoB = rho_coherent(Rg, R, P, S, sig) if show_coherent else None

    fig, axs = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    # density
    ax = axs[0]
    if show_mixture:
        ax.plot(Rg, rhoA, lw=LW, label="Mixture (no phase)")
    if show_coherent:
        ax.plot(Rg, rhoB, lw=LW, ls="--", label="Coherent (with phase)")
    if show_mixture and rhoA is not None:
        ax.scatter(R, np.interp(R, Rg, rhoA), s=12, alpha=0.7, label="replicas")

    ymax = 1e-6
    if show_mixture and rhoA is not None:
        ymax = max(ymax, float(rhoA.max()))
    if show_coherent and rhoB is not None:
        ymax = max(ymax, float(rhoB.max()))
    ax.set_ylim(0, ymax * 1.2)

    ax.set_ylabel(r"$\rho(R)$")
    ax.set_title(f"t = {t[k] * AU_TO_FS:.3f} fs  (index {k})")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)

    # difference
    ax2 = axs[1]
    if show_mixture and show_coherent:
        ax2.plot(Rg, rhoB - rhoA, lw=LW - 1)
    else:
        ax2.plot(Rg, np.zeros_like(Rg), lw=LW - 1)
    ax2.axhline(0, lw=1, ls=":")
    ax2.set_ylabel(r"$\rho_{\rm coh}-\rho_{\rm mix}$")
    ax2.set_xlabel("R (bohr)")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    if outpng:
        fig.savefig(outpng, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

    if outpng:
        print(f"[snapshot] saved {os.path.abspath(outpng)}")

def animate_ansatz(
    d,
    mass,
    outbase="ctmqc_ansatz",
    *,
    fps=25,
    frame_stride=3,
    n_grid=1200,
    max_frames=None,
    dpi=120,
    show=True,
    show_coherent=False,
    show_mixture=True,
):
    """
    Animated ansatz evolution (mixture/coherent nuclear densities).
    Saves MP4 if ffmpeg is available; else falls back to GIF.
    """
    from matplotlib.animation import FuncAnimation

    allR = npy(d, "pos.npy")
    allv = npy(d, "vel.npy")
    # S fallback to zero (same shape as velocities or positions)
    allS = load_or_default(
        d,
        "S.npy",
        default=np.zeros_like(allv)  # or allR — whichever shape is correct
    )
    allSig = npy(d, "sigma.npy")
    t = npy(d, "time.npy")

    try:
        allE = npy(d, "E.npy")
    except Exception:
        allE = None
        print("[movie] WARNING: E.npy missing; PES overlay skipped.")

    Tfull = allR.shape[0]
    idx = list(range(0, Tfull, max(1, int(frame_stride))))
    if max_frames is not None:
        idx = idx[: int(max_frames)]
    print(f"[movie] frames used: {len(idx)} / {Tfull} (stride={frame_stride})")

    Rg = make_global_grid(allR[idx], allSig[idx], n_grid=n_grid)

    def kernel_smooth(x, y, xgrid, bw):
        if bw <= 0:
            bw = (xgrid[1] - xgrid[0]) * 2.0
        W = np.exp(- (xgrid[:, None] - x[None, :]) ** 2 / (2 * bw ** 2))
        num = W @ y
        den = W.sum(axis=1) + 1e-300
        return num / den

    fig, ax = plt.subplots(figsize=(8, 4.5))
    lineA, = ax.plot([], [], lw=LW, label="Mixture (no phase)" if show_mixture else None)
    lineB, = ax.plot([], [], lw=LW, ls="--", label="Coherent (phase)" if show_coherent else None)
    scat = ax.scatter([], [], s=10, alpha=0.7)
    pes0, = ax.plot([], [], lw=LW - 1, ls=":", alpha=0.5, label="PES S0 (norm.)")
    pes1, = ax.plot([], [], lw=LW - 1, ls="-.", alpha=0.5, label="PES S1 (norm.)")

    ax.set_xlim(Rg[0], Rg[-1])
    ax.set_ylim(0, 1)
    ax.set_xlabel("R (bohr)")
    ax.set_ylabel(r"$\rho(R)$")
    ax.grid(alpha=0.3)
    if show_mixture or show_coherent:
        ax.legend(loc="best")
    title = ax.set_title("")

    def init():
        lineA.set_data([], [])
        lineB.set_data([], [])
        pes0.set_data([], [])
        pes1.set_data([], [])
        scat.set_offsets(np.c_[[], []])
        title.set_text("")
        return lineA, lineB, pes0, pes1, scat, title

    def update(j):
        k = idx[j]
        R, v, S, sig = allR[k], allv[k], allS[k], allSig[k]
        P = mass * v

        rhoA = rho_mixture(Rg, R, sig) if show_mixture else None
        rhoB = rho_coherent(Rg, R, P, S, sig) if show_coherent else None

        if show_mixture and rhoA is not None:
            lineA.set_data(Rg, rhoA)
        else:
            lineA.set_data([], [])

        if show_coherent and rhoB is not None:
            lineB.set_data(Rg, rhoB)
        else:
            lineB.set_data([], [])

        if show_mixture and rhoA is not None and R.size:
            ycent = np.interp(R, Rg, rhoA)
            scat.set_offsets(np.c_[R, ycent])
        else:
            scat.set_offsets(np.zeros((0, 2)))

        ymax = 1e-6
        if show_mixture and rhoA is not None:
            ymax = max(ymax, float(rhoA.max()))
        if show_coherent and rhoB is not None:
            ymax = max(ymax, float(rhoB.max()))
        ax.set_ylim(0, ymax * 1.2)

        if allE is not None:
            E_t = allE[k]
            if np.any(sig > 0):
                bw = float(np.median(sig[sig > 0]))
            else:
                bw = (Rg[1] - Rg[0]) * 2.0
            E0g = kernel_smooth(R, E_t[:, 0], Rg, bw)
            E1g = kernel_smooth(R, E_t[:, 1], Rg, bw)
            Emin, Emax = float(min(E0g.min(), E1g.min())), float(max(E0g.max(), E1g.max()))
            span = Emax - Emin if Emax > Emin else 1.0
            height = ymax * 0.95
            pes0.set_data(Rg, (E0g - Emin) / span * height)
            pes1.set_data(Rg, (E1g - Emin) / span * height)

        title.set_text(f"t = {t[k] * AU_TO_FS:.3f} fs  (frame {j + 1}/{len(idx)})")
        return lineA, lineB, pes0, pes1, scat, title

    anim = FuncAnimation(fig, update, frames=len(idx),
                         init_func=init, blit=False, interval=1000 / fps)

    outbase = os.path.abspath(outbase)
    mp4 = f"{outbase}.mp4"
    gif = f"{outbase}.gif"

    # Try MP4, then GIF
    try:
        from matplotlib.animation import FFMpegWriter
        if FFMpegWriter.isAvailable():
            writer = FFMpegWriter(
                fps=fps,
                codec="libx264",
                extra_args=[
                    "-pix_fmt", "yuv420p",
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                    "-crf", "28",
                    "-preset", "veryfast",
                    "-movflags", "faststart",
                ],
            )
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

    if show:
        plt.show()
    else:
        plt.close(fig)

# --------- CLI ----------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Minimal CTMQC diagnostics")

    # --- run directory & mass ---
    ap.add_argument(
        "-d", "--dir", dest="direct", type=str, default=None,
        help="Primary run directory containing *.npy outputs."
    )
    ap.add_argument(
        "--data", type=str, default=".",
        help="Alternative run directory (used if --dir not given and not '.')."
    )
    ap.add_argument(
        "--mass", type=float, default=None,
        help="Override nuclear mass (a.u.). If not set, use tullyInfo.json or default 2000."
    )

    # display / ansatz options
    ap.add_argument(
        "--no-show", dest="show", action="store_false",
        help="Disable interactive display; only save figures/movies.",
    )
    ap.set_defaults(show=True)

    ap.add_argument(
        "--frame", type=int, default=-1,
        help="Snapshot frame index if snapshot enabled.",
    )
    ap.add_argument(
        "--maxframes", type=int, default=None,
        help="Cap frames in the movie.",
    )
    ap.add_argument(
        "--fps", type=int, default=25,
        help="Movie FPS.",
    )
    ap.add_argument(
        "--stride", type=int, default=3,
        help="Movie frame stride.",
    )
    ap.add_argument(
        "--coherent", dest="coherent", action="store_true",
        help="Show coherent curve in ansatz.",
    )
    ap.add_argument(
        "--no-coherent", dest="coherent", action="store_false",
    )
    ap.set_defaults(coherent=False)

    ap.add_argument(
        "--mixture", dest="mixture", action="store_true",
        help="Show mixture curve in ansatz.",
    )
    ap.add_argument(
        "--no-mixture", dest="mixture", action="store_false",
    )
    ap.set_defaults(mixture=True)

    # feature toggles (defaults: energy + coherence + movie ON)
    ap.add_argument(
        "--do-etot", dest="DO_ETOT", action="store_true",
        help="Plot CTMQC total energy and components.",
    )
    ap.add_argument(
        "--no-etot", dest="DO_ETOT", action="store_false",
    )
    ap.set_defaults(DO_ETOT=True)

    ap.add_argument(
        "--do-c0coh", dest="DO_C0_COH", action="store_true",
        help="Plot ⟨|C0|^2⟩ and coherence.",
    )
    ap.add_argument(
        "--no-c0coh", dest="DO_C0_COH", action="store_false",
    )
    ap.set_defaults(DO_C0_COH=True)

    ap.add_argument(
        "--do-movie", dest="DO_MOVIE", action="store_true",
        help="Make ansatz movie.",
    )
    ap.add_argument(
        "--no-movie", dest="DO_MOVIE", action="store_false",
    )
    ap.set_defaults(DO_MOVIE=True)

    # extra (off by default)
    ap.add_argument(
        "--do-pop", dest="DO_POP", action="store_true",
        help="Old populations plot.",
    )
    ap.add_argument(
        "--no-pop", dest="DO_POP", action="store_false",
    )
    ap.set_defaults(DO_POP=False)

    ap.add_argument(
        "--do-snapshot", dest="DO_SNAPSHOT", action="store_true",
        help="Single-frame ansatz snapshot.",
    )
    ap.add_argument(
        "--no-snapshot", dest="DO_SNAPSHOT", action="store_false",
    )
    ap.set_defaults(DO_SNAPSHOT=False)

    args = ap.parse_args()

    # ---- default run + resolver ----
    DEFAULT_RUN = "/Users/benhumphries/Desktop/SB_model_send/Aaron_replica/CTMQC/Model_4/Kinit_40/Repeat_17"

    def _resolve_run_dir(args):
        """
        Prefer --dir, then --data (if not '.'), then DEFAULT_RUN.
        """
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
    ensure_dir(direct)

    # get mass
    mass, _dt_info = load_mass_dt(direct, default_mass=2000.0, default_dt=None)
    if args.mass is not None:
        mass = float(args.mass)
    print(f"[mass] using M = {mass} a.u.")

    # ---- enabled by default ----
    if args.DO_ETOT:
        plot_energies(
            direct,
            mass,
            os.path.join(direct, "E_total_basic.png"),
            show=args.show,
        )

    if args.DO_C0_COH:
        plot_c0_and_coherence(
            direct,
            os.path.join(direct, "c0_and_coherence.png"),
            show=args.show,
        )

    if args.DO_MOVIE:
        animate_ansatz(
            direct,
            mass,
            outbase=os.path.join(direct, "ctmqc_ansatz"),
            fps=args.fps,
            frame_stride=args.stride,
            n_grid=1200,
            max_frames=args.maxframes,
            dpi=120,
            show=args.show,
            show_coherent=bool(args.coherent),
            show_mixture=bool(args.mixture),
        )

    # ---- optional (off by default) ----
    if args.DO_POP:
        plot_populations(
            direct,
            os.path.join(direct, "populations.png"),
            show=args.show,
        )

    if args.DO_SNAPSHOT:
        out_png = os.path.join(direct, "ansatz_snapshot.png")
        plot_ansatz_snapshot(
            direct,
            mass,
            k=args.frame,
            outpng=out_png,
            show=args.show,
            show_coherent=bool(args.coherent),
            show_mixture=bool(args.mixture),
        )
