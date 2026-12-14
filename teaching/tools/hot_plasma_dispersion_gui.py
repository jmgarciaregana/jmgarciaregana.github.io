#!/usr/bin/env python3
"""
Hot plasma dispersion relation explorer: Maxwellian electrons + cold ions.

The companion of ../Cold_plasma_dispersion_relation/cold_plasma_dispersion_gui.py,
with the same three tabs (parallel, perpendicular and oblique propagation), the
same normalization (omega/Omega_e versus k c/Omega_e) and the same plasma
parameters, plus the electron temperature T_e.

Physics
-------
The electron susceptibility is the non-relativistic hot plasma tensor for a
Maxwellian (lecture notes, Sec. "Hot plasma waves"): a sum over the cyclotron
harmonics m, each weighted by Lambda_m(lambda) = exp(-lambda) I_m(lambda), with
lambda = (k_perp rho_e)^2 (FLR), and the plasma dispersion function
Z(zeta_m), zeta_m = (omega - m Omega_e) / (k_par v_te sqrt 2) (Landau and
cyclotron resonances). Conventions: exp(i k.x - i omega t), signed cyclotron
frequencies (Omega_s = -Omega_e for electrons), k = (k sin theta, 0, k cos theta),
v_te = sqrt(T_e/m_e), rho_e = v_te/Omega_e. The ions are kept cold, so ion
cyclotron harmonics, ion Bernstein waves and ion Landau damping are absent.

The wave equation  D(k, omega).E = 0,  D = n n - n^2 I + eps,  is solved for real
omega and real k with the Hermitian part of D (weak damping). For each root the
spatial damping rate is estimated to first order,
    Im k / Re k = |Im det D| / |k d(det D_H)/dk|,
and the root is coloured with it. Strongly damped roots (above a threshold) are
hidden: there the wave does not propagate.

What to look for
----------------
* Small T_e: everything collapses on the cold solutions (thick translucent).
* Parallel: the electrostatic omega = omega_pe line becomes the Bohm-Gross
  (Langmuir) wave, Landau damped as k lambda_De grows; the R wave is absorbed
  near Omega_e (cyclotron damping); an ion acoustic wave omega = k c_s appears.
* Field "harmonics" (0 = automatic): keeping |m| <= M gives the Bernstein
  branches of the bands below (M+1) Omega_e only. |m| <= 1 already gives the
  band (1, 2), since Lambda_1(lambda) is kept to all orders in k_perp rho_e;
  each further harmonic m adds the branch just above m Omega_e (for
  omega_pe = 2 Omega_e, m = 2 adds the band that contains omega_UH).
* Perpendicular: electron Bernstein waves between the harmonics of Omega_e;
  the X mode connects to them near the upper hybrid frequency. The O and X
  modes also acquire resonances next to the harmonics (short branches hugging
  m Omega_e), with weight Lambda_m ~ (k_perp rho_e)^(2|m|): the FLR coupling
  behind O1, X2, O2... heating. For k_par = 0 exactly there is no damping.
* Oblique: absorption bands near the harmonics m Omega_e (ECRH/ECE).

Usage:
    python3 hot_plasma_dispersion_gui.py            # interactive window
    python3 hot_plasma_dispersion_gui.py --save     # write the three figures as PNG
"""

import os
import sys
from dataclasses import dataclass, asdict

import numpy as np
import matplotlib
from scipy.special import wofz, ive

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "Cold_plasma_dispersion_relation"))
import cold_plasma_dispersion_gui as cold   # noqa: E402  (also sets the fonts)

bf = cold.bf
ME_C2_KEV = 510.999   # electron rest energy (keV)


# -----------------------------------------------------------------------------
# Physics (independent of the GUI)
# -----------------------------------------------------------------------------

@dataclass
class Params:
    wpe: float = 2.0      # omega_pe / Omega_e
    mu: float = 1836.0    # m_i / m_e
    Z: float = 1.0        # ion charge number
    Te: float = 1.0       # electron temperature (keV)
    kmin: float = 1e-2    # k c / Omega_e axis limits
    kmax: float = 1e2
    wmin: float = 1e-4    # omega / Omega_e axis limits
    wmax: float = 1e2
    log: bool = True      # logarithmic axes
    nw: int = 700         # grid points in omega
    nk: int = 900         # grid points in k
    dmax: float = 0.1     # roots with Im k / Re k above this are hidden
    nharm: int = 0        # harmonics kept, |m| <= nharm (0: as many as needed)


def thermal(p):
    """v_te/c (= rho_e Omega_e/c), lambda_De Omega_e/c, c_s/c."""
    vte = np.sqrt(p.Te / ME_C2_KEV)
    return dict(vte=vte, lde=vte / p.wpe, cs=vte * np.sqrt(p.Z / p.mu))


def Zfun(z):
    """Plasma dispersion function for real argument (k_par > 0)."""
    return 1j * np.sqrt(np.pi) * wofz(z + 0j)


def susceptibility(W, K, theta, p, tol=1e-15, nmax=150):
    """Electron (hot, Maxwellian) + ion (cold) susceptibility tensor elements.

    W: column of omega/Omega_e, shape (NW, 1); K: row of k c/Omega_e, shape (1, NK).
    Returns xx, yy, zz, xy, xz, yz (complex arrays (NW, NK)); the others follow
    from yx = -xy, zx = xz, zy = -yz."""
    s = -1.0                                   # signed Omega_e / |Omega_e|
    beta = np.sqrt(2.0) * thermal(p)["vte"]    # sqrt(2 T_e/m_e)/c
    th = np.radians(theta)
    cth = 0.0 if theta == 90 else np.cos(th)
    sth = 0.0 if theta == 0 else np.sin(th)
    Kpar, Kper = K * cth, K * sth
    lam = 0.5 * (Kper * beta) ** 2             # (k_perp rho_e)^2
    lamf = np.maximum(lam, 1e-12)
    lmax = float(lam.max())
    if p.nharm > 0:
        N = int(p.nharm)
    else:
        N = 2
        while N < nmax and ive(N - 1, lmax) > tol:
            N += 1
    Lam = {n: ive(abs(n), lam) for n in range(-N - 1, N + 2)}
    shape = (W.shape[0], K.shape[1])
    S = {key: np.zeros(shape, complex) for key in ("xx", "yy", "xy", "xz", "yz", "zz")}
    for n in range(-N, N + 1):
        L = Lam[n]
        Ld = 0.5 * (Lam[n - 1] + Lam[n + 1]) - L          # dLambda_n/dlambda
        R = ive(abs(n), lamf) / lamf                      # Lambda_n / lambda
        weight = L + np.abs(Ld) + (abs(n) == 1)
        cols = np.nonzero(weight[0] > tol)[0]
        if cols.size == 0:
            continue
        Wc = W
        if cth == 0.0:                                   # k_par = 0 exactly
            zZ = -Wc / (Wc - n * s) * np.ones((1, cols.size))
            zZp = np.zeros_like(zZ)
            zzZp = -zZ
        else:
            kb = Kpar[:, cols] * beta
            z0 = Wc / kb
            zn = (Wc - n * s) / kb
            Zn = Zfun(zn)
            Zp = -2.0 * (1.0 + zn * Zn)
            zZ, zZp, zzZp = z0 * Zn, z0 * Zp, z0 * zn * Zp
        Lc, Ldc, Rc, lc = L[:, cols], Ld[:, cols], R[:, cols], lam[:, cols]
        S["xx"][:, cols] += n * n * Rc * zZ
        S["yy"][:, cols] += (n * n * Rc - 2.0 * lc * Ldc) * zZ
        S["xy"][:, cols] += n * Ldc * zZ
        S["xz"][:, cols] += n * Rc * zZp
        S["yz"][:, cols] += Ldc * zZp
        S["zz"][:, cols] += Lc * zzZp
    pre = p.wpe ** 2 / W ** 2
    kb2 = 0.5 * Kper * beta                     # k_perp v_te sqrt2 / (2 |Omega_e|)
    chi = dict(xx=pre * S["xx"], yy=pre * S["yy"], zz=-pre * S["zz"],
               xy=1j * pre * S["xy"], xz=-pre * s * kb2 * S["xz"],
               yz=1j * pre * s * kb2 * S["yz"])
    # cold ions: omega_pi^2 = omega_pe^2 Z m_e/m_i, Omega_i = Omega_e Z m_e/m_i
    Oi, wpi2 = p.Z / p.mu, p.wpe ** 2 * p.Z / p.mu
    with np.errstate(divide="ignore", invalid="ignore"):
        chi["xx"] = chi["xx"] - wpi2 / (W ** 2 - Oi ** 2)
        chi["yy"] = chi["yy"] - wpi2 / (W ** 2 - Oi ** 2)
        chi["xy"] = chi["xy"] - 1j * wpi2 * Oi / (W * (W ** 2 - Oi ** 2))
        chi["zz"] = chi["zz"] - wpi2 / W ** 2
    return chi, N


def dispersion(W, K, theta, p):
    """det D (complex) and det D_H (Hermitian part, real) on the (omega, k) grid."""
    chi, N = susceptibility(W, K, theta, p)
    th = np.radians(theta)
    c2 = 0.0 if theta == 90 else np.cos(th) ** 2
    s2 = 0.0 if theta == 0 else np.sin(th) ** 2
    sc = np.sqrt(c2 * s2)
    n2 = (K / W) ** 2
    Dxx = 1 + chi["xx"] - n2 * c2
    Dyy = 1 + chi["yy"] - n2
    Dzz = 1 + chi["zz"] - n2 * s2
    Dxz = chi["xz"] + n2 * sc
    Dxy, Dyz = chi["xy"], chi["yz"]
    det = Dxx * Dyy * Dzz + Dxx * Dyz ** 2 + Dxy ** 2 * Dzz + 2 * Dxy * Dxz * Dyz - Dyy * Dxz ** 2
    a, b, c = Dxx.real, Dyy.real, Dzz.real
    pp, q, r = Dxy.imag, Dxz.real, Dyz.imag
    detH = a * b * c - a * r ** 2 - c * pp ** 2 - b * q ** 2 - 2 * pp * q * r
    return det, detH, N


def grids(p):
    if p.log:
        w = np.logspace(np.log10(p.wmin), np.log10(p.wmax), p.nw)
        k = np.logspace(np.log10(p.kmin), np.log10(p.kmax), p.nk)
    else:
        w = np.linspace(p.wmin, p.wmax, p.nw)
        k = np.linspace(p.kmin, p.kmax, p.nk)
    return w * (1 + 1e-9), k        # avoid landing exactly on a harmonic


def solve(p, theta):
    """Real roots (k, omega) of det D_H = 0 and their damping Im k / Re k."""
    w, k = grids(p)
    with np.errstate(all="ignore"):
        det, F, N = dispersion(w[:, None], k[None, :], theta, p)
    x = np.log(k) if p.log else k
    y = np.log(w) if p.log else w
    with np.errstate(all="ignore"):
        dF = np.gradient(F, x, axis=1) * (1.0 if p.log else k[None, :])   # k dF/dk
        delta = np.abs(det.imag) / np.abs(dF)
    sg = np.sign(F)
    ks, ws, ds = [], [], []
    # along k (det D_H is continuous in k for fixed omega)
    i, j = np.nonzero(sg[:, :-1] * sg[:, 1:] < 0)
    Fa, Fb = F[i, j], F[i, j + 1]
    t = Fa / (Fa - Fb)
    ks.append(x[j] + t * (x[j + 1] - x[j]))
    ws.append(y[i])
    ds.append(np.where(t < 0.5, delta[i, j], delta[i, j + 1]))
    # along omega, rejecting crossings where |F| grows towards them from both
    # sides: those go through a pole of eps (omega = m Omega_e, Omega_i), not a zero
    i, j = np.nonzero(sg[1:-2, :] * sg[2:-1, :] < 0)
    i = i + 1
    A = np.abs(F)
    ok = ~((A[i, j] > A[i - 1, j]) & (A[i + 1, j] > A[i + 2, j]))
    # and crossings whose interval contains a pole: Omega_i (cold ions) and, for
    # k_par = 0, the electron harmonics m Omega_e
    poles = [p.Z / p.mu] + (list(range(1, N + 2)) if theta == 90 else [])
    for wp in poles:
        ok &= ~((w[i] <= wp) & (wp <= w[i + 1]))
    i, j = i[ok], j[ok]
    Fa, Fb = F[i, j], F[i + 1, j]
    t = Fa / (Fa - Fb)
    ks.append(x[j])
    ws.append(y[i] + t * (y[i + 1] - y[i]))
    ds.append(np.where(t < 0.5, delta[i, j], delta[i + 1, j]))
    ks, ws, ds = (np.concatenate(a) for a in (ks, ws, ds))
    if p.log:
        ks, ws = np.exp(ks), np.exp(ws)
    good = np.isfinite(ks) & np.isfinite(ws) & np.isfinite(ds)
    return ks[good], ws[good], ds[good], N


def characteristic_frequencies(p):
    cp = cold.Params(wpe=p.wpe, mu=p.mu, Z=p.Z)
    return cold.characteristic_frequencies(cp)


# -----------------------------------------------------------------------------
# Plotting (independent of the GUI)
# -----------------------------------------------------------------------------

GUIDE = dict(color="#92c5de", lw=6, alpha=0.55, solid_capstyle="round", zorder=1)
DMIN = 1e-4


def damping_cmap():
    from matplotlib.colors import ListedColormap
    import matplotlib.cm as cm
    return ListedColormap(cm.inferno(np.linspace(0.0, 0.82, 256)))


def cold_curves(p, theta):
    """Cold plasma solutions (k, omega) at the same angle, for comparison."""
    cp = cold.Params(wpe=p.wpe, mu=p.mu, Z=p.Z, kmin=p.kmin, kmax=p.kmax,
                     wmin=p.wmin, wmax=p.wmax)
    w = (np.logspace(np.log10(p.wmin), np.log10(p.wmax), 20000) if p.log
         else np.linspace(p.wmin, p.wmax, 20000))
    if theta == 0:
        n2s = list(cold.n2_parallel(w, cp).values())
    elif theta == 90:
        n2s = list(cold.n2_perpendicular(w, cp).values())
    else:
        n2s = list(cold.n2_oblique(w, cp, theta).values())
    return [cold.branch(w, n2) for n2 in n2s]


def _references(ax, p, cf, th, show, harmonics=True):
    if not show:
        return
    labels = {"wpe": r"$\omega_{pe}$", "wL": r"$\omega_L$", "wR": r"$\omega_R$",
              "wUH": r"$\omega_{UH}$", "wLH": r"$\omega_{LH}$", "Oi": r"$\Omega_i$"}
    vals = [(cf[nm], labels[nm]) for nm in labels]
    if harmonics:
        vals += [(float(m), (r"$\Omega_e$" if m == 1 else r"$%d\Omega_e$" % m))
                 for m in range(1, 11) if m <= p.wmax]
    vals = sorted(v for v in vals if p.wmin < v[0] < p.wmax)
    if p.log:
        pos = [np.log10(v / p.wmin) / np.log10(p.wmax / p.wmin) for v, _ in vals]
    else:
        pos = [(v - p.wmin) / (p.wmax - p.wmin) for v, _ in vals]
    gap = 0.035
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    for (v, lab), y in zip(vals, pos):
        harm = "Omega_e" in lab
        ax.axhline(v, ls=":" if harm else "--", lw=0.8, color="0.45" if harm else "0.3",
                   zorder=0)
        if y < 1.02:
            ax.annotate(lab, xy=(1.0, v), xycoords=("axes fraction", "data"),
                        xytext=(1.01, y), textcoords="axes fraction", va="center",
                        ha="left", fontsize=10,
                        arrowprops=dict(arrowstyle="-", lw=0.5, color="0.5"))
    kk = np.logspace(np.log10(p.kmin), np.log10(p.kmax), 300) if p.log else \
        np.linspace(p.kmin, p.kmax, 300)
    for slope, txt in ((1.0, r"$\omega=kc$"), (cf["vA"], r"$\omega=kv_A$"),
                       (th["vte"], r"$\omega=kv_{te}$"), (th["cs"], r"$\omega=kc_s$")):
        ax.plot(kk, slope * kk, ls="--", lw=0.7, color="0.2", zorder=0)
        # label where the line leaves the box (top or right edge)
        kx = min(p.kmax, p.wmax / slope) / 1.25 if p.log else \
            min(p.kmax, p.wmax / slope) * 0.9
        if p.kmin < kx and p.wmin < slope * kx < p.wmax:
            ax.text(kx, slope * kx, txt, fontsize=9, ha="right", va="bottom",
                    rotation=0, color="0.15")


def plot_hot(ax, p, theta, title, show_ref=True, show_cold=True, cax=None, roots=None):
    from matplotlib.lines import Line2D
    ax.clear()
    cf = characteristic_frequencies(p)
    th = thermal(p)
    ks, ws, ds, N = roots if roots is not None else solve(p, theta)
    if show_cold:
        for k, w in cold_curves(p, theta):
            ax.plot(k, w, **GUIDE)
        if theta == 0:
            ax.axhline(cf["wpe"], **GUIDE)
    keep = ds <= p.dmax
    sc = ax.scatter(ks[keep], ws[keep], c=np.log10(np.maximum(ds[keep], DMIN)),
                    s=2.5, lw=0, cmap=damping_cmap(), vmin=np.log10(DMIN), vmax=0,
                    zorder=3, rasterized=True)
    _references(ax, p, cf, th, show_ref)
    ax.set_xscale("log" if p.log else "linear")
    ax.set_yscale("log" if p.log else "linear")
    ax.set_xlim(p.kmin, p.kmax)
    ax.set_ylim(p.wmin, p.wmax)
    ax.set_xlabel(r"$kc/\Omega_e$", fontsize=13)
    ax.set_ylabel(r"$\omega/\Omega_e$", fontsize=13)
    ax.set_title(title + r"   ($T_e=%g$ keV, $|m|\leq%d$)" % (p.Te, N), fontsize=11)
    ax.grid(True, which="major", lw=0.3, alpha=0.5)
    # top axis in units of the electron Larmor radius
    sec = ax.secondary_xaxis("top", functions=(lambda k: k * th["vte"],
                                               lambda x: x / th["vte"]))
    sec.set_xlabel(r"$k\rho_e$", fontsize=11)
    h = [Line2D([], [], marker="o", ls="", color="k", ms=4,
                label=r"hot roots, coloured by $\mathrm{Im}\,k/\mathrm{Re}\,k$"
                      r" (hidden above %g)" % p.dmax)]
    if show_cold:
        h.append(Line2D([], [], **{**GUIDE, "label": "cold plasma"}))
    ax.legend(handles=h, loc="upper left", fontsize=9, framealpha=0.9)
    if cax is not None:
        cax.clear()
        cb = ax.figure.colorbar(sc, cax=cax)
        cb.set_label(r"$\log_{10}(\mathrm{Im}\,k/\mathrm{Re}\,k)$", fontsize=10)
    return sc


TITLES = {"par": r"Parallel propagation ($%s\parallel %s_0$)" % (bf("k"), bf("B")),
          "perp": r"Perpendicular propagation ($%s\perp %s_0$)" % (bf("k"), bf("B")),
          "obl": r"Oblique, $\theta=%.1f^\circ$"}
THETA = {"par": 0.0, "perp": 90.0}


def save_figures(p=Params(), theta=45.0, prefix="hot_plasma"):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    jobs = [("parallel", 0.0, TITLES["par"], p),
            ("perpendicular", 90.0, TITLES["perp"], p),
            ("oblique", theta, TITLES["obl"] % theta, p),
            ("bernstein", 90.0, TITLES["perp"],
             Params(**{**asdict(p), "log": False, "kmin": 0.05, "kmax": 80,
                       "wmin": 0.05, "wmax": 5.5, "wpe": 2.0}))]
    for name, th, title, pp in jobs:
        fig = plt.figure(figsize=(11, 7.5))
        ax = fig.add_axes([0.08, 0.09, 0.74, 0.8])
        cax = fig.add_axes([0.92, 0.09, 0.015, 0.8])
        plot_hot(ax, pp, th, title, cax=cax)
        fig.savefig(f"{prefix}_{name}.png", dpi=100)
        plt.close(fig)
        print(f"saved {prefix}_{name}.png")


# -----------------------------------------------------------------------------
# GUI
# -----------------------------------------------------------------------------

def run_gui():
    import tkinter as tk
    from tkinter import ttk, messagebox
    matplotlib.use("TkAgg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import (FigureCanvasTkAgg,
                                                   NavigationToolbar2Tk)

    root = tk.Tk()
    root.title("Hot plasma dispersion relation (Maxwellian electrons, cold ions)")
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    root.geometry(f"{min(1450, int(0.95 * sw))}x{min(860, int(0.88 * sh))}")

    ctrl = ttk.Frame(root, padding=8)
    ctrl.pack(side=tk.LEFT, fill=tk.Y)
    d = Params()
    fields = [("ω_pe / Ω_e", "wpe", d.wpe), ("m_i / m_e", "mu", d.mu),
              ("Z (ion charge)", "Z", d.Z), ("T_e (keV)", "Te", d.Te),
              ("kc/Ω_e  min", "kmin", d.kmin), ("kc/Ω_e  max", "kmax", d.kmax),
              ("ω/Ω_e  min", "wmin", d.wmin), ("ω/Ω_e  max", "wmax", d.wmax),
              ("hide Im k/Re k >", "dmax", d.dmax),
              ("harmonics |m| ≤", "nharm", d.nharm)]
    vars_ = {}
    ttk.Label(ctrl, text="Plasma parameters", font=("", 11, "bold")).pack(anchor="w")
    for lab, key, val in fields:
        if key == "kmin":
            ttk.Separator(ctrl).pack(fill=tk.X, pady=6)
            ttk.Label(ctrl, text="Axes and display", font=("", 11, "bold")).pack(anchor="w")
        row = ttk.Frame(ctrl)
        row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text=lab, width=16).pack(side=tk.LEFT)
        v = tk.StringVar(value=f"{val:g}")
        e = ttk.Entry(row, textvariable=v, width=10)
        e.pack(side=tk.LEFT)
        e.bind("<Return>", lambda _e: redraw())
        vars_[key] = v
        if key == "nharm":
            ttk.Label(row, text="(0 = auto)").pack(side=tk.LEFT, padx=4)
    logv = tk.BooleanVar(value=True)
    show_ref = tk.BooleanVar(value=True)
    show_cold = tk.BooleanVar(value=True)
    for txt, var in (("Logarithmic axes", logv), ("Reference lines", show_ref),
                     ("Cold solutions (thick, blue)", show_cold)):
        ttk.Checkbutton(ctrl, text=txt, variable=var,
                        command=lambda: redraw()).pack(anchor="w")
    ttk.Button(ctrl, text="Update  (Enter)", command=lambda: redraw()).pack(fill=tk.X, pady=6)

    def preset(log=None, **kw):
        for k, v in kw.items():
            vars_[k].set(f"{v:g}")
        if log is not None:
            logv.set(log)
        redraw()

    ttk.Label(ctrl, text="Presets", font=("", 11, "bold")).pack(anchor="w", pady=(4, 0))
    for txt, kw in [("Full range (as the cold GUI)",
                     dict(log=True, kmin=1e-2, kmax=1e2, wmin=1e-4, wmax=1e2)),
                    ("Cold limit (T_e = 1 eV)", dict(Te=0.001)),
                    ("Electron Bernstein / harmonics (linear)",
                     dict(log=False, kmin=0.05, kmax=80, wmin=0.05, wmax=5.5)),
                    ("Langmuir and Landau damping (linear)",
                     dict(log=False, kmin=0.05, kmax=40, wmin=0.05, wmax=4)),
                    ("Ion acoustic (low frequency)",
                     dict(log=True, kmin=1e-1, kmax=1e3, wmin=1e-5, wmax=1e-1))]:
        ttk.Button(ctrl, text=txt, command=lambda kw=kw: preset(**kw)).pack(fill=tk.X, pady=1)

    ttk.Separator(ctrl).pack(fill=tk.X, pady=6)
    info = tk.StringVar(value="")
    ttk.Label(ctrl, text="Characteristic values", font=("", 11, "bold")).pack(anchor="w")
    ttk.Label(ctrl, textvariable=info, justify=tk.LEFT, font=("Courier", 10)).pack(anchor="w")
    cursor = tk.StringVar(value="")
    ttk.Label(ctrl, text="Cursor", font=("", 11, "bold")).pack(anchor="w", pady=(6, 0))
    ttk.Label(ctrl, textvariable=cursor, justify=tk.LEFT, font=("Courier", 10)).pack(anchor="w")
    status = tk.StringVar(value="")
    ttk.Label(ctrl, textvariable=status, foreground="#595959").pack(anchor="w", pady=(6, 0))

    nb = ttk.Notebook(root)
    nb.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
    tabs = {}
    for key, title in (("par", "Parallel  k ∥ B₀"), ("perp", "Perpendicular  k ⊥ B₀"),
                       ("obl", "Oblique")):
        frame = ttk.Frame(nb)
        nb.add(frame, text=title)
        top = ttk.Frame(frame)
        top.pack(side=tk.TOP, fill=tk.X)
        fig = Figure(figsize=(11, 7), dpi=100)
        ax = fig.add_axes([0.07, 0.09, 0.78, 0.8])
        cax = fig.add_axes([0.94, 0.09, 0.012, 0.8])
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        tb = NavigationToolbar2Tk(canvas, frame)
        tb.update()
        canvas.mpl_connect("motion_notify_event", lambda ev: on_move(ev))
        tabs[key] = dict(fig=fig, ax=ax, cax=cax, canvas=canvas, dirty=True)

    theta = tk.DoubleVar(value=45.0)
    top = nb.nametowidget(nb.tabs()[2]).winfo_children()[0]
    ttk.Label(top, text="θ (deg) between k and B₀:").pack(side=tk.LEFT, padx=6)
    th_lab = ttk.Label(top, text="45.0", width=6)
    scale = ttk.Scale(top, from_=0.0, to=90.0, variable=theta, orient=tk.HORIZONTAL,
                      length=280, command=lambda _v: th_lab.config(text=f"{theta.get():.1f}"))
    scale.pack(side=tk.LEFT, padx=4, pady=4)
    th_lab.pack(side=tk.LEFT)

    def on_theta(_e=None):
        tabs["obl"]["dirty"] = True
        draw_current()

    scale.bind("<ButtonRelease-1>", on_theta)
    ttk.Label(top, text="(θ → 0: parallel,  θ → 90°: perpendicular)").pack(side=tk.LEFT, padx=8)

    state = {}

    def read_params():
        try:
            kw = {k: float(v.get()) for k, v in vars_.items()}
        except ValueError:
            messagebox.showerror("Input error", "All parameters must be numbers.")
            return None
        nh = kw.pop("nharm")
        if (min(kw.values()) <= 0 or kw["kmin"] >= kw["kmax"] or kw["wmin"] >= kw["wmax"]
                or nh < 0 or nh != int(nh)):
            messagebox.showerror("Input error", "Parameters must be positive, min < max, "
                                 "and the number of harmonics an integer >= 0.")
            return None
        return Params(log=logv.get(), nharm=int(nh), **kw)

    def on_move(ev):
        p = state.get("p")
        if p is None or ev.inaxes is None or ev.xdata is None:
            cursor.set("")
            return
        th = thermal(p)
        k, w = ev.xdata, ev.ydata
        cursor.set(f"kc/Ω_e = {k:.3g}\nω/Ω_e  = {w:.3g}\nkρ_e   = {k * th['vte']:.3g}\n"
                   f"kλ_De  = {k * th['lde']:.3g}\nn = kc/ω = {k / w:.3g}")

    def draw_current(_e=None):
        key = ("par", "perp", "obl")[nb.index(nb.select())]
        t, p = tabs[key], state.get("p")
        if p is None or not t["dirty"]:
            return
        th = THETA.get(key, round(theta.get(), 1))
        title = TITLES[key] % th if key == "obl" else TITLES[key]
        status.set("computing...")
        root.config(cursor="watch")
        root.update_idletasks()
        try:
            plot_hot(t["ax"], p, th, title, show_ref.get(), show_cold.get(), cax=t["cax"])
        finally:
            root.config(cursor="")
        status.set("")
        t["dirty"] = False
        t["canvas"].draw_idle()

    nb.bind("<<NotebookTabChanged>>", draw_current)

    def redraw():
        p = read_params()
        if p is None:
            return
        cf = characteristic_frequencies(p)
        th = thermal(p)
        info.set("\n".join([f"ω_pe = {cf['wpe']:.4g}", f"ω_UH = {cf['wUH']:.4g}",
                            f"ω_L  = {cf['wL']:.4g}", f"ω_R  = {cf['wR']:.4g}",
                            f"ω_LH = {cf['wLH']:.4g}", f"Ω_i  = {cf['Oi']:.4g}",
                            "(units of Ω_e)",
                            f"v_te/c = {th['vte']:.4g}", f"c_s/c  = {th['cs']:.3g}",
                            f"ρ_e Ω_e/c   = {th['vte']:.4g}",
                            f"λ_De Ω_e/c  = {th['lde']:.4g}"]))
        state["p"] = p
        for t in tabs.values():
            t["dirty"] = True
        draw_current()

    root.protocol("WM_DELETE_WINDOW", root.quit)
    redraw()
    root.mainloop()
    root.destroy()


if __name__ == "__main__":
    if "--save" in sys.argv:
        save_figures()
    else:
        run_gui()
