#!/usr/bin/env python3
"""
Cold plasma dispersion relation explorer (electron + one ion species).

Graphical interface with three tabs:
  * Parallel propagation      (k || B0): electrostatic plasma oscillation and
                                          the L and R circularly polarized waves.
  * Perpendicular propagation (k _|_ B0): ordinary (O) and extraordinary (X) modes.
  * Oblique propagation       (angle theta between k and B0): the two roots of
                                          the Booker quartic.

Everything is normalized to the electron cyclotron frequency Omega_e:
    omega / Omega_e  versus  k c / Omega_e,
as in the figures of F. I. Parra's notes on cold plasma waves.

Conventions (as in the lecture notes): exp(i k.x - i omega t), signed cyclotron
frequencies Omega_s = Z_s e B0 / m_s, so that Omega_s = -Omega_e for electrons and
Omega_s = +Omega_i for ions. With them (Stix notation)
    R = 1 - sum_s omega_ps^2 / [omega (omega + Omega_s)] = eps_perp - g
    L = 1 - sum_s omega_ps^2 / [omega (omega - Omega_s)] = eps_perp + g
    P = 1 - sum_s omega_ps^2 / omega^2                   = eps_par
    S = (R + L) / 2 = eps_perp
Quasineutrality n_e = Z n_i is assumed, so omega_pi^2 = omega_pe^2 Z m_e / m_i
and Omega_i = Omega_e Z m_e / m_i.

Usage:
    python3 cold_plasma_dispersion_gui.py            # interactive window
    python3 cold_plasma_dispersion_gui.py --save     # write the three figures as PNG
"""

import sys
from dataclasses import dataclass

import shutil

import numpy as np
import matplotlib


def _setup_tex():
    """Render all plot text with LaTeX if a LaTeX installation is available;
    otherwise fall back to matplotlib's mathtext with Computer Modern fonts."""
    if shutil.which("latex") and (shutil.which("dvipng") or shutil.which("gs")):
        matplotlib.rcParams.update({
            "text.usetex": True,
            "font.family": "serif",
            "text.latex.preamble": r"\usepackage{amsmath}\usepackage{bm}",
        })
        return True
    matplotlib.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif"})
    return False


USETEX = _setup_tex()


def bf(sym):
    """Bold vector symbol, as in the lecture notes."""
    return (r"\bm{%s}" if USETEX else r"\mathbf{%s}") % sym


# -----------------------------------------------------------------------------
# Physics (independent of the GUI)
# -----------------------------------------------------------------------------


@dataclass
class Params:
    wpe: float = 2.0      # omega_pe / Omega_e
    mu: float = 1836.0    # m_i / m_e
    Z: float = 1.0        # ion charge number
    kmin: float = 1e-2    # k c / Omega_e axis limits
    kmax: float = 1e2
    wmin: float = 1e-4    # omega / Omega_e axis limits
    wmax: float = 1e2
    npts: int = 60000     # number of frequencies sampled


def species(p):
    """List of (omega_ps^2, signed Omega_s), normalized to Omega_e."""
    wpe2 = p.wpe**2
    Oi = p.Z / p.mu
    wpi2 = wpe2 * p.Z / p.mu
    return [(wpe2, -1.0), (wpi2, Oi)]


def stix(w, p):
    """Stix coefficients R, L, P, S, D for normalized frequency array w."""
    with np.errstate(divide="ignore", invalid="ignore"):
        R = 1.0 - sum(wp2 / (w * (w + Os)) for wp2, Os in species(p))
        L = 1.0 - sum(wp2 / (w * (w - Os)) for wp2, Os in species(p))
        P = 1.0 - sum(wp2 / w**2 for wp2, _ in species(p))
    S = 0.5 * (R + L)
    D = 0.5 * (R - L)
    return R, L, P, S, D


def characteristic_frequencies(p):
    """Cut-offs, resonances and reference speeds, normalized to Omega_e."""
    (wpe2, _), (wpi2, Oi) = species(p)
    Oe = 1.0
    root = np.sqrt(((Oe + Oi) / 2) ** 2 + wpe2 + wpi2)
    wL = root - (Oe - Oi) / 2
    wR = root + (Oe - Oi) / 2
    # Hybrid resonances: S = 0  ->  y^2 - b y + c = 0 with y = omega^2
    b = Oe**2 + Oi**2 + wpe2 + wpi2
    c = Oe**2 * Oi**2 + wpe2 * Oi**2 + wpi2 * Oe**2
    disc = np.sqrt(b**2 - 4 * c)
    wUH = np.sqrt((b + disc) / 2)
    wLH = np.sqrt((b - disc) / 2)
    vA = Oi / np.sqrt(wpi2)  # v_A / c = Omega_i / omega_pi
    return dict(wpe=np.sqrt(wpe2), wL=wL, wR=wR, wUH=wUH, wLH=wLH,
                Oe=Oe, Oi=Oi, vA=vA)


def n2_parallel(w, p):
    R, L, *_ = stix(w, p)
    return {"L": L, "R": R}


def n2_perpendicular(w, p):
    R, L, P, S, _ = stix(w, p)
    with np.errstate(divide="ignore", invalid="ignore"):
        X = R * L / S
    return {"O": P, "X": X}


def n2_oblique(w, p, theta_deg):
    """Two roots of A n^4 - B n^2 + C = 0 (Booker quartic, Stix form)."""
    return booker(*stix(w, p), theta_deg)


def booker(R, L, P, S, D, theta_deg):
    """Roots n^2 of the Booker quartic for given Stix coefficients."""
    th = np.radians(theta_deg)
    s2, c2 = np.sin(th) ** 2, np.cos(th) ** 2
    A = S * s2 + P * c2
    B = R * L * s2 + P * S * (1 + c2)
    C = P * R * L
    F2 = (R * L - P * S) ** 2 * s2**2 + 4 * P**2 * D**2 * c2   # >= 0
    F = np.sqrt(np.maximum(F2, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        n2_plus = (B + F) / (2 * A)
        # Second root written as C / (A n2_plus): finite where A -> 0.
        n2_minus = 2 * C / (B + F)
    return {"plus": n2_plus, "minus": n2_minus}


def branch(w, n2, jump=0.3):
    """Return (k, omega) of the propagating part (n^2 > 0) of a branch,
    with NaNs inserted at cut-offs/resonances so that lines are not joined."""
    with np.errstate(invalid="ignore"):
        k = np.where(np.isfinite(n2) & (n2 > 0), np.sqrt(n2) * w, np.nan)
    logk = np.log10(k)
    big = np.abs(np.diff(logk)) > jump
    k[1:][big] = np.nan
    return k, w


# -----------------------------------------------------------------------------
# Plotting (independent of the GUI)
# -----------------------------------------------------------------------------

COL_L, COL_R, COL_O, COL_X = "tab:blue", "tab:red", "tab:blue", "tab:red"
# Oblique tab: thick translucent guide paths for the two limiting cases
# (perpendicular path slightly thinner and on top, so overlaps stay visible)
GUIDE_PAR = dict(color="#f4a582", lw=7, alpha=0.5, solid_capstyle="round", zorder=1)
GUIDE_PERP = dict(color="#92c5de", lw=4.5, alpha=0.6, solid_capstyle="round", zorder=2)


def _reference(ax, p, cf, names, show):
    """Dashed horizontal lines at characteristic frequencies + light/Alfven lines."""
    if not show:
        return
    labels = {"wpe": r"$\omega_{pe}$", "wL": r"$\omega_L$", "wR": r"$\omega_R$",
              "wUH": r"$\omega_{UH}$", "wLH": r"$\omega_{LH}$",
              "Oe": r"$\Omega_e$", "Oi": r"$\Omega_i$"}
    visible = sorted((cf[nm], nm) for nm in names if p.wmin < cf[nm] < p.wmax)
    # Vertical positions of the labels (axes fraction), pushed apart if too close
    span = np.log10(p.wmax / p.wmin)
    ypos = [np.log10(v / p.wmin) / span for v, _ in visible]
    gap = 0.035
    for i in range(1, len(ypos)):
        ypos[i] = max(ypos[i], ypos[i - 1] + gap)
    for (val, nm), y in zip(visible, ypos):
        ax.axhline(val, ls="--", lw=0.8, color="0.35")
        ax.annotate(labels[nm], xy=(1.0, val), xycoords=("axes fraction", "data"),
                    xytext=(1.01, y), textcoords="axes fraction",
                    va="center", ha="left", fontsize=11,
                    arrowprops=dict(arrowstyle="-", lw=0.5, color="0.5"))
    kk = np.logspace(np.log10(p.kmin), np.log10(p.kmax), 200)
    ax.plot(kk, kk, ls="--", lw=0.8, color="k")                    # omega = k c
    ax.plot(kk, cf["vA"] * kk, ls="--", lw=0.8, color="k")         # omega = k v_A
    # Labels for the two straight lines, at a fraction of their visible length
    for slope, txt, frac in ((1.0, r"$\omega=kc$", 0.35), (cf["vA"], r"$\omega=kv_A$", 0.8)):
        k0 = max(p.kmin, p.wmin / slope)
        k1 = min(p.kmax, p.wmax / slope)
        if k1 > k0:
            kx = k0 * (k1 / k0) ** frac
            ax.text(kx, slope * kx * 1.5, txt, fontsize=10, ha="right", va="bottom")


def _frame(ax, p, title):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(p.kmin, p.kmax)
    ax.set_ylim(p.wmin, p.wmax)
    ax.set_xlabel(r"$kc/\Omega_e$", fontsize=13)
    ax.set_ylabel(r"$\omega/\Omega_e$", fontsize=13)
    ax.set_title(title, fontsize=11)
    ax.grid(True, which="major", lw=0.3, alpha=0.5)


def _wgrid(p):
    return np.logspace(np.log10(p.wmin), np.log10(p.wmax), p.npts)


def parallel_limit_bands(cf, fac=3.0):
    """Frequency bands of the limits a)-e) of the parallel dispersion relation
    worked out in the notes. A strong inequality "<<" is taken as a factor `fac`;
    "~=" (close to a cyclotron resonance) as the band just below it."""
    alfven = r"Alfv\'en" if USETEX else "Alfvén"
    near = 1.5
    return [
        (fac * max(cf["wR"], cf["Oe"]), np.inf,
         r"a) $\omega\gg\omega_L,\omega_R,\Omega_e$: light", "gold"),
        (cf["Oe"] / near, cf["Oe"],
         r"b) $\omega\simeq\Omega_e$: electron cyclotron wave", "tab:orange"),
        (fac * cf["Oi"], cf["Oe"] / fac,
         r"c) $\Omega_i\ll\omega\ll\Omega_e$: whistler", "tab:green"),
        (cf["Oi"] / near, cf["Oi"],
         r"d) $\omega\simeq\Omega_i$: ion cyclotron wave", "tab:purple"),
        (0.0, cf["Oi"] / fac,
         r"e) $\omega\ll\Omega_i$: %s wave" % alfven, "tab:cyan"),
    ]


def perpendicular_limit_bands(cf, fac=3.0):
    """Frequency bands of the limits a)-e) of the perpendicular dispersion
    relation (as in the notes)."""
    alfven = r"Alfv\'en" if USETEX else "Alfvén"
    near = 1.5
    return [
        (fac * cf["wR"], np.inf, r"a) $\omega\gg\omega_R$: light", "gold"),
        (max(cf["wL"], cf["wUH"] / near), cf["wUH"],
         r"b) $\omega\simeq\omega_{UH}$: upper hybrid wave (X)", "tab:orange"),
        (cf["wLH"], cf["wL"],
         r"c) $\omega_{LH}<\omega<\omega_L$: X and O evanescent (no whistler)", "0.6"),
        (cf["wLH"] / near, cf["wLH"],
         r"d) $\omega\simeq\omega_{LH}$: lower hybrid wave (X)", "tab:purple"),
        (0.0, cf["wLH"] / fac,
         r"e) $\omega\ll\omega_{LH}$: compressional %s wave (X)" % alfven, "tab:cyan"),
    ]


def _shade_limits(ax, p, cf, fac, bands=None):
    """Shade the bands and tag them a)-e) at the right edge; the description of
    each band goes into the legend (returned handles)."""
    from matplotlib.patches import Patch
    handles = []
    for lo, hi, txt, col in (bands or parallel_limit_bands(cf, fac)):
        lo_v, hi_v = max(lo, p.wmin), min(hi, p.wmax)
        if hi_v <= lo_v:
            continue
        ax.axhspan(lo_v, hi_v, color=col, alpha=0.15, lw=0, zorder=0)
        ax.text(p.kmax / 1.15, np.sqrt(lo_v * hi_v), txt.split(")")[0] + ")",
                fontsize=10, ha="right", va="center", zorder=1)
        handles.append(Patch(facecolor=col, alpha=0.3, edgecolor="none", label=txt))
    return handles


def plot_parallel(ax, p, show_ref=True, show_legend=True, show_limits=True, fac=3.0):
    ax.clear()
    cf = characteristic_frequencies(p)
    w = _wgrid(p)
    n2 = n2_parallel(w, p)
    bands = _shade_limits(ax, p, cf, fac) if show_limits else []
    ax.plot(*branch(w, n2["L"]), color=COL_L, lw=1.4, label=r"L (left-handed), $n^2=\epsilon_\perp+g$")
    ax.plot(*branch(w, n2["R"]), color=COL_R, lw=1.4, label=r"R (right-handed), $n^2=\epsilon_\perp-g$")
    ax.axhline(cf["wpe"], color="k", lw=1.4,
               label=r"Electrostatic, $\omega=\omega_{pe}$ ($\tilde{%s}\parallel %s_0$)" % (bf("E"), bf("B")))
    _reference(ax, p, cf, ["wL", "wR", "Oe", "Oi"], show_ref)
    _frame(ax, p, r"Parallel propagation ($%s\parallel %s_0$)" % (bf("k"), bf("B")))
    if show_legend:
        _legend_with_bands(ax, bands, fac)


def _legend_with_bands(ax, bands, fac):
    curves, _ = ax.get_legend_handles_labels()
    title = (r"Shaded: limits (``$\ll$'' as a factor %g)" if USETEX
             else r"Shaded: limits ($\ll$ as a factor %g)") % fac
    leg = ax.legend(handles=curves, loc="upper left", fontsize=9, framealpha=0.9)
    if bands:
        ax.add_artist(leg)
        ax.legend(handles=bands, loc="center left", bbox_to_anchor=(0.0, 0.42),
                  fontsize=8.5, framealpha=0.9, title=title, title_fontsize=8.5)


def plot_perpendicular(ax, p, show_ref=True, show_legend=True, show_limits=False, fac=3.0):
    ax.clear()
    cf = characteristic_frequencies(p)
    w = _wgrid(p)
    n2 = n2_perpendicular(w, p)
    bands = (_shade_limits(ax, p, cf, fac, perpendicular_limit_bands(cf, fac))
             if show_limits else [])
    ax.plot(*branch(w, n2["O"]), color=COL_O, lw=1.4,
            label=r"O mode, $n^2=\epsilon_\parallel$ ($\tilde{%s}\parallel %s_0$)" % (bf("E"), bf("B")))
    ax.plot(*branch(w, n2["X"]), color=COL_X, lw=1.4,
            label=r"X mode, $n^2=(\epsilon_\perp^2-g^2)/\epsilon_\perp$ ($\tilde{%s}\perp %s_0$)" % (bf("E"), bf("B")))
    # Omega_e and Omega_i drawn too: nothing happens there (cold plasma)
    _reference(ax, p, cf, ["wL", "wR", "wpe", "wUH", "wLH", "Oe", "Oi"], show_ref)
    _frame(ax, p, r"Perpendicular propagation ($%s\perp %s_0$)" % (bf("k"), bf("B")))
    if show_legend:
        _legend_with_bands(ax, bands, fac)


def plot_oblique(ax, p, theta, show_ref=True, show_legend=True):
    """Roots of the Booker quartic at angle theta (black), drawn over thick
    guide paths with all solutions for theta = 0 (parallel, salmon: n^2 = R,
    n^2 = L and the electrostatic omega = omega_pe) and theta = 90 deg
    (perpendicular, light blue: n^2 = P, n^2 = RL/S). Moving theta, the black curves
    slide from one set of paths to the other."""
    from matplotlib.lines import Line2D
    ax.clear()
    cf = characteristic_frequencies(p)
    w = _wgrid(p)
    R, L, P, S, D = stix(w, p)
    with np.errstate(divide="ignore", invalid="ignore"):
        perp = (P, R * L / S)
    for n2 in perp:
        ax.plot(*branch(w, n2), **GUIDE_PERP)
    for n2 in (R, L):
        ax.plot(*branch(w, n2), **GUIDE_PAR)
    ax.axhline(cf["wpe"], **GUIDE_PAR)
    for n2 in n2_oblique(w, p, theta).values():
        ax.plot(*branch(w, n2), color="k", lw=1.5, zorder=3)
    _reference(ax, p, cf, ["wL", "wR", "wpe", "wUH", "wLH", "Oe", "Oi"], show_ref)
    _frame(ax, p, r"Oblique propagation, $\theta=%.1f^\circ$ between $%s$ and $%s_0$"
           % (theta, bf("k"), bf("B")))
    if show_legend:
        h = [Line2D([], [], color="k", lw=1.5, label=r"$\theta=%.1f^\circ$" % theta),
             Line2D([], [], **{**GUIDE_PAR, "label": r"$\theta=0$ (parallel)"}),
             Line2D([], [], **{**GUIDE_PERP, "label": r"$\theta=90^\circ$ (perpendicular)"})]
        ax.legend(handles=h, loc="upper left", fontsize=9, framealpha=0.9,
                  title=r"Roots of $\alpha n^4+\beta n^2+\gamma=0$", title_fontsize=9)

# -----------------------------------------------------------------------------
# Fixed frequency, varying density: n versus X = omega_pe^2/omega^2
# (electrons and one ion species). With r = Z m_e/m_i, quasineutrality gives
#   omega_pi^2/omega^2 = r X   and   Omega_i/omega = r Y,
# so X, Y and r fix both species. Near the electron frequencies the ion terms are
# O(r) ~ 5e-4 and hardly visible; they matter for Y^2 >~ 1/r (lower hybrid).
# -----------------------------------------------------------------------------

def stix_XY(X, Y, r=1.0 / 1836):
    """Stix coefficients for electrons + ions, with X = omega_pe^2/omega^2,
    Y = Omega_e/omega and r = Z m_e/m_i (signed Omega_s: -Omega_e, +Omega_i).
    r = 0 gives the electron-only (immobile ions) result."""
    with np.errstate(divide="ignore", invalid="ignore"):
        R = 1.0 - X / (1.0 - Y) - r * X / (1.0 + r * Y)
        L = 1.0 - X / (1.0 + Y) - r * X / (1.0 - r * Y)
    P = 1.0 - X * (1.0 + r)
    return R, L, P, 0.5 * (R + L), 0.5 * (R - L)


def fixed_omega_marks(Y, r):
    """Values of X where R, L, P and S vanish (all linear in X at fixed Y):
    cut-offs omega_R, omega_L, omega_pe and the hybrid resonance (UH for Y < 1,
    LH for Y > 1). NaN where no positive solution exists."""
    def zero(c):            # 1 - c X = 0
        return 1.0 / c if c > 0 else np.nan
    return {"R": zero(1 / (1 - Y) + r / (1 + r * Y)),
            "L": zero(1 / (1 + Y) + r / (1 - r * Y)),
            "P": zero(1 + r),
            "S": zero(1 / (1 - Y**2) + r / (1 - (r * Y)**2))}


def nperp_fixed_npar(X, Y, Npar, r=1.0 / 1836):
    """Real positive solutions n_perp of the cold dispersion relation for given
    X, Y and fixed n_par, labelled O and X.

    With k = (k_perp, 0, k_par) the determinant gives a quadratic in u = n_perp^2:
        S u^2 - b u + c = 0,
        b = (S - n_par^2)(P + S) - D^2,   c = P [(S - n_par^2)^2 - D^2].
    For n_par = 0 the discriminant is the perfect square (SP - S^2 + D^2)^2 and the
    roots are u = P (O mode) and u = RL/S (X mode). Taking the square root with the
    sign of q = (S - n_par^2)(P - S) + D^2 keeps this labelling for n_par > 0."""
    R, L, P, S, D = stix_XY(X, Y, r)
    s = S - Npar**2
    b = s * (P + S) - D**2
    c = P * (s**2 - D**2)
    disc = b**2 - 4 * S * c
    q = s * (P - S) + D**2
    with np.errstate(invalid="ignore", divide="ignore"):
        sq = np.where(disc >= 0, np.sign(q) * np.sqrt(np.abs(disc)), np.nan)
        roots = {"O": (b + sq) / (2 * S), "X": (b - sq) / (2 * S)}
        out = {}
        for k, u in roots.items():
            ok = np.isfinite(u) & (u > 0)
            out[k] = np.where(ok, np.sqrt(np.where(ok, u, 1.0)), np.nan)
    return out


def _species_note(r):
    return r"electrons + ions, $Zm_e/m_i=1/%.4g$" % (1 / r) if r > 0 else "electrons only"


def plot_nperp_X(ax, Y, Npar, Xmax=2.0, show_ref=True, show_legend=True, r=1.0 / 1836):
    """n_perp versus X at fixed Y and n_par: O mode, fast X (FX) and slow X (SX).
    FX and SX are the X-mode solutions below and above the hybrid resonance
    S = 0 (upper hybrid for Y < 1)."""
    ax.clear()
    X = np.linspace(1e-6, Xmax, 8000)
    m = fixed_omega_marks(Y, r)
    X_UH = m["S"] if Y < 1 else -1.0
    X_pe = m["P"]
    sol = nperp_fixed_npar(X, Y, Npar, r)
    # Beyond the O cut-off (X > 1) the O root only exists for n_par > 0, as the
    # lower half of the loop that joins the SX branch (O-X coupling): drawn as SX.
    curves = [("O", np.where(X <= X_pe, sol["O"], np.nan), COL_O),
              ("FX", np.where(X < X_UH, sol["X"], np.nan), COL_X),
              ("SX", np.where(X > X_UH, sol["X"], np.nan), "tab:orange"),
              (None, np.where(X > X_pe, sol["O"], np.nan), "tab:orange")]
    for name, Np, col in curves:
        Np = Np.copy()
        with np.errstate(invalid="ignore"):
            jump = np.abs(np.diff(np.log10(Np))) > 0.3
        Np[1:][jump] = np.nan
        if np.any(np.isfinite(Np)):
            ax.plot(X, Np, color=col, lw=1.6, label=name)
    if show_ref:
        hyb = r"$\omega=\omega_{UH}$" if Y < 1 else r"$\omega=\omega_{LH}$"
        refs = [(m["R"], r"$\omega=\omega_R$"), (m["S"], hyb),
                (m["P"], r"$\omega=\omega_{pe}$"), (m["L"], r"$\omega=\omega_L$")]
        for xv, txt in refs:
            if 0 < xv < Xmax:
                ax.axvline(xv, ls="--", lw=0.8, color="0.35")
                ax.text(xv, 0.012, txt, rotation=90, ha="right", va="bottom", fontsize=10)
    ax.set_yscale("log")
    ax.set_xlim(0, Xmax)
    ax.set_ylim(1e-2, 1e1)
    ax.set_xlabel(r"$X=\omega_{pe}^2/\omega^2$", fontsize=13)
    if Npar == 0:
        # Exactly perpendicular: k = k_perp, so n_perp is the whole refractive index
        ax.set_ylabel(r"$n\equiv kc/\omega$", fontsize=13)
        ax.set_title(r"Fixed $\omega$, $%s\perp %s_0$: $Y=\Omega_e/\omega=%g$ (%s)"
                     % (bf("k"), bf("B"), Y, _species_note(r)), fontsize=11)
    else:
        ax.set_ylabel(r"$n_\perp=k_\perp c/\omega$", fontsize=13)
        ax.set_title(r"Fixed $\omega$: $Y=\Omega_e/\omega=%g$, $n_\parallel=%g$ (%s)"
                     % (Y, Npar, _species_note(r)), fontsize=11)
    ax.grid(True, which="major", lw=0.3, alpha=0.5)
    if show_legend:
        ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    if Npar > 0:
        # O-X coupling optimum: L cut-off at the O cut-off, n_par^2 = L(P = 0);
        # electrons only this is Y/(1+Y)
        Nopt = np.sqrt(stix_XY(X_pe, Y, r)[1])
        ax.text(0.02, 0.97, r"O--X coupling optimum: $n_\parallel^{\rm opt}=\sqrt{(\epsilon_\perp+g)|_{\epsilon_\parallel=0}}\simeq\sqrt{Y/(1+Y)}=%.3f$"
                % Nopt, transform=ax.transAxes, ha="left", va="top", fontsize=9,
                color="0.3")


def plot_npar_X(ax, Y, Xmax=2.0, show_ref=True, show_legend=True, r=1.0 / 1836):
    """Parallel propagation at fixed omega: n = n_par = k c/omega versus X:
    n^2 = R, n^2 = L, and the electrostatic oscillation P = 0 for any n
    (electrons only: R = 1 - X/(1-Y), L = 1 - X/(1+Y), P = 1 - X)."""
    ax.clear()
    X = np.linspace(1e-6, Xmax, 8000)
    R, L, P, S, D = stix_XY(X, Y, r)
    m = fixed_omega_marks(Y, r)
    for name, n2, col in ((r"L (left-handed), $n^2=\epsilon_\perp+g$", L, COL_L),
                          (r"R (right-handed), $n^2=\epsilon_\perp-g$", R, COL_R)):
        n = np.where(n2 > 0, np.sqrt(np.abs(n2)), np.nan)
        ax.plot(X, n, color=col, lw=1.6, label=name)
    if 0 < m["P"] < Xmax:
        ax.axvline(m["P"], color="k", lw=1.6,
                   label=r"Electrostatic, $\epsilon_\parallel=0$ (any $n$)")
    if show_ref:
        refs = [(m["R"], r"$\omega=\omega_R$"), (m["L"], r"$\omega=\omega_L$")]
        for xv, txt in refs:
            if 0 < xv < Xmax:
                ax.axvline(xv, ls="--", lw=0.8, color="0.35")
                ax.text(xv, 0.012, txt, rotation=90, ha="right", va="bottom", fontsize=10)
        ax.text(m["P"], 0.012, r"$\omega=\omega_{pe}$", rotation=90, ha="right",
                va="bottom", fontsize=10)
    ax.set_yscale("log")
    ax.set_xlim(0, Xmax)
    ax.set_ylim(1e-2, 1e1)
    ax.set_xlabel(r"$X=\omega_{pe}^2/\omega^2$", fontsize=13)
    ax.set_ylabel(r"$n=n_\parallel=kc/\omega$", fontsize=13)
    ax.set_title(r"Fixed $\omega$, $%s\parallel %s_0$: $Y=\Omega_e/\omega=%g$ (%s)"
                 % (bf("k"), bf("B"), Y, _species_note(r)), fontsize=11)
    ax.grid(True, which="major", lw=0.3, alpha=0.5)
    if show_legend:
        ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    if Y > 1:
        ax.text(0.02, 0.97, r"$Y>1$ ($\omega<\Omega_e$): R branch is the whistler, no cut-off",
                transform=ax.transAxes, ha="left", va="top", fontsize=9, color="0.3")


def plot_n_theta_X(ax, Y, theta, Xmax=2.0, show_ref=True, show_legend=True, r=1.0 / 1836):
    """Oblique propagation at fixed omega and fixed angle theta: n = kc/omega
    versus X from the Booker quartic (black), over thick guide paths for
    theta = 0 (salmon: n^2 = R, n^2 = L, electrostatic P = 0) and theta = 90 deg
    (light blue: n^2 = P, n^2 = RL/S)."""
    from matplotlib.lines import Line2D
    ax.clear()
    X = np.linspace(1e-6, Xmax, 8000)
    R, L, P, S, D = stix_XY(X, Y, r)
    m = fixed_omega_marks(Y, r)
    th = np.radians(theta)
    # Resonance n -> infinity where A = S sin^2(theta) + P cos^2(theta) = 0
    aS = 1 / (1 - Y**2) + r / (1 - (r * Y)**2)
    cA = aS * np.sin(th)**2 + (1 + r) * np.cos(th)**2
    X_res = 1 / cA if cA > 0 else np.nan

    def _n(n2):
        with np.errstate(invalid="ignore", divide="ignore"):
            n = np.where(n2 > 0, np.sqrt(np.abs(n2)), np.nan)
            jump = np.abs(np.diff(np.log10(n))) > 0.3
        n[1:][jump] = np.nan
        return n

    with np.errstate(divide="ignore", invalid="ignore"):
        perp = (P, R * L / S)
    for n2 in perp:
        ax.plot(X, _n(n2), **GUIDE_PERP)
    for n2 in (R, L):
        ax.plot(X, _n(n2), **GUIDE_PAR)
    if 0 < m["P"] < Xmax:
        ax.axvline(m["P"], **GUIDE_PAR)
    for n2 in booker(R, L, P, S, D, theta).values():
        ax.plot(X, _n(n2), color="k", lw=1.6, zorder=3)
    if show_ref:
        refs = [(m["R"], r"$\omega=\omega_R$"), (m["P"], r"$\omega=\omega_{pe}$"),
                (m["L"], r"$\omega=\omega_L$"),
                (X_res, r"resonance $\epsilon_\perp\sin^2\theta+\epsilon_\parallel\cos^2\theta=0$")]
        for xv, txt in refs:
            if 0 < xv < Xmax:
                ax.axvline(xv, ls="--", lw=0.8, color="0.35")
                ax.text(xv, 0.012, txt, rotation=90, ha="right", va="bottom", fontsize=10)
    ax.set_yscale("log")
    ax.set_xlim(0, Xmax)
    ax.set_ylim(1e-2, 1e1)
    ax.set_xlabel(r"$X=\omega_{pe}^2/\omega^2$", fontsize=13)
    ax.set_ylabel(r"$n=kc/\omega$", fontsize=13)
    ax.set_title(r"Fixed $\omega$, $\theta=%.1f^\circ$: $Y=\Omega_e/\omega=%g$ (%s)"
                 % (theta, Y, _species_note(r)), fontsize=11)
    ax.grid(True, which="major", lw=0.3, alpha=0.5)
    if show_legend:
        h = [Line2D([], [], color="k", lw=1.6, label=r"$\theta=%.1f^\circ$" % theta),
             Line2D([], [], **{**GUIDE_PAR, "label": r"$\theta=0$ (parallel)"}),
             Line2D([], [], **{**GUIDE_PERP, "label": r"$\theta=90^\circ$ (perpendicular)"})]
        ax.legend(handles=h, loc="upper right", fontsize=9, framealpha=0.9)

# -----------------------------------------------------------------------------
# Polarization of the wave electric field at a selected frequency
# -----------------------------------------------------------------------------

def polarization_vector(S, D, P, n2, theta_deg):
    """Complex E (unit norm) solving M.E = 0 for k = k (sin th, 0, cos th),
    B0 along z (Stix form; second row gives i E_x / E_y = (n^2 - S)/D)."""
    th = np.radians(theta_deg)
    s, c = np.sin(th), np.cos(th)
    M = np.array([[S - n2 * c * c, -1j * D, n2 * s * c],
                  [1j * D, S - n2, 0.0],
                  [n2 * s * c, 0.0, P - n2 * s * s]], dtype=complex)
    E = np.linalg.svd(M)[2][-1].conj()
    E = E * np.exp(-1j * np.angle(E[np.argmax(np.abs(E))]))
    return E / np.linalg.norm(E)


def describe_polarization(E, theta_deg):
    """Short description: shape of the ellipse, orientation with respect to B0
    and k, and sense of rotation of E_perp about B0."""
    th = np.radians(theta_deg)
    kh = np.array([np.sin(th), 0.0, np.cos(th)])
    Eb, Bb, kb = r"\tilde{%s}" % bf("E"), bf("B"), bf("k")
    a, b = np.linalg.svd(np.c_[E.real, E.imag], compute_uv=False)
    ratio = b / a
    par = abs(E[2])
    lng = abs(E @ kh)
    perp = np.hypot(abs(E[0]), abs(E[1]))
    out = []
    out.append("circular" if ratio > 0.97 else "linear" if ratio < 0.03
               else r"elliptical, axes ratio $%.2f$" % ratio)
    out.append(r"$%s\parallel%s_0$" % (Eb, Bb) if par > 0.99 else
               r"$%s\perp%s_0$" % (Eb, Bb) if par < 0.01 else
               r"$|%s_\parallel|/|%s|=%.2f$" % (Eb, Eb, par))
    out.append(r"$%s\parallel%s$ (longitudinal)" % (Eb, kb) if lng > 0.99 else
               r"$%s\perp%s$ (transverse)" % (Eb, kb) if lng < 0.01 else
               r"$|%s\cdot\hat{%s}|/|%s|=%.2f$" % (Eb, kb, Eb, lng))
    if ratio > 0.03 and perp > 0.01:
        rot = np.imag(np.conj(E[0]) * E[1])
        out.append(r"$%s_\perp$ rotates about $%s_0$ like %s" % (
            Eb, Bb, "electrons (R)" if rot > 0 else "ions (L)"))
    return out, ratio


def draw_polarization(axs, E, theta_deg, title, lines=(), ratio=0.0, note=None):
    """axs = (3D axes, text axes). 3D sketch: B0 (black, z), k (green), trajectory
    of Re[E exp(-i w t)] over one period (red), E at t = 0 and an arrow showing
    the sense of rotation; the description goes into the text axes."""
    ax, tx = axs
    ax.clear()
    ax.set_axis_off()
    tx.clear()
    tx.set_axis_off()
    th = np.radians(theta_deg)
    kh = np.array([np.sin(th), 0.0, np.cos(th)])
    phi = np.linspace(0, 2 * np.pi, 100)
    ax.plot(np.cos(phi), np.sin(phi), 0 * phi, color="0.8", lw=0.6, ls="--")
    ax.quiver(0, 0, 0, 0, 0, 1.3, color="k", lw=1.4, arrow_length_ratio=0.12)
    ax.text(-0.25, 0, 1.3, r"$%s_0$" % bf("B"), fontsize=9, ha="right")
    ax.quiver(0, 0, 0, *(1.15 * kh), color="tab:green", lw=1.4, arrow_length_ratio=0.12)
    ax.text(*(1.15 * kh + np.array([0.25, 0, 0])), r"$%s$" % bf("k"), color="tab:green",
            fontsize=9, ha="left")
    if E is not None:
        t = np.linspace(0, 2 * np.pi, 200)
        tr = np.real(np.outer(E, np.exp(-1j * t)))
        ax.plot(*tr, color="tab:red", lw=1.6)
        ax.quiver(0, 0, 0, *tr[:, 0], color="tab:red", lw=1.2, arrow_length_ratio=0.15)
        if ratio > 0.03:
            i, j = 40, 48
            ax.quiver(*tr[:, i], *(tr[:, j] - tr[:, i]), color="tab:red", lw=1.2,
                      arrow_length_ratio=0.9, length=1.0)
    for lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        lim(-1.1, 1.1)
    try:
        ax.set_box_aspect((1, 1, 1), zoom=1.25)
    except TypeError:
        ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=25, azim=-60)
    txt = "\n".join(lines) if note is None else note
    tx.text(0.0, 0.62, title, transform=tx.transAxes, fontsize=9.5, ha="left", va="bottom")
    tx.text(0.0, 0.58, txt, transform=tx.transAxes, fontsize=8.5, ha="left", va="top",
            linespacing=1.5)


def polarization_modes(p, w_sel, kind, theta=45.0):
    """(name, n^2 or None, angle) of the modes of each tab at omega = w_sel."""
    R, L, P, S, D = (float(v[0]) for v in stix(np.array([w_sel]), p))
    if kind == "par":
        return [("R wave", R, 0.0), ("L wave", L, 0.0), ("Electrostatic", None, 0.0)]
    if kind == "perp":
        return [("O mode", P, 90.0), ("X mode", R * L / S, 90.0)]
    roots = sorted(booker(R, L, P, S, D, theta).values(),
                   key=lambda v: -v if np.isfinite(v) else np.inf)
    return [("Root with larger $n$", roots[0], theta),
            ("Root with smaller $n$", roots[1], theta)]


def plot_polarization(axes, p, w_sel, kind, theta=45.0):
    """axes: list of (3D axes, text axes) pairs, one per mode."""
    R, L, P, S, D = (float(v[0]) for v in stix(np.array([w_sel]), p))
    for ax, (name, n2, th) in zip(axes, polarization_modes(p, w_sel, kind, theta)):
        if n2 is None:              # parallel electrostatic oscillation
            E = np.array([0, 0, 1], dtype=complex)
            lines, ratio = describe_polarization(E, th)
            draw_polarization(ax, E, th, r"%s (only at $\omega=\omega_{pe}$, any $k$)"
                              % name, lines, ratio)
        elif not np.isfinite(n2) or n2 <= 0:
            draw_polarization(ax, None, th, name,
                              note=r"evanescent at this $\omega$ ($n^2<0$)")
        else:
            E = polarization_vector(S, D, P, n2, th)
            lines, ratio = describe_polarization(E, th)
            draw_polarization(ax, E, th, r"%s, $n=%.3g$" % (name, np.sqrt(n2)), lines, ratio)
    axes[0][1].set_title(r"Polarization at $\omega/\Omega_e=%.3g$" % w_sel,
                         fontsize=11, loc="left", x=-0.6)


def mark_selection(ax, p, w_sel, kind, theta=45.0):
    """Dotted line at the selected frequency and circles on the propagating roots."""
    arts = [ax.axhline(w_sel, ls=":", lw=1.2, color="tab:purple", zorder=4)]
    for name, n2, th in polarization_modes(p, w_sel, kind, theta):
        if n2 is not None and np.isfinite(n2) and n2 > 0:
            arts += ax.plot(np.sqrt(n2) * w_sel, w_sel, "o", ms=7, mfc="none",
                            mec="tab:purple", mew=1.6, zorder=5)
    return arts


def tab_axes(fig, nrows, fixed_omega=True):
    """Left: dispersion relation; middle (only if fixed_omega): fixed-omega panel;
    right: nrows 3D polarization sketches."""
    if fixed_omega:
        gs = fig.add_gridspec(nrows, 4, width_ratios=[1, 1, 0.38, 0.5])
        ax = fig.add_subplot(gs[:, 0])
        ax2 = fig.add_subplot(gs[:, 1])
        c0 = 2
    else:
        gs = fig.add_gridspec(nrows, 3, width_ratios=[1, 0.38, 0.5])
        ax = fig.add_subplot(gs[:, 0])
        ax2 = None
        c0 = 1
    pols = [(fig.add_subplot(gs[i, c0], projection="3d"), fig.add_subplot(gs[i, c0 + 1]))
            for i in range(nrows)]
    return ax, ax2, pols


NPOL = {"par": 3, "perp": 2, "obl": 2}


# -----------------------------------------------------------------------------
# Headless export
# -----------------------------------------------------------------------------

def save_figures(p=Params(), theta=45.0, Y=0.5, Npar=0.6, w_sel=3.0, prefix="cold_plasma"):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = p.Z / p.mu
    jobs = [("parallel", "par", lambda ax: plot_parallel(ax, p),
             lambda ax: plot_npar_X(ax, Y, r=r)),
            ("perpendicular", "perp", lambda ax: plot_perpendicular(ax, p, show_limits=True),
             lambda ax: plot_nperp_X(ax, Y, 0.0, r=r)),
            ("oblique", "obl", lambda ax: plot_oblique(ax, p, theta),
             lambda ax: plot_nperp_X(ax, Y, Npar, Xmax=1.4, r=r)),
            ("oblique_theta", "obl", lambda ax: plot_oblique(ax, p, theta),
             lambda ax: plot_n_theta_X(ax, Y, theta, r=r))]
    for name, kind, f1, f2 in jobs:
        fig = plt.figure(figsize=(21, 7))
        ax, ax2, pols = tab_axes(fig, NPOL[kind])
        f1(ax)
        f2(ax2)
        mark_selection(ax, p, w_sel, kind, theta)
        plot_polarization(pols, p, w_sel, kind, theta)
        fig.subplots_adjust(left=0.04, right=0.99, bottom=0.09, top=0.93, wspace=0.22,
                            hspace=0.1)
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
    root.title("Cold plasma dispersion relation")
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    root.geometry(f"{min(1450, int(0.95 * sw))}x{min(820, int(0.88 * sh))}")

    # ---- control panel -------------------------------------------------------
    ctrl = ttk.Frame(root, padding=8)
    ctrl.pack(side=tk.LEFT, fill=tk.Y)

    defaults = Params()
    fields = [("ω_pe / Ω_e", "wpe", defaults.wpe),
              ("m_i / m_e", "mu", defaults.mu),
              ("Z (ion charge)", "Z", defaults.Z),
              ("kc/Ω_e  min", "kmin", defaults.kmin),
              ("kc/Ω_e  max", "kmax", defaults.kmax),
              ("ω/Ω_e  min", "wmin", defaults.wmin),
              ("ω/Ω_e  max", "wmax", defaults.wmax)]
    vars_ = {}
    ttk.Label(ctrl, text="Plasma parameters", font=("", 11, "bold")).pack(anchor="w")
    for i, (lab, key, val) in enumerate(fields):
        if key == "kmin":
            ttk.Separator(ctrl).pack(fill=tk.X, pady=6)
            ttk.Label(ctrl, text="Axis limits", font=("", 11, "bold")).pack(anchor="w")
        row = ttk.Frame(ctrl)
        row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text=lab, width=15).pack(side=tk.LEFT)
        v = tk.StringVar(value=f"{val:g}")
        e = ttk.Entry(row, textvariable=v, width=10)
        e.pack(side=tk.LEFT)
        e.bind("<Return>", lambda _e: redraw())
        vars_[key] = v

    ttk.Separator(ctrl).pack(fill=tk.X, pady=6)
    show_ref = tk.BooleanVar(value=True)
    show_leg = tk.BooleanVar(value=True)
    show_lim = tk.BooleanVar(value=True)
    ttk.Checkbutton(ctrl, text="Reference lines", variable=show_ref,
                    command=lambda: redraw()).pack(anchor="w")
    ttk.Checkbutton(ctrl, text="Legend", variable=show_leg,
                    command=lambda: redraw()).pack(anchor="w")
    ttk.Checkbutton(ctrl, text="Shade limits a)–e)", variable=show_lim,
                    command=lambda: redraw()).pack(anchor="w")
    frow = ttk.Frame(ctrl)
    frow.pack(fill=tk.X, pady=2)
    ttk.Label(frow, text="factor for ≪", width=15).pack(side=tk.LEFT)
    fac_var = tk.StringVar(value="3")
    fe = ttk.Entry(frow, textvariable=fac_var, width=10)
    fe.pack(side=tk.LEFT)
    fe.bind("<Return>", lambda _e: redraw())
    prow = ttk.Frame(ctrl)
    prow.pack(fill=tk.X, pady=2)
    ttk.Label(prow, text="polarization at ω/Ω_e", width=18).pack(side=tk.LEFT)
    wsel_var = tk.StringVar(value="3")
    pe = ttk.Entry(prow, textvariable=wsel_var, width=7)
    pe.pack(side=tk.LEFT)
    pe.bind("<Return>", lambda _e: redraw())
    ttk.Label(ctrl, text="(or click on the left panel)", font=("", 9)).pack(anchor="w")
    ttk.Button(ctrl, text="Update  (Enter)", command=lambda: redraw()).pack(fill=tk.X, pady=6)

    def preset(**kw):
        for k, v in kw.items():
            vars_[k].set(f"{v:g}")
        redraw()

    ttk.Label(ctrl, text="Presets", font=("", 11, "bold")).pack(anchor="w", pady=(6, 0))
    ttk.Button(ctrl, text="Parra, Fig. 3 (parallel)",
               command=lambda: preset(wpe=2, mu=1836, Z=1, kmin=1e-2, kmax=1e2,
                                      wmin=1e-4, wmax=1e2)).pack(fill=tk.X, pady=1)
    ttk.Button(ctrl, text="Parra, Fig. 4 (perpendicular)",
               command=lambda: preset(wpe=2, mu=1836, Z=1, kmin=1e-1, kmax=1e1,
                                      wmin=1e-3, wmax=1e1)).pack(fill=tk.X, pady=1)
    ttk.Button(ctrl, text="Strongly magnetized (ω_pe/Ω_e = 0.5)",
               command=lambda: preset(wpe=0.5)).pack(fill=tk.X, pady=1)

    ttk.Separator(ctrl).pack(fill=tk.X, pady=6)
    info = tk.StringVar(value="")
    ttk.Label(ctrl, text="Characteristic frequencies", font=("", 11, "bold")).pack(anchor="w")
    ttk.Label(ctrl, textvariable=info, justify=tk.LEFT, font=("Courier", 10)).pack(anchor="w")
    cursor = tk.StringVar(value="")
    ttk.Separator(ctrl).pack(fill=tk.X, pady=6)
    ttk.Label(ctrl, text="Cursor", font=("", 11, "bold")).pack(anchor="w")
    ttk.Label(ctrl, textvariable=cursor, justify=tk.LEFT, font=("Courier", 10)).pack(anchor="w")

    # ---- tabs ------------------------------------------------------------------
    nb = ttk.Notebook(root)
    nb.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
    tabs = {}
    for key, title in (("par", "Parallel  k ∥ B₀"),
                       ("perp", "Perpendicular  k ⊥ B₀"),
                       ("obl", "Oblique")):
        frame = ttk.Frame(nb)
        nb.add(frame, text=title)
        top = ttk.Frame(frame)
        top.pack(side=tk.TOP, fill=tk.X)
        fig = Figure(figsize=(14, 7), dpi=100)
        ax, _, pols = tab_axes(fig, NPOL[key], fixed_omega=False)
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        tb = NavigationToolbar2Tk(canvas, frame)
        tb.update()
        canvas.mpl_connect("motion_notify_event", lambda ev: on_move(ev))
        canvas.mpl_connect("button_press_event", lambda ev, k=key: on_click(ev, k))
        tabs[key] = dict(frame=frame, top=top, fig=fig, ax=ax, pols=pols,
                         canvas=canvas, toolbar=tb, marks=[])

    theta = tk.DoubleVar(value=45.0)
    obl_top = tabs["obl"]["top"]
    ttk.Label(obl_top, text="θ (deg) between k and B₀:").pack(side=tk.LEFT, padx=6)
    th_lab = ttk.Label(obl_top, text="45.0", width=6)
    scale = ttk.Scale(obl_top, from_=0.0, to=90.0, variable=theta, orient=tk.HORIZONTAL,
                      length=280,
                      command=lambda _v: th_lab.config(text=f"{theta.get():.1f}"))
    scale.pack(side=tk.LEFT, padx=4, pady=4)
    th_lab.pack(side=tk.LEFT)
    scale.bind("<ButtonRelease-1>", lambda _e: redraw())
    ttk.Label(obl_top, text="(θ → 0: parallel,  θ → 90°: perpendicular)").pack(side=tk.LEFT, padx=8)

    def read_params():
        try:
            kw = {k: float(v.get()) for k, v in vars_.items()}
        except ValueError:
            messagebox.showerror("Input error", "All parameters must be numbers.")
            return None
        if min(kw.values()) <= 0 or kw["kmin"] >= kw["kmax"] or kw["wmin"] >= kw["wmax"]:
            messagebox.showerror("Input error",
                                 "Parameters must be positive and min < max.")
            return None
        return Params(**kw)

    def on_move(ev):
        if ev.inaxes is None or ev.xdata is None or getattr(ev.inaxes, "name", "") == "3d":
            cursor.set("")
            return
        k, w = ev.xdata, ev.ydata
        cursor.set(f"kc/Ω_e = {k:.3g}\nω/Ω_e  = {w:.3g}\n"
                   f"n = kc/ω = {k / w:.3g}\nv_ph/c = {w / k:.3g}")

    state = {}

    def update_polarization(key):
        """Redraw only the selection marks and the polarization sketches."""
        p, t = state.get("p"), tabs[key]
        if p is None:
            return
        try:
            w_sel = float(wsel_var.get())
            assert w_sel > 0
        except (ValueError, AssertionError):
            messagebox.showerror("Input error", "The polarization frequency must be > 0.")
            return
        for a in t["marks"]:
            a.remove()
        t["marks"] = mark_selection(t["ax"], p, w_sel, key, theta.get())
        plot_polarization(t["pols"], p, w_sel, key, theta.get())
        t["canvas"].draw_idle()

    def on_click(ev, key):
        t = tabs[key]
        if ev.inaxes is not t["ax"] or ev.ydata is None or t["toolbar"].mode:
            return
        wsel_var.set(f"{ev.ydata:.4g}")
        update_polarization(key)

    def redraw():
        p = read_params()
        if p is None:
            return
        cf = characteristic_frequencies(p)
        info.set("\n".join([f"ω_pe = {cf['wpe']:.4g}", f"ω_L  = {cf['wL']:.4g}",
                            f"ω_R  = {cf['wR']:.4g}", f"ω_UH = {cf['wUH']:.4g}",
                            f"ω_LH = {cf['wLH']:.4g}", f"Ω_i  = {cf['Oi']:.4g}",
                            f"v_A/c = {cf['vA']:.4g}", "(units of Ω_e)"]))
        sr, sl = show_ref.get(), show_leg.get()
        try:
            fac = float(fac_var.get())
            assert fac > 1
        except (ValueError, AssertionError):
            messagebox.showerror("Input error", "The factor for ≪ must be a number > 1.")
            return
        plot_parallel(tabs["par"]["ax"], p, sr, sl, show_lim.get(), fac)
        plot_perpendicular(tabs["perp"]["ax"], p, sr, sl, show_lim.get(), fac)
        plot_oblique(tabs["obl"]["ax"], p, theta.get(), sr, sl)
        state["p"] = p
        for key, t in tabs.items():
            t["marks"] = []
            t["fig"].subplots_adjust(left=0.05, right=0.99, bottom=0.1, top=0.92,
                                     wspace=0.24, hspace=0.1)
            update_polarization(key)

    redraw()
    root.mainloop()


if __name__ == "__main__":
    if "--save" in sys.argv:
        save_figures()
    else:
        run_gui()
