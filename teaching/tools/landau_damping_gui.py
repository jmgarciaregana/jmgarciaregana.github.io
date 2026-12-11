#!/usr/bin/env python3
"""
Landau damping explorer: linear Vlasov-Poisson initial-value problem.

Solves numerically, for electrons with the ions as a fixed background, the
system of the lecture notes (Sec. "Landau damping")

    d f~/dt + i k v f~ - (e/m_e) E~ dF0/dv = 0                       (Vlasov)
    i k E~ = -(e/eps0) * integral of f~ dv                            (Poisson)

for a single Fourier mode exp(i k z), starting from a density perturbation
f~(v, t=0) = A * F0(v). Nothing is assumed about the time dependence: the
system is integrated in time, and the damping (or growth) comes out by itself.

Normalization (as in the lectures, v_th = sqrt(2 T_e / m_e)):
    t -> omega_pe t,   u = v / v_th,   k^ = k v_th / omega_pe = sqrt(2) k lambda_De,
    F0 in units of n0 / v_th:  F0(u) = exp(-u^2) / sqrt(pi)  (Maxwellian),
    g = f~ / (n0 / v_th),      E^ = e E~ / (m_e v_th omega_pe).
Then
    dg/dt + i k^ u g - E^ F0'(u) = 0,      E^ = (i / k^) * integral of g du.

What is shown:
  (a) F0(u) and the total distribution F0 + delta f at z = 0.
  (b) delta f(z, u) in phase space, over two wavelengths.
  (c) The change of the space-averaged distribution, <delta F>(u, t). It is of
      second order in A and is computed from the linear solution as
      d<F>/dt = d/du [ (1/2) Re(E^* g) ]. Electrons slightly slower than the
      wave are accelerated and electrons slightly faster are decelerated.
  (d) |E(t)| (log scale), with the exp(gamma t) slope predicted by the Landau
      root of the dispersion relation.

Optionally a beam (bump on tail) can be added to F0: with a positive slope at
v_ph the wave grows instead (inverse Landau damping).

Second mode, "imposed wave": the field is not computed from Poisson's equation
but imposed, E~ = E0 exp(-i omega t) with a fixed amplitude and a phase velocity
v_ph = omega/k chosen freely (as if an antenna kept the wave alive), and
f~(v, 0) = 0. Then, analytically,
    g = E0 F0'(u) exp(-i omega t) [1 - exp(-i x t)] / (i x),   x = k u - omega,
    <delta F> = d/du [ (1/2)|E0|^2 F0'(u) (1 - cos x t) / x^2 ],
which shows the resonant band around v_ph narrowing as 2 pi/(k t), and the
power absorbed by the electrons tends to -(pi/2k)|E0|^2 v_ph F0'(v_ph).
Linear theory holds while omega_pe t << 1/sqrt(k^ E0^) (particle trapping).

All velocities are parallel to B0 (v = v_par); F0(v_par) is the distribution
integrated over v_perp.

Usage:
    python3 landau_damping_gui.py            # interactive window
    python3 landau_damping_gui.py --save     # write a PNG snapshot and exit
"""

import sys

import numpy as np
import matplotlib
from scipy.special import wofz

matplotlib.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif"})

# ---------------------------------------------------------------------------
# Physics
# ---------------------------------------------------------------------------
U_MAX = 8.0            # velocity grid: u in [-U_MAX, U_MAX]
N_U = 4001             # dt below is fine for this grid
DT = 0.05              # time step (1/omega_pe)
DT_OUT = 0.25          # time between stored frames


def maxwellian(u, n, u0, w):
    return n * np.exp(-((u - u0) / w) ** 2) / (np.sqrt(np.pi) * w)


def f0_and_derivative(u, nb, ub, wb):
    """Bulk Maxwellian (density 1 - nb) plus an optional beam (nb, ub, wb)."""
    F = maxwellian(u, 1.0 - nb, 0.0, 1.0)
    dF = -2.0 * u * F
    if nb > 0:
        Fb = maxwellian(u, nb, ub, wb)
        F = F + Fb
        dF = dF - 2.0 * (u - ub) / wb ** 2 * Fb
    return F, dF


def Zp(z):
    """Derivative of the plasma dispersion function, Z'(z) = -2 (1 + z Z(z))."""
    Z = 1j * np.sqrt(np.pi) * wofz(z)
    return -2.0 * (1.0 + z * Z)


def epsilon(omega, kh, nb, ub, wb):
    comps = [(1.0 - nb, 0.0, 1.0)]
    if nb > 0:
        comps.append((nb, ub, wb))
    eps = 1.0 + 0j
    for n, u0, w in comps:
        zeta = (omega / kh - u0) / w
        eps -= n / (kh ** 2 * w ** 2) * Zp(zeta)
    return eps


def _newton(om, kh, nb, ub, wb):
    with np.errstate(all="ignore"):
        return _newton_raw(om, kh, nb, ub, wb)


def _newton_raw(om, kh, nb, ub, wb):
    for _ in range(60):
        f = epsilon(om, kh, nb, ub, wb)
        h = 1e-6
        df = (epsilon(om + h, kh, nb, ub, wb) - f) / h
        step = f / df
        if not np.isfinite(step):
            return np.nan + 1j * np.nan
        om -= step
        if abs(step) < 1e-12:
            return om
    return np.nan + 1j * np.nan


def landau_root(kh, nb, ub, wb):
    """Least damped (or fastest growing) root of epsilon(k, omega) = 0 with
    omega_r > 0: the mode that dominates the field at long times.
    Maxwellian: Newton's method with continuation from small k, where the
    Bohm-Gross guess is good. With a beam: Newton from a grid of starting
    points, keeping the root with the largest gamma."""
    k_start = min(kh, np.sqrt(2.0) * 0.2)
    om = np.sqrt(1.0 + 1.5 * k_start ** 2) - 1e-4j
    for k in np.linspace(k_start, kh, 25):
        om = _newton(om, k, 0.0, ub, wb)
    if nb <= 0:
        return om
    roots = [om] if np.isfinite(om) else []
    for wr in np.linspace(0.2, 3.0, 15):
        for wi in np.linspace(-0.6, 0.6, 7):
            r = _newton(wr + 1j * wi, kh, nb, ub, wb)
            if np.isfinite(r) and r.real > 0.05 and abs(epsilon(r, kh, nb, ub, wb)) < 1e-8:
                roots.append(r)
    roots = [r for r in roots if abs(epsilon(r, kh, nb, ub, wb)) < 1e-8]
    if not roots:
        return np.nan + 1j * np.nan
    return max(roots, key=lambda r: r.imag)


def solve(kh, t_max, nb, ub, wb):
    """Integrate the linear Vlasov-Poisson system for a unit perturbation
    g(u, 0) = F0(u). Integrating factor h = g exp(i k u t) removes the free
    streaming exactly; RK4 for the rest.
    Returns t (frames), g (frames x N_U), E (frames), G = int_0^t (1/2)Re(E* g)."""
    u = np.linspace(-U_MAX, U_MAX, N_U)
    du = u[1] - u[0]
    F, dF = f0_and_derivative(u, nb, ub, wb)

    def field(h, t):
        return 1j / kh * np.sum(h * np.exp(-1j * kh * u * t)) * du

    def rhs(h, t):
        E = field(h, t)
        return np.exp(1j * kh * u * t) * dF * E

    n_steps = int(round(t_max / DT))
    every = int(round(DT_OUT / DT))
    h = F.astype(complex)
    t = 0.0
    g = h.copy()
    E = field(h, 0.0)
    flux = 0.5 * np.real(np.conj(E) * g)
    G = np.zeros(N_U)

    ts, gs, Es, Gs = [0.0], [g.copy()], [E], [G.copy()]
    for n in range(1, n_steps + 1):
        k1 = rhs(h, t)
        k2 = rhs(h + 0.5 * DT * k1, t + 0.5 * DT)
        k3 = rhs(h + 0.5 * DT * k2, t + 0.5 * DT)
        k4 = rhs(h + DT * k3, t + DT)
        h = h + DT / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        t = n * DT
        g = h * np.exp(-1j * kh * u * t)
        E = field(h, t)
        new_flux = 0.5 * np.real(np.conj(E) * g)
        G += 0.5 * DT * (flux + new_flux)          # trapezoidal rule in time
        flux = new_flux
        if n % every == 0:
            ts.append(t); gs.append(g.copy()); Es.append(E); Gs.append(G.copy())
    return u, F, np.array(ts), np.array(gs), np.array(Es), np.array(Gs)


def solve_driven(kh, vph, t_max, nb, ub, wb):
    """Imposed wave E^ = exp(-i omega t) (unit amplitude), g(u, 0) = 0."""
    u = np.linspace(-U_MAX, U_MAX, N_U)
    du = u[1] - u[0]
    F, dF = f0_and_derivative(u, nb, ub, wb)
    om = kh * vph
    t = np.arange(0.0, t_max + 0.5 * DT_OUT, DT_OUT)
    x = kh * u - om
    T, X = np.meshgrid(t, x, indexing="ij")
    with np.errstate(all="ignore"):
        small = np.abs(X) * np.maximum(T, 1e-30) < 1e-6
        S = np.where(small, T, (1 - np.exp(-1j * X * T)) / (1j * X))
        C = np.where(small, 0.5 * T ** 2, (1 - np.cos(X * T)) / X ** 2)
        Sn = np.where(small, T, np.sin(X * T) / X)
    E = np.exp(-1j * om * t)
    g = dF[None, :] * E[:, None] * S
    G = 0.5 * dF[None, :] * C                    # int_0^t (1/2) Re(E* g) dt'
    P = -0.5 * np.sum(u * dF * Sn, axis=1) * du  # power to the electrons
    i_ph = np.argmin(np.abs(u - vph))
    P_inf = -np.pi / (2 * kh) * vph * dF[i_ph]
    return u, F, t, g, E, G, P, P_inf


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
class LandauFigure:
    def __init__(self, fig):
        self.fig = fig
        gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.28,
                              left=0.08, right=0.98, top=0.89, bottom=0.08)
        self.ax_f = fig.add_subplot(gs[0, 0])
        self.ax_ps = fig.add_subplot(gs[0, 1])
        self.ax_dF = fig.add_subplot(gs[1, 0])
        self.ax_E = fig.add_subplot(gs[1, 1])
        self.cbar = None

    def compute(self, klD, A, t_max, nb, ub, wb, mode="ivp", vph_drive=2.0):
        self.kh = np.sqrt(2.0) * klD
        self.A = A
        self.mode = mode
        self.nb, self.ub, self.wb = nb, ub, wb
        if mode == "driven":
            (self.u, self.F, self.t, self.g, self.E, self.G,
             self.P, self.P_inf) = solve_driven(self.kh, vph_drive, t_max, nb, ub, wb)
            self.om = self.kh * vph_drive + 0j
        else:
            (self.u, self.F, self.t, self.g, self.E, self.G) = solve(
                self.kh, t_max, nb, ub, wb)
            self.om = landau_root(self.kh, nb, ub, wb)
        du = self.u[1] - self.u[0]
        self.dF = np.gradient(self.G, du, axis=1)      # <delta F> per A^2
        self.vph = self.om.real / self.kh
        # energy budget (units of m n0 v_th^2, per A^2): field + kinetic
        self.W_E = np.abs(self.E) ** 2 / 4.0 if mode == "ivp" else None
        self.dK = 0.5 * np.sum(self.u ** 2 * self.dF, axis=1) * du
        self._setup_axes()

    # ---- static parts, redrawn when parameters change
    def _setup_axes(self):
        A, u = self.A, self.u
        umax = max(4.0, self.vph + 1.5) if np.isfinite(self.vph) else 4.0
        self.umax = min(umax, U_MAX)
        sel = np.abs(u) <= self.umax
        self.sel = sel
        vph_ok = np.isfinite(self.vph) and abs(self.vph) < self.umax
        vline = dict(color="tab:red", ls="--", lw=1.0)
        driven = self.mode == "driven"
        vph_list = [self.vph] if driven else [self.vph, -self.vph]

        # (a) distribution at z = 0
        ax = self.ax_f
        ax.clear()
        ax.plot(u[sel], self.F[sel], color="0.55", lw=1.5, label=r"$F_0(v_\parallel)$")
        (self.l_f,) = ax.plot(u[sel], self.F[sel], color="tab:blue", lw=1.5,
                              label=r"$F_0+\delta f$ at $z=0$")
        if vph_ok:
            lab = (r"$v_{ph}=\omega/k$" if driven else r"$\pm v_{ph}=\pm\omega_r/k$")
            for vv in vph_list:
                ax.axvline(vv, **vline, label=lab)
                lab = None
        ax.set_xlim(-self.umax, self.umax)
        ymax = 1.15 * (self.F.max() + A * np.abs(self.g[:, sel]).max())
        ax.set_ylim(min(0, -0.05 * ymax), ymax)
        ax.set_xlabel(r"$v_\parallel/v_{th}$")
        ax.set_ylabel(r"$F\;\;[n_0/v_{th}]$")
        ax.set_title(r"(a) distribution function at $z=0$ (integrated over $v_\perp$)", fontsize=11)
        ax.legend(fontsize=9, loc="upper left")

        # (b) phase space delta f(z, v) over two wavelengths
        ax = self.ax_ps
        ax.clear()
        self.theta = np.linspace(0, 4 * np.pi, 160)
        self.u_ps = u[sel][::4]
        self.g_ps = self.g[:, sel][:, ::4]
        vmax = A * np.abs(self.g_ps).max()
        self.im = ax.imshow(np.zeros((len(self.u_ps), len(self.theta))),
                            origin="lower", aspect="auto", cmap="RdBu_r",
                            extent=[0, 2, self.u_ps[0], self.u_ps[-1]],
                            vmin=-vmax, vmax=vmax, interpolation="bilinear")
        if vph_ok:
            for vv in vph_list:
                ax.axhline(vv, **vline)
        ax.set_xlabel(r"$z/\lambda$   ($\lambda=2\pi/k$)")
        ax.set_ylabel(r"$v_\parallel/v_{th}$")
        ax.set_title(r"(b) $\delta f(z,v_\parallel)$ in phase space", fontsize=11)
        if self.cbar is None:
            self.cbar = self.fig.colorbar(self.im, ax=ax, pad=0.01)
        else:
            self.cbar.update_normal(self.im)

        # (c) space-averaged change of the distribution (second order)
        ax = self.ax_dF
        ax.clear()
        A2 = A ** 2
        scale = A2 * np.abs(self.dF[:, sel]).max()
        ax.fill_between(u[sel], 0, self.F[sel] / self.F[sel].max() * scale,
                        color="0.9", label=r"$F_0$ (shape only)")
        ax.axhline(0, color="0.5", lw=0.6)
        (self.l_dF,) = ax.plot(u[sel], 0 * u[sel], color="tab:purple", lw=1.5,
                               label=r"$\langle\delta F\rangle_z$")
        if vph_ok:
            for vv in vph_list:
                ax.axvline(vv, **vline)
        ax.set_xlim(-self.umax, self.umax)
        ax.set_ylim(-1.15 * scale, 1.15 * scale)
        ax.set_xlabel(r"$v_\parallel/v_{th}$")
        ax.set_ylabel(r"$\langle\delta F\rangle_z\;\;[n_0/v_{th}]$")
        ax.set_title(r"(c) change of the space-averaged distribution, "
                     r"$\propto A^2$", fontsize=11)
        ax.legend(fontsize=9, loc="upper left")
        self.txt_dF = ax.text(0.99, 0.03, "", transform=ax.transAxes,
                              ha="right", va="bottom", fontsize=9)

        # (d) electric field amplitude, or absorbed power for the imposed wave
        ax = self.ax_E
        ax.clear()
        if driven:
            P = A ** 2 * self.P
            ax.plot(self.t, P, color="0.75", lw=1.0)
            (self.l_E,) = ax.plot(self.t[:1], P[:1], color="tab:blue", lw=1.5,
                                  label=r"$P(t)$, power to the electrons")
            (self.p_E,) = ax.plot(self.t[:1], P[:1], "o", color="tab:blue", ms=4)
            ax.axhline(A ** 2 * self.P_inf, color="tab:red", ls="--", lw=1.0,
                       label=r"$t\to\infty$: $-\frac{\pi}{2k}E_0^2\,v_{ph}F_0'(v_{ph})$")
            ax.axhline(0, color="0.5", lw=0.6)
            lo, hi = min(P.min(), 0), max(P.max(), A ** 2 * self.P_inf, 0)
            pad = 0.1 * (hi - lo + 1e-30)
            ax.set_ylim(lo - pad, hi + 3 * pad)
            ax.set_xlim(0, self.t[-1])
            ax.set_xlabel(r"$\omega_{pe}t$")
            ax.set_ylabel(r"$P\;\;[m_e n_0 v_{th}^2\omega_{pe}]$")
            ax.set_title(r"(d) power absorbed by the electrons", fontsize=11)
            ax.legend(fontsize=9, loc="upper right")
            t_trap = 1 / np.sqrt(self.kh * A)
            info = (r"Imposed wave:  $k\lambda_{De}=%.2f$,   $\omega/\omega_{pe}=%.3f$,   "
                    r"$v_{ph}/v_{th}=%.2f$   (linear theory valid for "
                    r"$\omega_{pe}t\ll 1/\sqrt{kE_0}\approx %.0f$)"
                    % (self.kh / np.sqrt(2), self.om.real, self.vph, t_trap))
            self.fig.suptitle(info, fontsize=12)
            return
        absE = A * np.abs(self.E)
        ax.semilogy(self.t, absE, color="0.75", lw=1.0)
        (self.l_E,) = ax.semilogy(self.t[:1], absE[:1], color="tab:blue", lw=1.5,
                                  label=r"$|E|$ (Vlasov$-$Poisson)")
        (self.p_E,) = ax.semilogy(self.t[:1], absE[:1], "o", color="tab:blue", ms=4)
        if np.isfinite(self.om):
            # anchor the Landau slope on the field envelope after the transient
            i0 = np.searchsorted(self.t, min(5.0, self.t[-1] / 3))
            seg = slice(i0, i0 + max(2, int(2 * np.pi / self.om.real / DT_OUT)) + 1)
            amp = absE[seg].max() * np.exp(-self.om.imag * self.t[seg][np.argmax(absE[seg])])
            ax.semilogy(self.t, amp * np.exp(self.om.imag * self.t), color="tab:red",
                        ls="--", lw=1.0, label=r"$\propto e^{\gamma t}$ (Landau root)")
        lo = max(absE.min(), absE.max() * 1e-6)
        ax.set_ylim(lo / 2, absE.max() * 3)
        ax.set_xlim(0, self.t[-1])
        ax.set_xlabel(r"$\omega_{pe}t$")
        ax.set_ylabel(r"$|E|\;\;[m_e v_{th}\omega_{pe}/e]$")
        ax.set_title(r"(d) wave electric field", fontsize=11)
        ax.legend(fontsize=9, loc="upper right")

        if np.isfinite(self.om):
            info = (r"$k\lambda_{De}=%.2f$:   $\omega_r/\omega_{pe}=%.3f$,   "
                    r"$\gamma/\omega_{pe}=%.3g$,   $v_{ph}/v_{th}=%.2f$"
                    % (self.kh / np.sqrt(2), self.om.real, self.om.imag, self.vph))
        else:
            info = r"$k\lambda_{De}=%.2f$: Landau root not found" % (self.kh / np.sqrt(2))
        self.fig.suptitle(info, fontsize=12)

    # ---- dynamic parts, for frame i
    def show_frame(self, i):
        A, sel = self.A, self.sel
        g = self.g[i]
        self.l_f.set_ydata(self.F[sel] + A * np.real(g[sel]))       # z = 0
        ps = A * np.real(self.g_ps[i][:, None] * np.exp(1j * self.theta[None, :]))
        self.im.set_data(ps)
        self.l_dF.set_ydata(A ** 2 * self.dF[i][sel])
        if self.mode == "driven":
            P = A ** 2 * self.P
            self.l_E.set_data(self.t[:i + 1], P[:i + 1])
            self.p_E.set_data([self.t[i]], [P[i]])
            if self.t[i] > 0:
                self.txt_dF.set_text(
                    r"$\omega_{pe}t=%.1f$:  resonant band  "
                    r"$\Delta v_\parallel\simeq 2\pi/(kt)=%.2f\,v_{th}$"
                    % (self.t[i], 2 * np.pi / (self.kh * self.t[i])))
            else:
                self.txt_dF.set_text("")
            return
        absE = A * np.abs(self.E)
        self.l_E.set_data(self.t[:i + 1], absE[:i + 1])
        self.p_E.set_data([self.t[i]], [absE[i]])
        W0 = self.W_E[0]
        self.txt_dF.set_text(
            r"$\omega_{pe}t=%.1f$:  field energy %.2f,  particle energy gained %+.2f"
            "\n" r"(both in units of the initial field energy)"
            % (self.t[i], self.W_E[i] / W0, self.dK[i] / W0))


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------
DEFAULTS = dict(klD=0.5, A=0.05, t_max=40.0, nb=0.0, ub=3.0, wb=0.3, vph=2.0)


def run_gui():
    import tkinter as tk
    from tkinter import ttk
    matplotlib.use("TkAgg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    root = tk.Tk()
    root.title("Landau damping: linear Vlasov-Poisson")
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    root.geometry("%dx%d" % (min(1500, int(sw * 0.95)), min(900, int(sh * 0.88))))

    fig = Figure(figsize=(11, 7.5))
    lf = LandauFigure(fig)
    canvas = FigureCanvasTkAgg(fig, master=root)
    canvas.get_tk_widget().pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    ctrl = ttk.Frame(root, padding=8)
    ctrl.pack(side=tk.RIGHT, fill=tk.Y)

    vars_ = {}

    def add_scale(key, label, lo, hi, fmt, on_release):
        ttk.Label(ctrl, text=label).pack(anchor="w", pady=(8, 0))
        v = tk.DoubleVar(value=DEFAULTS[key])
        lab = ttk.Label(ctrl, text=fmt % v.get())
        s = ttk.Scale(ctrl, from_=lo, to=hi, variable=v, orient=tk.HORIZONTAL, length=230,
                      command=lambda _x: lab.config(text=fmt % v.get()))
        s.pack(fill=tk.X)
        lab.pack(anchor="e")
        s.bind("<ButtonRelease-1>", lambda _e: on_release())
        vars_[key] = v
        return v

    state = {"i": 0, "playing": False}

    def recompute():
        root.config(cursor="watch"); root.update()
        lf.compute(vars_["klD"].get(), vars_["A"].get(), vars_["t_max"].get(),
                   vars_["nb"].get(), vars_["ub"].get(), vars_["wb"].get(),
                   mode=mode_var.get(), vph_drive=vars_["vph"].get())
        tscale.config(to=len(lf.t) - 1)
        state["i"] = min(state["i"], len(lf.t) - 1)
        tvar.set(state["i"])
        lf.show_frame(state["i"])
        canvas.draw_idle()
        root.config(cursor="")

    def restyle():                      # amplitude only rescales the display
        lf.A = vars_["A"].get()
        lf._setup_axes()
        lf.show_frame(state["i"])
        canvas.draw_idle()

    ttk.Label(ctrl, text="Mode", font=("TkDefaultFont", 11, "bold")).pack(anchor="w")
    mode_var = tk.StringVar(value="ivp")

    def on_mode():
        state["i"] = 0
        recompute()

    ttk.Radiobutton(ctrl, text="Initial-value problem (Vlasov + Poisson)",
                    variable=mode_var, value="ivp", command=on_mode).pack(anchor="w")
    ttk.Radiobutton(ctrl, text="Imposed wave (fixed E₀ and v_ph)",
                    variable=mode_var, value="driven", command=on_mode).pack(anchor="w")

    ttk.Separator(ctrl).pack(fill=tk.X, pady=8)
    ttk.Label(ctrl, text="Wave and plasma", font=("TkDefaultFont", 11, "bold")).pack(anchor="w")
    add_scale("klD", "k λ_De", 0.2, 1.0, "%.2f", recompute)
    add_scale("A", "Amplitude: δn/n₀ (initial value) or E₀ (imposed)", 0.005, 0.3, "%.3f", restyle)
    add_scale("vph", "Imposed wave only:  v_ph / v_th", 0.5, 4.0, "%.2f", recompute)
    add_scale("t_max", "Final time  ω_pe t_max", 10, 100, "%.0f", recompute)

    ttk.Separator(ctrl).pack(fill=tk.X, pady=8)
    ttk.Label(ctrl, text="Optional beam (bump on tail)",
              font=("TkDefaultFont", 11, "bold")).pack(anchor="w")
    add_scale("nb", "Beam density  n_b/n₀", 0.0, 0.2, "%.3f", recompute)
    add_scale("ub", "Beam velocity  u_b/v_th", 1.0, 5.0, "%.2f", recompute)
    add_scale("wb", "Beam width  Δu_b/v_th", 0.1, 1.0, "%.2f", recompute)

    ttk.Separator(ctrl).pack(fill=tk.X, pady=8)
    ttk.Label(ctrl, text="Time", font=("TkDefaultFont", 11, "bold")).pack(anchor="w")
    tvar = tk.IntVar(value=0)

    def on_time(_x=None):
        state["i"] = int(round(tvar.get()))
        lf.show_frame(state["i"])
        canvas.draw_idle()

    tscale = ttk.Scale(ctrl, from_=0, to=1, variable=tvar, orient=tk.HORIZONTAL,
                       length=230, command=on_time)
    tscale.pack(fill=tk.X)

    def tick():
        if not state["playing"]:
            return
        if state["i"] >= len(lf.t) - 1:
            state["playing"] = False
            play_btn.config(text="▶  Play")
            return
        state["i"] += 1
        tvar.set(state["i"])
        lf.show_frame(state["i"])
        canvas.draw_idle()
        root.after(30, tick)

    def toggle_play():
        if state["playing"]:
            state["playing"] = False
            play_btn.config(text="▶  Play")
        else:
            if state["i"] >= len(lf.t) - 1:
                state["i"] = 0
            state["playing"] = True
            play_btn.config(text="❚❚  Pause")
            tick()

    play_btn = ttk.Button(ctrl, text="▶  Play", command=toggle_play)
    play_btn.pack(fill=tk.X, pady=(6, 2))

    def reset():
        state["playing"] = False
        play_btn.config(text="▶  Play")
        for k, v in DEFAULTS.items():
            vars_[k].set(v)
        state["i"] = 0
        recompute()

    ttk.Button(ctrl, text="Reset parameters", command=reset).pack(fill=tk.X, pady=2)

    ttk.Separator(ctrl).pack(fill=tk.X, pady=8)
    ttk.Label(ctrl, wraplength=230, justify="left", foreground="#595959", text=(
        "Linear theory: the amplitude δn/n₀ only rescales the plots "
        "(δf ∝ A, ⟨δF⟩ ∝ A²).\n\n"
        "Try kλ_De = 0.2 (almost no damping), 0.5 and 1.0 (strong damping), "
        "and a beam with u_b ≈ v_ph to make the wave grow.\n\n"
        "Imposed wave: the field is kept fixed (no Poisson feedback). Move v_ph "
        "across the Maxwellian, or onto the slope of a beam, to change the sign "
        "of the absorbed power.")).pack(anchor="w")

    root.protocol("WM_DELETE_WINDOW", root.quit)
    recompute()
    root.mainloop()
    root.destroy()


def save_snapshot(path="landau_damping_snapshot.png"):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(13, 8))
    lf = LandauFigure(fig)
    d = DEFAULTS
    mode = "driven" if "--driven" in sys.argv else "ivp"
    lf.compute(d["klD"], d["A"], d["t_max"], d["nb"], d["ub"], d["wb"],
               mode=mode, vph_drive=d["vph"])
    lf.show_frame(int(len(lf.t) * 0.5))
    fig.savefig(path, dpi=110)
    print("saved", path)


if __name__ == "__main__":
    if "--save" in sys.argv:
        save_snapshot()
    else:
        run_gui()
