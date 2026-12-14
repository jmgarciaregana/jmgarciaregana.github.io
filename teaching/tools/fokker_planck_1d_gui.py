#!/usr/bin/env python3
"""
Fokker-Planck collision operator in one velocity dimension: drag and diffusion.

Solves, for a distribution f(v, t) of test particles, the 1D Fokker-Planck
equation of the lecture notes (Sec. "The Fokker-Planck collision operator")

    df/dt = - d/dv ( <Dv>/Dt f ) + d^2/dv^2 ( <(Dv)^2>/(2 Dt) f ),

with the simplest coefficients that contain the physics:

    <Dv>/Dt         = - nu v     (drag force: slows particles down towards v = 0)
    <(Dv)^2>/(2 Dt) =   D        (diffusive spreading in velocity space)

i.e. df/dt = -dj/dv with the flux in velocity space j = -nu v f - D df/dv.
Each term can be switched off independently.

Two solutions are computed side by side:
  * The PDE, in conservative finite-volume form (upwind drag, Crank-Nicolson in
    time, zero flux at |v| = V_MAX): the curve f(v, t).
  * Monte Carlo test particles (histogram), each updated at every step with
        v -> v - nu v dt + sqrt(2 D dt) R,      <R> = 0, <R^2> = 1,
    the rule applied by Monte Carlo codes in the "collision performed on an
    integration time step" slides. Both pictures must agree.

What is shown:
  (a) f(v, t), the initial f, the Monte Carlo histogram and, when both terms
      are on, the equilibrium Maxwellian f ~ exp(-nu v^2 / 2D).
  (b) The flux in velocity space split into its drag and diffusive parts. At
      equilibrium they cancel: -nu v f = D df/dv, so f is Maxwellian with
      T/m = D/nu (fluctuation-dissipation relation).
  (c) Mean velocity and variance versus time, with the exact results
        <v> = <v>_0 exp(-nu t),
        var = D/nu + (var_0 - D/nu) exp(-2 nu t)     (var_0 + 2 D t if nu = 0).

Normalization: v in units of v_th, t in units of a reference collision time
1/nu_0; nu and D in the corresponding units. With nu = 1, D = 0.5 the
equilibrium is f ~ exp(-v^2/v_th^2).

Usage:
    python3 fokker_planck_1d_gui.py            # interactive window
    python3 fokker_planck_1d_gui.py --save     # write a PNG snapshot and exit
"""

import sys

import numpy as np
import matplotlib
from scipy.linalg import solve_banded

matplotlib.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif"})

# ---------------------------------------------------------------------------
# Physics
# ---------------------------------------------------------------------------
V_MAX = 6.0            # velocity grid: v in [-V_MAX, V_MAX]
N_V = 481              # cell centres
DT = 0.005             # time step
DT_OUT = 0.05          # time between stored frames
N_P = 20000            # Monte Carlo particles
N_BINS = 120           # histogram bins

V = np.linspace(-V_MAX, V_MAX, N_V)
DV = V[1] - V[0]
V_FACE = 0.5 * (V[1:] + V[:-1])          # interior faces
EDGES = np.linspace(-V_MAX, V_MAX, N_BINS + 1)
CENTRES = 0.5 * (EDGES[1:] + EDGES[:-1])

INITIAL = {
    "Narrow beam at v₀": "beam",
    "Two counter-streaming beams ±v₀": "two",
    "Maxwellian + fast tail at v₀": "tail",
    "Flat top around v₀/2": "flat",
    "Hot Maxwellian (T = 4 T_eq)": "hot",
}


def gauss(x, m, s):
    return np.exp(-(x - m) ** 2 / (2 * s * s))


def initial_f(kind, v0):
    if kind == "two":
        f = gauss(V, v0, 0.25) + gauss(V, -v0, 0.25)
    elif kind == "tail":
        f = gauss(V, 0, np.sqrt(0.5)) + 0.12 * gauss(V, abs(v0), 0.3)
    elif kind == "flat":
        f = (np.abs(V - v0 / 2) < 1.5).astype(float)
    elif kind == "hot":
        f = gauss(V, 0, np.sqrt(2.0))
    else:
        f = gauss(V, v0, 0.2)
    return f / (f.sum() * DV)


def operator_bands(nu, D):
    """Tridiagonal L (banded storage) with df/dt = L f = -(J_{i+1/2} - J_{i-1/2})/dv,
    J = A+ f_left + A- f_right - D (f_right - f_left)/dv,  A = -nu v_face."""
    A = -nu * V_FACE
    Ap, Am = np.maximum(A, 0.0), np.minimum(A, 0.0)
    cl = Ap + D / DV            # coefficient of f_left  in J
    cr = Am - D / DV            # coefficient of f_right in J
    diag = np.zeros(N_V)
    upper = np.zeros(N_V)       # L[i, i+1]
    lower = np.zeros(N_V)       # L[i, i-1]
    # face k sits between cells k and k+1: it leaves cell k (-) and enters k+1 (+)
    diag[:-1] -= cl / DV
    upper[:-1] -= cr / DV
    diag[1:] += cr / DV
    lower[1:] += cl / DV
    return lower, diag, upper


def solve(kind, v0, nu, D, t_max, seed=1):
    f = initial_f(kind, v0)
    lower, diag, upper = operator_bands(nu, D)
    th = 0.5
    ab = np.zeros((3, N_V))                      # (I - th dt L)
    ab[0, 1:] = -th * DT * upper[:-1]
    ab[1, :] = 1.0 - th * DT * diag
    ab[2, :-1] = -th * DT * lower[1:]

    def explicit(g):                              # (I + (1-th) dt L) g
        Lg = diag * g
        Lg[:-1] += upper[:-1] * g[1:]
        Lg[1:] += lower[1:] * g[:-1]
        return g + (1 - th) * DT * Lg

    rng = np.random.default_rng(seed)
    cdf = np.concatenate([[0.0], np.cumsum(f) * DV])
    cdf /= cdf[-1]
    grid = np.concatenate([[V[0] - DV / 2], V + DV / 2])
    p = np.interp(rng.random(N_P), cdf, grid)
    sig = np.sqrt(2 * D * DT)

    n_out = int(round(t_max / DT_OUT))
    per = int(round(DT_OUT / DT))
    t = np.arange(n_out + 1) * DT_OUT
    F = np.empty((n_out + 1, N_V))
    H = np.empty((n_out + 1, N_BINS))
    F[0] = f
    H[0] = np.histogram(p, EDGES, density=True)[0]
    for n in range(1, n_out + 1):
        for _ in range(per):
            f = solve_banded((1, 1), ab, explicit(f))
            p = p - nu * p * DT + sig * rng.standard_normal(N_P)
            p = np.where(p > V_MAX, 2 * V_MAX - p, p)
            p = np.where(p < -V_MAX, -2 * V_MAX - p, p)
        F[n] = f
        H[n] = np.histogram(p, EDGES, density=True)[0]
    return t, F, H


def moments(F):
    m = (F * V).sum(axis=-1) * DV
    var = (F * V ** 2).sum(axis=-1) * DV - m ** 2
    return m, var


def exact_moments(t, m0, var0, nu, D):
    if nu > 0:
        return m0 * np.exp(-nu * t), D / nu + (var0 - D / nu) * np.exp(-2 * nu * t)
    return m0 + 0 * t, var0 + 2 * D * t


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
C_F, C_DRAG, C_DIFF, C_MC = "#c2185b", "#1565c0", "#e6a100", "#9fb8c8"


class FPFigure:
    def __init__(self, fig):
        self.fig = fig

    def compute(self, kind, v0, nu, D, on_drag, on_diff, t_max):
        self.nu = nu if on_drag else 0.0
        self.D = D if on_diff else 0.0
        self.t, self.F, self.H = solve(kind, v0, self.nu, self.D, t_max)
        self.m, self.var = moments(self.F)
        self.m_ex, self.var_ex = exact_moments(self.t, self.m[0], self.var[0], self.nu, self.D)
        self._setup_axes()

    def _setup_axes(self):
        fig = self.fig
        fig.clear()
        gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], hspace=0.38, wspace=0.25,
                              left=0.07, right=0.98, top=0.93, bottom=0.08)
        a = self.ax_f = fig.add_subplot(gs[0, :])
        b = self.ax_j = fig.add_subplot(gs[1, 0])
        c = self.ax_m = fig.add_subplot(gs[1, 1])
        fmax = max(self.F.max(), self.H.max()) * 1.08

        a.set_xlim(-V_MAX, V_MAX); a.set_ylim(0, fmax)
        a.set_xlabel(r"$v/v_{th}$"); a.set_ylabel(r"$f(v,t)$")
        a.set_title(r"(a)  $\partial_t f=-\partial_v\left(\frac{\langle\Delta v\rangle}{\Delta t}f\right)"
                    r"+\partial_v^2\left(\frac{\langle(\Delta v)^2\rangle}{2\Delta t}f\right)$,"
                    r"   $\frac{\langle\Delta v\rangle}{\Delta t}=-\nu v$,"
                    r"  $\frac{\langle(\Delta v)^2\rangle}{2\Delta t}=D$"
                    + "      [ν = %.2f, D = %.2f]" % (self.nu, self.D), fontsize=11)
        self.bars = a.bar(CENTRES, self.H[0], width=EDGES[1] - EDGES[0], color=C_MC,
                          alpha=0.7, label="Monte Carlo particles")
        a.plot(V, self.F[0], "k--", lw=1, label="initial $f$")
        if self.nu > 0 and self.D > 0:
            s2 = self.D / self.nu
            a.plot(V, np.exp(-V ** 2 / (2 * s2)) / np.sqrt(2 * np.pi * s2), ":", color=C_DRAG,
                   lw=2, label=r"equilibrium: Maxwellian, $T/m=D/\nu$")
        self.line_f, = a.plot(V, self.F[0], color=C_F, lw=2.5, label="$f(v,t)$, Fokker–Planck")
        self.arrow_m = a.axvline(self.m[0], color=C_F, lw=1, alpha=0.6)
        self.txt = a.text(0.01, 0.95, "", transform=a.transAxes, va="top", fontsize=11)
        a.legend(loc="upper right", fontsize=9, frameon=False)

        b.set_xlim(-V_MAX, V_MAX)
        jmax = 0.0
        for k in range(len(self.t)):
            jd, jf = self._fluxes(k)
            jmax = max(jmax, np.abs(jd).max(), np.abs(jf).max())
        b.set_ylim(-1.1 * jmax - 1e-9, 1.1 * jmax + 1e-9)
        b.axhline(0, color="0.6", lw=0.8)
        b.set_xlabel(r"$v/v_{th}$"); b.set_ylabel("flux in $v$-space")
        b.set_title(r"(b)  $j=-\nu v f-D\,\partial_v f$  (drag + diffusion),"
                    r"   $\partial_t f=-\partial_v j$", fontsize=11)
        self.line_jd, = b.plot(V, 0 * V, color=C_DRAG, lw=2, label="drag")
        self.line_jf, = b.plot(V, 0 * V, color=C_DIFF, lw=2, label="diffusion")
        self.line_j, = b.plot(V, 0 * V, "k", lw=1.2, label="total $j$")
        b.legend(loc="upper right", fontsize=9, frameon=False)

        c.set_xlim(0, self.t[-1])
        lo = min(self.m.min(), self.m_ex.min(), 0) - 0.2
        hi = max(self.var.max(), self.var_ex.max(), self.m.max()) + 0.3
        c.set_ylim(lo, hi)
        c.axhline(0, color="0.6", lw=0.8)
        c.set_xlabel(r"$\nu_0 t$")
        c.set_title(r"(c)  $\langle v\rangle$ and variance (dashed: exact)", fontsize=11)
        c.plot(self.t, self.m_ex, "--", color=C_DRAG, lw=1)
        c.plot(self.t, self.var_ex, "--", color=C_DIFF, lw=1)
        self.line_m, = c.plot([], [], color=C_DRAG, lw=2.2, label=r"$\langle v\rangle$")
        self.line_v, = c.plot([], [], color=C_DIFF, lw=2.2, label=r"$\langle(v-\langle v\rangle)^2\rangle$")
        c.legend(loc="best", fontsize=9, frameon=False)

    def _fluxes(self, k):
        f = self.F[k]
        return -self.nu * V * f, -self.D * np.gradient(f, DV)

    def show_frame(self, k):
        self.line_f.set_ydata(self.F[k])
        for r, h in zip(self.bars, self.H[k]):
            r.set_height(h)
        self.arrow_m.set_xdata([self.m[k], self.m[k]])
        self.txt.set_text("t = %.2f     ⟨v⟩ = %.2f     variance = %.2f"
                          % (self.t[k], self.m[k], self.var[k]))
        jd, jf = self._fluxes(k)
        self.line_jd.set_ydata(jd); self.line_jf.set_ydata(jf); self.line_j.set_ydata(jd + jf)
        self.line_m.set_data(self.t[:k + 1], self.m[:k + 1])
        self.line_v.set_data(self.t[:k + 1], self.var[:k + 1])


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------
DEFAULTS = dict(nu=1.0, D=0.5, v0=2.5, t_max=5.0)


def run_gui():
    import tkinter as tk
    from tkinter import ttk
    matplotlib.use("TkAgg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    root = tk.Tk()
    root.title("Fokker-Planck operator in 1D: drag and diffusion")
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    root.geometry("%dx%d" % (min(1500, int(sw * 0.95)), min(900, int(sh * 0.88))))

    fig = Figure(figsize=(11, 7.5))
    ff = FPFigure(fig)
    canvas = FigureCanvasTkAgg(fig, master=root)
    canvas.get_tk_widget().pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    ctrl = ttk.Frame(root, padding=8)
    ctrl.pack(side=tk.RIGHT, fill=tk.Y)

    vars_ = {}
    state = {"i": 0, "playing": False}

    def add_scale(key, label, lo, hi, fmt):
        ttk.Label(ctrl, text=label).pack(anchor="w", pady=(6, 0))
        v = tk.DoubleVar(value=DEFAULTS[key])
        lab = ttk.Label(ctrl, text=fmt % v.get())
        s = ttk.Scale(ctrl, from_=lo, to=hi, variable=v, orient=tk.HORIZONTAL, length=230,
                      command=lambda _x: lab.config(text=fmt % v.get()))
        s.pack(fill=tk.X)
        lab.pack(anchor="e")
        s.bind("<ButtonRelease-1>", lambda _e: recompute())
        vars_[key] = (v, lab, fmt)
        return v

    def recompute():
        root.config(cursor="watch"); root.update()
        ff.compute(INITIAL[ini_var.get()], vars_["v0"][0].get(), vars_["nu"][0].get(),
                   vars_["D"][0].get(), drag_var.get(), diff_var.get(), vars_["t_max"][0].get())
        tscale.config(to=len(ff.t) - 1)
        state["i"] = min(state["i"], len(ff.t) - 1)
        tvar.set(state["i"])
        ff.show_frame(state["i"])
        canvas.draw_idle()
        root.config(cursor="")

    bold = ("TkDefaultFont", 11, "bold")
    ttk.Label(ctrl, text="Terms of the operator", font=bold).pack(anchor="w")
    drag_var = tk.BooleanVar(value=True)
    diff_var = tk.BooleanVar(value=True)
    ttk.Checkbutton(ctrl, text="Drag force   ⟨Δv⟩/Δt = −ν v", variable=drag_var,
                    command=recompute).pack(anchor="w")
    add_scale("nu", "ν  (drag)", 0.1, 3.0, "%.2f")
    ttk.Checkbutton(ctrl, text="Diffusive spreading   ⟨(Δv)²⟩/2Δt = D", variable=diff_var,
                    command=recompute).pack(anchor="w", pady=(8, 0))
    add_scale("D", "D  (diffusion)", 0.05, 2.0, "%.2f")

    ttk.Separator(ctrl).pack(fill=tk.X, pady=8)
    ttk.Label(ctrl, text="Initial distribution", font=bold).pack(anchor="w")
    ini_var = tk.StringVar(value=list(INITIAL)[0])
    cb = ttk.Combobox(ctrl, textvariable=ini_var, values=list(INITIAL), state="readonly", width=32)
    cb.pack(fill=tk.X)
    cb.bind("<<ComboboxSelected>>", lambda _e: (state.update(i=0), recompute()))
    add_scale("v0", "v₀ / v_th", -4.0, 4.0, "%.2f")
    add_scale("t_max", "Final time  ν₀ t_max", 1.0, 15.0, "%.1f")

    ttk.Separator(ctrl).pack(fill=tk.X, pady=8)
    ttk.Label(ctrl, text="Time", font=bold).pack(anchor="w")
    tvar = tk.IntVar(value=0)

    def on_time(_x=None):
        state["i"] = int(round(tvar.get()))
        ff.show_frame(state["i"])
        canvas.draw_idle()

    tscale = ttk.Scale(ctrl, from_=0, to=1, variable=tvar, orient=tk.HORIZONTAL,
                       length=230, command=on_time)
    tscale.pack(fill=tk.X)

    def tick():
        if not state["playing"]:
            return
        if state["i"] >= len(ff.t) - 1:
            state["playing"] = False
            play_btn.config(text="▶  Play")
            return
        state["i"] += 1
        tvar.set(state["i"])
        ff.show_frame(state["i"])
        canvas.draw_idle()
        root.after(30, tick)

    def toggle_play():
        if state["playing"]:
            state["playing"] = False
            play_btn.config(text="▶  Play")
        else:
            if state["i"] >= len(ff.t) - 1:
                state["i"] = 0
            state["playing"] = True
            play_btn.config(text="❚❚  Pause")
            tick()

    play_btn = ttk.Button(ctrl, text="▶  Play", command=toggle_play)
    play_btn.pack(fill=tk.X, pady=(6, 2))

    def reset():
        state["playing"] = False
        play_btn.config(text="▶  Play")
        for k, (v, lab, fmt) in vars_.items():
            v.set(DEFAULTS[k]); lab.config(text=fmt % DEFAULTS[k])
        drag_var.set(True); diff_var.set(True)
        ini_var.set(list(INITIAL)[0])
        state["i"] = 0
        recompute()

    ttk.Button(ctrl, text="Reset parameters", command=reset).pack(fill=tk.X, pady=2)

    ttk.Separator(ctrl).pack(fill=tk.X, pady=8)
    ttk.Label(ctrl, wraplength=240, justify="left", foreground="#595959", text=(
        "Drag only: the distribution slides to v = 0 and narrows, ⟨v⟩ = v₀e^(−νt).\n\n"
        "Diffusion only: the centre stays, the variance grows as 2Dt "
        "(Brownian motion in v).\n\n"
        "Both: drag and diffusion fluxes cancel (panel b) and f relaxes to a "
        "Maxwellian with T/m = D/ν, whatever the initial f.\n\n"
        "Histogram: test particles with v → v − νv dt + √(2D dt)·R.")).pack(anchor="w")

    root.protocol("WM_DELETE_WINDOW", root.quit)
    recompute()
    root.mainloop()
    root.destroy()


def save_snapshot(path="fokker_planck_1d_snapshot.png"):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(13, 8))
    ff = FPFigure(fig)
    d = DEFAULTS
    ff.compute("beam", d["v0"], d["nu"], d["D"], True, True, d["t_max"])
    ff.show_frame(int(len(ff.t) * 0.2))
    fig.savefig(path, dpi=110)
    print("saved", path)


if __name__ == "__main__":
    if "--save" in sys.argv:
        save_snapshot()
    else:
        run_gui()
