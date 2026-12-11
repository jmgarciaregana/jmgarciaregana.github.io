#!/usr/bin/env python3
"""
What does a gyrating particle see? Finite Larmor radius (FLR) explorer.

A wave with perpendicular wave vector k_perp = k x^ and frequency omega,
    E(x, t) = cos(k x - omega t),
and a particle gyrating about its guiding centre (at x = 0) with Larmor
radius rho and gyrofrequency Omega,
    x(t) = rho sin(Omega t),   y(t) = rho cos(Omega t).
The field the particle sees is
    E(t) = cos(k rho sin(Omega t) - omega t)
         = sum_m J_m(k rho) cos((omega - m Omega) t)      (Jacobi-Anger),
a comb of frequencies omega - m Omega with amplitudes J_m(k rho), as in the
lecture notes (Sec. "Finite Larmor radius (FLR) effects").

Units: lengths in rho, times in 1/Omega, frequencies in Omega.

Panels:
  (a) the wave field in the plane perpendicular to B0 (red > 0, blue < 0),
      moving with phase velocity omega/k, and the particle on its orbit.
  (b) the field seen by the particle versus time, and its running time
      average (thick red). The average tends to J_m(k rho) if omega = m Omega
      and to zero otherwise: a nonzero static part of the field in the frame
      of the particle is what allows a secular energy exchange (resonance).
      Red dots: the particle back at the same point of its orbit. They sit at
      the same height whenever omega = m Omega, but that alone is not enough:
      in the cold limit (k rho -> 0) the dots line up for omega = Omega and
      yet the average vanishes, because J_1(0) = 0.
      Dashed grey (optional): the same for a frozen wave (omega = 0).
  (c) the comb: |J_m(k rho)| at the frequency omega - m Omega seen by the
      particle. A line at zero frequency means a static field in the frame
      of the particle, i.e. a resonance at the harmonic m = omega / Omega.

Things to try:
  * k rho -> 0 (cold limit): the particle stays within one wave front,
    only m = 0 survives and it sees cos(omega t). The red dots line up for
    omega = Omega, but the time average vanishes: no static part, no
    resonance. (In the cold plasma the cyclotron resonance needs a field
    that rotates with the particle, which this scalar picture leaves out.)
  * k rho = 2, omega = Omega (or 2 Omega): red dots at the same height.
  * omega = 1.3 Omega: red dots drift, no line of the comb at zero.
  * k rho ~ 2.4, 5.5 (zeros of J_0), 3.8 (zero of J_1): the corresponding
    harmonic disappears from the comb.
  * omega << Omega (gyrokinetics), e.g. k rho = 2, omega = 0.05 Omega: the
    average over one gyro-period (red) follows J_0(k rho) cos(omega t)
    (green, dashed). The m != 0 terms oscillate at ~ m Omega and average
    out; only m = 0 survives.

Usage:
    python3 flr_particle_sees_gui.py           # interactive window
    python3 flr_particle_sees_gui.py --save    # write a PNG snapshot and exit
"""

import sys

import numpy as np
import matplotlib
from scipy.special import jv

matplotlib.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif"})

X_HALF = 4.0          # half-width of the field panel (in rho)
Y_HALF = 2.0
T_WINDOW = 6 * 2 * np.pi   # time shown in panel (b): six gyro-periods
DT = 0.05             # time step per animation frame (1/Omega)
M_MAX = 8             # harmonics shown in the comb: |m| <= M_MAX
GK_OMEGA = 0.2        # omega/Omega below which the gyrokinetic limit is shown
DEFAULTS = dict(krho=2.0, omega=1.0)


class FLRFigure:
    def __init__(self, fig):
        self.fig = fig
        gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], height_ratios=[1, 1],
                              hspace=0.45, wspace=0.25,
                              left=0.07, right=0.97, top=0.9, bottom=0.09)
        self.ax_w = fig.add_subplot(gs[:, 0])
        self.ax_t = fig.add_subplot(gs[0, 1])
        self.ax_c = fig.add_subplot(gs[1, 1])
        self.show_frozen = True
        self.krho, self.omega = DEFAULTS["krho"], DEFAULTS["omega"]

        # (a) wave field and orbit
        nx, ny = 240, 120
        self.xg = np.linspace(-X_HALF, X_HALF, nx)
        yg = np.linspace(-Y_HALF, Y_HALF, ny)
        ax = self.ax_w
        self.im = ax.imshow(np.zeros((ny, nx)), extent=(-X_HALF, X_HALF, -Y_HALF, Y_HALF),
                            origin="lower", cmap="bwr", vmin=-1.6, vmax=1.6,
                            aspect="equal", interpolation="bilinear")
        th = np.linspace(0, 2 * np.pi, 200)
        ax.plot(np.sin(th), np.cos(th), color="k", lw=1.2)
        ax.plot([0], [0], "k.", ms=4)
        self.trail, = ax.plot([], [], color="k", lw=2.5, alpha=0.35)
        self.dot, = ax.plot([], [], "o", color="gold", mec="k", ms=11, zorder=5)
        ax.plot([0], [1], "o", color="tab:red", ms=6, zorder=4)   # reference point
        ax.annotate("", xy=(-X_HALF + 1.4, -Y_HALF + 0.3), xytext=(-X_HALF + 0.3, -Y_HALF + 0.3),
                    arrowprops=dict(arrowstyle="->", lw=1.5))
        ax.text(-X_HALF + 1.5, -Y_HALF + 0.3, r"$\mathbf{k}_\perp$", va="center", fontsize=12)
        ax.text(-X_HALF + 0.2, Y_HALF - 0.35, r"$\mathbf{B}_0\ \odot$", fontsize=12)
        ax.set_xlabel(r"$x/\rho_s$")
        ax.set_ylabel(r"$y/\rho_s$")
        self.title_w = ax.set_title("", fontsize=11)

        # (b) field seen by the particle
        ax = self.ax_t
        self.l_frozen, = ax.plot([], [], color="0.55", ls="--", lw=1.2,
                                 label=r"frozen wave ($\omega=0$)")
        self.l_seen, = ax.plot([], [], color="k", lw=1.5, label="field seen")
        self.l_marks, = ax.plot([], [], "o", color="tab:red", ms=5,
                                label="same orbit point")
        self.l_mean, = ax.plot([], [], color="tab:red", lw=2.2,
                               label=r"time average $\langle E\rangle_t$")
        self.l_jm = ax.axhline(np.nan, color="tab:red", lw=1, ls=":")
        self.l_gk, = ax.plot([], [], color="tab:green", lw=1.8, ls="--")
        self.txt_mean = ax.set_title("", fontsize=10, color="tab:red", loc="left")
        ax.set_xlim(0, T_WINDOW / (2 * np.pi))
        ax.set_ylim(-1.15, 1.15)
        ax.axhline(0, color="0.8", lw=0.8)
        for n in range(1, 6):
            ax.axvline(n, color="0.85", lw=0.8, ls=":")
        ax.set_xlabel(r"$\Omega_s t/2\pi$  (gyro-periods)")
        ax.set_ylabel(r"$\cos(k_\perp\rho_s\sin\Omega_s t-\omega t)$")
        ax.legend(loc="lower right", fontsize=8, ncol=2, frameon=False,
                  bbox_to_anchor=(1.0, 1.0))

        # (c) the comb
        ax = self.ax_c
        ax.set_xlabel(r"frequency seen by the particle, $(\omega-m\Omega_s)/\Omega_s$")
        ax.set_ylabel(r"$|J_m(k_\perp\rho_s)|$")
        self.t = 0.0
        self.set_params(self.krho, self.omega)

    # ------------------------------------------------------------------
    def set_params(self, krho, omega):
        self.krho, self.omega = krho, omega
        ax = self.ax_c
        ax.clear()
        m = np.arange(-M_MAX, M_MAX + 1)
        f = omega - m
        a = np.abs(jv(m, krho))
        if omega < GK_OMEGA:
            # gyrokinetic limit: the m != 0 lines average out over a gyro-period
            ax.vlines(f[m != 0], 0, a[m != 0], color="0.75", lw=2)
            ax.vlines(f[m == 0], 0, a[m == 0], color="tab:green", lw=3)
            ax.text(0.15, 1.05, r"$\omega\ll\Omega_s$: only $m=0$ survives" "\n"
                    r"the gyro-average, $J_0(k_\perp\rho_s)=%.2f$" % jv(0, krho),
                    color="tab:green", fontsize=8, va="top")
        else:
            res = np.abs(f) < 0.05
            ax.vlines(f[~res], 0, a[~res], color="tab:blue", lw=2)
            ax.vlines(f[res], 0, a[res], color="tab:red", lw=3)
            ax.axvline(0, color="tab:red", ls="--", lw=1)
            ax.text(0.1, 1.05, "static field\n(resonance)", color="tab:red", fontsize=8, va="top")
        for fi, ai, mi in zip(f, a, m):
            if ai > 0.04 and abs(fi) < 6.5:
                ax.text(fi, ai + 0.03, r"$%d$" % mi, ha="center", fontsize=8)
        ax.set_xlim(-6.5, 6.5)
        ax.set_ylim(0, 1.15)
        ax.set_xlabel(r"frequency seen by the particle, $(\omega-m\Omega_s)/\Omega_s$")
        ax.set_ylabel(r"$|J_m(k_\perp\rho_s)|$")
        ax.set_title(r"comb of harmonics (numbers: $m$)", fontsize=10)
        lam = 2 * np.pi / krho if krho > 0 else np.inf
        vph = omega / krho if krho > 0 else np.inf
        self.title_w.set_text(
            r"$k_\perp\rho_s=%.2f$  ($\lambda_\perp=%.2f\,\rho_s$),   $\omega=%.2f\,\Omega_s$,"
            r"   $v_{ph}=\omega/k_\perp=%.2f\,\rho_s\Omega_s$" % (krho, lam, omega, vph))
        self.reset_time()

    def reset_time(self):
        self.t = 0.0
        self.draw()

    def step(self):
        self.t += DT
        if self.t > T_WINDOW:
            self.t = 0.0
        self.draw()

    def draw(self):
        k, w, t = self.krho, self.omega, self.t
        X = self.xg[None, :]
        Y = np.linspace(-Y_HALF, Y_HALF, self.im.get_array().shape[0])[:, None]
        self.im.set_data(np.cos(k * X - w * t) + 0 * Y)
        th_tr = np.linspace(max(0.0, t - 1.5), t, 40)
        self.trail.set_data(np.sin(th_tr), np.cos(th_tr))
        self.dot.set_data([np.sin(t)], [np.cos(t)])

        ts = np.linspace(0, t, max(2, int(t / 0.02)))
        P = ts / (2 * np.pi)
        self.l_seen.set_data(P, np.cos(k * np.sin(ts) - w * ts))
        if self.show_frozen:
            self.l_frozen.set_data(P, np.cos(k * np.sin(ts)))
        else:
            self.l_frozen.set_data([], [])
        n = np.arange(0, int(t / (2 * np.pi)) + 1)
        tn = 2 * np.pi * n
        self.l_marks.set_data(n, np.cos(-w * tn))
        # running time average: tends to J_m(k rho) if omega = m Omega, else to 0
        E = np.cos(k * np.sin(ts) - w * ts)
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (E[1:] + E[:-1]) * np.diff(ts))])
        mean = np.where(ts > 0, cum / np.maximum(ts, 1e-12), E[0])
        sel = ts > 0.5
        self.l_mean.set_data(P[sel], mean[sel])
        self.l_gk.set_data([], [])
        m = int(round(w))
        if w < GK_OMEGA:
            # gyrokinetic limit: average over the last gyro-period vs J_0 cos(omega t)
            T = 2 * np.pi
            sel = ts >= T
            gyro = (cum[sel] - np.interp(ts[sel] - T, ts, cum)) / T
            self.l_mean.set_data(P[sel], gyro)
            self.l_gk.set_data(P[sel], jv(0, k) * np.cos(w * (ts[sel] - T / 2)))
            self.l_jm.set_ydata([np.nan, np.nan])
            self.txt_mean.set_text(r"$\langle E\rangle_{gyro}\approx J_0\cos\omega t$")
        elif abs(w - m) < 0.02:
            jm = jv(m, k)
            self.l_jm.set_ydata([jm, jm])
            self.txt_mean.set_text(r"$\omega=%d\,\Omega_s$: $\langle E\rangle_t\to J_{%d}(k_\perp\rho_s)=%.2f$"
                                   % (m, m, jm))
        else:
            self.l_jm.set_ydata([np.nan, np.nan])
            self.txt_mean.set_text(r"$\omega\neq m\Omega_s$: $\langle E\rangle_t\to0$")


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------
def run_gui():
    import tkinter as tk
    from tkinter import ttk
    matplotlib.use("TkAgg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    root = tk.Tk()
    root.title("What does a gyrating particle see? (FLR)")
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    root.geometry("%dx%d" % (min(1500, int(sw * 0.95)), min(850, int(sh * 0.85))))

    fig = Figure(figsize=(12, 6.5))
    ff = FLRFigure(fig)
    canvas = FigureCanvasTkAgg(fig, master=root)
    canvas.get_tk_widget().pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    ctrl = ttk.Frame(root, padding=8)
    ctrl.pack(side=tk.RIGHT, fill=tk.Y)
    state = {"playing": False, "speed": 1}
    vars_ = {}

    def apply():
        ff.set_params(vars_["krho"].get(), vars_["omega"].get())
        canvas.draw_idle()

    def add_scale(key, label, lo, hi, fmt):
        ttk.Label(ctrl, text=label).pack(anchor="w", pady=(8, 0))
        v = tk.DoubleVar(value=DEFAULTS[key])
        lab = ttk.Label(ctrl, text=fmt % v.get())
        s = ttk.Scale(ctrl, from_=lo, to=hi, variable=v, orient=tk.HORIZONTAL, length=230,
                      command=lambda _x: lab.config(text=fmt % v.get()))
        s.pack(fill=tk.X)
        lab.pack(anchor="e")
        s.bind("<ButtonRelease-1>", lambda _e: apply())
        vars_[key] = v

    ttk.Label(ctrl, text="Wave", font=("TkDefaultFont", 11, "bold")).pack(anchor="w")
    add_scale("krho", "k_⊥ ρ_s  (FLR parameter)", 0.0, 6.0, "%.2f")
    add_scale("omega", "ω / Ω_s", 0.0, 3.0, "%.2f")

    ttk.Label(ctrl, text="Presets", font=("TkDefaultFont", 11, "bold")).pack(anchor="w", pady=(10, 0))

    def preset(k, w):
        vars_["krho"].set(k)
        vars_["omega"].set(w)
        apply()

    for txt, k, w in [("Cold limit: k⊥ρ = 0.05, ω = Ω", 0.05, 1.0),
                      ("Resonance m = 1: k⊥ρ = 2, ω = Ω", 2.0, 1.0),
                      ("Resonance m = 2: k⊥ρ = 2, ω = 2Ω", 2.0, 2.0),
                      ("No resonance: k⊥ρ = 2, ω = 1.3Ω", 2.0, 1.3),
                      ("Frozen wave: k⊥ρ = 2, ω = 0", 2.0, 0.0),
                      ("J₁ = 0: k⊥ρ = 3.83, ω = Ω", 3.8317, 1.0),
                      ("Gyrokinetics: k⊥ρ = 2, ω = 0.05Ω", 2.0, 0.05)]:
        ttk.Button(ctrl, text=txt, command=lambda k=k, w=w: preset(k, w)).pack(fill=tk.X, pady=1)

    frozen = tk.BooleanVar(value=True)

    def on_frozen():
        ff.show_frozen = frozen.get()
        ff.draw()
        canvas.draw_idle()

    ttk.Checkbutton(ctrl, text="Show frozen wave (ω = 0) in (b)", variable=frozen,
                    command=on_frozen).pack(anchor="w", pady=(10, 0))

    ttk.Label(ctrl, text="Animation", font=("TkDefaultFont", 11, "bold")).pack(anchor="w", pady=(10, 0))
    speed = tk.IntVar(value=1)
    ttk.Label(ctrl, text="Speed (steps per frame)").pack(anchor="w")
    ttk.Scale(ctrl, from_=1, to=6, variable=speed, orient=tk.HORIZONTAL,
              length=230).pack(fill=tk.X)

    def tick():
        if not state["playing"]:
            return
        for _ in range(max(1, int(round(speed.get())))):
            ff.t += DT
            if ff.t > T_WINDOW:
                ff.t = 0.0
        ff.draw()
        canvas.draw_idle()
        root.after(30, tick)

    def toggle():
        state["playing"] = not state["playing"]
        play_btn.config(text="❚❚  Pause" if state["playing"] else "▶  Play")
        if state["playing"]:
            tick()

    play_btn = ttk.Button(ctrl, text="▶  Play", command=toggle)
    play_btn.pack(fill=tk.X, pady=(6, 2))

    def restart():
        ff.reset_time()
        canvas.draw_idle()

    ttk.Button(ctrl, text="Restart time", command=restart).pack(fill=tk.X, pady=2)

    ttk.Separator(ctrl).pack(fill=tk.X, pady=8)
    ttk.Label(ctrl, wraplength=230, justify="left", foreground="#595959", text=(
        "(a) Wave field E = cos(k⊥x − ωt) (red > 0, blue < 0) and the "
        "particle on its orbit. The red point marks a fixed point of the orbit.\n\n"
        "(b) Field seen by the particle and its time average (thick red). "
        "Resonance needs a static part: average → J_m(k⊥ρ) for ω = mΩ. "
        "Red dots (same orbit point) line up for any ω = mΩ, even in the "
        "cold limit, where the average still vanishes.\n\n"
        "(c) Comb: amplitude J_m(k⊥ρ) of each frequency ω − mΩ seen by the "
        "particle. Cold limit: only m = 0.\n\n"
        "ω ≪ Ω (gyrokinetics): (b) shows the average over one gyro-period, "
        "≈ J₀(k⊥ρ) cos ωt; only m = 0 survives.")).pack(anchor="w")

    root.protocol("WM_DELETE_WINDOW", root.quit)
    apply()
    root.mainloop()
    root.destroy()


def save_snapshot(path="flr_particle_sees_snapshot.png"):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(12, 6.5))
    ff = FLRFigure(fig)
    ff.t = 3.3 * 2 * np.pi
    ff.draw()
    fig.savefig(path, dpi=100)
    print("saved", path)


if __name__ == "__main__":
    if "--save" in sys.argv:
        save_snapshot()
    else:
        run_gui()
