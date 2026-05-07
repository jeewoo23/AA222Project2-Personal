"""
README plots for Project 2.
Run from project root: python -m project2_py.plots
Saves 8 PNG files to plots/ directory.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from project2_py.helpers import Simple1, Simple2
from project2_py.project2 import _augmented_lagrangian, _interior_point

os.makedirs("plots", exist_ok=True)

# ── Grid ─────────────────────────────────────────────────────────────────────

def _grid(n=350):
    x = np.linspace(-3, 3, n)
    X, Y = np.meshgrid(x, x)
    return X, Y

# ── Problem functions (vectorised for grid) ───────────────────────────────────

def _f1(X, Y):    return -X * Y + 2.0 / (3.0 * np.sqrt(3.0))
def _feas1(X, Y): return (X + Y**2 - 1 <= 0) & (-X - Y <= 0)

def _f2(X, Y):    return 100.0 * (Y - X**2)**2 + (1.0 - X)**2
def _feas2(X, Y): return ((X - 1)**3 - Y + 1 <= 0) & (X + Y - 2 <= 0)

# ── Fixed, infeasible starting points ────────────────────────────────────────
# simple1 x0 drawn from [0,2]²; need c1 = x+y²-1 > 0
S1_X0S = [np.array([1.5, 0.8]),   # c1=1.14 > 0
          np.array([0.8, 1.2]),   # c1=1.24 > 0
          np.array([1.2, 0.4])]   # c1=0.36 > 0

# simple2 starting points: ALM handles far/double-infeasible starts; IP needs start near (1,1)
# ALM: farther starts show longer BFGS paths (96, 52, 44 steps) → visible curves
S2_X0S_ALM = [np.array([2.0,  0.5]),   # c1=1.50, c2=0.50 > 0 (double infeasible)
              np.array([1.5,  0.0]),   # c1=1.13 > 0
              np.array([1.0, -1.0])]   # c1=2.00 > 0
# IP: Phase I must find feasible interior point → use starts close to boundary near (1,1)
S2_X0S_IP  = [np.array([0.8,  0.5]),   # c1=0.49 > 0
              np.array([0.7,  0.6]),   # c1=0.37 > 0
              np.array([0.6,  0.4])]   # c1=0.54 > 0
# Convergence plots: use IP starting points (closer to (1,1), converge with both rho schedules)
S2_X0S = S2_X0S_IP

COLORS = ["#ff7d7fff", "#78c2ffff", "#84ff80ff"]

ALM_S1      = dict(n_outer=10, rho0=1.0,  rho_scale=2.0)
ALM_S2      = dict(n_outer=15, rho0=100.0, rho_scale=2.0)
ALM_S2_VIZ  = dict(n_outer=15, rho0=1.0,  rho_scale=2.0)  # weaker rho for visible paths
IP_KW       = dict(mu0=1.0, mu_scale=0.1, n_outer=12)

# ── Algorithm runners ─────────────────────────────────────────────────────────

def _run_alm(ProbClass, x0, alm_kw, use_bfgs_path=False):
    """Returns (path_array, conv_hist) with no eval cap (for plotting).
    conv_hist starts with the initial point so convergence plots show the full drop."""
    p = ProbClass()
    p.nolimit()
    path, conv = [], []
    # Pre-pend initial state so convergence plots start from x0
    c0 = p.c(x0)
    conv.append((x0.copy(), float(np.max(np.maximum(c0, 0.0)))))
    _augmented_lagrangian(p.f, p.g, p.c, x0, p.n, p.count,
                          _bfgs_hist=path if use_bfgs_path else None,
                          _hist=None if use_bfgs_path else path,
                          _conv_hist=conv, **alm_kw)
    path_arr = np.array([x0] + path)
    return path_arr, conv

def _run_ip(ProbClass, x0, ip_kw, use_bfgs_path=False):
    """Returns (path_array, conv_hist) with no eval cap (for plotting).
    conv_hist starts with the initial point so convergence plots show the full drop."""
    p = ProbClass()
    p.nolimit()
    path, conv = [], []
    # Pre-pend initial state so convergence plots start from x0
    c0 = p.c(x0)
    conv.append((x0.copy(), float(np.max(np.maximum(c0, 0.0)))))
    _interior_point(p.f, p.g, p.c, x0, p.n, p.count,
                    _bfgs_hist=path if use_bfgs_path else None,
                    _hist=None if use_bfgs_path else path,
                    _conv_hist=conv, **ip_kw)
    path_arr = np.array([x0] + path)
    return path_arr, conv

# ── Contour + path plot ───────────────────────────────────────────────────────

def plot_contour_path(prob_name, ProbClass, f_fn, feas_fn,
                      runner, run_kw, x0s, alg_label, save_path,
                      use_bfgs_path=False):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    X, Y = _grid()
    Z = f_fn(X, Y)

    vlo, vhi = np.percentile(Z, 2), np.percentile(Z, 92)
    cf = ax.contourf(X, Y, np.clip(Z, vlo, vhi), levels=40,
                     cmap="jet", alpha=0.75)
    ax.contour(X, Y, np.clip(Z, vlo, vhi), levels=15,
               colors="white", linewidths=0.4, alpha=0.4)
    plt.colorbar(cf, ax=ax, label="f(x)", shrink=0.85)

    feas = feas_fn(X, Y).astype(float)
    ax.contourf(X, Y, feas, levels=[0.5, 1.5], colors=["#2ca02c"], alpha=0.18)
    ax.contour(X, Y, feas, levels=[0.5], colors=["#2ca02c"], linewidths=2.2)

    for x0, color in zip(x0s, COLORS):
        path, _ = runner(ProbClass, x0, run_kw, use_bfgs_path=use_bfgs_path)
        pts = np.clip(path, -3, 3)

        ax.plot(pts[:, 0], pts[:, 1], "-", color=color,
                linewidth=1.4, alpha=0.85, zorder=3)
        ax.plot(pts[0, 0], pts[0, 1], "s", color=color, markersize=8,
                zorder=5, label=f"IC ({x0[0]:.1f}, {x0[1]:.1f})")
        ax.plot(pts[-1, 0], pts[-1, 1], "*", color=color, markersize=13,
                zorder=5, markeredgecolor="k", markeredgewidth=0.5)

    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3)
    ax.set_xlabel("$x_1$", fontsize=12); ax.set_ylabel("$x_2$", fontsize=12)
    ax.set_title(f"{prob_name} — {alg_label}\nContour + optimization paths",
                 fontsize=11)
    ax.legend(fontsize=8, loc="upper right", framealpha=0.8)
    ax.text(-2.85, -2.75, "Feasible\nregion", color="#2ca02c",
            fontsize=8, style="italic")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved {save_path}")

# ── Convergence plot ──────────────────────────────────────────────────────────

def plot_convergence(ProbClass, runner, run_kw, x0s, alg_label,
                     metric, save_path):
    """metric: 'objective' or 'violation'"""
    ylabel = "Objective f(x)" if metric == "objective" else "Max constraint violation"
    fig, ax = plt.subplots(figsize=(6.5, 4.5))

    for x0, color in zip(x0s, COLORS):
        _, conv = runner(ProbClass, x0, run_kw, use_bfgs_path=False)
        if not conv:
            continue
        xs_arr = np.array([pt for pt, _ in conv])
        viols   = np.array([v for _, v in conv])

        p_tmp = ProbClass()
        if metric == "objective":
            vals = np.array([p_tmp._wrapped_f(pt) for pt in xs_arr])
        else:
            vals = viols

        iters = np.arange(len(vals))
        ax.semilogy(iters, np.maximum(vals, 1e-12), "-o",
                    color=color, markersize=4, linewidth=1.6,
                    label=f"IC ({x0[0]:.1f}, {x0[1]:.1f})")

    ax.set_xlabel("Outer iteration", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(f"Simple 2 — {alg_label}\n{ylabel} vs iteration",
                 fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved {save_path}")

# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Generating contour + path plots...")

    plot_contour_path("Simple 1", Simple1, _f1, _feas1,
                      _run_alm, ALM_S1, S1_X0S, "ALM",
                      "plots/simple1_alm_path.png")

    plot_contour_path("Simple 1", Simple1, _f1, _feas1,
                      _run_ip,  IP_KW,  S1_X0S, "Interior Point",
                      "plots/simple1_ip_path.png")

    plot_contour_path("Simple 2", Simple2, _f2, _feas2,
                      _run_alm, ALM_S2_VIZ, S2_X0S_ALM, "ALM",
                      "plots/simple2_alm_path.png", use_bfgs_path=True)

    plot_contour_path("Simple 2", Simple2, _f2, _feas2,
                      _run_ip,  IP_KW,  S2_X0S_IP, "Interior Point",
                      "plots/simple2_ip_path.png", use_bfgs_path=True)

    print("\nGenerating Simple 2 convergence plots...")

    for metric in ("objective", "violation"):
        plot_convergence(Simple2, _run_alm, ALM_S2, S2_X0S, "ALM",
                         metric, f"plots/simple2_alm_{metric}.png")

        plot_convergence(Simple2, _run_ip, IP_KW, S2_X0S, "Interior Point",
                         metric, f"plots/simple2_ip_{metric}.png")

    print("\nDone. All plots saved to plots/")
