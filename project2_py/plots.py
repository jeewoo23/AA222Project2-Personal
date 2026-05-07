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

# simple2 x0 drawn from [-1,1]²; need c1 = (x-1)³-y+1 > 0
S2_X0S = [np.array([0.8,  0.2]),   # c1=0.79 > 0
          np.array([0.5, -0.5]),   # c1=1.38 > 0
          np.array([0.9,  0.4])]   # c1=0.60 > 0

COLORS = ["#e41a1c", "#377eb8", "#4daf4a"]

ALM_S1 = dict(n_outer=10, rho0=1.0,   rho_scale=2.0)
ALM_S2 = dict(n_outer=15, rho0=100.0, rho_scale=2.0)
IP_KW  = dict(mu0=1.0, mu_scale=0.1,  n_outer=12)

# ── Algorithm runners ─────────────────────────────────────────────────────────

def _run_alm(ProbClass, x0, alm_kw):
    """Returns (path_array, conv_hist) using the actual eval budget."""
    p = ProbClass()
    path, conv = [], []
    _augmented_lagrangian(p.f, p.g, p.c, x0, p.n, p.count,
                          _hist=path, _conv_hist=conv, **alm_kw)
    path_arr = np.array([x0] + path)
    return path_arr, conv

def _run_ip(ProbClass, x0, ip_kw):
    """Returns (path_array, conv_hist) using the actual eval budget."""
    p = ProbClass()
    path, conv = [], []
    _interior_point(p.f, p.g, p.c, x0, p.n, p.count,
                    _hist=path, _conv_hist=conv, **ip_kw)
    path_arr = np.array([x0] + path)
    return path_arr, conv

# ── Contour + path plot ───────────────────────────────────────────────────────

def plot_contour_path(prob_name, ProbClass, f_fn, feas_fn,
                      runner, run_kw, x0s, alg_label, save_path):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    X, Y = _grid()
    Z = f_fn(X, Y)

    vlo, vhi = np.percentile(Z, 2), np.percentile(Z, 92)
    cf = ax.contourf(X, Y, np.clip(Z, vlo, vhi), levels=40,
                     cmap="YlOrRd", alpha=0.75)
    ax.contour(X, Y, np.clip(Z, vlo, vhi), levels=15,
               colors="white", linewidths=0.4, alpha=0.4)
    plt.colorbar(cf, ax=ax, label="f(x)", shrink=0.85)

    feas = feas_fn(X, Y).astype(float)
    ax.contourf(X, Y, feas, levels=[0.5, 1.5], colors=["#2ca02c"], alpha=0.18)
    ax.contour(X, Y, feas, levels=[0.5], colors=["#2ca02c"], linewidths=2.2)

    for x0, color in zip(x0s, COLORS):
        path, _ = runner(ProbClass, x0, run_kw)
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
    fig, ax = plt.subplots(figsize=(6.5, 4.5))

    for x0, color in zip(x0s, COLORS):
        _, conv = runner(ProbClass, x0, run_kw)
        if not conv:
            continue
        xs_arr = np.array([pt for pt, _ in conv])
        viols   = np.array([v for _, v in conv])

        p_tmp = ProbClass()
        if metric == "objective":
            vals = np.array([p_tmp._wrapped_f(pt) for pt in xs_arr])
            ylabel = "Objective f(x)"
        else:
            vals = viols
            ylabel = "Max constraint violation"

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
                      _run_alm, ALM_S2, S2_X0S, "ALM",
                      "plots/simple2_alm_path.png")

    plot_contour_path("Simple 2", Simple2, _f2, _feas2,
                      _run_ip,  IP_KW,  S2_X0S, "Interior Point",
                      "plots/simple2_ip_path.png")

    print("\nGenerating Simple 2 convergence plots...")

    for metric in ("objective", "violation"):
        plot_convergence(Simple2, _run_alm, ALM_S2, S2_X0S, "ALM",
                         metric, f"plots/simple2_alm_{metric}.png")

        plot_convergence(Simple2, _run_ip, IP_KW, S2_X0S, "Interior Point",
                         metric, f"plots/simple2_ip_{metric}.png")

    print("\nDone. All plots saved to plots/")
