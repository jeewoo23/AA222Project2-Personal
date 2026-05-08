#
# File: project2.py
#

## top-level submission file

'''
Note: Do not import any other modules here.
        To import from another file xyz.py here, type
        import project2_py.xyz
        However, do not import any modules except numpy in those files.
        It's ok to import modules only in files that are
        not imported here (e.g. for your plotting code).
'''
import numpy as np


# ─── Finite Difference ─────────────────────────────────────────────────────────

def _constraint_jacobian(c, x, c_x, h=1e-5):
    """
    Forward finite-difference Jacobian of c at x.

    c_x: pre-computed c(x) — caller provides to avoid a redundant eval.
    Returns J of shape (cdim, dim). Costs dim c-evals.
    """
    dim = len(x)
    c_x = np.asarray(c_x).ravel()
    J = np.zeros((len(c_x), dim))
    for j in range(dim):
        e = np.zeros(dim)
        e[j] = h
        J[:, j] = (np.asarray(c(x + e)).ravel() - c_x) / h
    return J


# ─── Line Search ───────────────────────────────────────────────────────────────

def _backtrack(obj, x, p, f_x, slope, count, n,
               alpha0=1.0, beta=0.5, c1=1e-4):
    """
    Armijo backtracking line search.

    Halves alpha up to 30 times until the sufficient-decrease condition is met
    or the budget runs out.  Returns (alpha, f(x + alpha*p)).
    """
    alpha = alpha0
    f_new = f_x
    for _ in range(30):
        if count() >= n:
            break
        f_new = obj(x + alpha * p)
        if f_new <= f_x + c1 * alpha * slope:
            break
        alpha *= beta
    return alpha, f_new


# ─── BFGS ──────────────────────────────────────────────────────────────────────

def _bfgs(obj, grad_fn, x0, count, n, max_iter=1000, _x_hist=None):
    """
    BFGS with Armijo backtracking line search.

    obj:      x → scalar   (tracks evals via count internally)
    grad_fn:  x → vector   (tracks evals via count internally)
    x0:       starting point (copied, not mutated)
    count:    () → int      (total evals used so far across f, g, c)
    n:        total eval budget
    max_iter: hard iteration cap (budget cap usually triggers first)

    Returns x_best: the point with the lowest obj value seen during the run.
    """
    x = x0.copy()
    dim = len(x)
    H = np.eye(dim)   # inverse Hessian approximation (starts as identity)

    if count() >= n:
        return x.copy()

    g_x = grad_fn(x)

    if count() >= n:
        return x.copy()

    f_x = obj(x)
    x_best, f_best = x.copy(), f_x

    for _ in range(max_iter):
        if count() >= n:
            break

        # Convergence check — already at a stationary point
        g_norm = np.linalg.norm(g_x)
        if g_norm < 1e-8:
            break

        # Compute search direction
        p = -H @ g_x
        slope = float(g_x @ p)

        # If p is not a descent direction (can happen when H drifts), reset H
        if slope >= 0.0:
            H = np.eye(dim)
            p = -g_x
            slope = float(g_x @ p)

        alpha, f_new = _backtrack(obj, x, p, f_x, slope, count, n)

        x_new = x + alpha * p

        if _x_hist is not None:
            _x_hist.append(x_new.copy())

        if f_new < f_best:
            f_best, x_best = f_new, x_new.copy()

        if count() >= n:
            break

        g_new = grad_fn(x_new)

        # BFGS inverse Hessian update (Nocedal & Wright eq. 7.17)
        s = x_new - x       # step
        y = g_new - g_x     # gradient difference
        sy = float(s @ y)

        # Only update if the curvature condition s^T y > 0 holds
        if sy > 1e-10:
            rho_k = 1.0 / sy
            I_d = np.eye(dim)
            A = I_d - rho_k * np.outer(s, y)
            H = A @ H @ A.T + rho_k * np.outer(s, s)
        else:
            # Curvature condition failed — skip update and keep current H
            # (common near constraints; resetting to I_d loses curvature info)
            pass

        x, g_x, f_x = x_new, g_new, f_new

    return x_best


# ─── Interior Point (Log Barrier) ─────────────────────────────────────────────

def _phase1(c, x0, count, n):
    """
    BFGS on Σ max(0, cᵢ + δ)² to find a strictly feasible starting point.
    Uses max(c + δ, 0) so the gradient is zero only when c ≤ -δ (strictly interior),
    preventing convergence to the boundary where c = 0 and the gradient vanishes.
    Uses only c-evals (no f or g calls).
    """
    delta = 1e-6

    def p1_obj(x_):
        c_val = c(x_)
        return float(np.sum(np.maximum(c_val + delta, 0.0) ** 2))

    def p1_grad(x_):
        c_val = c(x_)
        J = _constraint_jacobian(c, x_, c_val)
        phi = np.maximum(c_val + delta, 0.0)
        return 2.0 * J.T @ phi

    return _bfgs(p1_obj, p1_grad, x0, count, n)


def _interior_point(f, g, c, x0, n, count, mu0=1.0, mu_scale=0.1, n_outer=12,
                    _hist=None, _conv_hist=None, _bfgs_hist=None):
    """
    Log barrier interior point method for inequality constraints c(x) <= 0.

    B(x, μ) = f(x) − μ · Σᵢ log(−cᵢ(x))

    Shrinks μ each outer iteration so the solution slides along the central path
    toward the true constrained optimum.  Phase I is run first if x0 is
    infeasible; falls back to ALM if Phase I cannot find a feasible point.
    """
    x = x0.copy()
    dim = len(x)

    # safe_margin: max evals that can spill past inner_n + post-BFGS overhead
    # barrier_grad costs g(2) + c(1) + Jacobian(dim) = 3+dim; post: c(1)+f(1) = 2
    safe_margin = 5 + dim

    # Phase I ─ find strictly feasible starting point
    c_x = c(x)
    if np.any(c_x >= 0.0):
        phase1_budget = 250 if np.isinf(n) else min(int(n) // 8, 250)
        # Leave enough room for the barrier method after Phase I
        phase1_n = min(count() + phase1_budget,
                       n - safe_margin - n_outer * safe_margin)
        if np.isfinite(phase1_n) and phase1_n > count():
            x = _phase1(c, x, count, phase1_n)
        c_x = c(x)

    # Fall back to ALM if Phase I failed
    if np.any(c_x >= 0.0):
        return _augmented_lagrangian(f, g, c, x0, n, count)

    usable = n - count() - n_outer * safe_margin
    budget_per_outer = 10**7 if np.isinf(usable) else max(1, int(usable) // n_outer)

    mu = mu0
    x_best = x.copy()
    f_best = np.inf

    for _ in range(n_outer):
        if count() >= n:
            break

        mu_k = float(mu)
        if mu_k < 1e-8:
            break

        def barrier_obj(x_):
            c_val = c(x_)
            if np.any(c_val >= 0.0):
                return 1e20
            return f(x_) - mu_k * np.sum(np.log(-c_val))

        def barrier_grad(x_):
            g_val = g(x_)
            c_val = c(x_)
            if np.any(c_val >= 0.0):
                return g_val
            J = _constraint_jacobian(c, x_, c_val)
            return g_val - mu_k * J.T @ (1.0 / c_val)

        inner_n = min(count() + budget_per_outer, n - safe_margin)
        if inner_n <= count():
            break

        x_new = _bfgs(barrier_obj, barrier_grad, x, count, inner_n, _x_hist=_bfgs_hist)

        # Accept x_new only if still in the interior
        if count() < n:
            c_new = c(x_new)
            if np.all(c_new < 0.0):
                x = x_new
                if _hist is not None:
                    _hist.append(x.copy())
                c_viol = float(np.max(np.maximum(c_new, 0.0)))
                if _conv_hist is not None:
                    _conv_hist.append((x.copy(), c_viol))
                if count() < n:
                    f_new = f(x)
                    if f_new < f_best:
                        f_best = f_new
                        x_best = x.copy()

        mu *= mu_scale

    if f_best < np.inf:
        return x_best
    # Nothing improved — return the Phase I solution if it's feasible
    if np.all(c(x) <= 0.0):
        return x
    return x0.copy()


# ─── Augmented Lagrangian Method ───────────────────────────────────────────────

def _augmented_lagrangian(f, g, c, x0, n, count,
                          n_outer=None, rho0=1.0, rho_scale=2.0,
                          _hist=None, _conv_hist=None, _bfgs_hist=None):
    """
    Augmented Lagrangian Method (PHR formulation) for inequality constraints c(x) <= 0.

    Solves a sequence of unconstrained problems:
        L(x, λ, ρ) = f(x) + (1/2ρ) · Σᵢ [ max(0, λᵢ + ρ·cᵢ(x))² - λᵢ² ]

    After each inner BFGS solve:
        λᵢ ← max(0, λᵢ + ρ·cᵢ(x))   (multiplier update)
        ρ  ← min(ρ · γ, ρ_max)        (tighten penalty)

    Budget safety: inner_n = n - safe_margin guarantees that even if the last
    grad_fn call inside BFGS spills past inner_n, it cannot breach the global n.

    Proof: after BFGS, count ≤ inner_n + (2+1+dim) = (n - safe_margin) + (3+dim).
    With safe_margin = 5+dim: count ≤ n-2.  Post-BFGS c(x)+f(x) adds 2 → count ≤ n.
    """
    x = x0.copy()
    dim = len(x)

    if n_outer is None:
        n_outer = 10 if n <= 5000 else 15

    c_x = c(x)
    lam = np.zeros(len(c_x))
    rho = rho0
    rho_max = 1e6

    # safe_margin = max evals that can spill past inner_n + post-BFGS overhead
    # = grad_fn cost (2+1+dim) + c(x)+f(x) (2) = 5+dim
    safe_margin = 5 + dim

    # Distribute usable budget evenly; each outer iter gets budget_per_outer evals
    # before safe_margin is consumed.
    usable = n - count() - n_outer * safe_margin
    budget_per_outer = 10**7 if np.isinf(usable) else max(1, int(usable) // n_outer)

    x_best = x0.copy()
    f_best = np.inf
    x_least_infeasible = x0.copy()
    viol_least = np.inf
    consecutive_feasible = 0

    for _ in range(n_outer):
        if count() >= n:
            break

        # inner_n is capped at n-safe_margin so grad_fn overshoot can't breach n
        inner_n = min(count() + budget_per_outer, n - safe_margin)
        if inner_n <= count():
            break

        # Freeze multipliers/penalty for this outer iteration's closures.
        # Explicit copies are required: Python closures capture by name, so without
        # copying all iterations would see the final lam/rho after the loop ends.
        lam_k = lam.copy()
        rho_k = float(rho)

        def alm_obj(x_):
            f_val = f(x_)
            c_val = c(x_)
            # PHR penalty: (1/2ρ) · Σ [ max(0, λ + ρc)² - λ² ]
            penalty = np.sum(
                np.maximum(lam_k + rho_k * c_val, 0.0) ** 2 - lam_k ** 2
            ) / (2.0 * rho_k)
            return f_val + penalty

        def alm_grad(x_):
            g_val = g(x_)
            c_val = c(x_)
            J = _constraint_jacobian(c, x_, c_val)        # (cdim, dim)
            phi = np.maximum(lam_k + rho_k * c_val, 0.0)  # active multipliers
            return g_val + J.T @ phi

        x = _bfgs(alm_obj, alm_grad, x, count, inner_n, _x_hist=_bfgs_hist)
        if _hist is not None:
            _hist.append(x.copy())

        if count() >= n:
            break

        c_x = c(x)
        viol = float(np.max(np.maximum(c_x, 0.0)))
        if _conv_hist is not None:
            _conv_hist.append((x.copy(), viol))

        if viol == 0.0:
            consecutive_feasible += 1
            # Strictly feasible per autograder definition (np.all(c(x) <= 0))
            if count() < n:
                f_x = f(x)
                if f_x < f_best:
                    f_best = f_x
                    x_best = x.copy()
            if consecutive_feasible >= 3:
                break
        else:
            consecutive_feasible = 0
            if viol < viol_least:
                viol_least = viol
                x_least_infeasible = x.copy()

        lam = np.maximum(lam + rho * c_x, 0.0)
        rho = min(rho * rho_scale, rho_max)

    if f_best < np.inf:
        return x_best
    return x_least_infeasible  # fallback: least constraint violation seen


def optimize(f, g, c, x0, n, count, prob):
    """
    Args:
        f (function): Function to be optimized
        g (function): Gradient function for `f`
        c (function): Function evaluating constraints
        x0 (np.array): Initial position to start from
        n (int): Number of evaluations allowed. Remember `f` and `c` cost 1 and `g` costs 2
        count (function): takes no arguments are reutrns current count
        prob (str): Name of the problem. So you can use a different strategy
                 for each problem. `prob` can be `simple1`,`simple2`,`simple3`,
                 `secret1` or `secret2`
    Returns:
        x_best (np.array): best selection of variables found
    """
    _c_raw = c
    def c(x_):
        return np.asarray(_c_raw(x_)).ravel()

    if prob == "simple1":
        # 2D, smooth — default settings work well
        return _augmented_lagrangian(f, g, c, x0, n, count,
                                     n_outer=10, rho0=1.0, rho_scale=2.0)
    elif prob == "simple2":
        return _augmented_lagrangian(f, g, c, x0, n, count,
                                     n_outer=15, rho0=1.0, rho_scale=2.0)
    elif prob == "simple3":
        return _interior_point(f, g, c, x0, n, count,
                               mu0=1.0, mu_scale=0.1, n_outer=12)
    elif prob == "secret2":
        return _interior_point(f, g, c, x0, n, count,
                               mu0=1.0, mu_scale=0.1, n_outer=10)
    else:
        # secret1 — early exit after 3 consecutive feasible iterations
        return _augmented_lagrangian(f, g, c, x0, n, count,
                                     n_outer=10, rho0=1.0, rho_scale=2.0)
