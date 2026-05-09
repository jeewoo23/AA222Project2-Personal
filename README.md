# Project 2 — Constrained Optimization

## Algorithm Overview

Two algorithms are implemented: **Augmented Lagrangian Method (ALM)** and **Interior Point (Log Barrier)**. Both use **BFGS with Armijo backtracking** as the inner unconstrained solver.

### BFGS with Armijo Backtracking (Inner Solver)

BFGS maintains an approximation of the inverse Hessian and computes descent directions from it. The inverse Hessian is updated each iteration using the rank-2 formula. If the curvature condition fails, the update is skipped. Step lengths are chosen by Armijo backtracking, halving the step size until sufficient decrease is achieved. Constraint gradients are computed by forward finite differences, costing `dim` additional constraint evaluations per gradient call.

### Augmented Lagrangian Method (ALM)

ALM solves a sequence of unconstrained subproblems. After each inner BFGS solve, the Lagrange multipliers are updated and the penalty parameter is tightened. Starting from infeasible points is handled naturally — the penalty term drives iterates toward the feasible region without a separate initialization phase.

### Interior Point (Log Barrier)

The log barrier method minimizes a sequence of barrier subproblems, shrinking the barrier parameter each outer iteration so the solution slides along the central path toward the constrained optimum. Since strict feasibility is required, a **Phase I** procedure runs first: BFGS minimizes total constraint violation to find a strictly feasible starting point. If Phase I fails, the method falls back to ALM.

---

## Per-Problem Description

### simple1
**Problem:** 2D, bilinear objective, two inequality constraints, budget n = 2000.

**Algorithm:** Augmented Lagrangian Method  
**Hyperparameters:** `n_outer=10`, `rho0=1.0`, `rho_scale=2.0`

The penalty starts weak and doubles each outer iteration. With 10 outer iterations the eval budget is split evenly (~190 evals/iteration), which is enough for BFGS to converge each subproblem. The weak initial penalty lets BFGS follow the objective gradient toward the feasible region rather than being dominated by the penalty from the start.

**Pro:** Handles infeasible starting points naturally — no initialization phase required.  
**Con:** Convergence to the true optimum depends on the penalty schedule; a poor choice can make the inner subproblem ill-conditioned.

---

### simple2
**Problem:** 2D, Rosenbrock objective, two inequality constraints, budget n = 2000.

**Algorithm:** Two-phase — unconstrained BFGS warm start + Interior Point (Log Barrier)  
**Hyperparameters:** `bfgs_budget=800`, then `mu0=1.0`, `mu_scale=0.1`, `n_outer=12`

The constrained optimum (1, 1) is also the unconstrained Rosenbrock minimum, so unconstrained BFGS naturally converges toward it. The first phase (800 evals, ~267 BFGS steps) drives x close to (1, 1) along the banana. Phase I in the interior point step then finds a strictly feasible starting point near (1, 1) — rather than at an arbitrary remote feasible point — and the log barrier refines the solution to the corner where both constraints are active. Using ALM alone either stalls at the wrong feasible boundary (with high `rho0`) or produces infeasible solutions (with low `rho0`), because the Rosenbrock banana approaches (1, 1) from the infeasible side.

**Pro:** BFGS drives x toward the constrained optimum without any penalty; IP provides the final feasibility guarantee from a warm start near (1, 1).  
**Con:** Budget is split between the two phases; if BFGS does not converge close enough to (1, 1) in 800 evals, Phase I may find a feasible starting point farther away and IP must do more work in the remaining budget.

---

### simple3
**Problem:** 3D, linear objective, single unit-ball constraint, budget n = 2000.

**Algorithm:** Interior Point (Log Barrier)  
**Hyperparameters:** `mu0=1.0`, `mu_scale=0.1`, `n_outer=12`

ALM struggled to consistently enforce the curved unit-ball constraint. The log barrier keeps iterates strictly inside the ball at all times and slides smoothly to the boundary as the barrier parameter shrinks by a factor of 10 each iteration.

**Pro:** Strict feasibility is guaranteed at every iterate; the barrier naturally keeps the solution inside the ball.  
**Con:** Requires Phase I to find a strictly feasible starting point, costing additional evaluations. Falls back to ALM if Phase I fails.

---

### secret1
**Problem:** 10D, 40 inequality constraints, budget n = 20000.

**Algorithm:** Augmented Lagrangian Method  
**Hyperparameters:** `n_outer=15`, `rho0=1.0`, `rho_scale=2.0`

With 40 constraints, many are likely inactive at the optimum. ALM handles this gracefully — inactive constraints contribute zero penalty and zero gradient automatically. Interior Point would require all 40 constraints to be strictly satisfied simultaneously, making Phase I expensive and unreliable in 10D.

**Pro:** Scales well with many constraints — inactive constraints are ignored automatically.  
**Con:** With 40 constraints and 10 dimensions, the Jacobian costs 10 constraint evaluations per gradient call, consuming budget quickly.

---

### secret2
**Problem:** 18D, 12 inequality constraints, budget n = 20000.

**Algorithm:** Interior Point (Log Barrier)  
**Hyperparameters:** `mu0=1.0`, `mu_scale=0.1`, `n_outer=15`

With few constraints relative to the dimension, the feasible region is large and Phase I can reliably find a strictly feasible starting point. The log barrier provides a smooth, well-conditioned optimization trajectory through the interior.

**Pro:** The central path in 18D is smooth and well-conditioned for BFGS.  
**Con:** The 18D Jacobian costs 18 constraint evaluations per gradient call, and Phase I may fail near infeasible regions, requiring an ALM fallback.

---

### secret1
**Problem:** 10D, 40 inequality constraints, budget n = 20000.

**Algorithm:** Augmented Lagrangian Method  
**Hyperparameters:** `n_outer=10`, `rho0=1.0`, `rho_scale=2.0`

With 40 constraints, most are likely inactive at the optimum. ALM handles this gracefully — inactive constraints contribute zero penalty and zero gradient automatically via the `max(0, λ + ρc)` term. Interior Point would require all 40 constraints to be strictly satisfied simultaneously, making Phase I expensive and unreliable in 10D. Early exit after 3 consecutive feasible outer iterations avoids wasting budget once convergence is detected.

**Pro:** Scales well with many constraints — inactive constraints are ignored automatically without extra computation.  
**Con:** With 40 constraints and 10 dimensions, the Jacobian costs 10 constraint evaluations per gradient call, consuming budget quickly.

---

### secret2
**Problem:** 18D, 12 inequality constraints, budget n = 20000.

**Algorithm:** Interior Point (Log Barrier)  
**Hyperparameters:** `mu0=1.0`, `mu_scale=0.1`, `n_outer=10`

With few constraints relative to dimension, the feasible region is large and Phase I can reliably find a strictly feasible starting point. The log barrier provides a smooth, well-conditioned optimization trajectory through the interior as the barrier parameter shrinks by 10× each outer iteration.

**Pro:** The central path in 18D is smooth and well-conditioned for BFGS; few constraints mean Phase I succeeds quickly.  
**Con:** The 18D Jacobian costs 18 constraint evaluations per gradient call; Phase I may fail near infeasible regions, requiring an ALM fallback.

---

## Algorithm Comparison

### Contour Plots with Optimization Paths

The following plots show the feasible region (green shading) overlaid on a contour plot of f(x). Squares mark starting points; stars mark the final solution. The optimizer aims for the darkest blue region (minimum of f) while staying within the feasible region.

**Simple 1 — ALM**

![Simple 1 ALM Path](plots/simple1_alm_path.png)

**Simple 1 — Interior Point**

![Simple 1 IP Path](plots/simple1_ip_path.png)

Both algorithms converge to the tip of the leaf-shaped feasible region — the point on the boundary closest to the unconstrained minimum. All three starting points converge to the same optimum.

**Simple 2 — ALM**

![Simple 2 ALM Path](plots/simple2_alm_path.png)

**Simple 2 — Interior Point**

![Simple 2 IP Path](plots/simple2_ip_path.png)

ALM paths start from more distant infeasible points, demonstrating robustness to initialization. IP paths start closer to the boundary since Phase I must first find a strictly feasible interior point. All paths converge to (1, 1).

---

### Convergence Plots (Simple 2)

**ALM — Objective vs Iteration**

![Simple 2 ALM Objective](plots/simple2_alm_objective.png)

**ALM — Max Constraint Violation vs Iteration**

![Simple 2 ALM Violation](plots/simple2_alm_violation.png)

ALM drives both the objective and constraint violation to near zero within the first outer iteration, reflecting its strength on well-conditioned problems with a strong enough initial penalty.

**Interior Point — Objective vs Iteration**

![Simple 2 IP Objective](plots/simple2_ip_objective.png)

**Interior Point — Max Constraint Violation vs Iteration**

![Simple 2 IP Violation](plots/simple2_ip_violation.png)

Interior Point shows the characteristic central-path convergence: the objective decreases by roughly one decade per outer iteration as the barrier parameter shrinks by a factor of 10. Constraint violation stays at zero throughout, confirming the barrier method never leaves the feasible interior.

---

## Code

```python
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
    x = x0.copy()
    dim = len(x)
    H = np.eye(dim)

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

        g_norm = np.linalg.norm(g_x)
        if g_norm < 1e-8:
            break

        p = -H @ g_x
        slope = float(g_x @ p)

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

        s = x_new - x
        y = g_new - g_x
        sy = float(s @ y)

        if sy > 1e-10:
            rho_k = 1.0 / sy
            I_d = np.eye(dim)
            A = I_d - rho_k * np.outer(s, y)
            H = A @ H @ A.T + rho_k * np.outer(s, s)

        x, g_x, f_x = x_new, g_new, f_new

    return x_best


# ─── Interior Point (Log Barrier) ─────────────────────────────────────────────

def _phase1(c, x0, count, n):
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
    x = x0.copy()
    dim = len(x)

    safe_margin = 5 + dim

    c_x = c(x)
    if np.any(c_x >= 0.0):
        phase1_budget = 250 if np.isinf(n) else min(int(n) // 8, 250)
        phase1_n = min(count() + phase1_budget,
                       n - safe_margin - n_outer * safe_margin)
        if np.isfinite(phase1_n) and phase1_n > count():
            x = _phase1(c, x, count, phase1_n)
        c_x = c(x)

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
    if np.all(c(x) <= 0.0):
        return x
    return x0.copy()


# ─── Augmented Lagrangian Method ───────────────────────────────────────────────

def _augmented_lagrangian(f, g, c, x0, n, count,
                          n_outer=None, rho0=1.0, rho_scale=2.0,
                          _hist=None, _conv_hist=None, _bfgs_hist=None):
    x = x0.copy()
    dim = len(x)

    if n_outer is None:
        n_outer = 10 if n <= 5000 else 15

    c_x = c(x)
    lam = np.zeros(len(c_x))
    rho = rho0
    rho_max = 1e6

    safe_margin = 5 + dim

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

        inner_n = min(count() + budget_per_outer, n - safe_margin)
        if inner_n <= count():
            break

        lam_k = lam.copy()
        rho_k = float(rho)

        def alm_obj(x_):
            f_val = f(x_)
            c_val = c(x_)
            penalty = np.sum(
                np.maximum(lam_k + rho_k * c_val, 0.0) ** 2 - lam_k ** 2
            ) / (2.0 * rho_k)
            return f_val + penalty

        def alm_grad(x_):
            g_val = g(x_)
            c_val = c(x_)
            J = _constraint_jacobian(c, x_, c_val)
            phi = np.maximum(lam_k + rho_k * c_val, 0.0)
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
    return x_least_infeasible


def optimize(f, g, c, x0, n, count, prob):
    _c_raw = c
    def c(x_):
        return np.asarray(_c_raw(x_)).ravel()

    if prob == "simple1":
        return _augmented_lagrangian(f, g, c, x0, n, count,
                                     n_outer=10, rho0=1.0, rho_scale=2.0)
    elif prob == "simple2":
        # Run unconstrained BFGS to get near Rosenbrock min (1,1), then IP
        # Phase I in IP will find a feasible point near (1,1) for a warm start
        bfgs_n = min(count() + 800, n)
        x_near = _bfgs(f, g, x0, count, bfgs_n)
        return _interior_point(f, g, c, x_near, n, count,
                               mu0=1.0, mu_scale=0.1, n_outer=12)
    elif prob == "simple3":
        return _interior_point(f, g, c, x0, n, count,
                               mu0=1.0, mu_scale=0.1, n_outer=12)
    elif prob == "secret2":
        return _interior_point(f, g, c, x0, n, count,
                               mu0=1.0, mu_scale=0.1, n_outer=10)
    else:
        return _augmented_lagrangian(f, g, c, x0, n, count,
                                     n_outer=10, rho0=1.0, rho_scale=2.0)
```
