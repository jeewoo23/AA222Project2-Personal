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
    J = np.zeros((len(c_x), dim))
    for j in range(dim):
        e = np.zeros(dim)
        e[j] = h
        J[:, j] = (c(x + e) - c_x) / h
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

def _bfgs(obj, grad_fn, x0, count, n, max_iter=1000):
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
    x_best = x0

    return x_best
