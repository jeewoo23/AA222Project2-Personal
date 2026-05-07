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

**Algorithm:** Augmented Lagrangian Method  
**Hyperparameters:** `n_outer=15`, `rho0=100.0`, `rho_scale=2.0`

Rosenbrock has large gradients near the feasible boundary. A weak initial penalty is overwhelmed by the objective gradient and fails to enforce feasibility reliably. Starting at `rho0=100` ensures the constraint penalty is competitive with the objective gradient from the first outer iteration.

**Pro:** Robust to the large gradients of Rosenbrock — the high initial penalty enforces feasibility immediately.  
**Con:** A high initial penalty can make the first subproblem numerically difficult; BFGS may converge to a local minimum if started far from the optimum.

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
