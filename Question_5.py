"""
Question 5: Pareto front of the ZDT3 problem for n = 10.

For the ZDT3 problem, the Pareto optimal set satisfies

    x2 = x3 = ... = x10 = 0

Therefore, g(x) = 1 on the Pareto set, and the problem can be reduced
to a one-dimensional curve with u = x1:

    f1(u) = u
    f2(u) = 1 - sqrt(u) - u*sin(10*pi*u)

Because of the sine term, this candidate curve is not fully non-dominated.
I use dense sampling and non-dominated screening to keep only
the lower-envelope points, which form the numerical Pareto front.
"""

import numpy as np
import matplotlib.pyplot as plt


# -----------------------------------------------------------------------------
# 1. Generate a dense sample of x1 values
# -----------------------------------------------------------------------------
# A large N gives a finer numerical approximation of the discontinuous
# Pareto front segments.
N = 200000

# Since the Pareto set has x2 = ... = x10 = 0, only x1 needs to be sampled.
x1 = np.linspace(0.0, 1.0, N)


# -----------------------------------------------------------------------------
# 2. Compute the reduced ZDT3 objective functions
# -----------------------------------------------------------------------------
# On the Pareto set, g(x) = 1. Hence:
#     f1 = x1
#     f2 = 1 - sqrt(x1) - x1*sin(10*pi*x1)
f1 = x1
f2 = 1.0 - np.sqrt(x1) - x1 * np.sin(10.0 * np.pi * x1)


# -----------------------------------------------------------------------------
# 3. Non-dominated screening
# -----------------------------------------------------------------------------
# This is a bi-objective minimization problem.
# Since f1 = x1 increases as we scan from left to right, a point remains
# non-dominated only if its f2 value is smaller than all previous f2 values.
mask = np.zeros_like(x1, dtype=bool)
best_f2 = np.inf

for i in range(N):
    # Keep the point if it gives a new record-low f2 value.
    if f2[i] < best_f2:
        mask[i] = True
        best_f2 = f2[i]

# Extract the sampled Pareto front points.
pf1 = f1[mask]
pf2 = f2[mask]


# -----------------------------------------------------------------------------
# 4. Plot the candidate curve and the numerical Pareto front
# -----------------------------------------------------------------------------
plt.figure(figsize=(8, 5))

# The grey curve is the full one-dimensional candidate curve.
plt.plot(f1, f2, color="lightgray", label="Candidate curve")

# The scatter points are the non-dominated points after screening.
plt.scatter(pf1, pf2, s=5, label="Pareto front")

plt.xlabel(r"$f_1$")
plt.ylabel(r"$f_2$")
plt.title("Pareto front of ZDT3 (n=10)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
