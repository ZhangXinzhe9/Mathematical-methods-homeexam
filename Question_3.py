"""
Question 3: Linear stability regions of the 1-, 2-, and 3-step
Adams-Bashforth methods.

The standard test equation is

    y'(t) = lambda * y(t),     z = h * lambda

For each complex value z, the method is stable if all roots of the
corresponding characteristic equation satisfy |xi| <= 1.
The shaded areas show the stable regions, and the boundary curves are
computed from xi = exp(i * theta).
"""

import numpy as np
import matplotlib.pyplot as plt


# -----------------------------------------------------------------------------
# 1. Build a grid in the complex z-plane
# -----------------------------------------------------------------------------
# The stability region is drawn in terms of z = h * lambda.
# Here Re(z) is sampled from -3 to 1, and Im(z) is sampled from -2 to 2.
# X and Y are the real and imaginary coordinate grids.
re = np.linspace(-3.0, 1.0, 320)
im = np.linspace(-2.0, 2.0, 320)
X, Y = np.meshgrid(re, im)

# Convert the real-imaginary grid into a complex grid Z.
Z = X + 1j * Y

# A small tolerance is used to avoid numerical round-off problems near boundaries.
tol_ab1_ab2 = 1e-9
tol_ab3 = 1e-8


# -----------------------------------------------------------------------------
# 2. Stability test for AB1
# -----------------------------------------------------------------------------
# AB1 is the explicit Euler method:
#     y_{n+1} = y_n + h f_n
# For the test equation, the amplification factor is:
#     xi = 1 + z
# Stability requires:
#     |xi| = |1 + z| <= 1
ab1 = np.abs(1 + Z) <= 1 + tol_ab1_ab2


# -----------------------------------------------------------------------------
# 3. Stability test for AB2
# -----------------------------------------------------------------------------
# AB2 has the form:
#     y_{n+2} - y_{n+1} = z * (3/2*y_{n+1} - 1/2*y_n)
# Using y_n = xi^n gives the quadratic characteristic equation:
#     xi^2 - (1 + 3/2*z) xi + 1/2*z = 0
# We compute its two roots for every grid point z.
b = -(1 + 1.5 * Z)
c = 0.5 * Z

# Discriminant of xi^2 + b*xi + c = 0.
disc = np.sqrt(b * b - 4 * c)

# Two characteristic roots.
r1 = (-b + disc) / 2
r2 = (-b - disc) / 2

# AB2 is stable if both roots are inside or on the unit circle.
ab2 = np.maximum(np.abs(r1), np.abs(r2)) <= 1 + tol_ab1_ab2


# -----------------------------------------------------------------------------
# 4. Stability test for AB3
# -----------------------------------------------------------------------------
# AB3 has the form:
#     y_{n+3} - y_{n+2}
#       = z * (23/12*y_{n+2} - 16/12*y_{n+1} + 5/12*y_n)
# Using y_n = xi^n gives the cubic characteristic equation:
#     xi^3 - (1 + 23/12*z) xi^2 + (16/12*z) xi - (5/12*z) = 0
# Because it is a cubic, we compute all roots with numpy.roots at each grid point.
ab3 = np.zeros(Z.shape, dtype=bool)

for i in range(Z.shape[0]):
    for j in range(Z.shape[1]):
        z = Z[i, j]

        # Coefficients of the AB3 characteristic polynomial in descending powers.
        coeff = [
            1,
            -(1 + 23 * z / 12),
            4 * z / 3,
            -5 * z / 12,
        ]

        # Compute all three characteristic roots.
        roots = np.roots(coeff)

        # The grid point is stable only if every root satisfies |xi| <= 1.
        if np.max(np.abs(roots)) <= 1 + tol_ab3:
            ab3[i, j] = True


# -----------------------------------------------------------------------------
# 5. Boundary curves from the root-locus formula
# -----------------------------------------------------------------------------
# On the stability boundary, at least one characteristic root satisfies |xi| = 1.
# Therefore, we set:
#     xi = exp(i*theta),    theta in [0, 2*pi]
# and compute z(theta) = rho(xi) / sigma(xi).
theta = np.linspace(0, 2 * np.pi, 2000)
xi = np.exp(1j * theta)

# Boundary of AB1:
#     z = xi - 1
z1 = xi - 1

# Boundary of AB2:
#     z = 2*xi*(xi - 1) / (3*xi - 1)
z2 = 2 * xi * (xi - 1) / (3 * xi - 1)

# Boundary of AB3:
#     z = 12*xi^2*(xi - 1) / (23*xi^2 - 16*xi + 5)
z3 = 12 * xi**2 * (xi - 1) / (23 * xi**2 - 16 * xi + 5)


# -----------------------------------------------------------------------------
# 6. Plot the stability regions and their boundary curves
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5), constrained_layout=True)

for ax, stable, zb, title in zip(
    axes,
    [ab1, ab2, ab3],
    [z1, z2, z3],
    ["AB1", "AB2", "AB3"],
):
    # Shade the stable grid points.
    ax.contourf(X, Y, stable.astype(int), levels=[0.5, 1.5], alpha=0.25)

    # Plot the analytical boundary curve.
    ax.plot(zb.real, zb.imag, linewidth=2)

    # Draw the real and imaginary axes.
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(0, color="black", linewidth=0.8)

    # Format each subplot.
    ax.set_title(f"{title} stability region")
    ax.set_xlabel("Re(z)")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-3, 1)
    ax.set_ylim(-2, 2)
    ax.grid(True, alpha=0.3)

# Only the first subplot needs the y-axis label.
axes[0].set_ylabel("Im(z)")

fig.suptitle("Stability regions of the 1- to 3-step Adams-Bashforth methods")
plt.show()
