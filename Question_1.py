from __future__ import annotations

"""
Projectile trajectory analysis, uncertainty estimation, and 3D animation.

1. Read noisy 3D position measurements from ``projectile.csv``.
2. Build a time vector relative to the first detection time.
3. Fit the projectile trajectory with least squares:
   - x(t): linear model
   - y(t): linear model
   - z(t): quadratic model
4. Estimate key physical quantities:
   - launch time and launch point
   - impact time and impact point
   - peak time and peak height
   - ground speed
5. Estimate uncertainty using first-order error propagation.
6. Export figures and a 3D trajectory animation.
7. Save a plain-text summary of all important numerical results.
"""

import argparse
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------
# Matplotlib configuration
# ---------------------------------------------
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "mplconfig_projectile")
)

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Ellipse


# --------------------------------------
# Global constants
# --------------------------------------
# DT: nominal sampling interval.
# SIGMA_MEAS: standard deviation of the measurement noise in each coordinate.
# DPI: output resolution of saved figures.
DT = 0.1
SIGMA_MEAS = 50.0
DPI = 160


# -----------------------------------------------------------------------------
# Dataclasses used to keep results organized and readable
# -----------------------------------------------------------------------------
@dataclass
class FitResults:
    """Store the fitted model parameters and parameter covariance matrices.

    The fitted models are:
        x(t) = ax0 + bx * t
        y(t) = ay0 + by * t
        z(t) = az0 + bz * t + cz * t^2

    Sigma_x, Sigma_y, Sigma_z are the least-squares parameter covariance
    matrices under the assumption of independent Gaussian measurement noise.
    """

    ax0: float
    bx: float
    ay0: float
    by: float
    az0: float
    bz: float
    cz: float
    Sigma_x: np.ndarray
    Sigma_y: np.ndarray
    Sigma_z: np.ndarray


@dataclass
class KeyResults:
    """Store the main physical quantities derived from the fitted trajectory."""

    t_launch: float
    t_impact: float
    launch_point: np.ndarray
    impact_point: np.ndarray
    t_peak: float
    peak_point: np.ndarray
    v_ground: float


@dataclass
class UncertaintyResults:
    """Store standard deviations and 2D covariance matrices for key estimates."""

    sigma_t_launch: float
    sigma_t_impact: float
    sigma_x_launch: float
    sigma_y_launch: float
    sigma_x_impact: float
    sigma_y_impact: float
    cov_launch_xy: np.ndarray
    cov_impact_xy: np.ndarray


# -----------------------------------------------------------------------------
# Argument parsing and output directory management
# -----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.
    """
    default_input = Path(__file__).resolve().with_name("projectile.csv")
    default_outdir = Path(__file__).resolve().with_name("outputs")

    ap = argparse.ArgumentParser(
        description="Projectile fitting, uncertainty analysis, and 3D animation."
    )
    ap.add_argument("--input", type=Path, default=default_input,
                    help="Path to projectile.csv")
    ap.add_argument("--outdir", type=Path, default=default_outdir,
                    help="Output folder")
    ap.add_argument("--dt", type=float, default=DT,
                    help="Sampling interval in seconds")
    ap.add_argument("--sigma", type=float, default=SIGMA_MEAS,
                    help="Measurement noise standard deviation in meters")
    ap.add_argument("--frames", type=int, default=150,
                    help="Number of frames in the animation")
    return ap.parse_args()


def ensure_outdir(outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# Data loading
# -----------------------------------------------------------------------------
def load_data(csv_path: Path, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load measurement data and create the time vector.

    Parameters
    ----------
    csv_path : Path
        Path to the input CSV file.
    dt : float
        Sampling interval.

    Returns
    -------
    t, x, y, z : tuple of np.ndarray
        Time vector and measured coordinates.
    """
    df = pd.read_csv(csv_path)

    required = {"x_meas", "y_meas", "z_meas"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    x = df["x_meas"].to_numpy(dtype=float)
    y = df["y_meas"].to_numpy(dtype=float)
    z = df["z_meas"].to_numpy(dtype=float)

    # Time is relative to the first detection, so the first point is t = 0.
    t = np.arange(len(df), dtype=float) * dt
    return t, x, y, z


# -----------------------------------------------------------------------------
# Design matrices for least squares
# -----------------------------------------------------------------------------
def design_matrix_linear(t: np.ndarray) -> np.ndarray:
    """Return the design matrix for a linear model a + b t.

    Each row corresponds to one observation time t_i:
        [1, t_i]
    """
    return np.column_stack([np.ones_like(t), t])



def design_matrix_quadratic(t: np.ndarray) -> np.ndarray:
    """Return the design matrix for a quadratic model a + b t + c t^2.

    Each row corresponds to one observation time t_i:
        [1, t_i, t_i^2]
    """
    return np.column_stack([np.ones_like(t), t, t ** 2])


# -----------------------------------------------------------------------------
# Core least-squares solver
# -----------------------------------------------------------------------------
def least_squares_fit(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Solve the normal equations for the least-squares estimate.

    We solve
        theta_hat = (A^T A)^(-1) A^T y
    """
    return np.linalg.solve(A.T @ A, A.T @ y)


# -----------------------------------------------------------------------------
# Trajectory fitting
# -----------------------------------------------------------------------------
def fit_trajectory(
    t: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    sigma_meas: float,
) -> FitResults:
    """Fit x(t), y(t), and z(t) and compute parameter covariance matrices.

    Modeling assumptions:
    ---------------------
    - Horizontal motion has constant ground speed -> x(t), y(t) are linear.
    - Vertical motion is ballistic -> z(t) is quadratic.

    Parameter covariance:
    ---------------------
    Under independent Gaussian measurement noise with variance sigma^2,
    the least-squares covariance matrix is
        Sigma = sigma^2 (A^T A)^(-1)
    which is used later for uncertainty propagation.
    """
    A_lin = design_matrix_linear(t)
    A_quad = design_matrix_quadratic(t)

    theta_x = least_squares_fit(A_lin, x)
    theta_y = least_squares_fit(A_lin, y)
    theta_z = least_squares_fit(A_quad, z)

    Sigma_x = (sigma_meas ** 2) * np.linalg.inv(A_lin.T @ A_lin)
    Sigma_y = (sigma_meas ** 2) * np.linalg.inv(A_lin.T @ A_lin)
    Sigma_z = (sigma_meas ** 2) * np.linalg.inv(A_quad.T @ A_quad)

    return FitResults(
        ax0=float(theta_x[0]),
        bx=float(theta_x[1]),
        ay0=float(theta_y[0]),
        by=float(theta_y[1]),
        az0=float(theta_z[0]),
        bz=float(theta_z[1]),
        cz=float(theta_z[2]),
        Sigma_x=Sigma_x,
        Sigma_y=Sigma_y,
        Sigma_z=Sigma_z,
    )


# -----------------------------------------------------------------------------
# Fitted trajectory functions
# -----------------------------------------------------------------------------
def x_hat(t: np.ndarray | float, fit: FitResults):
    """Evaluate the fitted x-coordinate at time t."""
    return fit.ax0 + fit.bx * t



def y_hat(t: np.ndarray | float, fit: FitResults):
    """Evaluate the fitted y-coordinate at time t."""
    return fit.ay0 + fit.by * t



def z_hat(t: np.ndarray | float, fit: FitResults):
    """Evaluate the fitted z-coordinate at time t."""
    return fit.az0 + fit.bz * t + fit.cz * t ** 2


# -----------------------------------------------------------------------------
# Root finding and key physical results
# -----------------------------------------------------------------------------
def solve_roots_z(fit: FitResults) -> tuple[float, float]:
    """Solve z(t) = 0 to obtain launch and impact times.

    The quadratic equation has two roots:
    - the earlier root corresponds to launch
    - the later root corresponds to impact
    """
    roots = np.roots([fit.cz, fit.bz, fit.az0])

    # Convert nearly real values to real numbers. This protects against tiny
    # numerical imaginary parts caused by floating-point computations.
    roots = np.real_if_close(roots, tol=1000)
    roots = np.sort(np.real(roots))
    return float(roots[0]), float(roots[1])



def compute_key_results(fit: FitResults) -> KeyResults:
    """Compute launch, impact, peak, and ground-speed information.

    Important formulas
    ------------------
    Launch / impact times:
        z(t) = 0

    Peak time of the vertical parabola:
        t_peak = -bz / (2 cz)

    Ground speed magnitude:
        v_ground = sqrt(bx^2 + by^2)
    """
    t_launch, t_impact = solve_roots_z(fit)

    launch_point = np.array([x_hat(t_launch, fit), y_hat(t_launch, fit), 0.0])
    impact_point = np.array([x_hat(t_impact, fit), y_hat(t_impact, fit), 0.0])

    t_peak = -fit.bz / (2.0 * fit.cz)
    peak_point = np.array([x_hat(t_peak, fit), y_hat(t_peak, fit), z_hat(t_peak, fit)])

    v_ground = math.hypot(fit.bx, fit.by)

    return KeyResults(
        t_launch=t_launch,
        t_impact=t_impact,
        launch_point=launch_point,
        impact_point=impact_point,
        t_peak=t_peak,
        peak_point=peak_point,
        v_ground=v_ground,
    )


# -----------------------------------------------------------------------------
# Uncertainty propagation utilities
# -----------------------------------------------------------------------------
def root_time_jacobian(t_star: float, fit: FitResults) -> np.ndarray:
    """Return the Jacobian of a root time with respect to z-parameters.

    If the root is defined implicitly by
        F(t, theta_z) = az0 + bz t + cz t^2 = 0,
    then first-order error propagation gives
        dt ≈ J_t dtheta_z
    with
        J_t = -[1, t, t^2] / (bz + 2 cz t)
    """
    denom = fit.bz + 2.0 * fit.cz * t_star
    return -np.array([1.0, t_star, t_star ** 2], dtype=float) / denom



def compute_uncertainty(fit: FitResults, key: KeyResults) -> UncertaintyResults:
    """Compute time and position uncertainties using first-order propagation.

    Overview
    --------
    1. Propagate z-parameter covariance to launch/impact time variance.
    2. Propagate x/y parameter covariance and root-time variance to horizontal
       position covariance at launch and impact.
    """
    J_launch = root_time_jacobian(key.t_launch, fit)
    J_impact = root_time_jacobian(key.t_impact, fit)

    var_t_launch = float(J_launch @ fit.Sigma_z @ J_launch.T)
    var_t_impact = float(J_impact @ fit.Sigma_z @ J_impact.T)

    def xy_cov_at(t_star: float, var_t: float) -> np.ndarray:
        """Return the 2x2 covariance matrix of [x*, y*] at a given event time.

        For x* = ax0 + bx t* and y* = ay0 + by t*, the total uncertainty comes
        from two sources:
        - uncertainty in the fitted x/y parameters themselves
        - uncertainty in the event time t*

        The covariance term between x* and y* appears because both coordinates
        share the same uncertain time t*.
        """
        row = np.array([1.0, t_star], dtype=float)

        # Contribution from direct x/y parameter uncertainty plus contribution
        # from the uncertainty in the root time t*.
        var_x = float(row @ fit.Sigma_x @ row.T + (fit.bx ** 2) * var_t)
        var_y = float(row @ fit.Sigma_y @ row.T + (fit.by ** 2) * var_t)

        # Shared time uncertainty creates covariance between x* and y*.
        cov_xy = float((fit.bx * fit.by) * var_t)
        return np.array([[var_x, cov_xy], [cov_xy, var_y]], dtype=float)

    cov_launch_xy = xy_cov_at(key.t_launch, var_t_launch)
    cov_impact_xy = xy_cov_at(key.t_impact, var_t_impact)

    return UncertaintyResults(
        sigma_t_launch=math.sqrt(max(var_t_launch, 0.0)),
        sigma_t_impact=math.sqrt(max(var_t_impact, 0.0)),
        sigma_x_launch=math.sqrt(max(cov_launch_xy[0, 0], 0.0)),
        sigma_y_launch=math.sqrt(max(cov_launch_xy[1, 1], 0.0)),
        sigma_x_impact=math.sqrt(max(cov_impact_xy[0, 0], 0.0)),
        sigma_y_impact=math.sqrt(max(cov_impact_xy[1, 1], 0.0)),
        cov_launch_xy=cov_launch_xy,
        cov_impact_xy=cov_impact_xy,
    )


# -----------------------------------------------------------------------------
# Time grids used for smooth plots and full-flight visualization
# -----------------------------------------------------------------------------
def make_time_grids(key: KeyResults, t_obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Create dense time grids for plotting.
    """
    return (
        np.linspace(float(t_obs[0]), float(t_obs[-1]), 400),
        np.linspace(key.t_launch, key.t_impact, 600),
    )


# -----------------------------------------------------------------------------
# Utility for drawing uncertainty ellipses
# -----------------------------------------------------------------------------
def add_cov_ellipse(
    ax,
    mean_xy: np.ndarray,
    cov_xy: np.ndarray,
    n_std: float,
    label: str,
    linestyle: str = "-",
):
    """Add a covariance ellipse to a 2D axis.

    Parameters
    ----------
    n_std : float
        Radius of the ellipse in units of standard deviation.
        Typical choices are 1.0 for a 1σ ellipse and 1.96 for an approximate
        95% confidence ellipse.
    """
    vals, vecs = np.linalg.eigh(cov_xy)
    order = vals.argsort()[::-1]
    vals = vals[order]
    vecs = vecs[:, order]

    width = 2 * n_std * math.sqrt(max(vals[0], 0.0))
    height = 2 * n_std * math.sqrt(max(vals[1], 0.0))
    angle = math.degrees(math.atan2(vecs[1, 0], vecs[0, 0]))

    ell = Ellipse(
        mean_xy,
        width=width,
        height=height,
        angle=angle,
        facecolor="none",
        linewidth=1.8,
        linestyle=linestyle,
        label=label,
    )
    ax.add_patch(ell)


# -----------------------------------------------------------------------------
# Plotting functions
# -----------------------------------------------------------------------------
def plot_fits(t, x, y, z, fit, t_dense_obs, outpath: Path):
    """Plot measured components together with their fitted models.
    """
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 10), sharex=True)

    axes[0].scatter(t, x, s=14, alpha=0.7, label="Measured x")
    axes[0].plot(t_dense_obs, x_hat(t_dense_obs, fit), linewidth=2.0, label="Fitted x(t)")
    axes[0].set_ylabel("x [m]")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(t, y, s=14, alpha=0.7, label="Measured y")
    axes[1].plot(t_dense_obs, y_hat(t_dense_obs, fit), linewidth=2.0, label="Fitted y(t)")
    axes[1].set_ylabel("y [m]")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].scatter(t, z, s=14, alpha=0.7, label="Measured z")
    axes[2].plot(t_dense_obs, z_hat(t_dense_obs, fit), linewidth=2.0, label="Fitted z(t)")
    axes[2].set_xlabel("Time since first detection [s]")
    axes[2].set_ylabel("z [m]")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("Measured Components and Least-Squares Fits")
    fig.tight_layout()
    fig.savefig(outpath, dpi=DPI, bbox_inches="tight")
    plt.close(fig)



def plot_z_roots(fit, key, t_dense_full, outpath: Path):
    """Plot the vertical trajectory and highlight launch, peak, and impact.
    """
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.plot(t_dense_full, z_hat(t_dense_full, fit), linewidth=2.0, label="Fitted z(t)")
    ax.axhline(0.0, linewidth=1.2, linestyle="--", label="Sea level")
    ax.scatter([key.t_launch], [0.0], s=70, label="Launch")
    ax.scatter([key.t_peak], [key.peak_point[2]], s=70, label="Peak")
    ax.scatter([key.t_impact], [0.0], s=70, label="Impact")
    ax.set_xlabel("Time since first detection [s]")
    ax.set_ylabel("z [m]")
    ax.set_title("Vertical Trajectory and Sea-Level Intersections")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outpath, dpi=DPI, bbox_inches="tight")
    plt.close(fig)



def plot_3d_trajectory(t, x, y, z, fit, key, t_dense_full, outpath: Path):
    """Plot the measured points and the full fitted 3D ballistic trajectory.
    """
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(x, y, z, s=12, alpha=0.55, label="Measurements")
    ax.plot(
        x_hat(t_dense_full, fit),
        y_hat(t_dense_full, fit),
        z_hat(t_dense_full, fit),
        linewidth=2.2,
        label="Fitted trajectory",
    )
    ax.scatter(*key.launch_point, s=60, label="Launch")
    ax.scatter(*key.peak_point, s=60, label="Peak")
    ax.scatter(*key.impact_point, s=60, label="Impact")

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title("3D Ballistic Trajectory")
    ax.view_init(elev=25, azim=-60)
    ax.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(outpath, dpi=DPI, bbox_inches="tight")
    plt.close(fig)



def plot_xy_projection(t, x, y, fit, key, t_dense_full, outpath: Path):
    """Plot the ground-plane projection of the trajectory.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    x_full = x_hat(t_dense_full, fit)
    y_full = y_hat(t_dense_full, fit)

    ax.scatter(x, y, s=14, alpha=0.65, label="Measurements")
    ax.plot(x_full, y_full, linewidth=2.0, label="Fitted ground-track")
    ax.scatter(key.launch_point[0], key.launch_point[1], s=70, label="Launch")
    ax.scatter(key.impact_point[0], key.impact_point[1], s=70, label="Impact")

    # Add a small arrow segment to indicate travel direction in the x-y plane.
    mid = len(t_dense_full) // 2
    ax.annotate(
        "",
        xy=(x_full[mid + 8], y_full[mid + 8]),
        xytext=(x_full[mid - 8], y_full[mid - 8]),
        arrowprops=dict(arrowstyle="->", lw=1.8),
    )

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Ground-Plane Projection")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(outpath, dpi=DPI, bbox_inches="tight")
    plt.close(fig)



def plot_uncertainty_ellipses(key, unc, outpath: Path):
    """Plot 1σ and approximate 95% uncertainty ellipses for launch and impact.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    launch_xy = key.launch_point[:2]
    impact_xy = key.impact_point[:2]

    ax.scatter(*launch_xy, s=70, label="Launch estimate")
    ax.scatter(*impact_xy, s=70, label="Impact estimate")

    add_cov_ellipse(ax, launch_xy, unc.cov_launch_xy, 1.0, "Launch 1σ ellipse", linestyle="-")
    add_cov_ellipse(ax, impact_xy, unc.cov_impact_xy, 1.0, "Impact 1σ ellipse", linestyle="-")
    add_cov_ellipse(ax, launch_xy, unc.cov_launch_xy, 1.96, "Launch 95% ellipse", linestyle="--")
    add_cov_ellipse(ax, impact_xy, unc.cov_impact_xy, 1.96, "Impact 95% ellipse", linestyle="--")

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Launch and Impact Position Uncertainty")
    ax.grid(True, alpha=0.3)
    ax.axis("equal")
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(outpath, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# Animation
# -----------------------------------------------------------------------------
def animate_3d_trajectory(
    fit: FitResults,
    key: KeyResults,
    outpath_gif: Path,
    outpath_mp4: Path,
    n_frames: int,
):
    """Create a 3D animation of the complete projectile flight.

    Animation design choices
    ------------------------
    - The full fitted path is shown as a faint dashed reference curve.
    - The already-traveled part is shown as a solid line that grows with time.
    - The current projectile position is highlighted by a marker.
    - Launch, peak, and impact are always visible as fixed reference points.
    - Axis ranges are fixed in advance to avoid distracting frame-by-frame zoom.
    - GIF
    """
    t_anim = np.linspace(key.t_launch, key.t_impact, n_frames)
    x_anim = x_hat(t_anim, fit)
    y_anim = y_hat(t_anim, fit)
    z_anim = z_hat(t_anim, fit)

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")

    # Light reference curve for the full path.
    ax.plot(x_anim, y_anim, z_anim, linestyle="--", alpha=0.35, linewidth=1.5)

    # The "traveled" line grows over time; the current marker shows the missile.
    traveled, = ax.plot([], [], [], linewidth=2.5)
    current, = ax.plot([], [], [], marker="o", markersize=7, linestyle="None")

    ax.scatter(*key.launch_point, s=55, label="Launch")
    ax.scatter(*key.peak_point, s=55, label="Peak")
    ax.scatter(*key.impact_point, s=55, label="Impact")

    # Fix axis limits so the animation remains visually stable.
    x_margin = 0.06 * (np.max(x_anim) - np.min(x_anim))
    y_margin = 0.06 * (np.max(y_anim) - np.min(y_anim))
    z_margin = 0.10 * (np.max(z_anim) - np.min(z_anim))

    ax.set_xlim(np.min(x_anim) - x_margin, np.max(x_anim) + x_margin)
    ax.set_ylim(np.min(y_anim) - y_margin, np.max(y_anim) + y_margin)
    ax.set_zlim(0.0, np.max(z_anim) + z_margin)

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title("3D Missile Trajectory Animation")
    ax.view_init(elev=25, azim=-60)

    # A 2D overlay is convenient for showing the current time in each frame.
    time_text = ax.text2D(0.02, 0.95, "", transform=ax.transAxes)

    def init():
        """Initialize empty artists before the first animation frame."""
        traveled.set_data([], [])
        traveled.set_3d_properties([])
        current.set_data([], [])
        current.set_3d_properties([])
        time_text.set_text("")
        return traveled, current, time_text

    def update(i):
        """Update the traveled path and current projectile position."""
        traveled.set_data(x_anim[:i + 1], y_anim[:i + 1])
        traveled.set_3d_properties(z_anim[:i + 1])

        current.set_data([x_anim[i]], [y_anim[i]])
        current.set_3d_properties([z_anim[i]])

        time_text.set_text(f"t = {t_anim[i]:.2f} s")
        return traveled, current, time_text

    anim = FuncAnimation(
        fig,
        update,
        init_func=init,
        frames=n_frames,
        interval=50,
        blit=False,
    )

    anim.save(outpath_gif, writer=PillowWriter(fps=20), dpi=110)

    # GIF
    try:
        from matplotlib.animation import FFMpegWriter
        anim.save(outpath_mp4, writer=FFMpegWriter(fps=20), dpi=110)
    except Exception as exc:
        print(f"[warning] MP4 not saved: {exc}")

    plt.close(fig)


# -----------------------------------------------------------------------------
# Residual statistics and summary saving
# -----------------------------------------------------------------------------
def residual_std_linear(data: np.ndarray, model: np.ndarray, n_params: int) -> float:
    """Compute residual standard deviation using an unbiased DOF correction.
    """
    resid = data - model
    dof = max(len(data) - n_params, 1)
    return float(np.sqrt(np.sum(resid ** 2) / dof))



def save_summary(
    outpath: Path,
    fit: FitResults,
    key: KeyResults,
    unc: UncertaintyResults,
    t,
    x,
    y,
    z,
):
    """Save a plain-text summary of all major numerical results.
    """
    sx = residual_std_linear(x, x_hat(t, fit), 2)
    sy = residual_std_linear(y, y_hat(t, fit), 2)
    sz = residual_std_linear(z, z_hat(t, fit), 3)

    lines = [
        "Projectile analysis summary",
        "==========================",
        "",
        f"x(t) = {fit.ax0:.6f} + {fit.bx:.6f} t",
        f"y(t) = {fit.ay0:.6f} + {fit.by:.6f} t",
        f"z(t) = {fit.az0:.6f} + {fit.bz:.6f} t + {fit.cz:.6f} t^2",
        "",
        f"Residual std x = {sx:.6f} m",
        f"Residual std y = {sy:.6f} m",
        f"Residual std z = {sz:.6f} m",
        "",
        f"Launch time  = {key.t_launch:.6f} s",
        f"Impact time  = {key.t_impact:.6f} s",
        f"Peak time    = {key.t_peak:.6f} s",
        f"Peak height  = {key.peak_point[2]:.6f} m",
        f"Ground speed = {key.v_ground:.6f} m/s",
        "",
        f"Launch point = ({key.launch_point[0]:.6f}, {key.launch_point[1]:.6f}, {key.launch_point[2]:.6f}) m",
        f"Impact point = ({key.impact_point[0]:.6f}, {key.impact_point[1]:.6f}, {key.impact_point[2]:.6f}) m",
        "",
        f"sigma_t_launch = {unc.sigma_t_launch:.6f} s",
        f"sigma_t_impact = {unc.sigma_t_impact:.6f} s",
        f"sigma_x_launch = {unc.sigma_x_launch:.6f} m",
        f"sigma_y_launch = {unc.sigma_y_launch:.6f} m",
        f"sigma_x_impact = {unc.sigma_x_impact:.6f} m",
        f"sigma_y_impact = {unc.sigma_y_impact:.6f} m",
        "",
        "Launch covariance xy:",
        np.array2string(unc.cov_launch_xy, precision=6),
        "",
        "Impact covariance xy:",
        np.array2string(unc.cov_impact_xy, precision=6),
    ]
    outpath.write_text("\n".join(lines), encoding="utf-8")


# -----------------------------------------------------------------------------
# Main execution pipeline
# -----------------------------------------------------------------------------
def main():
    """Run the complete analysis pipeline.

    Order of operations
    -------------------
    1. Parse arguments and create output directory.
    2. Load the CSV data.
    3. Fit the trajectory models.
    4. Compute key physical results.
    5. Compute uncertainties.
    6. Build dense time grids for plotting.
    7. Export all static figures.
    8. Export the animation.
    9. Save the text summary.
    10. Print a concise console summary.
    """
    args = parse_args()
    ensure_outdir(args.outdir)

    t, x, y, z = load_data(args.input, args.dt)
    fit = fit_trajectory(t, x, y, z, sigma_meas=args.sigma)
    key = compute_key_results(fit)
    unc = compute_uncertainty(fit, key)
    t_dense_obs, t_dense_full = make_time_grids(key, t)

    # Export all static figures
    plot_fits(t, x, y, z, fit, t_dense_obs, args.outdir / "fit_components.png")
    plot_z_roots(fit, key, t_dense_full, args.outdir / "z_curve_roots.png")
    plot_3d_trajectory(t, x, y, z, fit, key, t_dense_full, args.outdir / "trajectory_3d.png")
    plot_xy_projection(t, x, y, fit, key, t_dense_full, args.outdir / "trajectory_xy_projection.png")
    plot_uncertainty_ellipses(key, unc, args.outdir / "uncertainty_ellipses.png")

    # Export the full-flight animation.
    animate_3d_trajectory(
        fit,
        key,
        args.outdir / "trajectory_3d.gif",
        args.outdir / "trajectory_3d.mp4",
        args.frames,
    )


    save_summary(args.outdir / "results_summary.txt", fit, key, unc, t, x, y, z)
    print("=== Fitted trajectory ===")
    print(f"x(t) = {fit.ax0:.4f} + {fit.bx:.4f} t")
    print(f"y(t) = {fit.ay0:.4f} + {fit.by:.4f} t")
    print(f"z(t) = {fit.az0:.4f} + {fit.bz:.4f} t + {fit.cz:.4f} t^2")
    print()

    print("=== Key results ===")
    print(f"Launch time : {key.t_launch:.4f} s")
    print(f"Launch point: ({key.launch_point[0]:.4f}, {key.launch_point[1]:.4f}, {key.launch_point[2]:.4f}) m")
    print(f"Impact time : {key.t_impact:.4f} s")
    print(f"Impact point: ({key.impact_point[0]:.4f}, {key.impact_point[1]:.4f}, {key.impact_point[2]:.4f}) m")
    print(f"Peak time   : {key.t_peak:.4f} s")
    print(f"Peak height : {key.peak_point[2]:.4f} m")
    print(f"Ground speed: {key.v_ground:.4f} m/s")
    print()

    print("=== 1σ uncertainty ===")
    print(f"sigma_t_launch = {unc.sigma_t_launch:.4f} s")
    print(f"sigma_t_impact = {unc.sigma_t_impact:.4f} s")
    print(f"sigma_x_launch = {unc.sigma_x_launch:.4f} m")
    print(f"sigma_y_launch = {unc.sigma_y_launch:.4f} m")
    print(f"sigma_x_impact = {unc.sigma_x_impact:.4f} m")
    print(f"sigma_y_impact = {unc.sigma_y_impact:.4f} m")
    print()

    print(f"All outputs saved to: {args.outdir.resolve()}")


if __name__ == "__main__":
    main()
