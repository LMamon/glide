"""
3D reference trajectory generation and kinematic analysis.

Generates a time-parameterized trajectory from spatial waypoints
using chord-length time allocation and natural cubic splines.

Computes position, velocity, acceleration, jerk, and geometric
curvature along the trajectory, with visualization and diagnostics
for reference trajectory evaluation.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline


# Input waypoints

WAYPOINTS = np.array(
    [
        [0.7205278045,  0.6245483458, 0.00],
        [0.7962881229, -0.0271733748, 0.15],
        [-0.2101442355, -0.9477192165, 0.30],
        [-0.9973511653, -0.0925987425, 0.20],
        [-0.0972803103,  0.5929280001, 0.00],
    ],
    dtype=float,
)

NOMINAL_SPEED_MPS = 0.50
NUM_SAMPLES = 500


# Time assignment
segment_vectors = np.diff(WAYPOINTS, axis=0)
segment_lengths = np.linalg.norm(segment_vectors, axis=1)

if np.any(segment_lengths <= 0.0):
    raise ValueError("Consecutive waypoints must be distinct.")

segment_times = segment_lengths / NOMINAL_SPEED_MPS
waypoint_times = np.concatenate(([0.0], np.cumsum(segment_times)))

t = np.linspace(waypoint_times[0], waypoint_times[-1], NUM_SAMPLES)



# Interpolating cubic splines

# Natural boundary conditions are a neutral first baseline:
# second derivative is zero at the endpoints.
sx = CubicSpline(waypoint_times, WAYPOINTS[:, 0], bc_type="natural")
sy = CubicSpline(waypoint_times, WAYPOINTS[:, 1], bc_type="natural")
sz = CubicSpline(waypoint_times, WAYPOINTS[:, 2], bc_type="natural")

# Position and derivatives

position = np.column_stack((sx(t), sy(t), sz(t)))

velocity = np.column_stack(
    (
        sx(t, 1),
        sy(t, 1),
        sz(t, 1),
    )
)

acceleration = np.column_stack(
    (
        sx(t, 2),
        sy(t, 2),
        sz(t, 2),
    )
)

jerk = np.column_stack(
    (
        sx(t, 3),
        sy(t, 3),
        sz(t, 3),
    )
)

speed = np.linalg.norm(velocity, axis=1)
accel_mag = np.linalg.norm(acceleration, axis=1)
jerk_mag = np.linalg.norm(jerk, axis=1)


# Geometric Curvature

# kappa = ||r'(t) x r''(t)|| / ||r'(t)||^3
cross_va = np.cross(velocity, acceleration)
numerator = np.linalg.norm(cross_va, axis=1)
denominator = np.linalg.norm(velocity, axis=1) ** 3

curvature = np.divide(
    numerator,
    denominator,
    out=np.zeros_like(numerator),
    where=denominator > 1e-12,
)


# Diagnostics

print("Waypoint times [s]:")
for i, (wp, wp_t) in enumerate(zip(WAYPOINTS, waypoint_times), start=1):
    print(
        f"  W{i}: t={wp_t:7.3f}  "
        f"x={wp[0]: .4f} y={wp[1]: .4f} z={wp[2]: .4f}"
    )

print()
print(f"Total geometric waypoint distance: {segment_lengths.sum():.3f} m")
print(f"Nominal traversal time:           {waypoint_times[-1]:.3f} s")
print(f"Peak spline speed:                {speed.max():.3f} m/s")
print(f"Peak acceleration:                {accel_mag.max():.3f} m/s^2")
print(f"Peak jerk:                        {jerk_mag.max():.3f} m/s^3")
print(f"Peak curvature:                   {curvature.max():.3f} 1/m")


# Plots
# 3D trajectory
fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")
ax.plot(position[:, 0], position[:, 1], position[:, 2], label="Cubic spline")
ax.plot(
    WAYPOINTS[:, 0],
    WAYPOINTS[:, 1],
    WAYPOINTS[:, 2],
    marker="o",
    label="Waypoints",
)
for i, wp in enumerate(WAYPOINTS, start=1):
    ax.text(wp[0], wp[1], wp[2], f"W{i}")

ax.set_xlabel("X [m]")
ax.set_ylabel("Y [m]")
ax.set_zlabel("Z [m]")
ax.set_title("3D interpolating trajectory")
ax.legend()
fig.tight_layout()

# Speed
fig = plt.figure()
ax = fig.add_subplot(111)
ax.plot(t, speed)
ax.set_xlabel("Time [s]")
ax.set_ylabel("Speed [m/s]")
ax.set_title("Trajectory speed")
ax.grid(True)
fig.tight_layout()

# Acceleration
fig = plt.figure()
ax = fig.add_subplot(111)
ax.plot(t, accel_mag)
ax.set_xlabel("Time [s]")
ax.set_ylabel("Acceleration [m/s²]")
ax.set_title("Acceleration magnitude")
ax.grid(True)
fig.tight_layout()

# Jerk
fig = plt.figure()
ax = fig.add_subplot(111)
ax.plot(t, jerk_mag)
ax.set_xlabel("Time [s]")
ax.set_ylabel("Jerk [m/s³]")
ax.set_title("Jerk magnitude")
ax.grid(True)
fig.tight_layout()

# Curvature
fig = plt.figure()
ax = fig.add_subplot(111)
ax.plot(t, curvature)
ax.set_xlabel("Time [s]")
ax.set_ylabel("Curvature [1/m]")
ax.set_title("Geometric curvature")
ax.grid(True)
fig.tight_layout()

plt.show()
