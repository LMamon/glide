import numpy as np

from .frame_geometry import MASS
from .dynamics import GRAVITY

# prediction horizon
N = 20  # number of prediction intervals
HORIZON = 2.0  # prediciton horizon
DT = HORIZON / N  # control timestep

# reference
REFERENCE_SPEED = 5.0  # nominal path speed [m/s]

HOVER_THRUST = MASS * GRAVITY

T_MIN = 0.0
T_MAX = 4.0 * HOVER_THRUST

RATE_MAX_RP = 1.8  # max roll/pitch command [rad/s] 
RATE_MAX_YAW = 0.9  # max yaw command [rad/s]

# state tracking weights
# [x, y, z, vx, vy, vz, qw, qx, qy, qz, p, q, r]
# tracking cost weights
# [x, y, z, vx, vy, vz, heading_x, heading_y]
Q_DIAG = np.array([
    20.0, 20.0, 20.0,  # position tracking
    5.0, 5.0, 5.0,  # velocity tracking
    8.0, 8.0
    # 1.0, 1.0, 1.0,  # quaternion orientation
    # 0.5, 0.5, 0.5  # body angular rates
])

# control effort weights
# [T, p_cmd, q_cmd, r_cmd]
R_DIAG = np.array([
    0.1,  # thrust deviation from hover
    0.5,  # roll-rate command
    0.5,  # pitch-rate command
    0.5,  # yaw-rate command
])

Q_TERMINAL_DIAG = Q_DIAG.copy()