"""
Figure-eight reference trajectory generation for NMPC.

Evaluates a periodic cubic spline over the prediction horizon
at each control cycle. Reference progress advances according
to a nominal traversal speed and elapsed simulation time.
"""

import numpy as np
from scipy.interpolate import CubicSpline

from config.gates import GATES_CENTERS
from config.mpc_params import DT, HOVER_THRUST, N, REFERENCE_SPEED

_points = np.asarray(GATES_CENTERS, dtype=float)
_closed_points = np.vstack([_points, _points[0]])
_chords = np.linalg.norm(np.diff(_closed_points, axis=0), axis=1)
_param = np.concatenate(([0.0], np.cumsum(_chords)))
_spline = CubicSpline(_param, _closed_points, axis=0, bc_type="periodic")

# parameter s is based on chord lengths, not actual spline arclength.
# precompute a dense numerical arclength map so 1 m/s means approximately
# 1 m/s along the curved path rather than 1 parameter unit/s.
_dense_s = np.linspace(0.0, _param[-1], 8193)
_dense_xyz = _spline(_dense_s)

_arc = np.concatenate(([0.0], np.cumsum(
    np.linalg.norm(np.diff(_dense_xyz, axis=0), axis=1)
)))
PATH_LENGTH_M = float(_arc[-1])


def generate_reference(samples=500):
    """Preserve existing path-sampling interface for visualization."""
    return _spline(np.linspace(0.0, _param[-1], samples))


def build_reference_horizon(progress_m):
    """Return (N+1,12) future cost targets for solve_mpc().

    [px,py,pz, vx,vy,vz, heading_x,heading_y,
     hover_thrust, p_cmd_ref,q_cmd_ref,r_cmd_ref]
    """
    # if not np.isfinite(progress_m):
    #     raise ValueError("progress_m must be finite")
    
    ahead = (float(progress_m) + REFERENCE_SPEED * DT * np.arange(N + 1)) % PATH_LENGTH_M
    spline_s = np.interp(ahead, _arc, _dense_s)
    positions = _spline(spline_s)
    tangent = _spline(spline_s, 1)
    tangent_norm = np.linalg.norm(tangent, axis=1)
    
    if np.any(tangent_norm < 1e-9):
        raise ValueError("Spline tangent is zero; cannot define velocity reference")
    
    velocities = REFERENCE_SPEED * tangent / tangent_norm[:, None]
    horizontal = velocities[:, :2]
    horizontal_norm = np.linalg.norm(horizontal, axis=1)

    if np.any(horizontal_norm < 1e-9):
        raise ValueError("Horizontal tangent vanishes; yaw undefined")
    
    heading_xy = horizontal / horizontal_norm[:, None]

    refs = np.zeros((N + 1, 12))
    refs[:, :3] = positions
    refs[:, 3:6] = velocities
    refs[:, 6:8] = heading_xy
    refs[:, 8] = HOVER_THRUST  # regularize thrust about hover
    return refs
