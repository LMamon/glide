"""
13-state, body-rate-commanded quadrotor NMPC.

The cost function penalizes position, velocity, and path-tangent
heading tracking errors while regularizing control inputs.

Reference interface:
    (N+1, 12): [position(3), velocity(3), heading_xy(2), nominal_control(4)]
    Terminal cost uses the first eight reference components.
"""

from time import perf_counter

import casadi as ca
import numpy as np
from acados_template import AcadosOcp, AcadosOcpSolver

from config.dynamics import export_quadrotor_ode_model
from config.mpc_params import (
    HORIZON, HOVER_THRUST, N,
    Q_DIAG, Q_TERMINAL_DIAG, R_DIAG,
    RATE_MAX_RP, RATE_MAX_YAW, T_MAX, T_MIN,
)

# Previous successful predictions, indexed by solver instance.
_HISTORY = {}


# class MPCSolveError(RuntimeError):
#     """Carries the inputs needed to reproduce a failed MPC step."""

#     def __init__(self, status, state, references, elapsed_s, previous_control):
#         super().__init__(f"acados SQP_RTI failed: status={status}, elapsed={elapsed_s:.6f}s")
#         self.status = int(status)
#         self.state = state.copy()
#         self.references = references.copy()
#         self.elapsed_s = float(elapsed_s)
#         self.previous_control = None if previous_control is None else previous_control.copy()


# def _normalise_state(state):
#     state = np.asarray(state, dtype=float).copy()

#     if state.shape != (13,) or not np.all(np.isfinite(state)):
#         raise ValueError("current_state must be a finite shape-(13,) vector")
    
#     norm = np.linalg.norm(state[6:10])
#     if norm < 1e-12:
#         raise ValueError("state has an invalid quaternion")
#     state[6:10] /= norm
#     return state


def create_ocp():
    """Define costs and constraints; no separate symbolic reference vector."""
    ocp = AcadosOcp()
    ocp.model = export_quadrotor_ode_model()
    ocp.solver_options.N_horizon = N
    ocp.solver_options.tf = HORIZON

    x, u = ocp.model.x, ocp.model.u
    # if int(x.numel()) != 13 or int(u.numel()) != 4:
    #     raise ValueError("Expected 13 states and 4 controls")

    # Horizontal projection of the quadrotor's body-forward (+X) direction.
    # q is scalar-first [w,x,y,z]. Dividing by its length gives a heading
    # direction insensitive to wrap at +/-pi. At near-vertical pitch, horizontal
    # heading is physically ill-defined; monitor attitude in the simulation.
    qw, qx, qy, qz = x[6], x[7], x[8], x[9]
    forward_x = 1 - 2 * (qy*qy + qz*qz)
    forward_y = 2 * (qx*qy + qw*qz)
    length = ca.sqrt(forward_x*forward_x + forward_y*forward_y + 1e-12)
    heading_xy = ca.vertcat(forward_x / length, forward_y / length)

    output_e = ca.vertcat(x[0:6], heading_xy)  # 3 pos + 3 vel + 2 heading = 8
    output = ca.vertcat(output_e, u)  # + thrust and 3 rates = 12

    weights = np.concatenate([Q_DIAG, R_DIAG])
    if weights.shape != (12,) or np.asarray(Q_TERMINAL_DIAG).shape != (8,):
        raise ValueError("Cost weights must have sizes 8 (Q), 4 (R), 8 (terminal Q)")

    ocp.cost.cost_type = "NONLINEAR_LS"
    ocp.cost.cost_type_e = "NONLINEAR_LS"

    ocp.model.cost_y_expr = output
    ocp.model.cost_y_expr_e = output_e
    
    ocp.cost.W = np.diag(weights)
    ocp.cost.W_e = np.diag(Q_TERMINAL_DIAG)

    # Starting reference is level hover at origin, facing +X.
    ocp.cost.yref = np.array([0., 0., 0., 0., 0., 0., 1., 0.,
                              HOVER_THRUST, 0., 0., 0.])
    ocp.cost.yref_e = ocp.cost.yref[:8].copy()

    ocp.constraints.idxbu = np.arange(4)
    ocp.constraints.lbu = np.array([T_MIN, -RATE_MAX_RP, -RATE_MAX_RP, -RATE_MAX_YAW])
    ocp.constraints.ubu = np.array([T_MAX, RATE_MAX_RP, RATE_MAX_RP, RATE_MAX_YAW])

    x0 = np.zeros(13)
    x0[6] = 1.0
    ocp.constraints.x0 = x0

    return ocp


def create_solver():
    """Generate and initialize acados once, at program startup."""
    ocp = create_ocp()
    ocp.solver_options.nlp_solver_type = "SQP_RTI"
    ocp.solver_options.integrator_type = "ERK"

    ocp.solver_options.sim_method_num_stages = 4
    ocp.solver_options.sim_method_num_steps = 1
    
    ocp.solver_options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    ocp.solver_options.hessian_approx = "GAUSS_NEWTON"
    
    return AcadosOcpSolver(ocp, json_file="glide_acados_ocp.json")


def solve_mpc(solver, current_state, reference_horizon):
    """Run one MPC update and return [thrust, p_cmd, q_cmd, r_cmd].

    Validate external inputs once at this boundary. Shift the last successful
    prediction forward one stage as the next initial guess. Raise on solver
    failure rather than applying a potentially invalid command.

    After success, solver.glide_diagnostics holds solve time, deadline status,
    and maximum predicted quaternion-norm error.
    """
    state = np.asarray(current_state, dtype=float).copy()
    refs = np.asarray(reference_horizon, dtype=float)
    if state.shape != (13,) or not np.all(np.isfinite(state)):
        raise ValueError("current_state must be a finite 13-vector")
    if refs.shape != (N + 1, 12) or not np.all(np.isfinite(refs)):
        raise ValueError(f"reference_horizon must have finite shape ({N + 1}, 12)")

    # Normalize measured/simulated attitude once, before fixing the MPC x0.
    qnorm = np.linalg.norm(state[6:10])
    if qnorm < 1e-12:
        raise ValueError("current_state contains a zero quaternion")
    state[6:10] /= qnorm

    previous = getattr(solver, "glide_prediction", None)
    if previous is None:
        for k in range(N + 1):
            solver.set(k, "x", state)
        for k in range(N):
            solver.set(k, "u", np.array([HOVER_THRUST, 0., 0., 0.]))
    else:
        xs, us = previous
        for k in range(N):
            solver.set(k, "x", xs[k + 1])
        solver.set(N, "x", xs[-1])
        for k in range(N - 1):
            solver.set(k, "u", us[k + 1])
        solver.set(N - 1, "u", us[-1])

    solver.set(0, "x", state)
    solver.constraints_set(0, "lbx", state)
    solver.constraints_set(0, "ubx", state)
    for k in range(N):
        solver.cost_set(k, "yref", refs[k])
    solver.cost_set(N, "yref", refs[-1, :8])

    start = perf_counter()
    status = solver.solve()
    elapsed = perf_counter() - start
    if status != 0:
        raise RuntimeError(f"acados solve failed: status={status}, time={elapsed:.4f}s")

    xs = np.stack([solver.get(k, "x") for k in range(N + 1)])
    us = np.stack([solver.get(k, "u") for k in range(N)])
    solver.glide_prediction = (xs, us)
    solver.glide_diagnostics = {
        "wall_solve_s": elapsed,
        "deadline_missed": elapsed > HORIZON / N,
        "max_quaternion_norm_error": float(
            np.max(np.abs(np.linalg.norm(xs[:, 6:10], axis=1) - 1.0))
        ),
    }
    return us[0].copy()


def get_last_diagnostics(solver):
    """Returns measured wall time, deadline status, and predicted quaternion drift."""
    previous = _HISTORY.get(id(solver))
    return {} if previous is None else previous[3].copy()
