import casadi as ca
from acados_template import AcadosModel

from .frame_geometry import MASS

# Physical parameters
GRAVITY = 9.81

# Assumed closed-loop body-rate response times [s]
# Illustrative values; validate against PX4 SIL later.
TAU_RP = 0.10  # roll/pitch rate response time [s]
TAU_YAW = 0.15  # yaw rate response time [s]


def export_quadrotor_ode_model() -> AcadosModel:
    """
    13-state quadrotor dynamics with quaternion attitude.

    World frame: ENU (Z up)
    Body frame: FLU (X forward, Y left, Z up)

    States:
        [x, y, z,
         vx, vy, vz,
         qw, qx, qy, qz,
         p, q, r]

    Inputs:
        [T, p_cmd, q_cmd, r_cmd]

    T: collective thrust [N]
    p_cmd, q_cmd, r_cmd: commanded body rates [rad/s]

    The body-rate response approximates an inner rate controller
    using first-order lag dynamics.
    """

    # state variables
    x = ca.SX.sym("x", 13)

    velocity = x[3:6]   # linear velocity (vx, vy, vz)
    quat = x[6:10]   # orientation (quaternion)
    omega = x[10:13]   # angular velocity (roll, pitch, yaw rates)

    qw, qx, qy, qz = quat[0], quat[1], quat[2], quat[3]
    p, q, r = omega[0], omega[1], omega[2]

    # control inputs
    u = ca.SX.sym("u", 4) # 4element control vector

    T = u[0]  # collective thrust
    omega_cmd = u[1:4]  # commanded angular rates (roll, pitch, yaw) [rad/s]

    # state derivative symbols
    xdot = ca.SX.sym("xdot", 13) # time derivativeds of the 13 states


    # quaternion rotation matrix 
    # 3x3 rotation matrix: body frame > world frame
    R = ca.vertcat(
        ca.horzcat(
            1 - 2 * (qy**2 + qz**2),
            2 * (qx*qy - qw*qz),
            2 * (qx*qz + qw*qy),
        ),
        ca.horzcat(
            2 * (qx*qy + qw*qz),
            1 - 2 * (qx**2 + qz**2),
            2 * (qy*qz - qw*qx),
        ),
        ca.horzcat(
            2 * (qx*qz - qw*qy),
            2 * (qy*qz + qw*qx),
            1 - 2 * (qx**2 + qy**2),
        ),
    )

    # translational dynamics
    thrust_body = ca.vertcat(0, 0, T)  # Thrust vector in body frame [N]
    gravity_world = ca.vertcat(0, 0, -GRAVITY)  # gravity acceleration in world frame [m/s^2]

    acceleration = R @ thrust_body / MASS + gravity_world  # linear acceleration

    # quaternion kinematics
    # rate of change of orientation from body angular velocity 
    quat_dot = 0.5 * ca.vertcat(
        -qx*p - qy*q - qz*r,
         qw*p + qy*r - qz*q,
         qw*q + qz*p - qx*r,
         qw*r + qx*q - qy*p,
    )

    # body-rate dynamics
    tau = ca.vertcat(TAU_RP, TAU_RP, TAU_YAW)  # roll, pitch, yaw response time consts [s]

    omega_dot = (omega_cmd - omega) / tau  # angular acceleration [rad/s^2]

    # complete state-space model
    f_expl = ca.vertcat(
        velocity,
        acceleration,
        quat_dot,
        omega_dot,
    )

    # acados model
    model = AcadosModel() # plant

    model.name = "quadrotor"

    model.x = x
    model.xdot = xdot
    model.u = u

    model.f_expl_expr = f_expl
    model.f_impl_expr = xdot - f_expl

    model.x_labels = [
        "x [m]", "y [m]", "z [m]",
        "vx [m/s]", "vy [m/s]", "vz [m/s]",
        "qw", "qx", "qy", "qz",
        "p [rad/s]", "q [rad/s]", "r [rad/s]",
    ]

    model.u_labels = [
        "T [N]",
        "p_cmd [rad/s]",
        "q_cmd [rad/s]",
        "r_cmd [rad/s]",
    ]

    model.t_label = "t [s]"

    return model