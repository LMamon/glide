"""
Numerical plant simulation for quadrotor dynamics.

Uses an independent acados explicit Runge-Kutta (ERK) integrator
to propagate the simulated vehicle state under control inputs
computed by the NMPC solver.
"""

from acados_template import AcadosSim, AcadosSimSolver

from config.dynamics import export_quadrotor_ode_model
from config.quaternion import normalize_state_quaternion

PLANT_DT = 0.004  # 250 Hz; MPC updates separately at 10 Hz.


def create_plant():
    """Generate one reusable 4 ms ERK integrator for the 13-state model."""
    sim = AcadosSim()
    sim.model = export_quadrotor_ode_model()
    sim.solver_options.T = PLANT_DT
    sim.solver_options.integrator_type = "ERK"
    sim.solver_options.num_stages = 4
    sim.solver_options.num_steps = 1
    return AcadosSimSolver(sim, json_file="glide_plant.json")


def step_plant(plant, state, control):
    """Apply a held MPC command for 4 ms and return the next physical state."""
    plant.set("x", state)
    plant.set("u", control)
    status = plant.solve()
    if status != 0:
        raise RuntimeError(f"Plant integration failed: status={status}")
    return normalize_state_quaternion(plant.get("x"))
