import csv

import numpy as np

from config.gates import GATES_CENTERS
from config.mpc_params import DT, REFERENCE_SPEED
from mpc_controller import create_solver, solve_mpc
from plant import PLANT_DT, create_plant, step_plant
from reference import PATH_LENGTH_M, build_reference_horizon
from viewer import save_animation

LAPS = 8
FPS = 60


def main():
    """Simulate flight, log telemetry, and export a 60 FPS video."""
    steps_per_control = round(DT / PLANT_DT)

    if not np.isclose(steps_per_control * PLANT_DT, DT):
        raise ValueError("Plant timestep must divide the MPC timestep")

    solver = create_solver()
    plant = create_plant()

    state = np.zeros(13)
    state[:3] = GATES_CENTERS[0]
    state[6] = 1.0

    duration = LAPS * PATH_LENGTH_M / REFERENCE_SPEED
    control_steps = int(np.ceil(duration / DT))

    # Record plant states at 250 Hz.
    states = [state.copy()]

    with open("glide_flight.csv", "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([
            "time_s",
            *[f"x{i}" for i in range(13)],
            "thrust_N", "p_cmd", "q_cmd", "r_cmd",
            "ref_x", "ref_y", "ref_z",
            "position_error_m",
            "solve_wall_s",
            "deadline_missed",
            "max_predicted_quaternion_norm_error",
            "reference_speed_mps",
            "actual_speed_mps",
            "error_x", "error_y", "error_z",
        ])

        for k in range(control_steps):
            t = k * DT
            refs = build_reference_horizon(REFERENCE_SPEED * t)

            try:
                command = solve_mpc(solver, state, refs)
            except RuntimeError:
                np.savez(
                    "glide_failure.npz",
                    time_s=t,
                    state=state,
                    references=refs,
                )
                raise

            diagnostics = getattr(solver, "glide_diagnostics", None)

            if diagnostics is None:
                from mpc_controller import get_last_diagnostics
                diagnostics = get_last_diagnostics(solver)

            position_error = refs[0, :3] - state[:3]
            error = float(np.linalg.norm(position_error))

            reference_speed = float(np.linalg.norm(refs[0, 3:6]))
            actual_speed = float(np.linalg.norm(state[3:6]))

            writer.writerow([
                t,
                *state,
                *command,
                *refs[0, :3],
                error,
                diagnostics.get("wall_solve_s", 0.0),
                int(diagnostics.get("deadline_missed", False)),
                diagnostics.get(
                    "max_quaternion_norm_error",
                    diagnostics.get("max_predicted_quaternion_norm_error", 0.0),
                ),
                reference_speed,
                actual_speed,
                *position_error,
            ])

            # Integrate plant at 250 Hz.
            for _ in range(steps_per_control):
                state = step_plant(plant, state, command)
                states.append(state.copy())

            if k % 50 == 0:
                print(
                    f"t={t:6.1f}s  "
                    f"position error={error:.2f}m  "
                    f"solve={diagnostics.get('wall_solve_s', 0.0)*1000:.1f}ms"
                )

    print("Simulation complete. Rendering video...")

    save_animation(
        states=np.asarray(states),
        plant_dt=PLANT_DT,
        fps=FPS,
        output="glide_demo.mp4",
    )

    print("Flight log: glide_flight.csv")
    print("Video: glide_demo.mp4")


if __name__ == "__main__":
    main()