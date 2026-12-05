import numpy as np
import matplotlib.pyplot as plt

from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.animation import FuncAnimation, FFMpegWriter

from config.frame_geometry import BODY_SIZE
from config.gates import GATES_CENTERS
from config.mpc_params import REFERENCE_SPEED

from reference import build_reference_horizon, generate_reference

def draw_quadrotor(ax, position, quaternion=None, artists=None):
    """Draw/update the quadrotor using its full body-to-world orientation.

    ``quaternion`` is scalar-first [w, x, y, z], matching the 13-state plant.
    Rotate the simple rectangular body (green top, red bottom) and red +X heading line.
    Reuse ``artists`` to update an existing drawing without adding objects.
    """
    position = np.asarray(position, dtype=float)
    if quaternion is None:
        quaternion = np.array([1., 0., 0., 0.])
    w, x, y, z = quaternion
    # Body FLU -> world ENU rotation, consistent with config/dynamics.py.
    R = np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ])

    def transform(points):
        """Convert body-frame vertices into world coordinates."""
        return np.asarray(points) @ R.T + position

    hx, hy, hz = BODY_SIZE / 2
    corners = transform(np.array([
        [-hx, -hy, -hz], [hx, -hy, -hz],
        [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy, hz], [hx, -hy, hz],
        [hx, hy, hz], [-hx, hy, hz],
    ]))
    faces = [corners[idx] for idx in (
        [0, 1, 2, 3], [4, 5, 6, 7],
        [0, 1, 5, 4], [1, 2, 6, 5],
        [2, 3, 7, 6], [3, 0, 4, 7],
    )]

    forward = transform([[0, 0, 0], [0.4, 0, 0]])

    if artists is None:
        body = Poly3DCollection(
            faces, facecolors=["red", "green", "dimgray", "dimgray", "dimgray", "dimgray"],
            edgecolor="black", alpha=0.85,
        )
        ax.add_collection3d(body)
        heading = ax.plot(*forward.T, color="red", linewidth=3)[0]
        return body, heading

    body, heading = artists
    body.set_verts(faces)
    heading.set_data_3d(forward[:, 0], forward[:, 1], forward[:, 2])
    return artists


def show_scene(reference, gates):
    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")

    # reference trajectory
    ax.plot(reference[:, 0],
            reference[:, 1],
            reference[:, 2],
            color="dodgerblue",
            linewidth=2,
            label="Reference")

    ax.scatter(gates[:, 0],
                gates[:, 1],
                gates[:, 2],
                color="orange",
                s=45,
                label="Gate Centers")

    for i, (x, y, z) in enumerate(gates, start=1):
        ax.text(x, y, z + 0.2, f"G{i}")

    # spawn at first gate
    draw_quadrotor(ax, position=gates[0])

    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")
    ax.set_title("GLIDE — 3D Figure-Eight Reference")
    ax.set_box_aspect((12, 8, 4))
    ax.legend()
    
    plt.show()


def create_display(path, gates, initial_state):
    """Create the flight animation and telemetry plots."""
    plt.ion()

    fig = plt.figure(figsize=(15, 8), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1.4, 1])

    ax3d = fig.add_subplot(grid[:, 0], projection="3d")
    ax_speed = fig.add_subplot(grid[0, 1])
    ax_error = fig.add_subplot(grid[1, 1])

    # 3D flight
    ax3d.plot(*path.T, label="Reference", color="tab:blue", alpha=0.65)
    ax3d.scatter(*gates.T, label="Waypoints", color="tab:orange")

    trace, = ax3d.plot([], [], [], label="Vehicle", color="tab:purple")
    vehicle = draw_quadrotor(
        ax3d, initial_state[:3], quaternion=initial_state[6:10]
    )

    ax3d.set(
        xlabel="X [m]",
        ylabel="Y [m]",
        zlabel="Z [m]",
        title="GLIDE — NMPC Trajectory Tracking",
    )
    ax3d.set_box_aspect((12, 8, 4))
    ax3d.legend()

    # Speed tracking
    speed_ref, = ax_speed.plot([], [], label="Reference", color="tab:blue")
    speed_actual, = ax_speed.plot([], [], label="Actual", color="tab:orange")

    ax_speed.set(
        xlabel="Time [s]",
        ylabel="Speed [m/s]",
        title="Speed Tracking",
    )
    ax_speed.legend()
    ax_speed.grid(True, alpha=0.3)

    # Position tracking error
    error_lines = [
        ax_error.plot([], [], label=label, color=color)[0]
        for label, color in [
            ("ex", "tab:blue"),
            ("ey", "tab:orange"),
            ("ez", "tab:green"),
            ("Total", "tab:purple"),
        ]
    ]

    ax_error.axhline(0, color="black", linewidth=0.8, alpha=0.5)
    ax_error.set(
        xlabel="Time [s]",
        ylabel="Error [m]",
        title="Position Tracking Error",
    )
    ax_error.legend()
    ax_error.grid(True, alpha=0.3)

    plt.show(block=False)

    return fig, trace, vehicle, (speed_ref, speed_actual), error_lines


def update_display(fig, trace, vehicle, positions, state, telemetry, lines):
    """Update flight animation, speed, and tracking error."""
    xyz = np.asarray(positions)

    trace.set_data(xyz[:, 0], xyz[:, 1])
    trace.set_3d_properties(xyz[:, 2])

    draw_quadrotor(
        fig.axes[0],
        state[:3],
        quaternion=state[6:10],
        artists=vehicle,
    )

    times = np.asarray(telemetry["time"])
    speeds = np.asarray(telemetry["speed"])
    errors = np.asarray(telemetry["error"])

    if len(times):
        speed_ref, speed_actual = lines[0]
        speed_ref.set_data(times, speeds[:, 0])
        speed_actual.set_data(times, speeds[:, 1])

        total_error = np.linalg.norm(errors, axis=1)

        for line, values in zip(
            lines[1],
            [errors[:, 0], errors[:, 1], errors[:, 2], total_error],
        ):
            line.set_data(times, values)

        for ax in fig.axes[1:]:
            ax.relim()
            ax.autoscale_view()

    fig.canvas.draw_idle()
    plt.pause(0.001)


def save_animation(states, plant_dt, fps=60, output="glide_demo.mp4"):
    """Render recorded plant states to a smooth MP4."""

    states = np.asarray(states)
    times = np.arange(len(states)) * plant_dt
    duration = times[-1]

    # Sample the recorded flight at the video's frame rate.
    frame_times = np.arange(
        0.0,
        duration,
        1.0 / fps,
    )

    # Use nearest recorded plant state.
    frame_indices = np.clip(
        np.rint(frame_times / plant_dt).astype(int),
        0,
        len(states) - 1,
    )

    frame_states = states[frame_indices]

    # Evaluate time-aligned references for each video frame.
    references = np.asarray([
        build_reference_horizon(REFERENCE_SPEED * t)[0]
        for t in frame_times
    ])

    positions = frame_states[:, :3]
    velocities = frame_states[:, 3:6]

    reference_positions = references[:, :3]
    reference_velocities = references[:, 3:6]

    actual_speed = np.linalg.norm(velocities, axis=1)
    reference_speed = np.linalg.norm(reference_velocities, axis=1)

    errors = reference_positions - positions
    total_error = np.linalg.norm(errors, axis=1)

    # Figure layout
    fig = plt.figure(figsize=(15, 8))
    grid = fig.add_gridspec(
        2, 2,
        width_ratios=[1.4, 1],
        wspace=0.3,
        hspace=0.35,
    )

    ax3d = fig.add_subplot(grid[:, 0], projection="3d")
    ax_speed = fig.add_subplot(grid[0, 1])
    ax_error = fig.add_subplot(grid[1, 1])

    # 3D flight
    path = generate_reference()

    ax3d.plot(
        *path.T,
        label="Reference",
        color="tab:blue",
        alpha=0.65,
    )

    ax3d.scatter(
        *GATES_CENTERS.T,
        label="Waypoints",
        color="tab:orange",
    )

    trace, = ax3d.plot(
        [], [], [],
        label="Vehicle",
        color="tab:purple",
    )

    vehicle = draw_quadrotor(
        ax3d,
        positions[0],
        quaternion=frame_states[0, 6:10],
    )

    ax3d.set(
        xlabel="X [m]",
        ylabel="Y [m]",
        zlabel="Z [m]",
        title="GLIDE — NMPC Trajectory Tracking",
    )

    ax3d.set_box_aspect((12, 8, 4))
    ax3d.legend()

    # Speed graph
    speed_ref_line, = ax_speed.plot(
        [], [],
        label="Reference",
        color="tab:blue",
    )

    speed_actual_line, = ax_speed.plot(
        [], [],
        label="Actual",
        color="tab:orange",
    )

    ax_speed.set(
        xlabel="Time [s]",
        ylabel="Speed [m/s]",
        title="Speed Tracking",
        xlim=(0, duration),
    )

    ax_speed.set_ylim(
        0,
        max(actual_speed.max(), reference_speed.max()) * 1.1,
    )

    ax_speed.legend()
    ax_speed.grid(True, alpha=0.3)

    # Position error graph
    error_lines = [
        ax_error.plot([], [], label=label, color=color)[0]
        for label, color in [
            ("ex", "tab:blue"),
            ("ey", "tab:orange"),
            ("ez", "tab:green"),
            ("Total", "tab:purple"),
        ]
    ]

    error_values = [
        errors[:, 0],
        errors[:, 1],
        errors[:, 2],
        total_error,
    ]

    error_limit = max(np.max(np.abs(errors)), total_error.max()) * 1.1

    ax_error.set(
        xlabel="Time [s]",
        ylabel="Error [m]",
        title="Position Tracking Error",
        xlim=(0, duration),
        ylim=(-error_limit, error_limit),
    )

    ax_error.axhline(0, color="black", linewidth=0.8, alpha=0.5)
    ax_error.legend()
    ax_error.grid(True, alpha=0.3)

    def update(frame):
        """Draw one video frame."""
        state = frame_states[frame]
        xyz = positions[:frame + 1]

        # Vehicle trajectory
        trace.set_data(xyz[:, 0], xyz[:, 1])
        trace.set_3d_properties(xyz[:, 2])

        draw_quadrotor(
            ax3d,
            state[:3],
            quaternion=state[6:10],
            artists=vehicle,
        )

        # Speed
        t = frame_times[:frame + 1]

        speed_ref_line.set_data(
            t,
            reference_speed[:frame + 1],
        )

        speed_actual_line.set_data(
            t,
            actual_speed[:frame + 1],
        )

        # Position error
        for line, values in zip(error_lines, error_values):
            line.set_data(t, values[:frame + 1])

        return (
            trace,
            speed_ref_line,
            speed_actual_line,
            *error_lines,
        )

    animation = FuncAnimation(
        fig,
        update,
        frames=len(frame_times),
        interval=1000 / fps,
        blit=False,
    )

    writer = FFMpegWriter(
        fps=fps,
        codec="libx264",
        bitrate=5000,
        extra_args=["-pix_fmt", "yuv420p"],
    )

    animation.save(
        output,
        writer=writer,
        dpi=120,
    )

    plt.close(fig)