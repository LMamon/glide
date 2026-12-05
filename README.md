# GLIDE — Quadrotor Trajectory Tracking NMPC

Nonlinear Model Predictive Control (NMPC) for 3D quadrotor trajectory tracking using CasADi and acados-generated C solvers. 

[Flight Demo0](glide_demo.mp4)

[![Flight Demo](https://img.youtube.com/vi/2wjCpmeJPcc/maxresdefault.jpg)](https://youtu.be/2wjCpmeJPcc)

under research/experimentation

## Architecture

GLIDE implements closed-loop trajectory tracking using a 13-state quaternion-based quadrotor model and a multi-rate control architecture.

- Periodic cubic splines with numerical arc-length parameterization.
- Nonlinear least-squares optimization of position, velocity, and path-tangent heading.
- Constrained collective thrust and body-rate commands.
- Receding-horizon optimization with shifted state and control warm starts.
- Independent numerical plant integration.
- Runtime monitoring of solver latency, quaternion drift, and solver failures.

| Parameter | Configuration |
|---|---|
| Prediction horizon | 2 s |
| Prediction intervals | 20 |
| Control frequency | 10 Hz |
| Plant integration | 250 Hz |
| Reference speed | 5 m/s |
| NLP solver | SQP-RTI |
| QP solver | Partial-condensing HPIPM |
| Hessian approximation | Gauss-Newton |
| Integrator | Four-stage ERK |

## Performance

Benchmarked on Apple M3 Pro with 18 GB of unified memory, tracking a 3D figure-eight trajectory at 5 m/s with a 10 Hz control loop. acados was compiled without OpenMP.

| Metric | Result |
|---|---:|
| Solver build time | 255.04 ms |
| Mean solver latency | 0.294 ms |
| P95 solver latency | 0.384 ms |
| Maximum solver latency | 2.521 ms |
| Mean position error | 9.33 cm |
| Mean position error (t ≥ 5s) | 5.36 cm |
| Position RMSE (t ≥ 5s) | 6.10 cm |
| Missed solver deadlines | 0 / 586 |

Full benchmark telemetry is available in [glide_flight.csv](glide_flight.csv).

Results represent nominal closed-loop simulation with ground-truth state feedback. Latency measurements reflect solver execution time.

## Installation

### Dependencies

- Python 3.11
- Conda
- CasADi
- acados
- FFmpeg
- CMake and C compiler

### Environment Setup

```bash
git clone https://github.com/LMamon/glide.git
cd glide

conda create -n glide -c conda-forge python=3.11 ffmpeg
conda activate glide
pip install -r requirements.txt
```

### acados

Follow the [official acados installation instructions](https://docs.acados.org/installation/index.html) to build the native solver and configure the required environment variables.

Tested commit: `77aebe195a686c736bf769fd06ea66e4694bf86a`

Install the Python interface within the activated GLIDE environment:

```bash
pip install -e /path/to/acados/interfaces/acados_template
```

## Usage

```bash
conda activate glide
python main.py
```

The simulation generates and compiles the solvers, executes trajectory tracking, records telemetry, and renders a 60 FPS flight demonstration.

| Output | Description |
|---|---|
| `glide_flight.csv` | Flight telemetry and solver diagnostics |
| `glide_demo.mp4` | 3D flight visualization |
| `glide_failure.npz` | Diagnostic snapshot on solver failure |

## Configuration

Controller weights, prediction horizon, reference speed, and control constraints can be modified in [`config/mpc_params.py`](config/mpc_params.py).

Reference waypoints are defined in [`config/gates.py`](config/gates.py).

## Repository Layout

```text
glide/
├── config/
│   ├── dynamics.py
│   ├── frame_geometry.py
│   ├── gates.py
│   ├── mpc_params.py
│   └── quaternion.py
├── main.py                # Closed-loop simulation
├── mpc_controller.py      # NMPC formulation and solver
├── plant.py               # Numerical plant integration
├── reference.py           # Reference horizon generation
├── trajectory_baseline.py # Spline kinematic analysis
├── viewer.py              # Visualization and video export
├── glide_flight.csv
├── glide_demo.mp4
└── requirements.txt
```

## Related Work

D. Falanga, P. Foehn, P. Lu, D. Scaramuzza,
"Perception-Aware Model Predictive Control for Quadrotors,"
IEEE/RSJ International Conference on Intelligent Robots
and Systems (IROS), 2018.
