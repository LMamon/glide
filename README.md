# GLIDE

Nonlinear Model Predictive Control (NMPC) for 3D quadrotor trajectory tracking using CasADi and acados.

## Overview

GLIDE implements closed-loop trajectory tracking using nonlinear quadrotor dynamics, cubic spline reference generation, and constrained optimal control.

The simulation tracks a 3D figure-eight trajectory while recording vehicle states, control inputs, tracking error, solver latency, and deadline violations.

## Demo

[Flight simulation](glide_demo.mp4)

## Performance

Benched over 8laps . acados was compiled without OpenMP.

| Metric | Result |
|---|---:|
| Solver build time | 255.04 ms |
| Mean solver latency | 0.294 ms |
| P95 solver latency | 0.384 ms |
| Maximum solver latency | 2.521 ms |
| Mean position error | 9.33 cm |
| Mean position error (t ≥ 5s) | 5.36 cm |
| Position RMSE (t ≥ 5s) | 6.10 cm |
| Missed control deadlines | 0 / 586 |

Full simulation metrics are available in `glide_flight.csv`.

## Installation

Create a Python environment and install dependencies:

```bash
conda create -n glide python=3.11
conda activate glide
pip install -r requirements.txt
```

GLIDE requires a native installation of acados and its Python interface.

Follow the [official acados installation guide](https://docs.acados.org/installation/index.html).

Tested acados commit:

`77aebe195a686c736bf769fd06ea66e4694bf86a`

## Stack

- Python
- CasADi
- acados
- NumPy
- SciPy
- Matplotlib


## Related 

> D. Falanga, P. Foehn, P. Lu, D. Scaramuzza, "PAMPC: Perception-Aware Model Predictive Control for Quadrotors," IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2018.
