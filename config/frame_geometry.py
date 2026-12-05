import numpy as np

BODY_SIZE = np.array([0.47, 0.47, 0.11])

ROTOR_RADIUS = 0.128

ROTOR_POSITIONS = np.array([
    [0.0935, -0.107, 0.03],
    [-0.0935, 0.107, 0.03],
    [0.0935, 0.107, 0.03],
    [-0.0935, -0.107, 0.03],
])

MASS = 1.55

INERTIA = np.diag([0.029125, 0.029125, 0.055225])