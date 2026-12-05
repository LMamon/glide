import numpy as np

def normalize_quaternion(q):
    """Normalize a scalar-first quaternion [w, x, y, z]."""

    q = np.asarray(q, dtype=float)

    if q.shape != (4,):
        raise ValueError("Quaternion must have shape (4,)")

    norm = np.linalg.norm(q)

    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Cannot normalize an invalid quaternion")

    return q / norm


def normalize_state_quaternion(state):
    """Return a state with its quaternion normalized."""

    state = np.asarray(state, dtype=float).copy()

    if state.shape != (13,):
        raise ValueError("State must have shape (13,)")

    state[6:10] = normalize_quaternion(state[6:10])

    return state