import numpy as np

def vanderpol(t, y, mu: float):
    """
    Van der Pol oscillator:
    y[0] = y1 (posisi)
    y[1] = y2 (kecepatan)
    """
    y1, y2 = float(y[0]), float(y[1])
    dy1 = y2
    dy2 = mu * (1.0 - y1**2) * y2 - y1
    return np.array([dy1, dy2], dtype=float)
