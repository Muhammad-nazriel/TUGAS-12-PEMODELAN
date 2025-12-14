import numpy as np

def euler_explicit(f, t0, t_end, y0, h, args=(), blow_up=1e6):
    """
    Euler eksplisit manual untuk menunjukkan instability pada stiff ODE.

    Return:
      t: np.ndarray
      y: np.ndarray shape (n, dim)
      status: str
    """
    if h <= 0:
        raise ValueError("h harus > 0")

    n = int(np.floor((t_end - t0) / h)) + 1
    t = np.linspace(t0, t0 + h*(n-1), n)

    y0 = np.array(y0, dtype=float)
    y = np.zeros((n, y0.size), dtype=float)
    y[0] = y0

    for i in range(n - 1):
        y[i+1] = y[i] + h * np.asarray(f(t[i], y[i], *args), dtype=float)

        if np.any(np.isnan(y[i+1])) or np.any(np.isinf(y[i+1])):
            return t[:i+2], y[:i+2], "Gagal (NaN/Inf)"

        if np.max(np.abs(y[i+1])) > blow_up:
            return t[:i+2], y[:i+2], "Gagal (Divergen/meledak)"

    return t, y, "Berhasil"
