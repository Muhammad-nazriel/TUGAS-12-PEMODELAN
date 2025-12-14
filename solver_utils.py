import time
import numpy as np
from scipy.integrate import solve_ivp

def run_solve_ivp(fun, t_span, y0, method, rtol=1e-6, atol=1e-9, max_step=float('inf')):
    """
    Wrapper solve_ivp + timing.
    """
    start = time.perf_counter()
    sol = solve_ivp(
        fun=fun,
        t_span=(float(t_span[0]), float(t_span[1])),
        y0=np.array(y0, dtype=float),
        method=method,
        rtol=rtol,
        atol=atol,
        max_step=max_step
    )
    elapsed = time.perf_counter() - start
    return sol, elapsed
