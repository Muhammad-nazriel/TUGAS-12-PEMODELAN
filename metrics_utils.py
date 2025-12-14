import pandas as pd

def make_metrics_table(euler_pack, rk_pack, stiff_pack, stiff_name):
    """
    euler_pack: (t_e, y_e, status_e)
    rk_pack: (sol_rk, time_rk)
    stiff_pack: (sol_st, time_st)
    """
    t_e, y_e, status_e = euler_pack
    sol_rk, time_rk = rk_pack
    sol_st, time_st = stiff_pack

    rows = [
        {"Metode": "Euler (manual)", "Waktu (detik)": None, "nfev": None,
         "Jumlah Titik": len(t_e), "Status": status_e},
        {"Metode": "RK45", "Waktu (detik)": round(time_rk, 6), "nfev": int(sol_rk.nfev),
         "Jumlah Titik": len(sol_rk.t), "Status": "Berhasil" if sol_rk.success else "Gagal"},
        {"Metode": stiff_name, "Waktu (detik)": round(time_st, 6), "nfev": int(sol_st.nfev),
         "Jumlah Titik": len(sol_st.t), "Status": "Berhasil" if sol_st.success else "Gagal"},
    ]
    return pd.DataFrame(rows)
