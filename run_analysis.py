import numpy as np
import matplotlib.pyplot as plt
from ode_models import vanderpol
from explicit_methods import euler_explicit
from solver_utils import run_solve_ivp
from metrics_utils import make_metrics_table

def main():
    # Inisialisasi parameter
    mu = 1000.0
    y0 = [2.0, 0.0]
    t0, t_end = 0.0, 50.0
    h = 0.01
    
    print("1. Menjalankan metode Euler eksplisit...")
    t_e, y_e, status_e = euler_explicit(vanderpol, t0, t_end, y0, h, args=(mu,), blow_up=1e6)
    print(f"   Status: {status_e}, Jumlah titik: {len(t_e)}")
    
    # Plot hasil Euler
    plt.figure(figsize=(10, 5))
    plt.plot(t_e, y_e[:, 0])
    plt.title(f"Metode Euler (mu={mu}, h={h}) | Status: {status_e}")
    plt.xlabel("Waktu (t)")
    plt.ylabel("y1")
    plt.grid(True)
    plt.savefig('euler_result.png')
    print("   Hasil plot disimpan sebagai 'euler_result.png'")
    
    print("\n2. Menjalankan metode RK45 dan Radau...")
    def ode_fun(t, y):
        return vanderpol(t, y, mu)
    
    sol_rk, time_rk = run_solve_ivp(ode_fun, (t0, t_end), y0, method="RK45")
    sol_st, time_st = run_solve_ivp(ode_fun, (t0, t_end), y0, method="Radau")
    
    print(f"   RK45 - Status: {sol_rk.success}, Waktu: {time_rk:.4f} detik, Jumlah titik: {len(sol_rk.t)}")
    print(f"   Radau - Status: {sol_st.success}, Waktu: {time_st:.4f} detik, Jumlah titik: {len(sol_st.t)}")
    
    # Plot perbandingan RK45 dan Radau
    plt.figure(figsize=(10, 5))
    plt.plot(sol_rk.t, sol_rk.y[0], label="RK45")
    plt.plot(sol_st.t, sol_st.y[0], label="Radau")
    plt.title(f"Perbandingan solve_ivp (mu={mu})")
    plt.xlabel("Waktu (t)")
    plt.ylabel("y1")
    plt.legend()
    plt.grid(True)
    plt.savefig('comparison_result.png')
    print("   Hasil plot perbandingan disimpan sebagai 'comparison_result.png'")
    
    # Plot phase plane untuk Radau
    plt.figure(figsize=(8, 8))
    plt.plot(sol_st.y[0], sol_st.y[1])
    plt.title("Phase Plane (Metode Radau)")
    plt.xlabel("y1")
    plt.ylabel("y2")
    plt.grid(True)
    plt.axis('equal')
    plt.savefig('phase_plane.png')
    print("   Hasil plot phase plane disimpan sebagai 'phase_plane.png'")
    
    # Membuat tabel metrik
    print("\n3. Membuat tabel metrik...")
    df_metrics = make_metrics_table(
        (t_e, y_e, status_e), 
        (sol_rk, time_rk), 
        (sol_st, time_st), 
        "Radau"
    )
    print("\nTabel Metrik:")
    print(df_metrics)
    
    print("\nAnalisis selesai. Hasil telah disimpan dalam file gambar.")

if __name__ == "__main__":
    main()
