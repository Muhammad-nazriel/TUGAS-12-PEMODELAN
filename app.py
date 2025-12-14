import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import style

# Import fungsi-fungsi kustom
from ode_models import vanderpol
from explicit_methods import euler_explicit
from solver_utils import run_solve_ivp
from plotting_utils import plot_series, plot_compare, plot_phase
from metrics_utils import make_metrics_table

# Konfigurasi halaman
st.set_page_config(
    page_title="Simulasi ODE Kaku (Van der Pol)",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS kustom untuk tampilan yang lebih baik
st.markdown("""
<style>
    /* Global Styles */
    :root {
        --primary-bg: #0A0A0A;
        --secondary-bg: #1A1A1A;
        --text-color: #F5F5F5;
    }
    
    /* Apply dark theme to main content */
    .stApp {
        background-color: var(--primary-bg);
        color: var(--text-color);
    }
    
    /* Sidebar */
    .css-1d391kg, .css-1vq4p4l {
        background-color: var(--secondary-bg) !important;
    }
    
    /* Buttons */
    .stButton>button {
        background-color: #1E88E5;
        color: white !important;
        border: none !important;
        border-radius: 4px;
        padding: 0.5rem 1rem;
        transition: all 0.3s;
        font-weight: 500;
    }
    
    .stButton>button:hover {
        background-color: #1565C0;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.3);
    }
    
    /* Input fields */
    .stTextInput>div>div>input, 
    .stNumberInput>div>div>input,
    .stSelectbox>div>div>select,
    .stSlider>div>div>div>div>div,
    .stSlider>div>div>div>div>div>div {
        background-color: #1E1E1E !important;
        color: #F5F5F5 !important;
        border: 1px solid #333 !important;
    }
    
    /* Fix for number input arrows */
    input[type=number]::-webkit-inner-spin-button, 
    input[type=number]::-webkit-outer-spin-button { 
        -webkit-appearance: none;
        margin: 0;
    }
    
    /* Slider */
    .stSlider>div>div>div>div {
        background-color: #1E88E5 !important;
    }
    
    /* Text and Headers */
    h1, h2, h3, h4, h5, h6, p, label, .stMarkdown, .stText, .stAlert, .stException {
        color: #F5F5F5 !important;
    }
    
    /* Fix for code blocks */
    pre, code {
        background-color: #2D2D2D !important;
        color: #F5F5F5 !important;
        border-radius: 4px;
        padding: 0.5em;
    }
    
    /* Cards and Containers */
    .st-bx, .stAlert, .stException, .stDataFrame, .stTable {
        background-color: #1E1E1E !important;
        border-radius: 8px;
        padding: 1rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.2);
        border: 1px solid #333;
    }
    
    /* Fix for dataframes */
    .stDataFrame {
        background-color: transparent !important;
    }
    
    /* Fix for expanders */
    .streamlit-expanderHeader {
        color: #F5F5F5 !important;
    }
    
    /* Fix for progress bar */
    .stProgress > div > div > div > div {
        background-color: #1E88E5 !important;
    }
</style>
""", unsafe_allow_html=True)

# Judul aplikasi
st.markdown("""
<div style="text-align: center; margin-bottom: 2rem;">
    <h1 style="color: #1E88E5; font-weight: 700;">SIMULASI OSILATOR VAN DER POL</h1>
    <p style="color: #B0BEC5;">Visualisasi Solusi Persamaan Diferensial Kaku</p>
</div>
""", unsafe_allow_html=True)

# Konfigurasi style matplotlib untuk tema gelap
plt.style.use('dark_background')
params = {
    'figure.facecolor': '#1E1E1E',
    'axes.facecolor': '#1E1E1E',
    'savefig.facecolor': '#1E1E1E',
    'axes.edgecolor': '#666666',
    'axes.labelcolor': 'white',
    'text.color': 'white',
    'xtick.color': 'white',
    'ytick.color': 'white',
    'grid.color': '#333333',
    'figure.titlesize': 'large',
    'axes.titlesize': 'medium',
    'axes.labelsize': 'small',
    'xtick.labelsize': 'small',
    'ytick.labelsize': 'small',
    'legend.fontsize': 'small',
    'legend.facecolor': '#2D2D2D',
    'legend.edgecolor': '#3D3D3D',
}
plt.rcParams.update(params)

# Sidebar dengan parameter
with st.sidebar:
    st.markdown("### ⚙️ Parameter Sistem")
    
    st.markdown("#### 🎛️ Parameter Dasar")
    mu = st.selectbox("μ (Koefisien Kekakuan)", [1.0, 10.0, 100.0, 1000.0], index=3, 
                     help="Nilai μ yang lebih besar membuat sistem lebih kaku")
    
    col1, col2 = st.columns(2)
    with col1:
        y0_0 = st.number_input("y₀ (Posisi Awal)", value=2.0, step=0.1, format="%.2f")
    with col2:
        y0_1 = st.number_input("y'₀ (Kecepatan Awal)", value=0.0, step=0.1, format="%.2f")
    y0 = [y0_0, y0_1]
    
    st.markdown("---")
    st.markdown("#### ⏱️ Waktu Simulasi")
    t_end = st.slider("Durasi Simulasi (t_end)", 
                     min_value=1.0, 
                     max_value=5000.0, 
                     value=3000.0 if mu >= 1000 else 20.0, 
                     step=10.0,
                     help="Durasi simulasi dalam detik")

    st.markdown("---")
    st.markdown("#### 📉 Metode Euler (Eksplisit)")
    h = st.slider("Ukuran Langkah (h)", 
                 min_value=1e-5, 
                 max_value=0.1, 
                 value=0.01, 
                 step=0.001,
                 format="%.5f",
                 help="Semakin kecil nilai h, semakin akurat hasilnya namun lebih lambat")
    
    blow_up = st.number_input("Batas Divergensi", 
                            value=1000000.0, 
                            min_value=1000.0, 
                            step=1000.0,
                            help="Nilai ambang untuk mendeteksi divergensi")

    st.markdown("---")
    st.markdown("#### 🧮 Metode Numerik Lanjutan")
    stiff_method = st.selectbox("Metode Penyelesaian Kaku", 
                              ["Radau", "BDF"], 
                              help="Pilih metode untuk menyelesaikan ODE kaku")
    
    rtol = st.slider("Toleransi Relatif (rtol)", 
                    min_value=1e-10, 
                    max_value=1e-3, 
                    value=1e-6, 
                    step=1e-7,
                    format="%.1e",
                    help="Toleransi relatif untuk solusi numerik")
    
    atol = st.slider("Toleransi Absolut (atol)", 
                    min_value=1e-12, 
                    max_value=1e-5, 
                    value=1e-9, 
                    step=1e-10,
                    format="%.1e",
                    help="Toleransi absolut untuk solusi numerik")
    
    st.markdown("---")
    st.markdown("#### ℹ️ Informasi")
    st.info("Aplikasi ini mensimulasikan osilator Van der Pol, sebuah sistem ODE kaku yang digunakan dalam berbagai aplikasi teknik dan fisika.")

run = st.button("Run Simulation")

def ode_fun(t, y):
    return vanderpol(t, y, mu)

if run:
    # Menambahkan progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Container untuk hasil
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📊 Hasil Metode Euler Eksplisit")
        
        # Menjalankan simulasi Euler
        status_text.info("🔄 Menjalankan simulasi dengan metode Euler...")
        progress_bar.progress(20)
        
        t_e, y_e, status_e = euler_explicit(vanderpol, 0.0, t_end, y0, h, args=(mu,), blow_up=blow_up)
        
        # Menampilkan status dengan warna yang sesuai
        if "Gagal" in str(status_e):
            st.error(f"Status: {status_e}")
        else:
            st.success(f"Status: {status_e}")
        
        # Menampilkan grafik
        progress_bar.progress(40)
        fig_euler = plot_series(t_e, y_e[:, 0], f"Metode Euler (μ={mu}, h={h})", "Posisi (y₁)")
        st.pyplot(fig_euler)
        plt.close(fig_euler)
        
        # Tombol unduh
        df_e = pd.DataFrame({"t": t_e, "y1": y_e[:, 0], "y2": y_e[:, 1]})
        st.download_button(
            label="⬇️ Unduh Data Euler (CSV)", 
            data=df_e.to_csv(index=False).encode("utf-8"),
            file_name=f"euler_mu{mu}_h{h}.csv", 
            mime="text/csv",
            help="Unduh data hasil simulasi Euler dalam format CSV"
        )
        
        # Tampilkan ringkasan statistik
        with st.expander("📊 Statistik Hasil Euler"):
            st.write(f"Jumlah titik data: {len(t_e)}")
            st.write(f"Nilai y1 akhir: {y_e[-1, 0]:.4f}")
            st.write(f"Nilai y2 akhir: {y_e[-1, 1]:.4f}")

    with col2:
        st.markdown(f"### 🚀 Perbandingan RK45 vs {stiff_method}")
        
        # Menjalankan simulasi RK45
        status_text.info("🔄 Menjalankan simulasi dengan metode RK45...")
        progress_bar.progress(60)
        sol_rk, time_rk = run_solve_ivp(ode_fun, (0.0, t_end), y0, "RK45", rtol=rtol, atol=atol)
        
        # Menjalankan simulasi metode stiff
        status_text.info(f"🔄 Menjalankan simulasi dengan metode {stiff_method}...")
        progress_bar.progress(80)
        sol_st, time_st = run_solve_ivp(ode_fun, (0.0, t_end), y0, stiff_method, rtol=rtol, atol=atol)
        
        # Menampilkan status
        col_rk, col_st = st.columns(2)
        with col_rk:
            st.metric("RK45", 
                     f"{sol_rk.nfev} evaluasi", 
                     f"{time_rk:.4f} detik",
                     help=f"Status: {'Berhasil' if sol_rk.success else 'Gagal'}")
        
        with col_st:
            metric_args = {
                'label': stiff_method,
                'value': f"{sol_st.nfev} evaluasi",
                'delta': f"{((time_rk-time_st)/time_rk*100):.1f}% lebih cepat" if time_rk > time_st else None,
                'delta_color': "inverse",
                'help': f"Status: {'Berhasil' if sol_st.success else 'Gagal'}"
            }
            st.metric(**{k: v for k, v in metric_args.items() if v is not None})
        
        # Menampilkan grafik perbandingan
        try:
            status_text.info("🖼️ Menyiapkan visualisasi...")
            progress_bar.progress(90)
            
            with st.expander("📈 Grafik Perbandingan", expanded=True):
                fig1 = plot_compare(sol_rk, "RK45", sol_st, stiff_method, f"Perbandingan Solusi (μ={mu})")
                st.pyplot(fig1)
                plt.close(fig1)
            
            with st.expander("🔄 Diagram Fase", expanded=True):
                fig2 = plot_phase(sol_st, f"Bidang Fase {stiff_method} (μ={mu})")
                st.pyplot(fig2)
                plt.close(fig2)
                
        except Exception as e:
            st.error(f"❌ Gagal menampilkan grafik: {str(e)}")
        
        # Tombol unduh untuk hasil
        st.markdown("#### 📥 Unduh Hasil")
        col_dl1, col_dl2 = st.columns(2)
        
        with col_dl1:
            df_rk = pd.DataFrame({"t": sol_rk.t, "y1": sol_rk.y[0], "y2": sol_rk.y[1]})
            st.download_button(
                label="⬇️ Unduh RK45 (CSV)",
                data=df_rk.to_csv(index=False).encode("utf-8"),
                file_name=f"rk45_mu{mu}.csv",
                mime="text/csv",
                help="Unduh data hasil simulasi RK45"
            )
        
        with col_dl2:
            df_st = pd.DataFrame({"t": sol_st.t, "y1": sol_st.y[0], "y2": sol_st.y[1]})
            st.download_button(
                label=f"⬇️ Unduh {stiff_method} (CSV)",
                data=df_st.to_csv(index=False).encode("utf-8"),
                file_name=f"{stiff_method.lower()}_mu{mu}.csv",
                mime="text/csv",
                help=f"Unduh data hasil simulasi {stiff_method}"
            )
        
        # Sembunyikan progress bar setelah selesai
        progress_bar.progress(100)
        status_text.success("✅ Simulasi selesai!")

    # Tabel perbandingan kinerja
    st.markdown("---")
    st.markdown("### 📊 Tabel Kinerja Metode Numerik")
    
    # Membuat tabel metrik
    df_metrics = make_metrics_table((t_e, y_e, status_e), (sol_rk, time_rk), (sol_st, time_st), stiff_method)
    
    # Format tabel agar lebih menarik
    st.dataframe(
        df_metrics.style
            .set_properties(**{'background-color': '#1E1E1E', 'color': '#F5F5F5', 'border': '1px solid #333'})
            .highlight_max(axis=0, color='#1E88E5')
            .highlight_min(axis=0, color='#4CAF50'),
        use_container_width=True
    )
    
    # Catatan kaki
    st.markdown("""
    ---
    <div style="text-align: center; color: #888; font-size: 0.9rem; margin-top: 2rem;">
        <p>Dibuat dengan ❤️ menggunakan Python, Streamlit, dan SciPy</p>
        <p>© 2025 - Simulasi Osilator Van der Pol</p>
    </div>
    """, unsafe_allow_html=True)
