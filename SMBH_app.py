import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import time

# ==========================================
# 0. Web Page Configuration
# ==========================================
st.set_page_config(page_title="Type 1 AGN Animation", layout="wide")
st.title("🌌 Type 1 AGN Kinematics (Interactive)")
st.markdown("Adjust the Supermassive Black Hole (SMBH) mass in the sidebar to update the Broad-Line Region (BLR) radius, spectrum, and observe the gas cloud orbits in real-time.")

# ==========================================
# 1. Core Physical Constants & Scaling Relations
# ==========================================
LAMBDA_0 = 656.3        # H-alpha rest wavelength (nm)
C_KM_S = 300000.0       # Speed of light (km/s)

BASE_MASS_LOG = 6.0     # Reference BH mass (10^6 M_sun)
BASE_RADIUS = 10.0      # BLR radius at reference mass (light-days)

FLUX_NARROW_BASE = 1.0 
FLUX_BROAD_BASE = 15.0  

BASE_FWHM_NARROW = 300.0  
BASE_FWHM_BROAD = 1000.0  

POWER_RADIUS = 0.50       
POWER_FWHM_BROAD = 0.218  
POWER_FWHM_NARROW = 0.25  

wavelengths = np.linspace(640, 675, 1000)

# ==========================================
# 2. Spectrum Generation Function
# ==========================================
def generate_spectra(x, fwhm_n_nm, fwhm_b_nm):
    # Narrow-Line Region (NLR)
    sigma_n = fwhm_n_nm / 2.355
    amp_n = FLUX_NARROW_BASE / (sigma_n * np.sqrt(2 * np.pi))
    peak_n = amp_n * np.exp(-0.5 * ((x - LAMBDA_0) / sigma_n)**2)
    blue_wing = (amp_n * 0.3) * np.exp(-0.5 * ((x - (LAMBDA_0 - 0.8)) / (sigma_n * 2.5))**2)
    nl_data = peak_n + blue_wing
    
    # Broad-Line Region (BLR)
    sigma_b = fwhm_b_nm / 2.355
    amp_b = FLUX_BROAD_BASE / (sigma_b * np.sqrt(2 * np.pi))
    bl_data = amp_b * np.exp(-0.5 * ((x - LAMBDA_0) / sigma_b)**2)
    
    return nl_data, bl_data

# ==========================================
# 3. Random Seed (Gas Cloud Initialization)
# ==========================================
@st.cache_data
def generate_clouds(n_clouds=300):
    np.random.seed(42)
    theta = np.random.uniform(0, 2*np.pi, n_clouds)
    r = np.random.uniform(1.2, 2.5, n_clouds)
    z = np.random.normal(0, 0.3, n_clouds)
    return theta, r, z

theta_blr_init, r_blr, z_blr = generate_clouds()

# ==========================================
# 4. Sidebar UI (Interactive Controls)
# ==========================================
with st.sidebar:
    st.header("⚙️ Observation Parameters")
    # Applied LaTeX formatting for solar mass
    log_M = st.slider(
        "SMBH Mass ($\log_{10} M_\odot$)", 
        min_value=6.0, max_value=10.0, value=8.0, step=0.1
    )
    
# ==========================================
# 5. Physics Calculations
# ==========================================
mass_ratio = 10**(log_M - BASE_MASS_LOG)
current_radius = BASE_RADIUS * (mass_ratio ** POWER_RADIUS)

fwhm_b_km = BASE_FWHM_BROAD * (mass_ratio ** POWER_FWHM_BROAD)
fwhm_n_km = BASE_FWHM_NARROW * (mass_ratio ** POWER_FWHM_NARROW)

fwhm_b_nm = fwhm_b_km * (LAMBDA_0 / C_KM_S)
fwhm_n_nm = fwhm_n_km * (LAMBDA_0 / C_KM_S)

# ==========================================
# 6. Main Layout (Left: 3D Dynamic / Right: 1D Static)
# ==========================================
col1, col2 = st.columns(2)

# [Right] Static Spectrum 
with col2:
    fig_spec = plt.figure(figsize=(6, 7))
    ax_spec = fig_spec.add_subplot(111)
    
    nl_data, bl_data = generate_spectra(wavelengths, fwhm_n_nm, fwhm_b_nm)
    total_data = nl_data + bl_data

    ax_spec.plot(wavelengths, nl_data, label='Narrow Line (NLR)', color='blue', linestyle=':')
    ax_spec.plot(wavelengths, bl_data, label='Broad Line (BLR)', color='orange', linestyle='--', linewidth=2)
    ax_spec.plot(wavelengths, total_data, label='Total Observed', color='black', linewidth=2.5)

    # FWHM Indicator
    half_max = np.max(bl_data) / 2.0
    ax_spec.plot([LAMBDA_0 - (fwhm_b_nm/2), LAMBDA_0 + (fwhm_b_nm/2)], [half_max, half_max], color='red', linewidth=2, marker='|')
    ax_spec.text(LAMBDA_0, half_max + (np.max(total_data)*0.05), "FWHM", color='red', ha='center', va='bottom', fontweight='bold')

    # Info Box containing Mass and Kinematics
    info_str = (
        f"SMBH Mass : $10^{{{log_M:.2f}}} M_\\odot$\n\n"
        "  [ BLR Kinematics ]  \n"
        "----------------------\n"
        f"FWHM : {fwhm_b_km:6.0f} km/s\n"
        f"FWHM : {fwhm_b_nm:6.2f} nm"
    )
    ax_spec.text(0.02, 0.95, info_str, transform=ax_spec.transAxes, 
                 fontsize=11, verticalalignment='top', 
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

    ax_spec.set_xlim(645, 668)
    ax_spec.set_ylim(0, np.max(total_data) * 1.1)
    ax_spec.set_xlabel('Wavelength (nm)', fontsize=12)
    ax_spec.set_ylabel('Relative Intensity (Flux Normalized)', fontsize=12)
    ax_spec.grid(True, linestyle='--', alpha=0.5)
    ax_spec.legend(loc='upper right')
    
    st.pyplot(fig_spec)
    plt.close(fig_spec)

# [Left] 3D Animation Area
with col1:
    st.markdown("<h5 style='text-align: center; font-weight: bold; margin-bottom: 0px;'>3D Kinematics Geometry</h5>", unsafe_allow_html=True)
    anim_container = st.empty()

# ==========================================
# 7. Real-time Animation Loop (Optimized)
# ==========================================
frame = 0

while True:
    # Reduced figsize for better rendering/transmission speed
    fig_3d = plt.figure(figsize=(5.5, 6.0)) 
    ax3d = fig_3d.add_subplot(111, projection='3d')
    ax3d.set_axis_off()
    ax3d.view_init(elev=30, azim=45)
    
    limit = 2.5 * current_radius
    ax3d.set_xlim([-limit, limit])
    ax3d.set_ylim([-limit, limit])
    ax3d.set_zlim([-limit/2, limit/2])
    
    # [Optimization] Reduced accretion disk polygons -> faster rendering
    theta_d = np.linspace(0, 2*np.pi, 30) 
    R_d_val = np.linspace(0.1, 1.0, 5) * current_radius
    T, R_d = np.meshgrid(theta_d, R_d_val)
    ax3d.plot_surface(R_d*np.cos(T), R_d*np.sin(T), np.zeros_like(T), color='cyan', alpha=0.2)
    
    # Black Hole Center
    ax3d.scatter([0], [0], [0], color='black', s=100, edgecolor='white')
    
    # Text Labels & Radius Indicator
    ax3d.text2D(0.4, 0.45, "Accretion Disk", transform=ax3d.transAxes, color='teal')
    ax3d.text2D(0.65, 0.5, "Broad-Line Region", transform=ax3d.transAxes, color='olive')
    ax3d.plot([0, 1.8 * current_radius], [0, 1.8 * current_radius], [0, 0], color='red', linestyle='-', linewidth=2)
    ax3d.text(1.9 * current_radius, 1.9 * current_radius, 0, f" R: {current_radius:.1f} l-days", color='red', fontweight='bold')
    
    # [Optimization] Increased angular velocity for smoother visual perception
    omega = 0.08 * (mass_ratio ** 0.1) 
    current_theta = theta_blr_init + omega * frame
    
    # 3D Positions Calculation
    X_blr = current_radius * r_blr * np.cos(current_theta)
    Y_blr = current_radius * r_blr * np.sin(current_theta)
    Z_blr = current_radius * z_blr
    
    # Plot Clouds
    ax3d.scatter(X_blr, Y_blr, Z_blr, color='orange', s=18, alpha=0.8)
    
    # Render Frame
    anim_container.pyplot(fig_3d)
    
    # Prevent Memory Leak
    plt.close(fig_3d)
    
    frame += 1
    
    # Minimal Delay
    time.sleep(0.01)