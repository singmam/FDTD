import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
import io
# ===================================================================
# 1. THE FDTD CORE LOGIC (NOW WITH MONITORING & MOVIE FRAME CAPTURE)
# ===================================================================
def fdtd_core_logic(grid_x, grid_y, timesteps, source_params, rect_params, sub_params, mon_params, movie_params):
    """
    Core FDTD engine.
    - Now returns final field, monitor data, and movie frames.
    """
    # --- Create the Material Grid ---
    epsilon_r = np.ones((grid_x, grid_y))
    sub_y_pos = sub_params['thickness']
    epsilon_r[:, :sub_y_pos] = sub_params['epsilon']
    r_x, r_y = int(rect_params['x']), int(rect_params['y'])
    r_w, r_h = int(rect_params['width']), int(rect_params['height'])
    epsilon_r[r_x - r_w//2 : r_x + r_w//2, r_y - r_h//2 : r_y + r_h//2] = rect_params['epsilon']
    # --- Initialize fields, coefficients, and data recorders ---
    ez = np.zeros((grid_x, grid_y))
    hx = np.zeros((grid_x, grid_y))
    hy = np.zeros((grid_x, grid_y))
    ceze = 1.0 / epsilon_r
    monitor_data = [] # To store field values at the monitor over time
    movie_frames = [] # To store full Ez field for animation
    # --- Main FDTD Time-Stepping Loop ---
    for t in range(1, timesteps):
        hy[:-1, :] += 0.5 * (ez[1:, :] - ez[:-1, :])
        hx[:, :-1] -= 0.5 * (ez[:, 1:] - ez[:, :-1])
        ez[source_params['x_pos'], :] += np.sin(source_params['freq'] * t)
        ez[1:, 1:] += ceze[1:, 1:] * 0.5 * ((hy[1:, 1:] - hy[:-1, 1:]) - (hx[1:, 1:] - hx[1:, :-1]))
        # --- Record Monitor Data ---
        if mon_params['type'] == 'Horizontal':
            monitor_data.append(ez[:, mon_params['pos']].copy())
        elif mon_params['type'] == 'Vertical':
            monitor_data.append(ez[mon_params['pos'], :].copy())
        # --- Record Movie Frame ---
        if movie_params['generate'] and t % movie_params['interval'] == 0:
            movie_frames.append(ez.T.copy()) # Transpose for correct visual orientation
    return ez, np.array(monitor_data), movie_frames
# ===================================================================
# 2. HELPER FUNCTION TO DRAW THE GEOMETRY PREVIEW
# ===================================================================
def plot_geometry_preview(grid_size, rect_params, sub_params, source_x, mon_params):
    """Draws the complete simulation layout including source and monitor."""
    fig, ax = plt.subplots(figsize=(6,6))
    ax.set_title("Live Geometry Preview")
    # Draw Substrate and Pillar
    ax.add_patch(patches.Rectangle((0, 0), grid_size, sub_params['thickness'], facecolor='lightgrey', label='Substrate'))
    r_x, r_y, r_w, r_h = rect_params['x'], rect_params['y'], rect_params['width'], rect_params['height']
    ax.add_patch(patches.Rectangle((r_x - r_w/2, r_y - r_h/2), r_w, r_h, facecolor='royalblue', label='Pillar'))
    # Draw Source Plane
    ax.axvline(x=source_x, color='red', linestyle='--', label='Source Plane')
    # Draw Monitor Line
    if mon_params['type'] == 'Horizontal':
        ax.axhline(y=mon_params['pos'], color='green', linestyle='-.', label='Monitor')
    elif mon_params['type'] == 'Vertical':
        ax.axvline(x=mon_params['pos'], color='green', linestyle='-.', label='Monitor')
    # Indicate E-Field Direction (Out of plane)
    ax.plot(grid_size*0.9, grid_size*0.9, 'o', ms=10, mfc='white', mec='black')
    ax.plot(grid_size*0.9, grid_size*0.9, '.', ms=3, mfc='black')
    ax.text(grid_size*0.9, grid_size*0.8, '$E_z$', ha='center')
    ax.set_xlim(0, grid_size)
    ax.set_ylim(0, grid_size)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel("X position")
    ax.set_ylabel("Y position")
    ax.legend(loc='upper left', bbox_to_anchor=(-0.1, -0.1), ncol=2)
    st.pyplot(fig)
# ===================================================================
# 3. HELPER FUNCTION TO CREATE ANIMATION
# ===================================================================
def create_animation(frames):
    """Generates and saves an animation from captured frames."""
    fig, ax = plt.subplots()
    im = ax.imshow(frames[0], cmap='viridis', origin='lower')
    ax.set_title("Wave Propagation")
    ax.set_xlabel("X position")
    ax.set_ylabel("Y position")
    fig.colorbar(im, ax=ax)
    def animate(i):
        im.set_array(frames[i])
        return [im]
    anim = FuncAnimation(fig, animate, frames=len(frames), interval=50, blit=True)
    # Save animation to an in-memory buffer
    buf = io.BytesIO()
    anim.save(buf, writer='pillow', fps=15)
    plt.close(fig) # Close the figure to prevent it from displaying statically
    return buf.getvalue()
# ===================================================================
# 4. STREAMLIT USER INTERFACE
# ===================================================================
st.set_page_config(layout="wide")
st.title(":microscope: Advanced 2D FDTD Simulation Engine")
# --- UI Layout ---
col1, col2 = st.columns([1, 1.2])
with col1:
    st.header("Simulation Parameters")
    # --- General Settings ---
    grid_size = st.slider("Grid Size (NxN)", 100, 300, 150)
    timesteps = st.slider("Timesteps", 100, 1000, 300)
    # --- Source Settings ---
    with st.expander("Source Settings", expanded=True):
        source_x = st.slider("Source X Position", 10, grid_size-10, 20)
        source_freq = st.slider("Source Frequency", 0.01, 0.5, 0.1)
        source_params = {'x_pos': source_x, 'freq': source_freq}
    # --- Geometry & Material Settings ---
    with st.expander("Geometry Settings", expanded=True):
        sub_thickness = st.slider("Substrate Thickness", 0, int(grid_size/2), 30)
        rect_x = st.slider("Pillar Center X", 0, grid_size, 75)
        rect_y = st.slider("Pillar Center Y", sub_thickness, grid_size, 75)
        rect_width = st.slider("Pillar Width", 10, 100, 20)
        rect_height = st.slider("Pillar Height", 10, 100, 50)
        sub_params = {'thickness': sub_thickness, 'epsilon': 2.25} # n=1.5
        rect_params = {'x': rect_x, 'y': rect_y, 'width': rect_width, 'height': rect_height, 'epsilon': 1000.0}
    # --- Monitor Settings ---
    mon_params = {'type': 'None'}
    with st.expander("Monitor Settings"):
        mon_type = st.selectbox("Monitor Type", ["None", "Horizontal", "Vertical"])
        if mon_type != 'None':
            pos_label = "Monitor Y Position" if mon_type == 'Horizontal' else "Monitor X Position"
            mon_pos = st.slider(pos_label, 0, grid_size-1, int(grid_size*0.8))
            mon_params = {'type': mon_type, 'pos': mon_pos}
    # --- Advanced Settings ---
    with st.expander("Advanced Output"):
        gen_movie = st.checkbox("Generate Movie (slower)")
        movie_params = {'generate': gen_movie, 'interval': 5} # Capture frame every 5 steps
with col2:
    st.header("Live Preview & Results")
    plot_geometry_preview(grid_size, rect_params, sub_params, source_x, mon_params)
    results_container = st.container() # To hold the plots after simulation
# --- Run Button ---
if st.button(":rocket: Run FDTD Simulation", use_container_width=True):
    with st.spinner('Calculating... This may take a moment, especially with movie generation.'):
        # --- Run simulation ---
        final_ez, monitor_data, movie_frames = fdtd_core_logic(
            grid_size, grid_size, timesteps, source_params, rect_params, sub_params, mon_params, movie_params
        )
        results_container.success(':white_check_mark: Simulation Complete!')
        # --- Display Movie ---
        if movie_params['generate'] and movie_frames:
            results_container.subheader(":movie_camera: Wave Propagation Movie")
            gif_bytes = create_animation(movie_frames)
            results_container.image(gif_bytes, caption="FDTD Animation")
        # --- Display Final Snapshot ---
        results_container.subheader(":frame_with_picture: Final Field Snapshot")
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(final_ez.T, cmap='viridis', origin='lower', aspect='auto')
        ax.set_title(f"Electric Field (Ez) at t={timesteps}")
        fig.colorbar(im, ax=ax, label="Ez Field Amplitude")
        results_container.pyplot(fig)
        # --- Display Monitor Data ---
        if mon_params['type'] != 'None' and len(monitor_data) > 0:
            results_container.subheader(":chart_with_upwards_trend: Monitor Data (Space vs. Time)")
            fig, ax = plt.subplots(figsize=(8, 4))
            im = ax.imshow(monitor_data, aspect='auto', cmap='viridis', origin='lower',
                           extent=[0, grid_size, 0, timesteps])
            ax.set_xlabel("Position along Monitor")
            ax.set_ylabel("Time Step")
            fig.colorbar(im, ax=ax, label="Ez Field Amplitude")
            results_container.pyplot(fig)









