"""
🌀 Digital Twin Simulator — Counterfactual Physics Engine
World-first: Interactive telemetry replay with live what-if physics mutation.
"""
import streamlit as st
import pandas as pd, numpy as np, plotly.graph_objects as go
from plotly.subplots import make_subplots
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from utils.theme_manager import apply_theme, get_current_theme, icon, icon_badge, render_sidebar_brand
from utils.digital_twin_engine import detect_signals, enrich_synthetic, simulate, get_frame

st.set_page_config(page_title="Digital Twin Simulator — AutoAnalytics Pro", page_icon="🌀", layout="wide")
apply_theme()
t = get_current_theme()

with st.sidebar:
    render_sidebar_brand()
    st.markdown("---")

# ── Header ──
st.markdown(f"""
<div style="background: linear-gradient(135deg, rgba(34,211,238,0.12), rgba(139,92,246,0.10));
            backdrop-filter: blur(20px); border: 1px solid rgba(34,211,238,0.25);
            border-radius: 20px; padding: 2.2rem 2rem; margin-bottom: 2rem;
            text-align: center; box-shadow: 0 20px 40px rgba(0,0,0,0.3);">
    <div style="margin-bottom:0.5rem;">{icon_badge("digital_twin", "cyan", "#22D3EE", 56)}</div>
    <div style="font-family:'Outfit',sans-serif; font-size:2.2rem; font-weight:800;
                background: linear-gradient(135deg, #22D3EE, #A78BFA);
                -webkit-background-clip:text; -webkit-text-fill-color:transparent;
                margin-bottom:0.5rem;">Digital Twin Simulator</div>
    <div style="font-size:1rem; color:{t['text_secondary']}; max-width:650px; margin:0 auto;">
        Mutate physics parameters and watch your vehicle's digital twin diverge in real-time.<br>
        <span style="color:#22D3EE; font-weight:600;">No other analytics tool has this.</span>
    </div>
</div>
""", unsafe_allow_html=True)

if st.session_state.get('df') is None:
    st.warning("⚠️ No dataset loaded. Go to **Home** to upload or load a sample dataset.")
    st.stop()

df = st.session_state.df
sigs = detect_signals(df)
df_enriched, sigs = enrich_synthetic(df, sigs)

# ═══ CONTROL PANEL ═══
st.markdown(f"### {icon('atom', '#A78BFA')} What-If Mutation Controls", unsafe_allow_html=True)
c1, c2, c3, c4 = st.columns(4)
with c1:
    temp_delta = st.slider("🌡️ Ambient Temp Δ (°C)", -30, 50, 0, help="Shift ambient temperature")
with c2:
    aggression = st.slider("🏎️ Driver Aggressiveness", 0.2, 2.5, 1.0, 0.1, help="1.0 = baseline, 2.5 = aggressive")
with c3:
    mass_delta = st.slider("📦 Payload Mass Δ (kg)", 0, 1000, 0, 50, help="Extra cargo weight")
with c4:
    thermal_limit = st.slider("🔥 Thermal Limit (°C)", 35, 80, 60, help="Battery thermal throttle threshold")

# ═══ RUN SIMULATION ═══
mutations = {'temp_delta': temp_delta, 'aggression': aggression,
             'mass_delta': mass_delta, 'thermal_limit': thermal_limit}

with st.spinner("Running physics simulation..."):
    sim_df, summary = simulate(df_enriched, sigs, mutations)

# ═══ HUD GAUGE ROW ═══
st.markdown("---")
st.markdown(f"### {icon('digital_twin', '#22D3EE')} Live Telemetry HUD", unsafe_allow_html=True)

if 'is_playing' not in st.session_state:
    st.session_state.is_playing = False
if 'hud_scrub' not in st.session_state:
    st.session_state.hud_scrub = len(sim_df)//2

c1, c2, c3, c4, c5 = st.columns([1, 1, 1, 2, 7])
with c1:
    if st.button("⏮️", help="Step backward", use_container_width=True):
        st.session_state.hud_scrub = max(0, st.session_state.hud_scrub - 1)
        st.session_state.is_playing = False
        st.rerun()
with c2:
    if st.button("⏸️" if st.session_state.is_playing else "▶️", help="Play/Pause", use_container_width=True):
        st.session_state.is_playing = not st.session_state.is_playing
        st.rerun()
with c3:
    if st.button("⏭️", help="Step forward", use_container_width=True):
        st.session_state.hud_scrub = min(len(sim_df)-1, st.session_state.hud_scrub + 1)
        st.session_state.is_playing = False
        st.rerun()
with c4:
    play_speed = st.selectbox("Speed", ["0.5x", "1x", "2x", "5x"], index=1, label_visibility="collapsed")
with c5:
    scrub_idx = st.slider("Timeline", 0, len(sim_df)-1, st.session_state.hud_scrub, key="scrub_slider", label_visibility="collapsed")
    if scrub_idx != st.session_state.hud_scrub:
        st.session_state.hud_scrub = scrub_idx
        st.session_state.is_playing = False
        st.rerun()

frame = get_frame(sim_df, st.session_state.hud_scrub)

def gauge_card(label, orig, cf, unit, color, delta_good="lower"):
    delta = round(cf - orig, 1)
    delta_color = "#10B981" if (delta < 0 and delta_good == "lower") or (delta > 0 and delta_good == "higher") else "#EF4444"
    return f"""
    <div style="background:{t['bg_card']}; backdrop-filter:blur(12px); border:1px solid rgba(255,255,255,0.06);
                border-radius:14px; padding:1.2rem; text-align:center;">
        <div style="font-size:0.75rem; color:{t['text_secondary']}; text-transform:uppercase; letter-spacing:1px;">{label}</div>
        <div style="font-size:2rem; font-weight:800; color:{color}; margin:0.3rem 0;">{cf}{unit}</div>
        <div style="font-size:0.8rem; color:{t['text_secondary']};">Original: {orig}{unit}</div>
        <div style="font-size:0.85rem; font-weight:700; color:{delta_color}; margin-top:0.3rem;">
            {"▲" if delta > 0 else "▼"} {abs(delta)}{unit}
        </div>
    </div>"""

gauge_placeholder = st.empty()
with gauge_placeholder.container():
    g1, g2, g3, g4 = st.columns(4)
    with g1:
        st.markdown(gauge_card("Speed", frame['speed_orig'], frame['speed_cf'], " km/h", "#3B82F6", "higher"), unsafe_allow_html=True)
    with g2:
        st.markdown(gauge_card("Power", frame['power_orig_kw'], frame['power_cf_kw'], " kW", "#F59E0B", "lower"), unsafe_allow_html=True)
    with g3:
        st.markdown(gauge_card("Batt Temp", frame['temp_orig'], frame['temp_cf'], "°C", "#EF4444", "lower"), unsafe_allow_html=True)
    with g4:
        st.markdown(gauge_card("SoC", frame['soc_orig'], frame['soc_cf'], "%", "#10B981", "higher"), unsafe_allow_html=True)

if st.session_state.is_playing:
    import time
    speed_mult = float(play_speed.replace('x', ''))
    time.sleep(0.1 / speed_mult)
    st.session_state.hud_scrub = min(len(sim_df)-1, st.session_state.hud_scrub + 1)
    if st.session_state.hud_scrub >= len(sim_df) - 1:
        st.session_state.is_playing = False
    st.rerun()

# ═══ COMPARATIVE DUAL PLOTS ═══
st.markdown("---")
st.markdown(f"### {icon('chart_line', '#60A5FA')} Original vs Counterfactual Telemetry", unsafe_allow_html=True)

def dual_plot(y_orig, y_cf, title, yaxis, color_o="#3B82F6", color_c="#F43F5E"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sim_df['timestep'], y=sim_df[y_orig], name='Original',
                             line=dict(color=color_o, width=2), fill='tonexty' if False else None))
    fig.add_trace(go.Scatter(x=sim_df['timestep'], y=sim_df[y_cf], name='Counterfactual',
                             line=dict(color=color_c, width=2, dash='dot')))
    # Delta shading
    fig.add_trace(go.Scatter(x=sim_df['timestep'].tolist()+sim_df['timestep'].tolist()[::-1],
                             y=sim_df[y_orig].tolist()+sim_df[y_cf].tolist()[::-1],
                             fill='toself', fillcolor='rgba(244,63,94,0.08)',
                             line=dict(width=0), name='Delta Zone', showlegend=False))
    fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)',
                      plot_bgcolor='rgba(0,0,0,0)', title=title, yaxis_title=yaxis,
                      xaxis_title='Timestep', height=350, margin=dict(l=40,r=20,t=40,b=30),
                      legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1))
    return fig

p1, p2 = st.columns(2)
with p1:
    st.plotly_chart(dual_plot('speed_orig', 'speed_cf', 'Speed Profile', 'km/h'), use_container_width=True)
with p2:
    st.plotly_chart(dual_plot('power_orig_kw', 'power_cf_kw', 'Power Demand', 'kW', '#F59E0B', '#EF4444'), use_container_width=True)

p3, p4 = st.columns(2)
with p3:
    st.plotly_chart(dual_plot('temp_orig', 'temp_cf', 'Battery Temperature', '°C', '#EF4444', '#F97316'), use_container_width=True)
with p4:
    st.plotly_chart(dual_plot('soc_orig', 'soc_cf', 'State of Charge', '%', '#10B981', '#F43F5E'), use_container_width=True)

# ═══ IMPACT SUMMARY ═══
st.markdown("---")
st.markdown(f"### {icon('sparkles', '#F59E0B')} Counterfactual Impact Summary", unsafe_allow_html=True)

def kpi_card(label, value, sub, color):
    return f"""<div style="background:{t['bg_card']}; backdrop-filter:blur(12px); border:1px solid rgba(255,255,255,0.06);
                border-radius:14px; padding:1.2rem; text-align:center;">
        <div style="font-size:0.7rem; color:{t['text_secondary']}; text-transform:uppercase; letter-spacing:1px;">{label}</div>
        <div style="font-size:1.8rem; font-weight:800; color:{color}; margin:0.2rem 0;">{value}</div>
        <div style="font-size:0.75rem; color:{t['text_secondary']};">{sub}</div></div>"""

k1, k2, k3, k4, k5 = st.columns(5)
s = summary
with k1:
    st.markdown(kpi_card("Range Δ", f"{s['range_delta_pct']:+.1f}%", f"{s['range_cf_km']:.0f} vs {s['range_orig_km']:.0f} km", "#3B82F6"), unsafe_allow_html=True)
with k2:
    st.markdown(kpi_card("Peak Temp Δ", f"{s['peak_temp_cf']-s['peak_temp_orig']:+.1f}°C", f"CF peak: {s['peak_temp_cf']}°C", "#EF4444"), unsafe_allow_html=True)
with k3:
    st.markdown(kpi_card("Final SoC Δ", f"{s['final_soc_cf']-s['final_soc_orig']:+.1f}%", f"CF: {s['final_soc_cf']}% remaining", "#10B981"), unsafe_allow_html=True)
with k4:
    st.markdown(kpi_card("Avg Power Δ", f"{s['avg_pwr_cf']-s['avg_pwr_orig']:+.1f} kW", f"CF avg: {s['avg_pwr_cf']} kW", "#F59E0B"), unsafe_allow_html=True)
with k5:
    st.markdown(kpi_card("Throttle Events", f"{s['throttle_events']}", "Thermal protection activations", "#F43F5E"), unsafe_allow_html=True)

# ═══ EXPORT ═══
st.markdown("---")
e1, e2, _ = st.columns([1, 1, 3])
with e1:
    csv = sim_df.to_csv(index=False)
    st.download_button("📥 Export Simulation CSV", csv, "digital_twin_simulation.csv", "text/csv", use_container_width=True)
with e2:
    report = "\n".join(f"{k}: {v}" for k, v in summary.items())
    st.download_button("📋 Export Summary Report", report, "twin_impact_report.txt", "text/plain", use_container_width=True)
