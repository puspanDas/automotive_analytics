"""
🌀 Digital Twin Engine — Counterfactual physics simulation.
"""
import pandas as pd, numpy as np
from scipy.integrate import cumulative_trapezoid

_SIG_PATTERNS = {
    'speed': ['speed','velocity','avg_speed','speed_kmh','speed_mph'],
    'rpm': ['rpm','engine_rpm','rev'],
    'torque': ['torque','torque_nm'],
    'power': ['horsepower','hp','power_hp','bhp','power','kw'],
    'temperature': ['temp','temperature','ambient_temp','coolant_temp','battery_temp'],
    'battery_soc': ['soc','state_of_charge','battery_pct','battery_health','soh'],
    'fuel': ['fuel_consumption','mpg','fuel_efficiency','fuel_efficiency_mpg'],
    'mileage': ['mileage','odometer','distance','mileage_km'],
    'co2': ['co2','co2_emissions','carbon'],
    'energy': ['energy_consumption','kwh_per_100km'],
    'price': ['price','cost','msrp'],
    'year': ['year','model_year'],
}

_P = dict(mass=1800, cd=0.28, area=2.3, crr=0.012, rho=1.225,
          batt_kwh=75, th_mass=5000, cool=15, t_amb=25, eff=0.92, soh_loss=0.0002)

def detect_signals(df):
    """Map canonical signal names → actual numeric columns."""
    found, cmap = {}, {c: c.lower().replace(' ','_') for c in df.columns}
    for sig, pats in _SIG_PATTERNS.items():
        for orig, low in cmap.items():
            if (low in pats or any(p in low for p in pats)) and pd.api.types.is_numeric_dtype(df[orig]):
                found[sig] = orig; break
    return found

def enrich_synthetic(df, sigs):
    """Add synthetic telemetry if missing so twin always works."""
    df, n, rng = df.copy(), len(df), np.random.default_rng(42)
    t = np.linspace(0, 8*np.pi, n)
    fills = {
        'speed': ('_tw_spd', np.clip(45+35*np.sin(t)+15*np.sin(3.7*t)+rng.normal(0,5,n), 0, 180)),
        'battery_soc': ('_tw_soc', np.clip(np.linspace(95,15,n)+rng.normal(0,1.5,n), 0, 100)),
        'temperature': ('_tw_tmp', 25+10*np.sin(np.linspace(0,4*np.pi,n))+rng.normal(0,2,n)),
    }
    for sig, (col, vals) in fills.items():
        if sig not in sigs:
            df[col] = vals; sigs[sig] = col
    return df, sigs

def simulate(df, sigs, mutations=None):
    """Run counterfactual physics. Returns (result_df, summary_dict)."""
    m = mutations or {}
    p = dict(_P, mass=_P['mass']+m.get('mass_delta',0), t_amb=_P['t_amb']+m.get('temp_delta',0))
    agg, t_lim, n, dt = m.get('aggression', 1.0), m.get('thermal_limit', 60), len(df), 1.0

    # Speed profile
    if 'speed' in sigs:
        spd = df[sigs['speed']].fillna(0).values.astype(float)
    elif 'mileage' in sigs:
        mil = df[sigs['mileage']].fillna(0).values.astype(float)
        spd = np.clip(np.abs(np.diff(mil, prepend=mil[0])), 0, 200)
    else:
        spd = 60 + 40*np.sin(np.linspace(0, 4*np.pi, n))

    v0 = np.clip(spd/3.6, 0, 100)  # km/h→m/s
    a0 = np.gradient(v0, dt)
    a_cf = a0 * agg
    v_cf = np.clip(v0[0] + np.concatenate([[0], cumulative_trapezoid(a_cf, dx=dt)]), 0, 100)

    # Vectorized force/power
    def forces(v, a, par):
        fd = 0.5*par['rho']*par['cd']*par['area']*v**2
        fr = par['crr']*par['mass']*9.81
        return v*(fd+fr+par['mass']*a)

    pw0, pw_cf = forces(v0, a0, _P), forces(v_cf, a_cf, p)

    # Thermal & SoC step-by-step (state-dependent)
    tb0 = tb_cf = p['t_amb']; soc0 = soc_cf = 100.0
    tb0_arr, tb_cf_arr, soc0_arr, soc_cf_arr, thr = [np.empty(n) for _ in range(5)]
    for i in range(n):
        tb0 += (abs(pw0[i])*0.05 - _P['cool']*(tb0-_P['t_amb'])) / _P['th_mass']
        tb_cf += (abs(pw_cf[i])*0.05 - p['cool']*(tb_cf-p['t_amb'])) / p['th_mass']
        tf = max(0.3, 1-(tb_cf-t_lim)*0.05) if tb_cf > t_lim else 1.0
        pw_cf[i] *= tf
        soc0 = max(0, soc0 - pw0[i]/(p['batt_kwh']*36000))
        soc_cf = max(0, soc_cf - pw_cf[i]/(p['batt_kwh']*36000))
        tb0_arr[i], tb_cf_arr[i], soc0_arr[i], soc_cf_arr[i], thr[i] = tb0, tb_cf, soc0, soc_cf, tf

    rdf = pd.DataFrame({
        'timestep': np.arange(n), 'speed_orig': v0*3.6, 'speed_cf': v_cf*3.6,
        'power_orig_kw': pw0/1000, 'power_cf_kw': pw_cf/1000,
        'temp_orig': tb0_arr, 'temp_cf': tb_cf_arr,
        'soc_orig': soc0_arr, 'soc_cf': soc_cf_arr, 'throttle': thr,
    })
    ro, rc = np.trapezoid(v0*3.6, dx=dt)/1000, np.trapezoid(v_cf*3.6, dx=dt)/1000
    summary = {
        'range_orig_km': round(ro,1), 'range_cf_km': round(rc,1),
        'range_delta_pct': round((rc-ro)/max(ro,.01)*100, 1),
        'peak_temp_orig': round(tb0_arr.max(),1), 'peak_temp_cf': round(tb_cf_arr.max(),1),
        'final_soc_orig': round(soc0_arr[-1],1), 'final_soc_cf': round(soc_cf_arr[-1],1),
        'avg_pwr_orig': round(rdf['power_orig_kw'].mean(),1),
        'avg_pwr_cf': round(rdf['power_cf_kw'].mean(),1),
        'throttle_events': int((thr<1).sum()),
    }
    return rdf, summary

def get_frame(sim_df, idx):
    """Single-instant HUD payload."""
    r = sim_df.iloc[max(0, min(idx, len(sim_df)-1))]
    return {k: round(float(r[k]),1) for k in r.index}
