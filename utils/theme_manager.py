"""
🎨 Theme Manager — Midnight Pro Dark Theme with premium SVG icons
Provides dark theme styling, CSS generation, and modern icon system.
Matches the AutoAnalytics Pro HTML reference design.
"""

import streamlit as st
import os

# ═══════════════════════════════════════════════════════
# THEME DEFINITIONS
# ═══════════════════════════════════════════════════════

THEMES = {
    "Midnight Pro": {
        "label": "Midnight Pro",
        "description": "Premium dark theme with blue/purple accents — matches HTML reference",
        "bg_primary": "#0B1120",
        "bg_secondary": "#111827",
        "bg_card": "rgba(17, 24, 39, 0.6)",
        "bg_glass": "rgba(17, 24, 39, 0.6)",
        "sidebar_bg_start": "#0F172A",
        "sidebar_bg_end": "#0B1120",
        "accent_primary": "#3B82F6",
        "accent_primary_glow": "rgba(59, 130, 246, 0.25)",
        "accent_secondary": "#8B5CF6",
        "accent_secondary_glow": "rgba(139, 92, 246, 0.2)",
        "accent_success": "#10B981",
        "accent_danger": "#EF4444",
        "accent_purple": "#8B5CF6",
        "accent_warning": "#F59E0B",
        "text_primary": "#F8FAFC",
        "text_secondary": "#94A3B8",
        "text_muted": "#475569",
        "border_subtle": "rgba(255, 255, 255, 0.05)",
        "border_glow": "rgba(59, 130, 246, 0.3)",
        "gradient_hero_start": "rgba(59, 130, 246, 0.08)",
        "gradient_hero_end": "rgba(139, 92, 246, 0.08)",
        "gradient_orb1": "rgba(59, 130, 246, 0.08)",
        "gradient_orb2": "rgba(139, 92, 246, 0.08)",
        "gradient_btn": "linear-gradient(135deg, #3B82F6, #2563EB)",
        "logo_gradient": "linear-gradient(135deg, #60A5FA, #A78BFA)",
        "gradient_text": "linear-gradient(to right, #60A5FA, #A78BFA)",
    },
}


# ═══════════════════════════════════════════════════════
# PREMIUM SVG ICONS
# ═══════════════════════════════════════════════════════

def _svg_icon(svg_content, size=24, color=None):
    """Wrap SVG content with consistent styling."""
    color_attr = f'color: {color};' if color else ''
    return f'<span style="display:inline-flex; align-items:center; {color_attr}" class="premium-icon">{svg_content}</span>'


ICONS = {
    # ── Navigation / Brand ──────────────────────────────────────
    "car": lambda c="#60A5FA", s=28: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M5 17h-1a2 2 0 0 1-2-2v-3a1 1 0 0 1 .1-.44l1.5-3A2 2 0 0 1 5.4 7h9.2a2 2 0 0 1 1.8 1.06l1.5 3a1 1 0 0 1 .1.44v3a2 2 0 0 1-2 2h-1"/><path d="M5 13h10"/><circle cx="7.5" cy="17" r="2.5"/><circle cx="16.5" cy="17" r="2.5"/><path d="M10 17h4"/><path d="M14 7l1-2h2l1 2"/></svg>''',

    "dashboard": lambda c="#60A5FA", s=22: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="9" rx="2"/><rect x="14" y="3" width="7" height="5" rx="2"/><rect x="14" y="12" width="7" height="9" rx="2"/><rect x="3" y="16" width="7" height="5" rx="2"/></svg>''',

    "search": lambda c="#60A5FA", s=22: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/><path d="M11 8a3 3 0 0 0-3 3"/></svg>''',

    "racing": lambda c="#60A5FA", s=22: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M12 6v2"/><path d="M6.93 8.93l1.41 1.41"/><path d="M6 14h2"/><path d="M17.07 8.93l-1.41 1.41"/><path d="M16 14h2"/><circle cx="12" cy="14" r="2"/><path d="m12 12 2.5-4"/></svg>''',

    "brain": lambda c="#60A5FA", s=22: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M12 5a3 3 0 1 0-5.997.125 4 4 0 0 0-2.526 5.77 4 4 0 0 0 .556 6.588A4 4 0 1 0 12 18Z"/><path d="M12 5a3 3 0 1 1 5.997.125 4 4 0 0 1 2.526 5.77 4 4 0 0 1-.556 6.588A4 4 0 1 1 12 18Z"/><path d="M15 13a4.5 4.5 0 0 1-3-4 4.5 4.5 0 0 1-3 4"/><path d="M12 5v13"/></svg>''',

    "wrench": lambda c="#60A5FA", s=22: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/></svg>''',

    # ── Charts & Data ───────────────────────────────────────────
    "chart_bar": lambda c="#60A5FA", s=22: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"/><rect x="7" y="10" width="3" height="8" rx="1" fill="{c}" opacity="0.15"/><rect x="14" y="5" width="3" height="13" rx="1" fill="{c}" opacity="0.15"/><rect x="7" y="10" width="3" height="8" rx="1"/><rect x="14" y="5" width="3" height="13" rx="1"/></svg>''',

    "chart_line": lambda c="#60A5FA", s=22: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"/><path d="m7 14 4-4 3 3 5-7"/><circle cx="7" cy="14" r="1.5" fill="{c}" opacity="0.3"/><circle cx="11" cy="10" r="1.5" fill="{c}" opacity="0.3"/><circle cx="14" cy="13" r="1.5" fill="{c}" opacity="0.3"/><circle cx="19" cy="6" r="1.5" fill="{c}" opacity="0.3"/></svg>''',

    # ── Effects & AI ────────────────────────────────────────────
    "sparkles": lambda c="#F59E0B", s=22: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3L12 3Z"/><path d="M5 3v4"/><path d="M19 17v4"/><path d="M3 5h4"/><path d="M17 19h4"/></svg>''',

    "lightning": lambda c="#F59E0B", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M13 2 3 14h9l-1 8 10-12h-9l1-8z" fill="{c}" opacity="0.1"/><path d="M13 2 3 14h9l-1 8 10-12h-9l1-8z"/></svg>''',

    "rocket": lambda c="#F59E0B", s=22: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M4.5 16.5c-1.5 1.26-2 5-2 5s3.74-.5 5-2c.71-.84.7-2.13-.09-2.91a2.18 2.18 0 0 0-2.91-.09z"/><path d="m12 15-3-3a22 22 0 0 1 2-3.95A12.88 12.88 0 0 1 22 2c0 2.72-.78 7.5-6 11a22.35 22.35 0 0 1-4 2z"/><path d="M9 12H4s.55-3.03 2-4c1.62-1.08 5 0 5 0"/><path d="M12 15v5s3.03-.55 4-2c1.08-1.62 0-5 0-5"/></svg>''',

    # ── Actions ─────────────────────────────────────────────────
    "upload": lambda c="#60A5FA", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>''',

    "download": lambda c="#60A5FA", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>''',

    "filter": lambda c="#60A5FA", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/></svg>''',

    "trash": lambda c="#EF4444", s=18: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18"/><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/><path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/><line x1="10" y1="11" x2="10" y2="17"/><line x1="14" y1="11" x2="14" y2="17"/></svg>''',

    "plus": lambda c="#60A5FA", s=18: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/></svg>''',

    # ── Science & Lab ───────────────────────────────────────────
    "flask": lambda c="#8B5CF6", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M10 2v7.527a2 2 0 0 1-.211.896L4.72 20.55a1 1 0 0 0 .9 1.45h12.76a1 1 0 0 0 .9-1.45l-5.069-10.127A2 2 0 0 1 14 9.527V2"/><path d="M8.5 2h7"/><path d="M7 16.5h10"/></svg>''',

    "atom": lambda c="#A78BFA", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="1.5" fill="{c}" opacity="0.3"/><circle cx="12" cy="12" r="1"/><path d="M20.2 20.2c2.04-2.04.02-7.36-4.5-11.9-4.54-4.52-9.86-6.54-11.9-4.5-2.04 2.04-.02 7.36 4.5 11.9 4.54 4.52 9.86 6.54 11.9 4.5Z"/><path d="M15.7 15.7c4.52-4.54 6.54-9.86 4.5-11.9-2.04-2.04-7.36-.02-11.9 4.5-4.52 4.54-6.54 9.86-4.5 11.9 2.04 2.04 7.36.02 11.9-4.5Z"/></svg>''',

    "dna": lambda c="#22D3EE", s=22: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M2 15c6.667-6 13.333 0 20-6"/><path d="M9 22c1.798-1.998 2.518-3.995 2.807-5.993"/><path d="M15 2c-1.798 1.998-2.518 3.995-2.807 5.993"/><path d="m17 6-2.5-2.5"/><path d="m14 8-1-1"/><path d="m7 18 2.5 2.5"/><path d="m3.5 14.5.5.5"/><path d="m20 9 .5.5"/><path d="m6.5 12.5 1 1"/><path d="m16.5 10 1 1"/><path d="M2 9c6.667 6 13.333 0 20 6"/></svg>''',

    # ── Data ────────────────────────────────────────────────────
    "clipboard": lambda c="#60A5FA", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><rect x="8" y="2" width="8" height="4" rx="1" ry="1"/><path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/><path d="M12 11h4"/><path d="M12 16h4"/><path d="M8 11h.01"/><path d="M8 16h.01"/></svg>''',

    "data_table": lambda c="#60A5FA", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 9h18"/><path d="M3 15h18"/><path d="M9 3v18"/></svg>''',

    "database": lambda c="#60A5FA", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/></svg>''',

    "columns": lambda c="#60A5FA", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/><path d="M9 3v18"/><path d="M15 3v18"/></svg>''',

    "rows": lambda c="#60A5FA", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 9h18"/><path d="M3 15h18"/></svg>''',

    "layers": lambda c="#60A5FA", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/><path d="m6.08 9.5-3.5 1.6a1 1 0 0 0 0 1.81l8.6 3.91a2 2 0 0 0 1.65 0l8.58-3.9a1 1 0 0 0 0-1.83l-3.5-1.59"/><path d="m6.08 14.5-3.5 1.6a1 1 0 0 0 0 1.81l8.6 3.91a2 2 0 0 0 1.65 0l8.58-3.9a1 1 0 0 0 0-1.83l-3.5-1.59"/></svg>''',

    "clean": lambda c="#60A5FA", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22a1 1 0 0 1-.707-.293l-7-7A1 1 0 0 1 4 14V4a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2v10a1 1 0 0 1-.293.707l-7 7A1 1 0 0 1 12 22Z"/><path d="m 7 8 3 3-3 3"/><line x1="13" y1="14" x2="17" y2="14"/></svg>''',

    # ── Metrics & Trends ────────────────────────────────────────
    "trend_up": lambda c="#10B981", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/></svg>''',

    "trend_down": lambda c="#EF4444", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 17 13.5 8.5 8.5 13.5 2 7"/><polyline points="16 17 22 17 22 11"/></svg>''',

    "activity": lambda c="#10B981", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>''',

    "gauge": lambda c="#F59E0B", s=22: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M12 16v-4"/><path d="m15.2 8.8-2.5 2.5"/><circle cx="12" cy="16" r="1.5" fill="{c}" opacity="0.2"/><path d="M4.6 19a10 10 0 1 1 14.8 0"/></svg>''',

    "target": lambda c="#EF4444", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>''',

    # ── Labels & Tags ───────────────────────────────────────────
    "numeric": lambda c="#60A5FA", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M4 17V7"/><path d="M4 7l4 5-4 5"/><path d="M12 17h4"/><path d="M14 7v10"/><path d="M20 10a2 2 0 1 0 0-4 2 2 0 0 0 0 4Z"/><path d="M20 18a2 2 0 1 0 0-4 2 2 0 0 0 0 4Z"/></svg>''',

    "tag": lambda c="#60A5FA", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M12.586 2.586A2 2 0 0 0 11.172 2H4a2 2 0 0 0-2 2v7.172a2 2 0 0 0 .586 1.414l8.704 8.704a2.426 2.426 0 0 0 3.42 0l6.58-6.58a2.426 2.426 0 0 0 0-3.42z"/><circle cx="7.5" cy="7.5" r="1" fill="{c}" opacity="0.3"/></svg>''',

    # ── Status ──────────────────────────────────────────────────
    "check_circle": lambda c="#10B981", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10" fill="{c}" opacity="0.08"/><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>''',

    "alert": lambda c="#F59E0B", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z" fill="{c}" opacity="0.08"/><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>''',

    "eye": lambda c="#60A5FA", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M2.062 12.348a1 1 0 0 1 0-.696 10.75 10.75 0 0 1 19.876 0 1 1 0 0 1 0 .696 10.75 10.75 0 0 1-19.876 0"/><circle cx="12" cy="12" r="3"/></svg>''',

    # ── UI / Settings ───────────────────────────────────────────
    "settings": lambda c="#60A5FA", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z"/><circle cx="12" cy="12" r="3"/></svg>''',

    "lightbulb": lambda c="#FBBF24", s=18: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg>''',

    "palette": lambda c="#60A5FA", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><circle cx="13.5" cy="6.5" r="1" fill="{c}" opacity="0.4"/><circle cx="17.5" cy="10.5" r="1" fill="{c}" opacity="0.4"/><circle cx="8.5" cy="7.5" r="1" fill="{c}" opacity="0.4"/><circle cx="6.5" cy="12.5" r="1" fill="{c}" opacity="0.4"/><path d="M12 2C6.5 2 2 6.5 2 12s4.5 10 10 10c.926 0 1.648-.746 1.648-1.688 0-.437-.18-.835-.437-1.125-.29-.289-.438-.652-.438-1.125a1.64 1.64 0 0 1 1.668-1.668h1.996c3.051 0 5.555-2.503 5.555-5.554C21.965 6.012 17.461 2 12 2z"/></svg>''',

    # ── Communication ───────────────────────────────────────────
    "link": lambda c="#60A5FA", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/></svg>''',

    "chat": lambda c="#60A5FA", s=22: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" fill="{c}" opacity="0.06"/><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/><circle cx="8" cy="10" r="1" fill="{c}"/><circle cx="12" cy="10" r="1" fill="{c}"/><circle cx="16" cy="10" r="1" fill="{c}"/></svg>''',

    # ── Forecasting & Prediction ────────────────────────────────
    "crystal_ball": lambda c="#60A5FA", s=22: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="11" r="8" fill="{c}" opacity="0.06"/><circle cx="12" cy="11" r="8"/><path d="M12 19v3"/><path d="M8 22h8"/><path d="M7.5 7.5a4 4 0 0 1 4-2.5"/></svg>''',

    # ── Packages & Modules ──────────────────────────────────────
    "package": lambda c="#60A5FA", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="m16.5 9.4-9-5.19"/><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/><polyline points="3.27 6.96 12 12.01 20.73 6.96"/><line x1="12" y1="22.08" x2="12" y2="12"/></svg>''',

    "cpu": lambda c="#60A5FA", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6" rx="1" fill="{c}" opacity="0.15"/><path d="M9 2v2"/><path d="M15 2v2"/><path d="M9 20v2"/><path d="M15 20v2"/><path d="M2 9h2"/><path d="M2 15h2"/><path d="M20 9h2"/><path d="M20 15h2"/></svg>''',

    # ── Slow / Performance ──────────────────────────────────────
    "turtle": lambda c="#FB923C", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="m12 10 2 4v3a1 1 0 0 0 1 1h2a1 1 0 0 0 1-1v-3a8 8 0 1 0-16 0v3a1 1 0 0 0 1 1h2a1 1 0 0 0 1-1v-3l2-4h4Z"/><path d="M4.82 7.9 8 10"/><path d="M15.18 7.9 12 10"/><path d="M16.93 10H20a2 2 0 0 1 0 4H2"/></svg>''',

    # ── Domain: Digital Twin & Sentinel ─────────────────────────
    "digital_twin": lambda c="#22D3EE", s=22: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><circle cx="7" cy="12" r="3" fill="{c}" opacity="0.1"/><circle cx="17" cy="12" r="3" fill="{c}" opacity="0.1"/><circle cx="7" cy="12" r="3"/><circle cx="17" cy="12" r="3"/><path d="M10 10.5h4" opacity="0.5"/><path d="M10 12h4"/><path d="M10 13.5h4" opacity="0.5"/><path d="M7 3v6"/><path d="M17 3v6"/><path d="M7 15v6"/><path d="M17 15v6"/></svg>''',

    "sentinel": lambda c="#F43F5E", s=22: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" fill="{c}" opacity="0.08"/><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><circle cx="12" cy="11" r="3"/><path d="M12 8v-1"/><path d="M12 14v1"/><path d="M9 11H8"/><path d="M16 11h-1"/></svg>''',

    "shield_check": lambda c="#10B981", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" fill="{c}" opacity="0.08"/><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>''',

    # ── Domain: Story & Film ────────────────────────────────────
    "film": lambda c="#22D3EE", s=22: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="2" width="20" height="20" rx="2.18" ry="2.18"/><line x1="7" y1="2" x2="7" y2="22"/><line x1="17" y1="2" x2="17" y2="22"/><line x1="2" y1="12" x2="22" y2="12"/><line x1="2" y1="7" x2="7" y2="7"/><line x1="2" y1="17" x2="7" y2="17"/><line x1="17" y1="7" x2="22" y2="7"/><line x1="17" y1="17" x2="22" y2="17"/></svg>''',

    # ── Project / Session ──────────────────────────────────────
    "save": lambda c="#10B981", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v11a2 2 0 0 1-2 2z"/><polyline points="17 21 17 13 7 13 7 21"/><polyline points="7 3 7 8 15 8"/></svg>''',

    "folder_open": lambda c="#F59E0B", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="m6 14 1.5-2.9A2 2 0 0 1 9.24 10H20a2 2 0 0 1 1.94 2.5l-1.54 6a2 2 0 0 1-1.95 1.5H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h3.9a2 2 0 0 1 1.69.9l.81 1.2a2 2 0 0 0 1.67.9H18a2 2 0 0 1 2 2v2"/></svg>''',

    "history": lambda c="#A78BFA", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/><path d="M12 7v5l4 2"/></svg>''',

    "disk": lambda c="#60A5FA", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/><circle cx="12" cy="17" r="1" fill="{c}" opacity="0.4"/></svg>''',

    "exit": lambda c="#EF4444", s=20: f'''<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/><polyline points="16 17 21 12 16 7"/><line x1="21" y1="12" x2="9" y2="12"/></svg>''',
}


# ═══════════════════════════════════════════════════════
# ICON HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════

def icon(name, color=None, size=None):
    """Get an SVG icon by name with optional color override."""
    theme = get_current_theme()
    default_color = theme["accent_primary"]
    c = color or default_color

    if name in ICONS:
        kwargs = {"c": c}
        if size:
            kwargs["s"] = size
        return ICONS[name](**kwargs)
    return f"[{name}]"


def icon_text(icon_name, text, color=None, size=None):
    """Get an icon followed by text, styled consistently."""
    return f'{icon(icon_name, color, size)} {text}'


# Color theme mapping for icon badges
_BADGE_THEMES = {
    "blue":    ("rgba(59,130,246,0.15)", "rgba(59,130,246,0.35)"),
    "purple":  ("rgba(139,92,246,0.15)", "rgba(139,92,246,0.35)"),
    "cyan":    ("rgba(6,182,212,0.15)",  "rgba(6,182,212,0.35)"),
    "amber":   ("rgba(245,158,11,0.15)", "rgba(245,158,11,0.35)"),
    "emerald": ("rgba(16,185,129,0.15)", "rgba(16,185,129,0.35)"),
    "rose":    ("rgba(244,63,94,0.15)",  "rgba(244,63,94,0.35)"),
    "orange":  ("rgba(249,115,22,0.15)", "rgba(249,115,22,0.35)"),
    "red":     ("rgba(239,68,68,0.15)",  "rgba(239,68,68,0.35)"),
    "green":   ("rgba(16,185,129,0.15)", "rgba(16,185,129,0.35)"),
}


def icon_badge(icon_name, color_theme="blue", icon_color=None, size=48, icon_size=None):
    """Render a glassmorphic badge container around an icon with colored glow.

    Args:
        icon_name: Key from ICONS dict.
        color_theme: One of 'blue','purple','cyan','amber','emerald','rose','orange','red','green'.
        icon_color: Override icon stroke color (defaults to theme-appropriate color).
        size: Badge container size in px.
        icon_size: SVG icon size inside the badge.
    """
    bg, border = _BADGE_THEMES.get(color_theme, _BADGE_THEMES["blue"])
    i_size = icon_size or max(int(size * 0.5), 16)
    ic = icon_color or None
    svg = icon(icon_name, ic, i_size)
    return f'''<div class="icon-badge icon-badge-{color_theme}" style="width:{size}px;height:{size}px;background:{bg};border:1px solid {border};border-radius:{max(size//4,8)}px;display:inline-flex;align-items:center;justify-content:center;">{svg}</div>'''


# ═══════════════════════════════════════════════════════
# THEME STATE MANAGEMENT
# ═══════════════════════════════════════════════════════

def get_current_theme_name():
    """Get the currently selected theme name from session state."""
    if 'app_theme' not in st.session_state:
        st.session_state.app_theme = "Midnight Pro"
    return st.session_state.app_theme


def get_current_theme():
    """Get the current theme dictionary."""
    name = get_current_theme_name()
    if name not in THEMES:
        name = "Midnight Pro"
        st.session_state.app_theme = name
    return THEMES[name]


def render_theme_switcher():
    """No-op — kept for backward compatibility. Single theme, no switcher needed."""
    pass


def generate_theme_css():
    """Generate CSS custom properties from the current theme."""
    t = get_current_theme()
    
    return f"""
    :root {{
        --bg-primary: {t['bg_primary']};
        --bg-secondary: {t['bg_secondary']};
        --bg-card: {t['bg_card']};
        --bg-glass: {t['bg_glass']};
        --accent-primary: {t['accent_primary']};
        --accent-primary-glow: {t['accent_primary_glow']};
        --accent-secondary: {t['accent_secondary']};
        --accent-secondary-glow: {t['accent_secondary_glow']};
        --accent-green: {t['accent_success']};
        --accent-red: {t['accent_danger']};
        --accent-purple: {t['accent_purple']};
        --accent-amber: {t.get('accent_warning', '#F59E0B')};
        --accent-amber-glow: rgba(245, 158, 11, 0.25);
        --accent-blue: {t['accent_primary']};
        --accent-blue-glow: {t['accent_primary_glow']};
        --text-primary: {t['text_primary']};
        --text-secondary: {t['text_secondary']};
        --text-muted: {t['text_muted']};
        --border-subtle: {t['border_subtle']};
        --border-glow: {t['border_glow']};
    }}

    .stApp {{
        background: radial-gradient(ellipse at 15% 50%, {t['gradient_orb1']}, transparent 50%),
                    radial-gradient(ellipse at 85% 30%, {t['gradient_orb2']}, transparent 50%),
                    {t['bg_primary']} !important;
    }}

    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, {t['sidebar_bg_start']} 0%, {t['sidebar_bg_end']} 100%) !important;
        border-right: 1px solid {t['border_subtle']} !important;
    }}

    .hero-section {{
        background: linear-gradient(135deg, {t['gradient_hero_start']} 0%, {t['gradient_hero_end']} 100%);
    }}

    .hero-section::after {{
        background: radial-gradient(circle, {t['accent_primary_glow']}, transparent 60%);
    }}

    .hero-section::before {{
        background: radial-gradient(circle, {t['accent_secondary_glow']}, transparent 60%);
    }}

    div[data-testid="stMetric"] [data-testid="stMetricValue"] {{
        color: {t['accent_primary']} !important;
    }}

    .metric-card::before {{
        background: linear-gradient(90deg, {t['accent_primary']}, {t['accent_secondary']});
    }}

    .metric-value {{
        color: {t['accent_primary']};
    }}

    .metric-card:hover {{
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.5), 0 0 20px {t['accent_primary_glow']};
    }}

    div[data-testid="stMetric"]:hover {{
        border-color: {t['border_glow']};
        box-shadow: 0 0 35px {t['accent_primary_glow']};
    }}

    .feature-card:hover {{
        border-color: rgba(96, 165, 250, 0.3);
        box-shadow: 0 0 35px {t['accent_primary_glow']};
    }}

    .why-badge {{
        background: rgba(17, 24, 39, 0.8);
        border-color: {t['border_subtle']};
        color: {t['text_secondary']};
    }}

    .why-badge strong {{
        color: {t['text_primary']};
    }}

    /* Theme-adaptive button overrides */
    .stButton > button[kind="primary"], 
    .stButton > button[data-testid="stBaseButton-primary"] {{
        background: {t['gradient_btn']} !important;
    }}

    /* Theme preview dot */
    .theme-dot {{
        width: 12px;
        height: 12px;
        border-radius: 50%;
        display: inline-block;
        margin-right: 6px;
        border: 1.5px solid rgba(255,255,255,0.2);
    }}

    /* Premium icon styling */
    .premium-icon svg {{
        filter: drop-shadow(0 1px 2px rgba(0,0,0,0.3));
        transition: all 0.3s ease;
    }}

    .feature-card:hover .premium-icon svg,
    .glass-card:hover .premium-icon svg {{
        filter: drop-shadow(0 2px 8px {t['accent_primary_glow']});
        transform: scale(1.1);
    }}

    /* Icon container for feature cards */
    .icon-container {{
        width: 48px;
        height: 48px;
        border-radius: 12px;
        background: {t['accent_primary_glow']};
        display: flex;
        align-items: center;
        justify-content: center;
        margin-bottom: 0.75rem;
        transition: all 0.3s ease;
    }}

    .feature-card:hover .icon-container {{
        background: {t['accent_primary']};
        transform: scale(1.05);
        box-shadow: 0 4px 16px {t['accent_primary_glow']};
    }}

    .feature-card:hover .icon-container svg {{
        stroke: #fff !important;
    }}
    """


def apply_theme():
    """Apply the current theme's CSS to the page. Call this at the top of every page."""
    # Load base CSS
    css_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'assets', 'custom.css')
    base_css = ""
    if os.path.exists(css_path):
        with open(css_path, 'r', encoding='utf-8') as f:
            base_css = f.read()
    
    # Generate theme overrides
    theme_css = generate_theme_css()
    
    # Inject both
    st.markdown(f'<style>{base_css}\n{theme_css}</style>', unsafe_allow_html=True)

    # ── Inject beforeunload JS for unsaved-changes warning ──
    # This runs client-side: warns the user before closing/refreshing the browser
    # tab when the session has unsaved changes, and triggers a visibility-change
    # auto-save via a hidden Streamlit component message.
    if st.session_state.get('_is_dirty', False):
        st.markdown("""
        <script>
        (function() {
            // Prevent duplicate listeners
            if (window._aaprojBeforeUnloadSet) return;
            window._aaprojBeforeUnloadSet = true;

            window.addEventListener('beforeunload', function(e) {
                e.preventDefault();
                e.returnValue = 'You have unsaved changes. Are you sure you want to leave?';
                return e.returnValue;
            });

            // Auto-save trigger on tab visibility change (background)
            document.addEventListener('visibilitychange', function() {
                if (document.visibilityState === 'hidden') {
                    // Signal Streamlit to auto-save via a hidden button click
                    var autoSaveBtn = document.getElementById('auto-save-trigger');
                    if (autoSaveBtn) autoSaveBtn.click();
                }
            });
        })();
        </script>
        """, unsafe_allow_html=True)


def render_sidebar_brand():
    """Render the premium sidebar branding with dark theme aesthetic."""
    t = get_current_theme()
    
    st.markdown(f"""
    <div style="text-align:center; padding: 1rem 0 0.5rem;">
        <div style="width: 44px; height: 44px; border-radius: 14px; 
             background: linear-gradient(135deg, {t['accent_primary']}, {t['accent_purple']});
             display: inline-flex; align-items: center; justify-content: center;
             box-shadow: 0 4px 16px {t['accent_primary_glow']};
             margin-bottom: 0.6rem;">
            {icon("car", "#ffffff", 24)}
        </div>
        <div style="font-size: 1.15rem; font-weight: 700; 
             background: {t['logo_gradient']};
             -webkit-background-clip: text; -webkit-text-fill-color: transparent;
             background-clip: text;">AutoAnalytics Pro</div>
        <div style="font-size: 0.65rem; color: {t['text_muted']}; letter-spacing: 0.12em; 
             text-transform: uppercase; margin-top: 0.2rem;">
            Data Toolkit
        </div>
    </div>
    """, unsafe_allow_html=True)
