"""
🎭 Data Story Director — Cinematic Data Narrative Generator
Auto-generates a chapter-based visual story from your dataset's statistical DNA.
No other analytics tool has this feature.
"""

import streamlit as st
import pandas as pd
import numpy as np
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from utils.theme_manager import apply_theme, get_current_theme, icon, icon_badge, render_sidebar_brand

st.set_page_config(page_title="Data Story Director — AutoAnalytics Pro", page_icon="🎭", layout="wide")
apply_theme()
t = get_current_theme()

with st.sidebar:
    render_sidebar_brand()
    st.markdown("---")

# ── Header ──
st.markdown(f"""
<div style="background: linear-gradient(135deg, rgba(6,182,212,0.12), rgba(139,92,246,0.10));
            backdrop-filter: blur(20px); border: 1px solid rgba(6,182,212,0.25);
            border-radius: 20px; padding: 2.5rem 2rem; margin-bottom: 2rem;
            text-align: center; position:relative; overflow:hidden;
            box-shadow: 0 20px 40px rgba(0,0,0,0.3);">
    <div style="position:relative; z-index:1;">
        <div style="margin-bottom:0.5rem;">{icon_badge("film", "cyan", "#22D3EE", 56)}</div>
        <div style="font-family:'Outfit',sans-serif; font-size:2.4rem; font-weight:800;
                    background: linear-gradient(135deg, #22D3EE, #A78BFA);
                    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
                    margin-bottom:0.6rem;">Data Story Director</div>
        <div style="font-size:1.05rem; color:{t['text_secondary']}; max-width:650px; margin:0 auto;">
            Your data wrote an autobiography — and it's surprisingly dramatic.<br>
            <span style="color:#22D3EE; font-weight:600;">No other analytics tool has this.</span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

if st.session_state.get('df') is None:
    st.warning("⚠️ No dataset loaded. Please go to the **Home page** to upload or load a sample dataset.")
    st.stop()

df = st.session_state.df

# ══════════════════════════════════════════════════════
# NARRATIVE ENGINE — Pure algorithmic, no LLM
# ══════════════════════════════════════════════════════

def drama_score_color(score):
    if score >= 75: return "#EF4444"
    if score >= 50: return "#F59E0B"
    if score >= 25: return "#22D3EE"
    return "#10B981"

def render_drama_meter(score, label="Drama Score"):
    color = drama_score_color(score)
    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:0.8rem; margin:0.5rem 0 1rem 0;">
        <div style="font-size:0.75rem; color:{t['text_secondary']}; text-transform:uppercase;
                    letter-spacing:0.08em; min-width:90px;">{label}</div>
        <div style="flex:1; height:8px; background:rgba(255,255,255,0.06); border-radius:99px; overflow:hidden;">
            <div style="width:{score}%; height:100%; border-radius:99px;
                        background: linear-gradient(90deg, {color}, {color}aa);
                        box-shadow: 0 0 12px {color}66;
                        transition: width 1s cubic-bezier(0.16,1,0.3,1);"></div>
        </div>
        <div style="font-size:1rem; font-weight:700; color:{color}; min-width:40px; text-align:right;">{score}</div>
    </div>
    """, unsafe_allow_html=True)

def render_chapter_header(num, title, subtitle, color="#22D3EE"):
    st.markdown(f"""
    <div class="story-chapter" style="border-left: 3px solid {color};">
        <div style="display:flex; align-items:baseline; gap:0.8rem; margin-bottom:0.3rem;">
            <span style="font-family:'Outfit',sans-serif; font-size:0.7rem; font-weight:700;
                         color:{color}; text-transform:uppercase; letter-spacing:0.15em;">
                {'Prologue' if num == 0 else 'Epilogue' if num == 99 else f'Chapter {num}'}
            </span>
        </div>
        <div style="font-family:'Outfit',sans-serif; font-size:1.5rem; font-weight:700;
                    color:{t['text_primary']}; margin-bottom:0.2rem;">{title}</div>
        <div style="font-size:0.88rem; color:{t['text_secondary']}; font-style:italic;">{subtitle}</div>
    </div>
    """, unsafe_allow_html=True)

def narrate(text):
    st.markdown(f"""<div class="narrative-text">{text}</div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
# GENERATE STORY
# ══════════════════════════════════════════════════════

if st.button("🎬 Generate My Data Story", type="primary", use_container_width=True):

    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    n_rows, n_cols = df.shape
    completeness = (1 - df.isna().mean().mean()) * 100
    n_missing = int(df.isna().sum().sum())
    n_dupes = int(df.duplicated().sum())

    overall_drama = 0  # accumulate

    # ────────────────────────────────────────────────
    # PROLOGUE: The Dataset Arrives
    # ────────────────────────────────────────────────
    st.markdown("---")
    render_chapter_header(0, "The Dataset Arrives", "First impressions of the raw data", "#22D3EE")

    size_adj = "massive" if n_rows > 50000 else "substantial" if n_rows > 5000 else "modest" if n_rows > 500 else "compact"
    health_adj = "pristine" if completeness > 98 else "healthy" if completeness > 90 else "wounded" if completeness > 75 else "critically damaged"

    narrate(f"""
    A <strong>{size_adj}</strong> dataset of <strong>{n_rows:,}</strong> rows and
    <strong>{n_cols}</strong> columns enters the stage. It carries
    <strong>{len(numeric_cols)}</strong> numeric voices and
    <strong>{len(cat_cols)}</strong> categorical characters.
    """)

    health_drama = max(0, min(100, int(100 - completeness) * 3))
    if n_missing > 0:
        narrate(f"""
        <span style="color:#F59E0B;">⚡ But there's trouble beneath the surface.</span>
        <strong>{n_missing:,}</strong> values are missing — the dataset's condition is
        <strong>{health_adj}</strong> at <strong>{completeness:.1f}%</strong> completeness.
        """)
    else:
        narrate(f"""
        <span style="color:#10B981;">✨ Remarkably clean.</span> Not a single missing value.
        The dataset arrives in <strong>{health_adj}</strong> condition — <strong>{completeness:.1f}%</strong> complete.
        """)

    if n_dupes > 0:
        narrate(f'<span style="color:#EF4444;">🔁 {n_dupes:,} duplicate rows</span> lurk within, like echoes of data already told.')
        health_drama = min(100, health_drama + 15)

    render_drama_meter(health_drama)
    overall_drama += health_drama

    cols_p = st.columns(4)
    cols_p[0].metric("Rows", f"{n_rows:,}")
    cols_p[1].metric("Columns", f"{n_cols}")
    cols_p[2].metric("Completeness", f"{completeness:.1f}%")
    cols_p[3].metric("Duplicates", f"{n_dupes:,}")

    # ────────────────────────────────────────────────
    # CHAPTER 1: The Characters
    # ────────────────────────────────────────────────
    st.markdown("---")
    render_chapter_header(1, "The Characters", "Who are the columns, and what stories do they carry?", "#8B5CF6")

    if len(numeric_cols) > 0:
        # Find the most volatile and most stable columns
        cv_map = {}
        for c in numeric_cols:
            s = df[c].dropna()
            if len(s) > 1 and s.mean() != 0:
                cv_map[c] = abs(s.std() / s.mean()) * 100

        if cv_map:
            most_wild = max(cv_map, key=cv_map.get)
            most_calm = min(cv_map, key=cv_map.get)
            narrate(f"""
            Among the numeric cast, <strong>{most_wild}</strong> is the wildcard —
            with a coefficient of variation of <strong>{cv_map[most_wild]:.1f}%</strong>, it swings
            unpredictably. Meanwhile, <strong>{most_calm}</strong> is the steady anchor
            at just <strong>{cv_map[most_calm]:.1f}%</strong> variation.
            """)
            char_drama = min(100, int(cv_map[most_wild] / 2))
        else:
            narrate("The numeric columns hold their values close — little variation to speak of.")
            char_drama = 10
    else:
        narrate("No numeric characters on stage — this is a purely categorical tale.")
        char_drama = 20

    if len(cat_cols) > 0:
        max_card = max(cat_cols, key=lambda c: df[c].nunique())
        min_card = min(cat_cols, key=lambda c: df[c].nunique())
        narrate(f"""
        On the categorical side, <strong>{max_card}</strong> has the richest vocabulary
        with <strong>{df[max_card].nunique()}</strong> unique values, while
        <strong>{min_card}</strong> speaks in just <strong>{df[min_card].nunique()}</strong> distinct terms.
        """)

    render_drama_meter(char_drama)
    overall_drama += char_drama

    # Sparkline-style distribution previews
    if len(numeric_cols) > 0:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        show_cols = numeric_cols[:8]
        fig = make_subplots(rows=2, cols=min(4, len(show_cols)),
                            subplot_titles=[c[:20] for c in show_cols[:8]],
                            vertical_spacing=0.18, horizontal_spacing=0.06)
        for i, col in enumerate(show_cols):
            r, c_idx = (i // 4) + 1, (i % 4) + 1
            vals = df[col].dropna()
            fig.add_trace(go.Histogram(x=vals, nbinsx=30, marker_color="#22D3EE",
                                       opacity=0.7, showlegend=False), row=r, col=c_idx)

        fig.update_layout(
            height=320, margin=dict(l=20, r=20, t=40, b=20),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#94A3B8", size=10),
        )
        fig.update_xaxes(showgrid=False, showticklabels=False)
        fig.update_yaxes(showgrid=False, showticklabels=False)
        st.plotly_chart(fig, use_container_width=True)

    # ────────────────────────────────────────────────
    # CHAPTER 2: Rising Tensions (Correlations)
    # ────────────────────────────────────────────────
    corr_drama = 10
    if len(numeric_cols) >= 2:
        st.markdown("---")
        render_chapter_header(2, "Rising Tensions", "Hidden alliances and rivalries between variables", "#F59E0B")

        corr_matrix = df[numeric_cols].corr()
        # Find strongest correlations (excluding self)
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
        corr_pairs = []
        for i in range(len(numeric_cols)):
            for j in range(i+1, len(numeric_cols)):
                r = corr_matrix.iloc[i, j]
                if not np.isnan(r):
                    corr_pairs.append((numeric_cols[i], numeric_cols[j], r))

        corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)

        if corr_pairs and abs(corr_pairs[0][2]) > 0.5:
            top = corr_pairs[0]
            rel = "powerful alliance" if top[2] > 0 else "fierce rivalry"
            narrate(f"""
            A <strong>{rel}</strong> emerges between <strong>{top[0]}</strong> and
            <strong>{top[1]}</strong> — correlation of <strong>{top[2]:.2f}</strong>.
            {"When one rises, the other follows." if top[2] > 0 else "When one rises, the other falls."}
            """)
            corr_drama = min(100, int(abs(top[2]) * 100))

            if len(corr_pairs) > 1 and abs(corr_pairs[1][2]) > 0.4:
                t2 = corr_pairs[1]
                narrate(f'Another notable bond: <strong>{t2[0]}</strong> & <strong>{t2[1]}</strong> (r = {t2[2]:.2f}).')
        else:
            narrate("The variables keep their distance — no strong alliances or rivalries detected. Each column tells its own independent story.")

        render_drama_meter(corr_drama)

        # Heatmap
        import plotly.express as px
        fig_h = px.imshow(corr_matrix, text_auto=".2f", color_continuous_scale="RdBu_r",
                          zmin=-1, zmax=1, aspect="auto")
        fig_h.update_layout(
            height=400, margin=dict(l=20, r=20, t=20, b=20),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#94A3B8", size=10),
            coloraxis_colorbar=dict(thickness=12, len=0.6),
        )
        st.plotly_chart(fig_h, use_container_width=True)
        overall_drama += corr_drama

    # ────────────────────────────────────────────────
    # CHAPTER 3: The Outliers (CLIMAX)
    # ────────────────────────────────────────────────
    outlier_drama = 10
    if len(numeric_cols) >= 1:
        st.markdown("---")
        render_chapter_header(3, "The Outliers", "Not everything follows the rules", "#EF4444")

        # Z-score outlier detection
        outlier_report = {}
        for col in numeric_cols[:10]:
            s = df[col].dropna()
            if len(s) > 10 and s.std() > 0:
                z = np.abs((s - s.mean()) / s.std())
                n_out = int((z > 3).sum())
                if n_out > 0:
                    outlier_report[col] = n_out

        total_outliers = sum(outlier_report.values()) if outlier_report else 0

        if outlier_report:
            worst_col = max(outlier_report, key=outlier_report.get)
            narrate(f"""
            <span style="color:#EF4444; font-weight:700;">⚠️ {total_outliers} data points defy the norm.</span>
            The biggest rebel is <strong>{worst_col}</strong> with
            <strong>{outlier_report[worst_col]}</strong> values lurking beyond 3 standard deviations
            from the crowd.
            """)
            outlier_drama = min(100, int(total_outliers / max(1, n_rows) * 2000))

            # Scatter of worst outlier column
            import plotly.graph_objects as go
            s = df[worst_col].dropna().reset_index(drop=True)
            z = np.abs((s - s.mean()) / s.std())
            colors = ['#EF4444' if v > 3 else 'rgba(34,211,238,0.25)' for v in z]
            sizes = [10 if v > 3 else 3 for v in z]

            fig_o = go.Figure()
            fig_o.add_trace(go.Scatter(
                x=list(range(len(s))), y=s, mode='markers',
                marker=dict(color=colors, size=sizes, line=dict(width=0)),
                hovertemplate=f"{worst_col}: %{{y:.2f}}<extra></extra>"
            ))
            fig_o.update_layout(
                title=dict(text=f"Outlier Map: {worst_col}", font=dict(color="#F8FAFC", size=14)),
                height=300, margin=dict(l=40, r=20, t=50, b=30),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#94A3B8"),
                xaxis=dict(showgrid=False, title="Index"),
                yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.04)", title=worst_col),
            )
            st.plotly_chart(fig_o, use_container_width=True)

            if len(outlier_report) > 1:
                other_rebels = [f"**{c}** ({n})" for c, n in sorted(outlier_report.items(), key=lambda x: -x[1]) if c != worst_col][:4]
                st.markdown(f"Other columns with outliers: {', '.join(other_rebels)}")
        else:
            narrate("""
            <span style="color:#10B981;">🎯 Remarkably well-behaved.</span> No extreme outliers detected —
            every value stays within 3 standard deviations. This dataset plays by the rules.
            """)

        render_drama_meter(outlier_drama)
        overall_drama += outlier_drama

    # ────────────────────────────────────────────────
    # CHAPTER 4: Hidden Patterns
    # ────────────────────────────────────────────────
    pattern_drama = 15
    if len(numeric_cols) >= 2:
        st.markdown("---")
        render_chapter_header(4, "Hidden Patterns", "What the data reveals when you look deeper", "#10B981")

        try:
            from sklearn.preprocessing import StandardScaler
            from sklearn.cluster import KMeans

            cluster_cols = numeric_cols[:6]
            df_clean = df[cluster_cols].dropna()

            if len(df_clean) > 30:
                scaler = StandardScaler()
                X = scaler.fit_transform(df_clean)

                # Optimal k via simple elbow (max 5)
                k = min(4, max(2, len(df_clean) // 100))
                km = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=100)
                labels = km.fit_predict(X)

                cluster_sizes = pd.Series(labels).value_counts().sort_index()
                biggest = cluster_sizes.idxmax()
                smallest = cluster_sizes.idxmin()

                narrate(f"""
                Beneath the surface, <strong>{k} distinct tribes</strong> emerge from the data.
                The largest group holds <strong>{cluster_sizes[biggest]:,}</strong> members,
                while the smallest has just <strong>{cluster_sizes[smallest]:,}</strong> —
                {"a well-balanced population." if cluster_sizes.std() / cluster_sizes.mean() < 0.3 else "a sign of natural segmentation."}
                """)

                pattern_drama = min(80, int(cluster_sizes.std() / max(1, cluster_sizes.mean()) * 100 + 20))

                # Show 2D projection using first 2 numeric cols
                import plotly.express as px
                plot_df = df_clean.copy()
                plot_df['Cluster'] = [f"Group {l+1}" for l in labels]
                c1, c2 = cluster_cols[0], cluster_cols[1]
                fig_c = px.scatter(plot_df, x=c1, y=c2, color='Cluster',
                                   color_discrete_sequence=["#22D3EE", "#A78BFA", "#F59E0B", "#EF4444", "#10B981"],
                                   opacity=0.6)
                fig_c.update_layout(
                    height=350, margin=dict(l=40, r=20, t=20, b=40),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#94A3B8"), legend=dict(font=dict(color="#94A3B8")),
                    xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.04)"),
                    yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.04)"),
                )
                st.plotly_chart(fig_c, use_container_width=True)
            else:
                narrate("The dataset is too small for meaningful pattern discovery. More data needed to reveal hidden tribes.")
        except Exception:
            narrate("Pattern analysis couldn't run on this dataset — the columns may need cleaning first.")

        render_drama_meter(pattern_drama)
        overall_drama += pattern_drama

    # ────────────────────────────────────────────────
    # EPILOGUE: The Verdict
    # ────────────────────────────────────────────────
    st.markdown("---")
    n_chapters = 2 + (1 if len(numeric_cols) >= 2 else 0) + (1 if len(numeric_cols) >= 1 else 0) + (1 if len(numeric_cols) >= 2 else 0)
    final_drama = min(100, max(5, overall_drama // max(1, n_chapters - 1)))
    render_chapter_header(99, "The Verdict", "What this data is trying to tell you", "#A78BFA")

    # Generate top insights
    insights = []
    if n_missing > 0:
        insights.append(f"🩹 <strong>Data hygiene:</strong> {n_missing:,} missing values need attention ({100-completeness:.1f}% gaps).")
    if n_dupes > 0:
        insights.append(f"🔁 <strong>Duplicates:</strong> {n_dupes:,} duplicate rows should be reviewed.")
    if outlier_report:
        insights.append(f"🎯 <strong>Outliers:</strong> {total_outliers} extreme values detected — investigate {worst_col} first.")
    if corr_pairs and abs(corr_pairs[0][2]) > 0.7:
        tp = corr_pairs[0]
        insights.append(f"🔗 <strong>Multicollinearity risk:</strong> {tp[0]} & {tp[1]} (r={tp[2]:.2f}) — consider dropping one for ML models.")
    if not insights:
        insights.append("✅ <strong>Clean bill of health.</strong> This dataset is well-structured and ready for analysis.")

    drama_label = "🔥 Explosive" if final_drama >= 75 else "⚡ Dramatic" if final_drama >= 50 else "🌊 Moderate" if final_drama >= 25 else "😌 Calm"

    st.markdown(f"""
    <div class="verdict-card">
        <div style="text-align:center; margin-bottom:1.2rem;">
            <div style="font-size:2.5rem; font-weight:800; color:{drama_score_color(final_drama)};
                        font-family:'Outfit',sans-serif;">{final_drama}</div>
            <div style="font-size:0.85rem; color:{t['text_secondary']}; text-transform:uppercase;
                        letter-spacing:0.1em;">Overall Drama Score — {drama_label}</div>
        </div>
        <div style="border-top:1px solid rgba(255,255,255,0.06); padding-top:1rem;">
            <div style="font-size:0.8rem; color:{t['text_secondary']}; text-transform:uppercase;
                        letter-spacing:0.08em; margin-bottom:0.6rem; font-weight:600;">Key Findings</div>
            {''.join(f'<div style="padding:0.4rem 0; font-size:0.9rem; color:{t["text_primary"]}; line-height:1.6;">{ins}</div>' for ins in insights)}
        </div>
    </div>
    """, unsafe_allow_html=True)

    render_drama_meter(final_drama, "Overall Drama")

    st.markdown(f"""
    <div style="text-align:center; padding:1.5rem 0; color:{t['text_muted']}; font-size:0.78rem;">
        🎭 Story generated from {n_rows:,} rows × {n_cols} columns — no AI, pure statistics.
    </div>
    """, unsafe_allow_html=True)
