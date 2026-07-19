import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go

st.set_page_config(
    page_title="F1 Overcut Predictor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Light theme CSS
st.markdown("""
<style>
    .stApp { background-color: #f5f5f5; color: #1a1a1a; }
    [data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 2px solid #e0e0e0;
    }
    .section-header {
        color: #cc0000;
        font-size: 1.1rem;
        font-weight: 700;
        border-bottom: 2px solid #cc0000;
        padding-bottom: 4px;
        margin-bottom: 12px;
    }
    .verdict-success {
        background-color: #e8f5e9;
        border-left: 6px solid #2e7d32;
        border-radius: 8px;
        padding: 16px 20px;
        font-size: 1.2rem;
        font-weight: 700;
        color: #1b5e20;
    }
    .verdict-marginal {
        background-color: #fff8e1;
        border-left: 6px solid #f57f17;
        border-radius: 8px;
        padding: 16px 20px;
        font-size: 1.2rem;
        font-weight: 700;
        color: #e65100;
    }
    .verdict-fail {
        background-color: #ffebee;
        border-left: 6px solid #c62828;
        border-radius: 8px;
        padding: 16px 20px;
        font-size: 1.2rem;
        font-weight: 700;
        color: #b71c1c;
    }
    h1 { color: #cc0000 !important; font-weight: 800; }
    h2, h3 { color: #1a1a1a !important; }
    label { color: #333333 !important; font-weight: 500; }
    hr { border-color: #e0e0e0; }
    [data-testid="stMetricValue"] {
        color: #1a1a1a;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)

# Load models
model = joblib.load('models/overcut_model.pkl')
circuit_encoder = joblib.load('models/overcut_circuit_encoder.pkl')

# Feature order — MUST match training exactly
features_oc = [
    'CarPaceDelta',
    'GapWhenBPits',
    'TyreAgeDiff',
    'GapBuffer',
    'A_CompoundCode',
    'B_CompoundCode',
    'LapsAStayedOut',
    'OvercutDifficulty',
    'A_TyreLife',
    'B_TyreLife',
    'RemainingLaps',
    'CircuitCode',
    'AvgTrackTemp',
]

compound_map = {'SOFT': 0, 'MEDIUM': 1, 'HARD': 2,
                'INTERMEDIATE': 3, 'WET': 4}
available_circuits = list(circuit_encoder.classes_)

pit_loss_map = {
    'Monaco': 24, 'Singapore': 23, 'Hungary': 22, 'Spain': 22,
    'Bahrain': 21, 'Australia': 21, 'Monza': 18, 'Belgium': 19,
    'Japan': 20, 'Mexico': 22, 'Brazil': 21, 'Baku': 20,
}

def predict_overcut(
    gap_when_b_pits, car_pace_delta,
    a_tyre_life, b_tyre_life,
    a_compound, b_compound,
    laps_a_stayed_out, remaining_laps,
    circuit, avg_track_temp=40.0
):
    try:
        c_code = circuit_encoder.transform([circuit])[0]
    except ValueError:
        return None

    pit_loss = pit_loss_map.get(circuit, 21.0)
    a_code = compound_map.get(a_compound, 1)
    b_code = compound_map.get(b_compound, 1)

    tyre_age_diff = a_tyre_life - b_tyre_life
    fresh_tire_gain = laps_a_stayed_out * 1.5
    overcut_difficulty = fresh_tire_gain - pit_loss
    gap_buffer = pit_loss - gap_when_b_pits

    feature_row = pd.DataFrame([{
        'CarPaceDelta': car_pace_delta,
        'GapWhenBPits': gap_when_b_pits,
        'TyreAgeDiff': tyre_age_diff,
        'GapBuffer': gap_buffer,
        'A_CompoundCode': a_code,
        'B_CompoundCode': b_code,
        'LapsAStayedOut': laps_a_stayed_out,
        'OvercutDifficulty': overcut_difficulty,
        'A_TyreLife': a_tyre_life,
        'B_TyreLife': b_tyre_life,
        'RemainingLaps': remaining_laps,
        'CircuitCode': c_code,
        'AvgTrackTemp': avg_track_temp,
    }])[features_oc]

    prob = model.predict_proba(feature_row)[0][1]
    return prob

# ============ HEADER ============
st.title("🏎️ F1 Overcut Predictor")
st.markdown(
    "<p style='color:#555555; font-size:1rem;'>"
    "XGBoost model trained on 246 real pit stop events "
    "across 26 races (2023-2025) — ROC-AUC: 0.865 | "
    "CV ROC-AUC: 0.751 ± 0.088</p>",
    unsafe_allow_html=True
)

# Key difference callout
st.info(
    "**Overcut scenario**: Rival (B) pits first. "
    "Your driver (A) stays out to gain track position. "
    "Will A still be ahead when both drivers have pitted?"
)

tab1, tab2 = st.tabs(["🔮 Prediction", "📊 Sensitivity Analysis"])

# ============ TAB 1: PREDICTION ============
with tab1:
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown(
            "<div class='section-header'>Circuit & Conditions</div>",
            unsafe_allow_html=True
        )
        circuit = st.selectbox("Circuit", options=available_circuits)
        avg_track_temp = st.slider(
            "Track Temperature (°C)",
            min_value=24.0, max_value=49.0, value=40.0
        )
        remaining_laps = st.number_input(
            "Remaining Race Laps",
            min_value=1, max_value=80, value=30
        )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            "<div class='section-header'>Gap & Pace</div>",
            unsafe_allow_html=True
        )
        gap_when_b_pits = st.slider(
            "Gap When Rival (B) Pits (seconds)",
            min_value=0.1, max_value=5.0,
            value=1.5, step=0.1,
            help="How far behind B were you when B pitted"
        )
        car_pace_delta = st.slider(
            "Car Pace Delta (s/lap) — positive = you are faster",
            min_value=-2.0, max_value=2.0,
            value=0.0, step=0.1,
            help="Positive = your car is faster than rival's"
        )
        laps_a_stayed_out = st.number_input(
            "Laps You Plan to Stay Out After B Pits",
            min_value=1, max_value=12, value=4,
            help="Maximum 12 laps — beyond this the overcut window closes"
        )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            "<div class='section-header'>Tyre Information</div>",
            unsafe_allow_html=True
        )

        tc1, tc2 = st.columns(2)
        with tc1:
            st.markdown("**Your Driver (A) — Staying Out**")
            a_compound = st.selectbox(
                "Your Compound",
                options=['SOFT', 'MEDIUM', 'HARD'],
                key='a_compound',
                help="HARD = most durable = best for overcut"
            )
            a_tyre_life = st.number_input(
                "Your Tyre Age (laps)",
                min_value=1, max_value=60, value=12,
                key='a_tyre_life'
            )
        with tc2:
            st.markdown("**Rival (B) — Just Pitted**")
            b_compound = st.selectbox(
                "Rival's Old Compound",
                options=['SOFT', 'MEDIUM', 'HARD'],
                key='b_compound',
                help="What compound B was on when they pitted"
            )
            b_tyre_life = st.number_input(
                "Rival's Tyre Age When They Pitted (laps)",
                min_value=1, max_value=60, value=18,
                key='b_tyre_life'
            )

    with col_right:
        prob = predict_overcut(
            gap_when_b_pits=gap_when_b_pits,
            car_pace_delta=car_pace_delta,
            a_tyre_life=a_tyre_life,
            b_tyre_life=b_tyre_life,
            a_compound=a_compound,
            b_compound=b_compound,
            laps_a_stayed_out=laps_a_stayed_out,
            remaining_laps=remaining_laps,
            circuit=circuit,
            avg_track_temp=avg_track_temp
        )

        if prob is not None:
            pit_loss = pit_loss_map.get(circuit, 21.0)

            # Gauge
            gauge_color = (
                '#2e7d32' if prob >= 0.65
                else '#f57f17' if prob >= 0.30
                else '#c62828'
            )
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number={'suffix': '%', 'font': {'size': 48,
                                                 'color': '#1a1a1a'}},
                title={
                    'text': "Overcut Success Probability",
                    'font': {'size': 18, 'color': '#1a1a1a'}
                },
                gauge={
                    'axis': {'range': [0, 100],
                             'tickcolor': '#1a1a1a',
                             'tickfont': {'color': '#1a1a1a'}},
                    'bar': {'color': gauge_color},
                    'bgcolor': '#f0f0f0',
                    'bordercolor': '#cccccc',
                    'steps': [
                        {'range': [0, 30], 'color': '#ffebee'},
                        {'range': [30, 50], 'color': '#fff8e1'},
                        {'range': [50, 65], 'color': '#f1f8e9'},
                        {'range': [65, 100], 'color': '#e8f5e9'},
                    ],
                    'threshold': {
                        'line': {'color': '#333333', 'width': 3},
                        'thickness': 0.8,
                        'value': 50
                    }
                }
            ))
            fig_gauge.update_layout(
                height=300,
                paper_bgcolor='#ffffff',
                font={'color': '#1a1a1a'},
                margin=dict(l=30, r=30, t=60, b=20)
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

            # Verdict
            if prob >= 0.65:
                verdict = "✅ STAY OUT — High confidence overcut"
                css_class = "verdict-success"
            elif prob >= 0.45:
                verdict = "🟡 CONSIDER STAYING — Moderate confidence"
                css_class = "verdict-marginal"
            elif prob >= 0.30:
                verdict = "⚠️ MARGINAL — Low confidence either way"
                css_class = "verdict-marginal"
            else:
                verdict = "❌ PIT NOW — Overcut unlikely to work"
                css_class = "verdict-fail"

            st.markdown(
                f"<div class='{css_class}'>{verdict}</div>",
                unsafe_allow_html=True
            )

            st.markdown("<br>", unsafe_allow_html=True)

            # Key metrics
            st.markdown(
                "<div class='section-header'>Key Factors</div>",
                unsafe_allow_html=True
            )
            m1, m2, m3 = st.columns(3)
            fresh_tire_gain = laps_a_stayed_out * 1.5
            overcut_difficulty = fresh_tire_gain - pit_loss

            with m1:
                st.metric(
                    "Car Pace Advantage",
                    f"{car_pace_delta:+.2f}s/lap",
                    delta="Favours overcut"
                    if car_pace_delta > 0 else "Against overcut"
                )
            with m2:
                st.metric(
                    "Track Position Buffer",
                    f"{pit_loss - gap_when_b_pits:.1f}s",
                    delta="Gap you gained when B pitted"
                )
            with m3:
                st.metric(
                    "Overcut Difficulty",
                    f"{overcut_difficulty:+.1f}s",
                    delta="Negative = still viable"
                    if overcut_difficulty < 0 else "Window closing"
                )

            st.markdown("<br>", unsafe_allow_html=True)

            # Probability bar
            st.markdown(
                "<div class='section-header'>"
                "Confidence Breakdown</div>",
                unsafe_allow_html=True
            )
            bar_color = (
                "#2e7d32" if prob >= 0.65
                else "#f57f17" if prob >= 0.30
                else "#c62828"
            )
            fig_bar = go.Figure()
            fig_bar.add_bar(
                x=[prob * 100], y=['Overcut'],
                orientation='h',
                marker_color=bar_color,
                text=[f"{prob:.1%}"],
                textposition='inside',
                textfont=dict(color='white', size=14)
            )
            fig_bar.add_bar(
                x=[(1 - prob) * 100], y=['Overcut'],
                orientation='h',
                marker_color='#e0e0e0',
                text=[f"{1-prob:.1%}"],
                textposition='inside',
                textfont=dict(color='#666666', size=14)
            )
            fig_bar.update_layout(
                barmode='stack',
                height=80,
                paper_bgcolor='#ffffff',
                plot_bgcolor='#ffffff',
                showlegend=False,
                margin=dict(l=0, r=0, t=0, b=0),
                xaxis=dict(
                    range=[0, 100],
                    showticklabels=False,
                    showgrid=False
                ),
                yaxis=dict(
                    showticklabels=False,
                    showgrid=False
                )
            )
            st.plotly_chart(fig_bar, use_container_width=True)

            # Overcut window warning
            if laps_a_stayed_out >= 10:
                st.warning(
                    f"⚠️ Staying out {laps_a_stayed_out} laps gives B "
                    f"{fresh_tire_gain:.1f}s of fresh tire advantage — "
                    f"approaching the limit of the overcut window."
                )
            elif overcut_difficulty > 0:
                st.error(
                    "🚨 B has already recovered the pit loss on fresh tires. "
                    "The overcut window has closed — pit immediately."
                )

    st.markdown("---")
    st.caption(
        "Model: XGBoost | 246 training examples | 26 races 2023-2025 | "
        "ROC-AUC 0.865 | CV ROC-AUC 0.751 | "
        "Max overcut window: 12 laps. "
        "Car pace delta must be manually estimated."
    )

# ============ TAB 2: SENSITIVITY ============
with tab2:
    st.subheader("Sensitivity Analysis")
    st.caption(
        "How does overcut success probability change "
        "as gap and car pace vary?"
    )

    s1, s2, s3 = st.columns(3)
    with s1:
        sens_circuit = st.selectbox(
            "Circuit", options=available_circuits,
            key='sens_circuit'
        )
        sens_temp = st.slider(
            "Track Temp (°C)", 24.0, 49.0, 40.0,
            key='sens_temp'
        )
    with s2:
        sens_remaining = st.number_input(
            "Remaining Laps", 5, 80, 30,
            key='sens_remaining'
        )
        sens_laps_out = st.number_input(
            "Laps A Stays Out", 1, 12, 4,
            key='sens_laps_out'
        )
    with s3:
        sens_a_compound = st.selectbox(
            "Your Compound (A)",
            ['SOFT', 'MEDIUM', 'HARD'],
            key='sens_a'
        )
        sens_b_compound = st.selectbox(
            "Rival's Old Compound (B)",
            ['SOFT', 'MEDIUM', 'HARD'],
            key='sens_b'
        )
        sens_a_tyre = st.number_input(
            "Your Tyre Age", 1, 60, 12,
            key='sens_a_tyre'
        )
        sens_b_tyre = st.number_input(
            "Rival Tyre Age When Pitting", 1, 60, 18,
            key='sens_b_tyre'
        )

    if st.button("Generate Sensitivity Heatmap", type="primary"):
        with st.spinner("Computing 2500 predictions..."):
            gap_range = np.linspace(0.1, 5.0, 50)
            pace_range = np.linspace(-2.0, 2.0, 50)
            GAP, PACE = np.meshgrid(gap_range, pace_range)

            probs_grid = np.zeros(GAP.shape)
            for i in range(GAP.shape[0]):
                for j in range(GAP.shape[1]):
                    p = predict_overcut(
                        gap_when_b_pits=GAP[i, j],
                        car_pace_delta=PACE[i, j],
                        a_tyre_life=sens_a_tyre,
                        b_tyre_life=sens_b_tyre,
                        a_compound=sens_a_compound,
                        b_compound=sens_b_compound,
                        laps_a_stayed_out=sens_laps_out,
                        remaining_laps=sens_remaining,
                        circuit=sens_circuit,
                        avg_track_temp=sens_temp
                    )
                    probs_grid[i, j] = p if p is not None else 0.5

        fig_heat = go.Figure()
        fig_heat.add_trace(go.Contour(
            x=gap_range,
            y=pace_range,
            z=probs_grid,
            colorscale=[
                [0.0, '#ffebee'],
                [0.25, '#ffcdd2'],
                [0.4, '#fff8e1'],
                [0.5, '#f9fbe7'],
                [0.65, '#c8e6c9'],
                [1.0, '#1b5e20'],
            ],
            contours=dict(coloring='heatmap', showlines=True),
            colorbar=dict(
                title='Success Probability',
                tickformat='.0%',
                tickfont=dict(color='#1a1a1a'),
                titlefont=dict(color='#1a1a1a')
            ),
            hovertemplate=(
                'Gap: %{x:.2f}s<br>'
                'Pace Delta: %{y:.2f}s/lap<br>'
                'Probability: %{z:.1%}'
                '<extra></extra>'
            )
        ))

        # 50% boundary
        fig_heat.add_trace(go.Contour(
            x=gap_range,
            y=pace_range,
            z=probs_grid,
            contours=dict(start=0.5, end=0.5, coloring='lines'),
            line=dict(color='#333333', width=3),
            showscale=False,
            hoverinfo='skip',
            name='50% boundary'
        ))

        # Equal pace reference
        fig_heat.add_hline(
            y=0,
            line_dash='dash',
            line_color='#cc0000',
            opacity=0.8,
            annotation_text='Equal car pace',
            annotation_position='right',
            annotation_font_color='#cc0000'
        )

        fig_heat.update_layout(
            xaxis_title='Gap When B Pits (seconds)',
            yaxis_title='Car Pace Delta (B slower - A slower, s/lap)',
            title=dict(
                text=f'Overcut Success Probability — {sens_circuit}',
                font=dict(color='#1a1a1a', size=16)
            ),
            plot_bgcolor='#ffffff',
            paper_bgcolor='#f5f5f5',
            font=dict(color='#1a1a1a'),
            height=520,
            xaxis=dict(gridcolor='#e0e0e0'),
            yaxis=dict(gridcolor='#e0e0e0')
        )
        st.plotly_chart(fig_heat, use_container_width=True)
        st.caption(
            "Black line = 50% decision boundary. "
            "Red dashed = equal car pace reference. "
            "Green = overcut favoured. Red = pit now."
        )

st.markdown("---")
st.caption(
    "F1 Overcut Predictor | XGBoost | 2023-2025 race data | "
    "246 training examples | Max window: 12 laps | "
    "Built from scratch — F1 strategy ML project"
)