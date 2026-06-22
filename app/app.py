"""TurboPM — Streamlit dashboard for RUL prediction with SHAP explanations."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
import matplotlib.pyplot as plt

# ---------- paths (resolve relative to this file so it works locally + on HF Spaces)
ROOT = Path(__file__).resolve().parent.parent
ART  = ROOT / 'artifacts'
DATA = ROOT / 'data' / 'processed'
RAW  = ROOT / 'data' / 'raw'
SRC  = ROOT / 'src'

st.set_page_config(page_title='TurboPM — Engine RUL', layout='wide')

# ---------- load
@st.cache_resource
def load_artifacts():
    model = joblib.load(ART / 'model.pkl')
    with open(SRC / 'feature_cols.json') as f:
        feature_cols = json.load(f)
    with open(ART / 'results.json') as f:
        results = json.load(f)
    shap_pkg = np.load(ART / 'shap_values.npz')
    return model, feature_cols, results, shap_pkg['shap_test'], float(shap_pkg['expected_value'])

@st.cache_data
def load_test_data():
    # full per-cycle test frame for plotting sensor traces
    COLUMNS = (['unit_id', 'cycle']
               + [f'op_setting_{i}' for i in range(1, 4)]
               + [f'sensor_{i}' for i in range(1, 22)])
    test = pd.read_csv(RAW / 'test_FD001.txt', sep=r'\s+', header=None, names=COLUMNS)

    # last-cycle features (what the model actually scored)
    test_last = pd.read_feather(DATA / 'test_last.feather')

    # ground-truth RUL per unit
    rul = pd.read_csv(RAW / 'RUL_FD001.txt', sep=r'\s+', header=None, names=['RUL'])
    rul['unit_id'] = np.arange(1, len(rul) + 1)
    return test, test_last, rul

model, FEATURE_COLS, results, shap_test, expected_value = load_artifacts()
test_full, test_last, rul_df = load_test_data()

# ---------- header
st.title('TurboPM — Remaining Useful Life')
st.caption('Predicting cycles-to-failure on NASA C-MAPSS FD001 turbofan engines, with per-engine SHAP explanations.')

c1, c2, c3, c4 = st.columns(4)
c1.metric('Test RMSE',       f"{results['test']['rmse']:.2f}",   'cycles')
c2.metric('Test MAE',        f"{results['test']['mae']:.2f}",    'cycles')
c3.metric('NASA Score',      f"{results['test']['nasa_score']:.0f}")
c4.metric('Engines scored',  '100')

st.divider()

# ---------- engine selector
left, right = st.columns([1, 2])

with left:
    st.subheader('Select an engine')

    # quick filter to surface interesting cases
    rul_df_sorted = rul_df.sort_values('RUL').reset_index(drop=True)
    filter_mode = st.radio('Filter:', ['All', 'Failing (RUL < 30)', 'Mid-life (30–80)', 'Healthy (> 80)'])

    if filter_mode == 'Failing (RUL < 30)':
        choices = rul_df_sorted[rul_df_sorted['RUL'] < 30]['unit_id'].tolist()
    elif filter_mode == 'Mid-life (30–80)':
        choices = rul_df_sorted[(rul_df_sorted['RUL'] >= 30) & (rul_df_sorted['RUL'] <= 80)]['unit_id'].tolist()
    elif filter_mode == 'Healthy (> 80)':
        choices = rul_df_sorted[rul_df_sorted['RUL'] > 80]['unit_id'].tolist()
    else:
        choices = rul_df_sorted['unit_id'].tolist()

    unit_id = st.selectbox('Engine ID:', choices, index=0)

    true_rul = int(rul_df[rul_df['unit_id'] == unit_id]['RUL'].iloc[0])
    row = test_last[test_last['unit_id'] == unit_id].iloc[0]
    X_row = row[FEATURE_COLS].values.reshape(1, -1)
    pred = float(np.clip(model.predict(X_row)[0], 0, None))
    error = pred - true_rul

    st.metric('Predicted RUL', f'{pred:.1f} cycles')
    st.metric('Ground truth',  f'{true_rul} cycles',
              delta=f'{error:+.1f}',
              delta_color='inverse' if error > 0 else 'normal',
              help='Positive delta = LATE prediction (worse — would miss failure)')

with right:
    st.subheader(f'Engine {unit_id} — sensor history')
    unit_history = test_full[test_full['unit_id'] == unit_id].copy()

    top_sensors = ['sensor_4', 'sensor_11', 'sensor_15', 'sensor_2', 'sensor_9']
    fig, axes = plt.subplots(len(top_sensors), 1, figsize=(10, 7), sharex=True)
    for ax, s in zip(axes, top_sensors):
        ax.plot(unit_history['cycle'], unit_history[s], color='steelblue', lw=1.2)
        ax.set_ylabel(s, fontsize=9)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel('cycle')
    fig.suptitle(f'Top-5 sensors over engine {unit_id} lifetime ({len(unit_history)} cycles observed)',
                 fontsize=10)
    plt.tight_layout()
    st.pyplot(fig)

st.divider()

# ---------- SHAP waterfall
st.subheader(f'Why this prediction? — SHAP waterfall for engine {unit_id}')

idx = unit_id - 1
exp = shap.Explanation(
    values=shap_test[idx],
    base_values=expected_value,
    data=row[FEATURE_COLS].values,
    feature_names=FEATURE_COLS,
)
fig_w = plt.figure(figsize=(10, 6))
shap.plots.waterfall(exp, max_display=12, show=False)
plt.tight_layout()
st.pyplot(fig_w)

st.caption(
    'Each bar shows how that feature shifted the prediction away from the dataset mean. '
    'Red bars push toward higher RUL (healthier), blue toward lower (closer to failure). '
    'The model converges to a final prediction by summing these contributions.'
)

st.divider()

# ---------- global importance
with st.expander('Global feature importance (across all val engines)'):
    st.image(str(ART / 'shap_global_bar.png'), use_container_width=True)
    st.markdown(
        "**Top drivers:** sensor 4 (HPC outlet temperature) dominates, "
        "with rolling means over 5–10 cycles and the 30-cycle slope of sensor 11 "
        "rounding out the top features. This aligns with the published FD001 literature "
        "on which sensors carry the strongest degradation signal."
    )

# ---------- footer
st.caption(
    f'Model: LightGBM, {len(FEATURE_COLS)} features (rolling mean/std/slope over 5/10/30-cycle windows). '
    f'Trained on 80 engines, validated on 20, evaluated on 100 held-out test engines.'
)