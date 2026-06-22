# TurboPM — Remaining Useful Life prediction for rotating equipment

Predict cycles-to-failure on multivariate sensor traces from turbofan engines, with per-sensor SHAP explanations and a deployed dashboard for engine-level inspection.

**Live demo:** _coming soon — HF Spaces link_

## Why this matters

In a connected factory, drives, motors, pumps, and turbines stream telemetry continuously. The question for plant engineers is not *will this asset fail* but *when, and which sensor reading is driving the prediction*. TurboPM tackles both: a regression model that estimates remaining useful life (RUL) per engine, and a SHAP-based explanation layer so the prediction is auditable rather than a black-box number.

## Dataset

NASA C-MAPSS Turbofan Degradation Simulation, subset **FD001**: 100 train engines run to failure, 100 test engines truncated mid-life, 21 sensors + 3 operational settings per cycle. Single operating condition, single fault mode. Canonical PdM benchmark (Saxena et al., 2008).

## Approach

| Stage | Method |
|-------|--------|
| Labels | `RUL = max_cycle - current_cycle`, clipped at 125 (piecewise-linear degradation) |
| Split  | By unit ID (never by row) to prevent within-engine leakage |
| Features | Rolling mean, std, slope over 5/10/30-cycle windows per sensor; constant sensors dropped |
| Model  | LightGBM regression, tuned with Optuna |
| Eval   | RMSE, MAE, NASA asymmetric scoring function (penalizes late predictions ~10× early) |
| Explain | SHAP global importance + per-engine waterfall |
| Serve  | Streamlit dashboard on Hugging Face Spaces |

## Results

_filled in after training — RMSE, NASA score, comparison to published baselines_

## Repo layout

\`\`\`
turbopm/
├── data/raw/         # CMAPSS files (gitignored)
├── notebooks/        # EDA, modeling, SHAP analysis
├── src/              # data loading, features, model
├── app/              # Streamlit app
├── requirements.txt
└── README.md
\`\`\`

## Setup

\`\`\`bash
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
\`\`\`

Download the CMAPSS dataset from the [NASA PCoE Data Repository](https://www.nasa.gov/intelligent-systems-division/) or via Kaggle (`behrad3d/nasa-cmaps`) and place `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt` in `data/raw/`.

## References

- Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). *Damage propagation modeling for aircraft engine run-to-failure simulation*. PHM Conference.
- Heimes, F. O. (2008). *Recurrent neural networks for remaining useful life estimation*. PHM Conference.
