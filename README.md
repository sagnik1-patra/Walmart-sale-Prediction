DemandCast — Walmart Sales Forecasting (README)

End-to-end, Jupyter-friendly pipeline to train a demand model on your Walmart CSV, generate evaluation plots (accuracy line chart + error heatmap), and produce multi-step future forecasts per Store × Dept. Paths are preset for your Windows machine.

📁 Project layout (local)
C:\Users\NXTWAVE\Downloads\Walmart sale Prediction\
│
├─ archive\
│   └─ Walmart.csv
│
├─ walmart_demandcast.py                # train + save artifacts
├─ walmart_accuracy_and_heatmap.py      # show & save accuracy graph + heatmap
├─ walmart_future_forecast_fixed.py     # robust future forecast (recursive)
│
├─ forecast_model.pkl                   # saved sklearn pipeline (created by training)
├─ dl_model.h5                          # optional Keras MLP (if TF installed)
├─ dl_preprocess.pkl                    # preprocessor for the Keras model
├─ config.yaml                          # run configuration
├─ metrics.json                         # MAE/RMSE/MAPE (tree; and Keras if used)
├─ accuracy_plot.png                    # validation Actual vs Predicted
├─ error_heatmap.png                    # validation error heatmap
├─ future_forecast_store{S}_dept{D}.csv # per-series future forecasts
├─ future_forecast_store{S}_dept{D}.png # per-series plots (history + forecast)
└─ future_forecast_all.csv              # concatenated forecasts (all requested series)

🧰 Requirements

Python 3.10+ (works on 3.11 too)

Packages:

pip install pandas numpy scikit-learn pyyaml matplotlib seaborn
pip install lightgbm   ^|^| echo (optional; uses RandomForest if missing)
pip install tensorflow ^|^| echo (optional; only for dl_model.h5)


If tensorflow isn’t installed, the .h5 export is skipped (you’ll still get .pkl, config.yaml, metrics.json, and plots).

🗂️ Dataset

Place your file at:

C:\Users\NXTWAVE\Downloads\Walmart sale Prediction\archive\Walmart.csv


The scripts auto-detect common Walmart columns. Expected candidates:

Date: Date, date, Week, week, ds

Target: Weekly_Sales, Sales, y, target

Store: Store, store, store_id

Dept / Item: Dept, Department, dept, Item, item, Category

Holidays: IsHoliday, Holiday, is_holiday, Holiday_Flag

(Optional) Exogenous: Temperature, Fuel_Price, CPI, Unemployment, etc.

If some fields are missing, sensible defaults are created (e.g., a single store/dept, holiday flag = 0).

🚀 1) Train & save artifacts

Runs feature engineering (calendar + lags/rolling stats), trains a tree model (LightGBM if available; else RandomForest), evaluates on the last 12 weeks (time split), and saves artifacts.

python walmart_demandcast.py


Outputs

forecast_model.pkl

config.yaml

metrics.json

(optional) dl_model.h5, dl_preprocess.pkl if TensorFlow present

📊 2) Accuracy line graph & error heatmap

Shows and saves:

accuracy_plot.png — Actual vs Predicted on validation

error_heatmap.png — mean (Actual − Predicted) by Store × Date

python walmart_accuracy_and_heatmap.py


Files saved to the project root.

Heatmap uses seaborn if available; otherwise falls back to matplotlib.

🔮 3) Future forecasting (multi-step, recursive)

This script loads forecast_model.pkl and produces future forecasts for chosen (Store, Dept) pairs. It:

Recreates all training-time feature columns expected by your pipeline

Carries forward last-known exogenous values per series (e.g., Temperature, CPI, etc.)

Updates lags/rolling features with each new predicted value (recursive)

Prevents “columns are missing” errors by ensuring the exact numeric/categorical inputs exist

python walmart_future_forecast_fixed.py


Outputs

future_forecast_store{S}_dept{D}.csv and .png for each pair

future_forecast_all.csv (concatenated)

Choose which series to forecast

Open walmart_future_forecast_fixed.py and edit near the bottom:

pairs = [(1, 1), (1, 2), (2, 5)]   # (Store, Dept)
HORIZON_WEEKS = 12                 # forecast length (e.g., 12/26/52)


By default it takes the first 5 unique pairs in your data.

⚙️ Feature engineering (summary)

Calendar: year, month, weekofyear, quarter, dom, dow, is_month_start, is_month_end

Lags: (1, 2, 3, 4, 8, 12) weeks

Rolling stats: mean/std over (2, 4, 8) weeks (shifted by one to avoid leakage)

Exogenous: whatever columns exist in your CSV (e.g., Temperature, Fuel_Price, CPI, Unemployment, IsHoliday/Holiday_Flag) are carried forward into the future as last-known values per (Store, Dept).

You can pin a fixed exogenous list inside walmart_future_forecast_fixed.py (look for the EXOG_CANDIDATES block) if you prefer strict control over which fields are propagated.

📈 Metrics

Validation window: last 12 weeks (time-based split)

Reported: MAE, RMSE, MAPE in metrics.json

Optional: if TensorFlow available, a small MLP is trained and its metrics are added under the Keras key.

🖼️ Plots

accuracy_plot.png
Time series of actual vs predicted values on validation.

error_heatmap.png
Heatmap of (actual − predicted) aggregated by Store × Date.
Blue ≈ under-prediction, Red ≈ over-prediction.
![Confusion Matrix Heatmap](error_heatmap.png)
🧪 Repro tips

Run from CMD/PowerShell in the project folder.

Ensure the CSV path and script paths match the ones in this README (they’re already set for you).

Prefer a virtual environment (optional):

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt   # if you create one

🛠️ Troubleshooting
❗ValueError: columns are missing: {...}

Cause: When calling predict for future dates, the pipeline’s ColumnTransformer expects exact training-time columns (calendar, lags, rolling, plus exogenous fields like Temperature, Fuel_Price, CPI, Unemployment, Holiday_Flag).

Fix: Use walmart_future_forecast_fixed.py. It:

Reads the expected numeric/categorical column lists from the fitted preprocessor

Recreates calendar/lag/roll features

Carries forward last-known exogenous values

Fills any still-missing numeric with 0.0 and categorical with "NA"

❗FileNotFoundError: CSV not found

Check that Walmart.csv is at:

C:\Users\NXTWAVE\Downloads\Walmart sale Prediction\archive\Walmart.csv

❗TensorFlow not installed; skipping Keras .h5

Informational. Install TF only if you need the .h5 model:

pip install tensorflow

❗Charts not showing

Scripts save PNGs to disk always.

walmart_accuracy_and_heatmap.py also calls plt.show(). If running headless, rely on the saved files instead.

🔧 Customization ideas

Change validation window: set valid_weeks in the scripts (default 12).

Add more lags/longer windows (e.g., lags=(1,2,3,4,8,12,26,52)).

Constrain future holidays: if you have known holiday calendars, set the holiday flag for future weeks instead of carrying forward 0.

Swap model: LightGBM (pip install lightgbm) is used automatically if present. You can also plug XGBoost/CatBoost into the reg step.
