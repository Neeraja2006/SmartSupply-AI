# SmartSupply AI — Retail Demand Forecasting & Inventory Planning

An end-to-end academic portfolio project that aggregates historical retail sales, engineers time-series and calendar features, trains and evaluates XGBoost regression models, generates recursive demand forecasts, and presents forecasting and inventory-planning outputs in a Streamlit dashboard.

## Project highlights

- Aggregates daily unit sales across the FOODS, HOUSEHOLD and HOBBIES categories.
- Creates lag, rolling-average, calendar and event-type features.
- Compares XGBoost models using 5, 10 and 16 input features.
- Uses a chronological 80/20 train/test split.
- Evaluates the final 16-feature XGBoost model with MAE, RMSE and R².
- Runs three-fold `TimeSeriesSplit` evaluation in the notebook.
- Generates recursive 7-, 14- and 28-day forecasts.
- Provides a Streamlit dashboard with Executive Overview, Demand Forecasting, Inventory Optimization, Model Performance and About Project pages.

## Reported model results

The notebook reports the following chronological holdout results:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| XGBoost — 5 features | 2,644.73 | 3,862.27 | 0.6647 |
| XGBoost — 10 features | 2,247.88 | 3,415.97 | 0.7377 |
| XGBoost — 16 features | **2,008.96** | **3,076.87** | **0.7872** |

The notebook's three-fold time-series cross-validation for the 16-feature model reports average MAE 2,090.52, average RMSE 2,961.04 and average R² 0.7748.

These are results reported by the supplied notebook. They have not been independently reproduced here because the source dataset and saved output CSVs/model binary were not among the two uploaded files.

## Repository layout

```text
SmartSupply_AI/
├── app.py
├── smart_supply_xgboost_model.pkl
├── requirements.txt
├── .gitignore
├── README.md
├── docs/
│   ├── MODEL_CARD.md
│   ├── VALIDATION_REPORT.md
│   ├── INVENTORY_LOGIC_AND_LIMITATIONS.md
│   ├── PORTFOLIO_SUMMARY.md
│   └── INTERVIEW_PREPARATION.md
├── data/
│   ├── forecast_7_days.csv
│   ├── forecast_14_days.csv
│   ├── forecast_28_days.csv
│   ├── smartsupply_processed_data.csv
│   ├── smartsupply_model_performance.csv
│   └── smartsupply_inventory_recommendations.csv
└── SmartSupply_AI_Demand_Forecasting.ipynb
```

The `data/` files, notebook and model are expected project assets. They were not included in the two attachments reviewed for this documentation pack. Keep your existing working copies and place them in the structure above before publishing the repository.

## Run locally

Use Python 3.11 or 3.12 as a practical environment choice. Your current local virtual environment has successfully loaded the saved `XGBRegressor`; do not delete it if it is working.

### Windows PowerShell

```powershell
cd "C:\Users\<YOUR_USER>\Downloads\SmartSupply_AI"
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m streamlit run app.py
```

If you are creating a fresh environment:

```powershell
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`).

## Important implementation notes

- The live forecast uses the last 28 observed daily totals to build lag and rolling features, then recursively feeds each prediction into the next forecast step.
- In the current app, future event flags are set to `is_event=0` and `event_type_1_None=1`. Therefore, the live forecast does not currently model known future holidays/events.
- Inventory recommendations are loaded from a precomputed CSV. They are not dynamically recalculated from the Live AI Forecast.
- The inventory notebook uses aggregate total demand, a 7-day lead-time assumption, a 14-day target-stock horizon, a service-level z-value of 1.65 and a fixed current-inventory assumption of 250,000 units. These assumptions need business-specific calibration before operational use.
- Category totals in the Executive Overview are hardcoded in `app.py`; they match the category totals printed in the notebook, but are not loaded dynamically from a data file.
- This is a portfolio/learning prototype, not a production replenishment system. It does not connect to live point-of-sale, supplier, warehouse or inventory systems.

## Data source

The notebook uses the M5 retail forecasting dataset files, including `sales_train_validation.csv`, `calendar.csv` and `sell_prices.csv`. Include the dataset source and applicable terms/attribution in your public repository. Do not upload restricted or oversized source data if the dataset terms or platform rules do not permit it.

## Suggested GitHub publishing checklist

1. Add the notebook, app, documentation and required small output CSVs.
2. Add the trained model only after checking file size and repository policy. If it is too large, use Git LFS or provide a reproducible training/export step.
3. Do not upload `venv/`, cache folders, personal paths, credentials or private data.
4. Run the app from a clean environment.
5. Verify all five pages and the live 7-, 14- and 28-day forecast options.
6. Add screenshots to a `screenshots/` folder.
7. Add the dataset source/attribution.
8. Update this README if filenames or setup steps differ from your actual folder.
