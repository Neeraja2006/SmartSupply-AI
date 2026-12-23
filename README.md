# 📦 SmartSupply AI
### Retail Demand Forecasting & Dynamic Inventory Optimization

SmartSupply AI is a machine learning-based retail analytics application that forecasts future sales and helps businesses make better inventory planning decisions.

The project uses historical retail sales data, an XGBoost regression model, and an interactive Streamlit dashboard to generate demand forecasts and inventory recommendations.

## 🚀 Key Features

- **Historical Sales Analysis:** Explore historical retail sales trends.
- **Demand Forecasting:** Generate 7-day, 14-day and 28-day sales forecasts.
- **Live AI Forecasting:** Generate new predictions using a trained XGBoost model.
- **Dynamic Inventory Optimization:** Calculate lead-time demand, safety stock, reorder points and recommended order quantities.
- **Model Evaluation:** Compare machine learning models using MAE, RMSE and R².
- **Interactive Dashboard:** Explore results through five Streamlit pages.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas & NumPy | Data processing |
| XGBoost | Demand prediction |
| Scikit-learn | Model evaluation |
| Matplotlib | Data visualization |
| Streamlit | Interactive dashboard |
| Jupyter Notebook | Model development and analysis |

## 📊 Model Performance

The final XGBoost model uses 16 engineered features.

| Metric | Result |
|---|---:|
| MAE | 2,008.96 |
| RMSE | 3,076.87 |
| R² Score | 0.7872 |

Three-fold time-series cross-validation results:

- Average MAE: 2,090.52
- Average RMSE: 2,961.04
- Average R²: 0.7748

The model was evaluated using a chronological train-test split to respect the time-series nature of the data.

## 📦 Dynamic Inventory Optimization

The application allows users to enter:

- Current available stock
- Supplier lead time
- Target stock coverage

It then calculates:

1. Forecasted lead-time demand.
2. Safety stock.
3. Reorder point.
4. Target stock.
5. Recommended order quantity.
6. Stock status.

The inventory calculation uses the live 28-day forecast and the user's selected coverage period.

## 🖥️ Dashboard Pages

1. Executive Overview
2. Demand Forecasting
3. Inventory Optimization
4. Model Performance
5. About Project

## 📁 Project Structure

```text
SmartSupply-AI/
│
├── app.py
├── SmartSupply_AI_Demand_Forecasting.ipynb
├── smart_supply_xgboost_model.pkl
├── requirements.txt
├── README.md
├── .gitignore
│
└── data/
    ├── forecast_7_days.csv
    ├── forecast_14_days.csv
    ├── forecast_28_days.csv
    ├── smartsupply_processed_data.csv
    ├── smartsupply_model_performance.csv
    └── smartsupply_inventory_recommendations.csv
```

## ⚙️ How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/Neeraja2006/SmartSupply-AI.git
```

### 2. Open the project folder

```bash
cd SmartSupply-AI
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Install dependencies

Windows:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 5. Run the Streamlit application

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

`http://localhost:8501`

## ⚠️ Project Limitations

- The project uses historical M5 retail sales data from 2011–2016, not live 2026 retail data.
- Forecasts represent aggregate daily sales across FOODS, HOUSEHOLD and HOBBIES categories, not individual product-level demand.
- Future events and holidays are currently assumed to be absent in live forecasting.
- Inventory recommendations are illustrative and use user-provided stock assumptions; they are not connected to a live warehouse or supplier system.
- Category sales distribution in the Executive Overview uses predefined category totals.

This project is an academic and portfolio prototype, not a production-ready inventory management system.

## 🎯 Project Objective

The objective of SmartSupply AI is to demonstrate how machine learning and data analytics can support retail businesses in understanding demand patterns, forecasting future sales and making informed inventory planning decisions.

---

**Developed as an AI & Data Science portfolio project.**

**Author:** Neeraja

**GitHub:** https://github.com/Neeraja2006/SmartSupply-AI
