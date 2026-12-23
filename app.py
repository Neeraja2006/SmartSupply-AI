
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SmartSupply AI",
    page_icon="📦",
    layout="wide"
)

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODEL_PATH = BASE_DIR / "smart_supply_xgboost_model.pkl"


# ==========================================
# 2. LOAD PROJECT DATA
# ==========================================

@st.cache_data
def load_data():

    forecast_7 = pd.read_csv(DATA_DIR / "forecast_7_days.csv")
    forecast_14 = pd.read_csv(DATA_DIR / "forecast_14_days.csv")
    forecast_28 = pd.read_csv(DATA_DIR / "forecast_28_days.csv")

    processed = pd.read_csv(
        DATA_DIR / "smartsupply_processed_data.csv"
    )

    performance = pd.read_csv(
        DATA_DIR / "smartsupply_model_performance.csv"
    )

    inventory = pd.read_csv(
        DATA_DIR / "smartsupply_inventory_recommendations.csv"
    )

    return (
        forecast_7,
        forecast_14,
        forecast_28,
        processed,
        performance,
        inventory
    )


try:

    (
        forecast_7,
        forecast_14,
        forecast_28,
        processed,
        performance,
        inventory
    ) = load_data()

    processed["date"] = pd.to_datetime(processed["date"])

    forecast_7["date"] = pd.to_datetime(forecast_7["date"])
    forecast_14["date"] = pd.to_datetime(forecast_14["date"])
    forecast_28["date"] = pd.to_datetime(forecast_28["date"])

    inventory["date"] = pd.to_datetime(inventory["date"])

except Exception as e:

    st.error(f"Unable to load project data: {e}")
    st.stop()


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

try:

    model = joblib.load(MODEL_PATH)
    model_status = "Loaded successfully"

except Exception as e:

    model = None
    model_status = f"Unavailable: {e}"


# ==========================================
# 4. LIVE AI FORECASTING FUNCTION
# ==========================================

FEATURES = [
    "lag_1",
    "lag_7",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
    "day_of_week",
    "month",
    "day_of_month",
    "year",
    "is_weekend",
    "is_event",
    "event_type_1_Cultural",
    "event_type_1_National",
    "event_type_1_None",
    "event_type_1_Religious",
    "event_type_1_Sporting"
]


def generate_live_forecast(days, processed, model):

    history = processed["total_sales"].tolist()

    last_date = pd.to_datetime(processed["date"]).max()

    predictions = []

    if len(history) < 28:
        raise ValueError("At least 28 days of historical data are required.")

    for i in range(days):

        next_date = last_date + pd.Timedelta(days=i + 1)

        row = pd.DataFrame([{

            "lag_1": history[-1],
            "lag_7": history[-7],
            "lag_28": history[-28],

            "rolling_mean_7": np.mean(history[-7:]),
            "rolling_mean_28": np.mean(history[-28:]),

            "day_of_week": next_date.dayofweek,
            "month": next_date.month,
            "day_of_month": next_date.day,
            "year": next_date.year,

            "is_weekend": int(next_date.dayofweek >= 5),

            "is_event": 0,
            "event_type_1_Cultural": 0,
            "event_type_1_National": 0,
            "event_type_1_None": 1,
            "event_type_1_Religious": 0,
            "event_type_1_Sporting": 0

        }])

        prediction = model.predict(row[FEATURES])[0]

        prediction = max(0, prediction)

        predictions.append({

            "date": next_date,
            "predicted_sales": round(prediction)

        })

        history.append(prediction)

    return pd.DataFrame(predictions)


# ==========================================
# 5. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("📦 SmartSupply AI")

st.sidebar.caption(
    "Intelligent Retail Demand Forecasting"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Executive Overview",
        "Demand Forecasting",
        "Inventory Optimization",
        "Model Performance",
        "About Project"
    ]
)

st.sidebar.markdown("---")

st.sidebar.success("Dashboard Data Loaded")


# ==========================================
# 6. EXECUTIVE OVERVIEW
# ==========================================

if page == "Executive Overview":

    st.title("📊 Executive Overview")

    st.write(
        "Retail demand forecasting and inventory intelligence platform."
    )

    total_sales = forecast_28["predicted_sales"].sum()
    avg_demand = forecast_28["predicted_sales"].mean()
    max_demand = forecast_28["predicted_sales"].max()
    min_demand = forecast_28["predicted_sales"].min()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "28-Day Expected Sales",
        f"{total_sales:,.0f}"
    )

    col2.metric(
        "Average Daily Demand",
        f"{avg_demand:,.0f}"
    )

    col3.metric(
        "Peak Demand",
        f"{max_demand:,.0f}"
    )

    col4.metric(
        "Lowest Demand",
        f"{min_demand:,.0f}"
    )

    st.markdown("---")

    st.subheader("Historical Sales Trend")

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        processed["date"],
        processed["total_sales"],
        label="Daily Sales"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Sales Units")
    ax.set_title("Historical Daily Retail Sales")
    ax.legend()
    ax.grid(alpha=0.3)

    st.pyplot(fig)

    st.subheader("Category Sales Distribution")

    category_sales = {
        "FOODS": 45089939,
        "HOUSEHOLD": 14480670,
        "HOBBIES": 6124800
    }

    fig2, ax2 = plt.subplots(figsize=(7, 4))

    ax2.pie(
        category_sales.values(),
        labels=category_sales.keys(),
        autopct="%1.1f%%"
    )

    ax2.set_title("Sales by Product Category")

    st.pyplot(fig2)


# ==========================================
# 7. DEMAND FORECASTING
# ==========================================

elif page == "Demand Forecasting":

    st.title("📈 Demand Forecasting")

    st.write(
        "Generate demand predictions using historical forecasts "
        "or the trained machine learning model."
    )

    forecast_mode = st.radio(
        "Forecast Mode",
        [
            "Saved Forecasts",
            "Live AI Forecast"
        ],
        horizontal=True
    )

    # --------------------------------------
    # SAVED FORECASTS
    # --------------------------------------

    if forecast_mode == "Saved Forecasts":

        horizon = st.selectbox(
            "Choose Forecast Period",
            ["7 Days", "14 Days", "28 Days"]
        )

        forecast_map = {
            "7 Days": forecast_7,
            "14 Days": forecast_14,
            "28 Days": forecast_28
        }

        selected_forecast = forecast_map[horizon]

        total_expected = selected_forecast[
            "predicted_sales"
        ].sum()

        average_expected = selected_forecast[
            "predicted_sales"
        ].mean()

        col1, col2 = st.columns(2)

        col1.metric(
            "Expected Total Sales",
            f"{total_expected:,.0f}"
        )

        col2.metric(
            "Average Daily Demand",
            f"{average_expected:,.0f}"
        )

        st.subheader(f"{horizon} Sales Forecast")

        st.dataframe(
            selected_forecast,
            use_container_width=True
        )

        fig, ax = plt.subplots(figsize=(12, 5))

        ax.plot(
            selected_forecast["date"],
            selected_forecast["predicted_sales"],
            marker="o"
        )

        ax.set_title(f"{horizon} Demand Forecast")
        ax.set_xlabel("Date")
        ax.set_ylabel("Predicted Sales")
        ax.grid(alpha=0.3)

        st.pyplot(fig)

        csv = selected_forecast.to_csv(index=False)

        st.download_button(
            "Download Forecast CSV",
            data=csv,
            file_name="demand_forecast.csv",
            mime="text/csv"
        )

    # --------------------------------------
    # LIVE AI FORECAST
    # --------------------------------------

    elif forecast_mode == "Live AI Forecast":

        st.subheader("🤖 Live XGBoost Demand Prediction")

        days = st.selectbox(
            "Select Forecast Horizon",
            [7, 14, 28]
        )

        if model is None:

            st.error(
                "Trained model is unavailable. "
                "Please check your model file."
            )

        else:

            if st.button("Generate Live Forecast"):

                try:

                    live_forecast = generate_live_forecast(
                        days=days,
                        processed=processed,
                        model=model
                    )

                    st.success(
                        f"{days}-Day Live Forecast Generated Successfully!"
                    )

                    col1, col2, col3, col4 = st.columns(4)

                    col1.metric(
                        "Total Expected Sales",
                        f"{live_forecast['predicted_sales'].sum():,.0f}"
                    )

                    col2.metric(
                        "Average Daily Demand",
                        f"{live_forecast['predicted_sales'].mean():,.0f}"
                    )

                    col3.metric(
                        "Highest Demand",
                        f"{live_forecast['predicted_sales'].max():,.0f}"
                    )

                    col4.metric(
                        "Lowest Demand",
                        f"{live_forecast['predicted_sales'].min():,.0f}"
                    )

                    st.markdown("---")

                    st.subheader("Live Forecast Results")

                    st.dataframe(
                        live_forecast,
                        use_container_width=True
                    )

                    fig, ax = plt.subplots(figsize=(12, 5))

                    ax.plot(
                        live_forecast["date"],
                        live_forecast["predicted_sales"],
                        marker="o",
                        label="Live Predicted Sales"
                    )

                    ax.set_title(
                        f"{days}-Day Live Demand Forecast"
                    )

                    ax.set_xlabel("Date")
                    ax.set_ylabel("Predicted Sales")
                    ax.legend()
                    ax.grid(alpha=0.3)

                    st.pyplot(fig)

                    csv = live_forecast.to_csv(index=False)

                    st.download_button(
                        "Download Live Forecast CSV",
                        data=csv,
                        file_name="live_demand_forecast.csv",
                        mime="text/csv"
                    )

                except Exception as e:

                    st.error(f"Forecast generation failed: {e}")



# ==========================================
# 8. INVENTORY OPTIMIZATION
# ==========================================

elif page == "Inventory Optimization":

    st.title("📦 Inventory Optimization")

    st.write(
        "Calculate inventory requirements using live AI demand forecasts."
    )

    st.subheader("Dynamic Inventory Scenario")

    st.info(
        "This is an aggregate inventory scenario based on total "
        "retail demand, not individual product stock."
    )

    # --------------------------------------
    # USER INPUTS
    # --------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:
        current_stock = st.number_input(
            "Current Available Stock (Units)",
            min_value=0,
            value=250000,
            step=1000
        )

    with col2:
        lead_time = st.number_input(
            "Supplier Lead Time (Days)",
            min_value=1,
            max_value=28,
            value=7,
            step=1
        )

    with col3:
        target_coverage = st.number_input(
            "Target Stock Coverage (Days)",
            min_value=1,
            max_value=28,
            value=14,
            step=1
        )

    if target_coverage < lead_time:
        st.warning(
            "Target stock coverage should be at least equal "
            "to supplier lead time."
        )

    st.caption(
        "A fresh 28-day forecast is generated when you calculate the plan."
    )

    # --------------------------------------
    # DYNAMIC INVENTORY CALCULATION
    # --------------------------------------

    if st.button("Calculate Dynamic Inventory Plan"):

        if model is None:

            st.error(
                "Trained XGBoost model is unavailable. "
                "Please check the model file."
            )

        elif target_coverage < lead_time:

            st.error(
                "Please increase target stock coverage "
                "to at least the supplier lead time."
            )

        else:

            try:

                # Generate live 28-day demand forecast
                live_forecast = generate_live_forecast(
                    days=28,
                    processed=processed,
                    model=model
                )

                daily_predictions = live_forecast[
                    "predicted_sales"
                ]

                # ----------------------------------
                # 1. LEAD-TIME DEMAND
                # ----------------------------------

                lead_time_demand = daily_predictions.iloc[
                    :int(lead_time)
                ].sum()

                # ----------------------------------
                # 2. SAFETY STOCK
                # ----------------------------------

                demand_std = processed[
                    "total_sales"
                ].std()

                z_value = 1.65

                safety_stock = (
                    z_value
                    * demand_std
                    * np.sqrt(lead_time)
                )

                # ----------------------------------
                # 3. REORDER POINT
                # ----------------------------------

                reorder_point = (
                    lead_time_demand + safety_stock
                )

               
                # ----------------------------------
                # 4. TARGET STOCK
                # ----------------------------------
                # Calculate demand for the selected coverage period
                target_period_demand = daily_predictions.head(
                int(target_coverage)
                ).sum()

                # Add safety stock to calculate target inventory
                target_stock = (
                target_period_demand
                + safety_stock
                )

                # ----------------------------------
                # 5. REORDER QUANTITY
                # ----------------------------------

                reorder_quantity = max(
                    target_stock - current_stock,
                    0
                )

                # ----------------------------------
                # 6. STOCK STATUS
                # ----------------------------------

                if current_stock <= reorder_point:

                    stock_status = "Reorder Required"

                else:

                    stock_status = "Stock Sufficient"

                # ----------------------------------
                # DISPLAY RESULTS
                # ----------------------------------

                st.success(
                    "Dynamic Inventory Plan Calculated Successfully!"
                )

                st.markdown("---")

                st.subheader("Inventory Recommendations")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Lead-Time Demand",
                    f"{lead_time_demand:,.0f}"
                )

                col2.metric(
                    "Safety Stock",
                    f"{safety_stock:,.0f}"
                )

                col3.metric(
                    "Reorder Point",
                    f"{reorder_point:,.0f}"
                )

                col4, col5, col6 = st.columns(3)

                col4.metric(
                    "Current Stock",
                    f"{current_stock:,.0f}"
                )

                col5.metric(
                    "Recommended Order",
                    f"{reorder_quantity:,.0f}"
                )

                col6.metric(
                    "Stock Status",
                    stock_status
                )

                # ----------------------------------
                # CALCULATION TABLE
                # ----------------------------------

                st.markdown("---")

                st.subheader("Calculation Details")

                results = pd.DataFrame({
                    "Metric": [
                        "Current Stock",
                        "Lead-Time Demand",
                        "Safety Stock",
                        "Reorder Point",
                        "Target Stock",
                        "Recommended Order Quantity"
                    ],

                    "Value": [
                        round(current_stock),
                        round(lead_time_demand),
                        round(safety_stock),
                        round(reorder_point),
                        round(target_stock),
                        round(reorder_quantity)
                    ]
                })

                st.dataframe(
                    results,
                    use_container_width=True
                )

                # ----------------------------------
                # FORECAST CHART
                # ----------------------------------

                st.subheader("Live Demand Forecast Used")

                st.line_chart(
                    live_forecast.set_index("date")[
                        "predicted_sales"
                    ]
                )

                # ----------------------------------
                # DOWNLOAD RESULTS
                # ----------------------------------

                download_data = results.to_csv(
                    index=False
                )

                st.download_button(
                    label="Download Dynamic Inventory Plan",
                    data=download_data,
                    file_name="dynamic_inventory_plan.csv",
                    mime="text/csv"
                )

            except Exception as e:

                st.error(
                    f"Inventory calculation failed: {e}"
                )

    # --------------------------------------
    # HISTORICAL INVENTORY RECOMMENDATIONS
    # --------------------------------------

    st.markdown("---")

    st.subheader("Historical Inventory Recommendations")

    st.caption(
        "These recommendations come from the original precomputed dataset."
    )

    st.dataframe(
        inventory.tail(30),
        use_container_width=True
    )

    # Historical reorder quantity chart

    st.subheader("Historical Reorder Quantity Trend")

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        inventory["date"].tail(60),
        inventory["reorder_quantity"].tail(60)
    )

    ax.set_title("Historical Inventory Reorder Quantity")
    ax.set_xlabel("Date")
    ax.set_ylabel("Reorder Quantity")
    ax.grid(alpha=0.3)

    st.pyplot(fig)

    # Download historical inventory data

    csv = inventory.to_csv(index=False)

    st.download_button(
        label="Download Historical Inventory Recommendations",
        data=csv,
        file_name="inventory_recommendations.csv",
        mime="text/csv"
    )


# ==========================================
# 9. MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.title("🤖 Model Performance")

    st.subheader("Model Comparison")

    st.dataframe(
        performance,
        use_container_width=True
    )

    best_model_result = performance.loc[
        performance["R2 Score"].idxmax()
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Best Model",
        str(best_model_result["Model"])
    )

    col2.metric(
        "MAE",
        f"{best_model_result['MAE']:,.2f}"
    )

    col3.metric(
        "R² Score",
        f"{best_model_result['R2 Score']:.4f}"
    )

    st.markdown("---")

    st.subheader("R² Score Comparison")

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        performance["Model"],
        performance["R2 Score"]
    )

    ax.set_ylabel("R² Score")
    ax.set_title("XGBoost Model Comparison")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.3)

    st.pyplot(fig)

    st.info(
        f"Trained model file status: {model_status}"
    )


# ==========================================
# 10. ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.title("About SmartSupply AI")

    st.write("""
    SmartSupply AI is an intelligent retail demand
    forecasting and inventory optimization project.

    The platform uses historical retail sales data,
    calendar features and machine learning to
    generate demand forecasts.
    """)

    st.subheader("Technology Stack")

    st.markdown("""
    - Python
    - Pandas and NumPy
    - XGBoost
    - Scikit-learn
    - Matplotlib
    - Streamlit
    """)

    st.subheader("Project Capabilities")

    st.markdown("""
    1. Historical sales analysis
    2. 7, 14 and 28-day demand forecasting
    3. Live machine learning predictions
    4. Inventory reorder recommendations
    5. Model performance evaluation
    6. Interactive business dashboard
    """)

    st.subheader("Machine Learning Model")

    st.write("XGBoost Regressor")

    st.write("Model R² Score: 0.7872")


# ==========================================
# 11. FOOTER
# ==========================================

st.markdown("---")

st.caption(
    "SmartSupply AI | Intelligent Retail Forecasting & Inventory Optimization"
)
