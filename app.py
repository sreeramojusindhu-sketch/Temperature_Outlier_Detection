import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Temperature Outlier Detection",
    page_icon="🌡️",
    layout="wide"
)

st.title("🌡️ Temperature Outlier Detection System")

st.write(
    "A statistical and machine learning based "
    "temperature monitoring application."
)

st.divider()

# ==========================================
# 2. CSV UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload your temperature CSV file",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Please upload a CSV file to begin.")
    st.stop()

try:
    df = pd.read_csv(uploaded_file)

    # Standardize column names
    df.columns = df.columns.str.strip().str.lower()

    # Support both naming formats
    df = df.rename(columns={
        "time_sec": "time",
        "temperature": "temp"
    })

    # ======================================
    # 3. VALIDATE DATA
    # ======================================

    if "time" not in df.columns or "temp" not in df.columns:
        st.error(
            "CSV must contain time and temp columns "
            "(or time_sec and temperature)."
        )
        st.stop()

    # Convert columns into numeric values
    df["time"] = pd.to_numeric(
        df["time"], errors="coerce"
    )

    df["temp"] = pd.to_numeric(
        df["temp"], errors="coerce"
    )

    total_rows = len(df)

    missing_temp = int(df["temp"].isna().sum())

    missing_time = int(df["time"].isna().sum())

    valid_temp = df["temp"].dropna()

    # ======================================
    # 4. DATA CLEANING
    # ======================================

    st.header("1. Data Cleaning")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Readings", total_rows)

    col2.metric("Missing Temperatures", missing_temp)

    col3.metric("Missing Times", missing_time)

    col4.metric("Valid Temperatures", len(valid_temp))

    st.write("Uploaded Data:")

    st.dataframe(df, use_container_width=True)

    if len(valid_temp) < 2:
        st.error("At least two valid temperatures are required.")
        st.stop()

    # ======================================
    # 5. STATISTICAL ANALYSIS
    # ======================================

    st.header("2. Statistical Analysis")

    mean_temp = valid_temp.mean()

    median_temp = valid_temp.median()

    mode_values = valid_temp.mode().tolist()

    std_temp = valid_temp.std(ddof=1)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Mean",
        f"{mean_temp:.3f} °C"
    )

    col2.metric(
        "Median",
        f"{median_temp:.3f} °C"
    )

    col3.metric(
        "Standard Deviation",
        f"{std_temp:.3f} °C"
    )

    col4.metric(
        "Number of Modes",
        len(mode_values)
    )

    st.write(
        "Mode values:",
        ", ".join(f"{x:.2f}" for x in mode_values)
    )

    # ======================================
    # 6. THREE SIGMA CALCULATION
    # ======================================

    st.header("3. Three-Sigma Analysis")

    upper_limit = mean_temp + (3 * std_temp)

    lower_limit = mean_temp - (3 * std_temp)

    col1, col2 = st.columns(2)

    col1.metric(
        "Upper Control Limit",
        f"{upper_limit:.3f} °C"
    )

    col2.metric(
        "Lower Control Limit",
        f"{lower_limit:.3f} °C"
    )

    # ======================================
    # 7. STATISTICAL OUTLIER DETECTION
    # ======================================

    df["Statistical_Status"] = "Normal"

    df.loc[
        df["temp"].isna(),
        "Statistical_Status"
    ] = "Missing"

    outlier_condition = (
        (df["temp"] > upper_limit) |
        (df["temp"] < lower_limit)
    )

    df.loc[
        outlier_condition,
        "Statistical_Status"
    ] = "Outlier"

    statistical_outliers = df[
        df["Statistical_Status"] == "Outlier"
    ]

    st.header("4. Statistical Outlier Detection")

    col1, col2 = st.columns(2)

    col1.metric(
        "Normal Readings",
        int((df["Statistical_Status"] == "Normal").sum())
    )

    col2.metric(
        "Outliers Detected",
        len(statistical_outliers)
    )

    if len(statistical_outliers) > 0:
        st.write("Detected Outliers:")
        st.dataframe(
            statistical_outliers,
            use_container_width=True
        )
    else:
        st.success("No statistical outliers detected.")

    # ======================================
    # 8. MACHINE LEARNING
    # ======================================

    st.header("5. Machine Learning - Isolation Forest")

    df["ML_Status"] = "Not evaluated"

    ml_enabled = st.checkbox(
        "Enable Isolation Forest anomaly detection",
        value=True
    )

    if ml_enabled:

        if len(valid_temp) >= 10:

            model = IsolationForest(
                n_estimators=100,
                contamination="auto",
                random_state=42
            )

            predictions = model.fit_predict(
                valid_temp.to_numpy().reshape(-1, 1)
            )

            df.loc[valid_temp.index, "ML_Status"] = np.where(
                predictions == -1,
                "ML Anomaly",
                "ML Normal"
            )

            ml_anomalies = df[
                df["ML_Status"] == "ML Anomaly"
            ]

            col1, col2 = st.columns(2)

            col1.metric(
                "ML Normal Readings",
                int((df["ML_Status"] == "ML Normal").sum())
            )

            col2.metric(
                "ML Anomalies",
                len(ml_anomalies)
            )

            st.write("Machine Learning Results:")
            st.dataframe(
                ml_anomalies,
                use_container_width=True
            )

        else:
            st.warning(
                "At least 10 valid readings are recommended "
                "for Isolation Forest in this project."
            )

    # ======================================
    # 9. GRAPH VISUALIZATION
    # ======================================

    st.header("6. Temperature Visualization")

    plot_df = df.dropna(subset=["time"]).sort_values("time")

    fig = go.Figure()

    # Temperature line - blue
    fig.add_trace(
        go.Scatter(
            x=plot_df["time"],
            y=plot_df["temp"],
            mode="lines",
            name="Temperature",
            line=dict(color="blue", width=2),
            connectgaps=False
        )
    )

    # Normal readings - blue points
    normal = df[
        df["Statistical_Status"] == "Normal"
    ]

    fig.add_trace(
        go.Scatter(
            x=normal["time"],
            y=normal["temp"],
            mode="markers",
            name="Normal",
            marker=dict(color="blue", size=8)
        )
    )

    # Statistical outliers - red points
    outliers = df[
        df["Statistical_Status"] == "Outlier"
    ]

    fig.add_trace(
        go.Scatter(
            x=outliers["time"],
            y=outliers["temp"],
            mode="markers",
            name="Outlier",
            marker=dict(color="red", size=13, symbol="circle")
        )
    )

    # Mean line
    fig.add_hline(
        y=mean_temp,
        line_dash="dash",
        line_color="green",
        annotation_text="Mean"
    )

    # Upper limit
    fig.add_hline(
        y=upper_limit,
        line_dash="dot",
        line_color="red",
        annotation_text="Upper 3-Sigma"
    )

    # Lower limit
    fig.add_hline(
        y=lower_limit,
        line_dash="dot",
        line_color="orange",
        annotation_text="Lower 3-Sigma"
    )

    fig.update_layout(
        title="Temperature vs Time",
        xaxis_title="Time (seconds)",
        yaxis_title="Temperature (°C)",
        hovermode="x unified"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Blue = Normal | Red = Statistical outlier | "
        "Missing values appear as gaps in the line."
    )

    # ======================================
    # 10. MISSING DATA REPORT
    # ======================================

    st.header("7. Missing Data Report")

    missing_data = df[df["temp"].isna()]

    if len(missing_data) > 0:
        st.warning(
            f"{len(missing_data)} missing temperature readings found."
        )

        st.dataframe(
            missing_data,
            use_container_width=True
        )
    else:
        st.success("No missing temperature readings.")

    # ======================================
    # 11. DOWNLOAD FINAL RESULTS
    # ======================================

    st.header("8. Download Final Analysis")

    csv_output = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Analyzed CSV",
        data=csv_output,
        file_name="temperature_analysis_results.csv",
        mime="text/csv"
    )

    st.success(
        "Temperature analysis completed successfully!"
    )

except Exception as e:

    st.error(f"An error occurred: {e}")