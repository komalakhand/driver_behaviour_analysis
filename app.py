import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt

st.title("🚗 Driver Behavior Classification")

file = st.file_uploader("Upload CSV file")

# ===============================
# MODEL (CACHED)
# ===============================
@st.cache_resource
def train_model(X, y):
    model = RandomForestClassifier(n_estimators=120, max_depth=12, random_state=42)
    model.fit(X, y)
    return model

if file:
    try:
        # ===============================
        # LOAD DATA
        # ===============================
        data = pd.read_csv(file)

        # ===============================
        # HANDLE BOTH COLUMN TYPES
        # ===============================
        if 'longitudinal_acceleration (forward/backward)' in data.columns:
            data = data.rename(columns={
                'longitudinal_acceleration (forward/backward)': 'x',
                'lateral_acceleration (left/right)': 'y',
                'vertical_acceleration (up/down)': 'z'
            })

        elif not all(col in data.columns for col in ['x', 'y', 'z']):
            st.error("CSV must contain either (x,y,z) OR original accelerometer columns")
            st.stop()

        data = data[['x','y','z']].dropna()

        # ===============================
        # FEATURE ENGINEERING
        # ===============================
        data['acc_mag'] = np.sqrt(data['x']**2 + data['y']**2 + data['z']**2)

        window = 5
        data['mean_acc'] = data['acc_mag'].rolling(window).mean()
        data['std_acc'] = data['acc_mag'].rolling(window).std()
        data['jerk'] = data['acc_mag'].diff()
        data['range_acc'] = data['acc_mag'].rolling(window).max() - data['acc_mag'].rolling(window).min()

        data = data.dropna()

        # ===============================
        # LABELING
        # ===============================
        def label_func(val):
            if val > 2.5:
                return 0  # Aggressive
            elif val > 1.7:
                return 1  # Normal
            else:
                return 2  # Safe

        data['label'] = data['acc_mag'].apply(label_func)

        # ===============================
        # FEATURES
        # ===============================
        X = data[['mean_acc','std_acc','jerk','range_acc']]
        y = data['label']

        # ===============================
        # TRAIN MODEL
        # ===============================
        model = train_model(X, y)

        # ===============================
        # PREDICTION
        # ===============================
        pred = model.predict(X)

        classes = ['Aggressive','Normal','Safe']

        # ===============================
        # 🔥 DISTRIBUTION OUTPUT (FIX)
        # ===============================
        unique, counts = np.unique(pred, return_counts=True)
        result_dict = dict(zip(unique, counts))

        total = len(pred)

        st.subheader("📊 Prediction Summary")

        for key in result_dict:
            percent = (result_dict[key] / total) * 100
            st.write(f"{classes[key]}: {result_dict[key]} samples ({percent:.2f}%)")

        # ===============================
        # 🔥 FINAL DECISION
        # ===============================
        final_class = max(result_dict, key=result_dict.get)
        st.success(f"🚦 Overall Driver Behavior: {classes[final_class]}")

        # ===============================
        # GRAPH
        # ===============================
        labels = [classes[k] for k in result_dict.keys()]
        values = list(result_dict.values())

        plt.figure()
        plt.bar(labels, values)
        plt.title("Driver Behavior Distribution")
        plt.xlabel("Behavior")
        plt.ylabel("Count")
        st.pyplot(plt)

        # ===============================
        # SAMPLE DATA
        # ===============================
        st.subheader("Sample Processed Data")
        st.dataframe(data.head())

    except Exception as e:
        st.error(f"Error: {e}")
