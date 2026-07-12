import streamlit as st
import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Student Attention Detection", layout="wide")

# =======================
# Load Final Trained Model
# =======================
try:
    model = joblib.load("final_decision_tree_model.joblib")
except:
    st.error("❌ Model file not found. Please ensure final_decision_tree_model.joblib exists.")
    st.stop()

st.title("🎓 Student Attention Detection System")
st.write("This app predicts whether a student is **Attentive** or **Inattentive** using ML.")

# =======================
# TRAINING FEATURE ORDER
# =======================
EXPECTED_COLS = [
    'no_of_face', 'face_x', 'face_y', 'face_w', 'face_h', 'face_con',
    'no_of_hand', 'pose_x', 'pose_y', 'phone', 'phone_x', 'phone_y',
    'phone_w', 'phone_h', 'phone_con',
    'pose_forward', 'pose_left', 'pose_right'
]

# =======================
# File Upload
# =======================
uploaded = st.file_uploader("Upload CSV file with student features", type=["csv"])

if uploaded:

    df = pd.read_csv(uploaded)
    st.subheader("📌 Uploaded Dataset Preview")
    st.dataframe(df.head())

    # --------------------------
    # Handle Pose Encoding
    # --------------------------
    if "pose" in df.columns:
        df["pose"] = df["pose"].astype(str).str.lower()

        df["pose_forward"] = (df["pose"] == "forward").astype(int)
        df["pose_left"]    = (df["pose"] == "left").astype(int)
        df["pose_right"]   = (df["pose"] == "right").astype(int)

        df.drop("pose", axis=1, inplace=True)

    # If pose encoded columns missing, add them
    for col in ["pose_forward", "pose_left", "pose_right"]:
        if col not in df.columns:
            df[col] = 0

    # --------------------------
    # Create Missing Numerical Columns
    # --------------------------
    for col in EXPECTED_COLS:
        if col not in df.columns:
            df[col] = 0

    # --------------------------
    # Ensure Correct Column Order
    # --------------------------
    X = df[EXPECTED_COLS]

    st.subheader("🔍 Processed Data (Used for Prediction)")
    st.dataframe(X.head())

    # =======================
    # Prediction
    # =======================
    st.subheader("🔮 Predictions")

    if st.button("Predict Attention"):
        try:
            preds = model.predict(X)
        except Exception as e:
            st.error("❌ Feature mismatch detected!")
            st.write(e)
            st.stop()

        df["Prediction"] = pd.Series(preds).map({0: "Attentive", 1: "Inattentive"})


        st.success("Prediction Completed!")
        st.dataframe(df)

        st.write("### Prediction Summary")
        st.bar_chart(df["Prediction"].value_counts())

    # =======================
    # Feature Importance
    # =======================
    st.subheader("📌 Feature Importance (Decision Tree)")

    try:
        importances = model.feature_importances_
        fi = pd.DataFrame({"feature": EXPECTED_COLS, "importance": importances})
        fi = fi.sort_values("importance", ascending=False)

        st.bar_chart(fi.set_index("feature"))
    except:
        st.info("Feature importance unavailable for this model.")

else:
    st.info("Please upload a CSV file to start analysis.")
