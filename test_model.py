import pandas as pd
import joblib
import warnings
warnings.filterwarnings('ignore')

# Load model
model = joblib.load("final_decision_tree_model.joblib")

# Load data
df = pd.read_csv("attention_detection_dataset_v1 (1).csv")

# Process data
if "pose" in df.columns:
    df["pose_forward"] = (df["pose"] == "forward").astype(int)
    df["pose_left"] = (df["pose"] == "left").astype(int)
    df["pose_right"] = (df["pose"] == "right").astype(int)
    df.drop("pose", axis=1, inplace=True)

# Remove label
X = df.drop("label", axis=1, errors='ignore')

print("Features in X:", X.columns.tolist())
print("\nModel expects:", model.feature_names_in_.tolist() if hasattr(model, 'feature_names_in_') else "Unknown")

# Try prediction
try:
    preds = model.predict(X.head(5))
    print("\n✅ Prediction successful!")
    print("Predictions:", preds)
except Exception as e:
    print("\n❌ Error:", e)
