import pandas as pd
import joblib

MODEL_PATH = "models/typesense_xgb_model.pkl"
ENCODER_PATH = "models/label_encoder.pkl"

model = joblib.load(MODEL_PATH)
label_encoder = joblib.load(ENCODER_PATH)

new_data = pd.read_csv("latest_features.csv")

prediction_encoded = model.predict(new_data)
prediction_label = label_encoder.inverse_transform(prediction_encoded)

print("\n--- Prediction Result ---")
print(f"Cognitive State: {prediction_label[0]}")