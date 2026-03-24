from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler

app = FastAPI()

# Load the pre-trained model and scaler
MODEL_PATH = 'Sleep_health.pkl'
SCALER_PATH = 'scaler.pkl'

try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print(f"Successfully loaded model from {MODEL_PATH} and scaler from {SCALER_PATH}")
except FileNotFoundError as e:
    print(f"Error loading file: {e}. Make sure 'Sleep_health.pkl' and 'scaler.pkl' are in the same directory.")
    raise HTTPException(status_code=500, detail=f"Error loading model/scaler: {e}. Make sure files exist.")
except Exception as e:
    print(f"An unexpected error occurred while loading the model or scaler: {e}")
    raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {e}")

# Define Pydantic models for request and response
class SleepFeatures(BaseModel):
    Age: float
    Sleep_Duration: float
    Quality_of_Sleep: float
    Physical_Activity_Level: float
    Stress_Level: float
    Heart_Rate: float
    Daily_Steps: float

class PredictionOutput(BaseModel):
    Sleep_Disorder: str

# Root endpoint
@app.get("/", response_model=str)
async def read_root():
    return "Welcome to the Sleep Disorder Prediction API! Visit /docs for API documentation."

feature_names = [
    'Age', 'Sleep Duration', 'Quality of Sleep', 'Physical Activity Level',
    'Stress Level', 'Heart Rate', 'Daily Steps'
]

# Fix column name in feature_names to match the original X (df['Sleep Duration'] was used in X)
# This is a critical correction based on the `X` variable state: 
#     `X = df[[
#         'Age','Sleep Duration',
#         'Quality of Sleep', 'Physical Activity Level', 'Stress Level',
#         'Heart Rate', 'Daily Steps'
#     ]]`
# and `df.head()` output. The pydantic model uses `Sleep_Duration`, so we need to map it correctly.

@app.post("/predict", response_model=PredictionOutput)
async def predict_sleep_disorder(features: SleepFeatures):
    try:
        # Convert input features to a DataFrame
        input_data = pd.DataFrame([features.dict()])

        # Rename 'Sleep_Duration' to 'Sleep Duration' to match the column name used during training
        input_data = input_data.rename(columns={'Sleep_Duration': 'Sleep Duration'})

        # Ensure the column order matches the training features for scaling and prediction
        input_data_ordered = input_data[feature_names] # Use the global feature_names list for correct order

        # Scale the input features
        scaled_features = scaler.transform(input_data_ordered)

        # Make prediction
        prediction = model.predict(scaled_features)[0]

        return PredictionOutput(Sleep_Disorder=prediction)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == '__main__':
    import uvicorn
    port = int(os.environ.get('PORT', 8000))
    uvicorn.run(app, host='0.0.0.0', port=port)
