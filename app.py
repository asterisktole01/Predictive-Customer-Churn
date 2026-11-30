from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
import os
import uvicorn

# 1. Lifespan event (fixes the DeprecationWarning)
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model on startup
    global model
    model_path = "models/churn_model.joblib"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")
    model = joblib.load(model_path)
    print("Model loaded successfully into memory!")
    yield
    # Clean up on shutdown (if needed)
    print("Shutting down...")

# Initialize FastAPI with lifespan
app = FastAPI(
    title="Telco Churn Prediction API",
    description="An end-to-end ML API to predict customer churn.",
    version="1.0.0",
    lifespan=lifespan
)

# 2. Input Schema
class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

@app.get("/")
def read_root():
    return {"status": "healthy", "message": "Telco Churn API is running!"}

@app.post("/predict")
def predict_churn(data: CustomerData):
    try:
        # Convert to DataFrame
        input_dict = data.model_dump() # Pydantic V2
        input_df = pd.DataFrame([input_dict])
        
        # Make prediction
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]
        
        return {
            "churn_prediction": int(prediction),
            "churn_probability": round(float(probability), 4),
            "risk_level": "High" if probability > 0.5 else "Low"
        }
    except Exception as e:
        # This will print the exact error to your terminal so we can debug it
        print(f"ERROR: {str(e)}") 
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)