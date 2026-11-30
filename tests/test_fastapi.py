from fastapi.testclient import TestClient
from app import app

# Create a test client
client = TestClient(app)

def test_read_root():
    """Test if the API is running (Health Check)."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_predict_churn_valid_data():
    """Test the prediction endpoint with a realistic customer profile."""
    # This represents a high-risk customer (Month-to-month, Fiber optic, no support)
    payload = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.70,
        "TotalCharges": 70.70
    }
    
    response = client.post("/predict", json=payload)
    
    # Check that the API succeeded
    assert response.status_code == 200
    
    # Check that the response contains our expected keys
    data = response.json()
    assert "churn_prediction" in data
    assert "churn_probability" in data
    assert "risk_level" in data
    
    # Since this is a high-risk profile, the probability should be > 0.5
    assert data["churn_probability"] > 0.5

def test_predict_churn_invalid_data():
    """Test that the API rejects missing data."""
    # Missing the 'tenure' field and others
    bad_payload = {"gender": "Male"}
    
    response = client.post("/predict", json=bad_payload)
    
    # FastAPI should automatically return a 422 Unprocessable Entity error
    assert response.status_code == 422