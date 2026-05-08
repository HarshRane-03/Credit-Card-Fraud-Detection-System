from fastapi import FastAPI
from pydantic import BaseModel
from inference import predict_fraud

# 1. Initialize the FastAPI app
app = FastAPI(title="Credit Card Fraud Detection Service")

# 2. Define the 'Data Schema' (Tells the API what to expect)
class TransactionData(BaseModel):
    Time: float
    V1: float; V2: float; V3: float; V4: float; V5: float; V6: float
    V7: float; V8: float; V9: float; V10: float; V11: float; V12: float
    V13: float; V14: float; V15: float; V16: float; V17: float; V18: float
    V19: float; V20: float; V21: float; V22: float; V23: float; V24: float
    V25: float; V26: float; V27: float; V28: float
    Amount: float

# 3. Create the 'Predict' route
@app.post("/predict")
async def predict(data: TransactionData):
    # Convert incoming data to dictionary
    data_dict = data.dict()
    
    # Run prediction using your verified inference script
    result = predict_fraud(data_dict)
    
    return result