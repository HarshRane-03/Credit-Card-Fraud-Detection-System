# importing necessary libraries
import pandas as pd
import joblib
import numpy as np

# load the model and scaler
model = joblib.load('xgboost_grid_search_model.pkl')
scaler = joblib.load('scaler.pkl')

# function to predict fraud based on input data  
def predict_fraud(input_data):
    # Convert input data to DataFrame
    if isinstance(input_data, dict):
        input_df = pd.DataFrame([input_data])
    else:
        input_df = pd.DataFrame(input_data)
    
    # Scale Time and Amount
    input_df[['Time', 'Amount']] = scaler.transform(input_df[['Time', 'Amount']])
    
    # Make predictions
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]  # Probability of being fraud
    
    # Return result as a dictionary
    return {
        "prediction": "Fraud" if prediction == 1 else "Not Fraud",
        "probability": round(float(probability), 4)
    }

# Example usage
if __name__ == "__main__":
    # Simulate a single transaction (Time, V1...V28, Amount)
    # This is a sample 'Safe' transaction format
    sample_transaction = {
        "Time": 0.0,
        "V1": -1.359807, "V2": -0.072781, "V3": 2.536347, "V4": 1.378155, 
        "V5": -0.338321, "V6": 0.462388, "V7": 0.239599, "V8": 0.098698, 
        "V9": 0.363787, "V10": 0.090794, "V11": -0.5516, "V12": -0.6178, 
        "V13": -0.9913, "V14": -0.3111, "V15": 1.4681, "V16": -0.4704, 
        "V17": 0.2079, "V18": 0.0257, "V19": 0.4039, "V20": 0.2514, 
        "V21": -0.0183, "V22": 0.2778, "V23": -0.1104, "V24": 0.0669, 
        "V25": 0.1285, "V26": -0.1891, "V27": 0.1335, "V28": -0.0210, 
        "Amount": 149.62
    }
    
    print("Testing inference...")
    try:
        prediction = predict_fraud(sample_transaction)
        print("Success! Result:", prediction)
    except Exception as e:
        print("Error during inference:", e)