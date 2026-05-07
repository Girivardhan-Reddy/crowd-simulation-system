import os
import joblib
import numpy as np

# -----------------------------
# PATH RESOLUTION
# -----------------------------
# Get absolute path of this file
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# Model is in the same ml directory
MODEL_PATH = os.path.join(CURRENT_DIR, "congestion_model.pkl")

# Load model with error handling
try:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at: {MODEL_PATH}")
    
    model_data = joblib.load(MODEL_PATH)
    print(f"Model loaded successfully from: {MODEL_PATH}")
    
    # Handle different model types
    if isinstance(model_data, dict) and 'model_type' in model_data:
        # This is a Logistic Regression model with scaler
        model = model_data['model']
        scaler = model_data['scaler']
        model_type = model_data['model_type']
        print(f"Loaded {model_type} with scaler")
    else:
        # This is a tree-based model (Random Forest or Gradient Boosting)
        model = model_data
        scaler = None
        print("Loaded tree-based model")
        
except Exception as e:
    print(f"ERROR: Failed to load model from {MODEL_PATH}")
    print(f"Error details: {e}")
    print("\nPlease run ml/train.py first to train and save the model")
    raise

def predict_congestion(num_shoppers, avg_speed, aisle_density, time_step):
    """
    Predict congestion level based on simulation metrics.
    
    Parameters:
    - num_shoppers: Number of shoppers served
    - avg_speed: Average speed (not used in current model but kept for compatibility)
    - aisle_density: Congestion density metric
    - time_step: Simulation time steps
    
    Returns:
    - "Low", "Medium", or "High"
    """
    try:
        # Create feature array matching training data columns
        X = np.array([[num_shoppers, avg_speed, aisle_density, time_step]])
        
        # Scale features if using Logistic Regression
        if scaler is not None:
            X = scaler.transform(X)
        
        # Predict
        prediction = model.predict(X)[0]
        
        # Map numeric prediction to string labels
        # Note: Ensure this matches the training labels (0=Low, 1=Medium, 2=High)
        congestion_levels = ["Low", "Medium", "High"]
        
        if prediction < 0 or prediction >= len(congestion_levels):
            print(f"WARNING: Prediction value {prediction} out of range. Defaulting to Medium.")
            return "Medium"
        
        return congestion_levels[prediction]
        
    except Exception as e:
        print(f"ERROR in predict_congestion: {e}")
        # Fallback logic based on aisle_density
        if aisle_density < 1.0:
            return "Low"
        elif aisle_density < 2.5:
            return "Medium"
        else:
            return "High"

# Optional: Test function for debugging
if __name__ == "__main__":
    print("\nTesting ML model prediction...")
    test_cases = [
        (50, 1.0, 0.8, 500),   # Should be Low
        (100, 1.0, 1.5, 500),  # Should be Medium
        (150, 1.0, 3.0, 500),  # Should be High
    ]
    
    for test in test_cases:
        result = predict_congestion(*test)
        print(f"Input: {test} -> Prediction: {result}")