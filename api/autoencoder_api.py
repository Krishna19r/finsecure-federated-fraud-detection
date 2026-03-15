import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
from fastapi import FastAPI, File, UploadFile
import io
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import uvicorn
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd #assuming test_data is a pandas DataFrame
from fastapi.middleware.cors import CORSMiddleware

# Load trained autoencoder model and scaler
autoencoder = tf.keras.models.load_model("night_4.h5")
autoencoder.compile(optimizer='adam', loss='mse')  # ✅ Compile the model
scaler = joblib.load("scaler.pkl")  # ✅ Load pre-trained scaler

# Initialize FastAPI app
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow requests from any origin (use ["http://localhost:5173"] for stricter security)
    allow_credentials=True,
    allow_methods=["*"],  # Allow all HTTP methods (GET, POST, etc.)
    allow_headers=["*"],  # Allow all headers
)


@app.post("/detect_anomalies/")
async def detect_anomalies(file: UploadFile = File(...)):
    # Read CSV file into DataFrame
    contents = await file.read()
    test_data = pd.read_csv(io.BytesIO(contents))

    # ✅ Store user IDs before dropping them
    user_ids = test_data["user_id"] if "user_id" in test_data.columns else None

    # Drop unnecessary columns
    unnecessary_columns = ['user_id', 'account_number', 'transaction_id', 'Unnamed: 0']
    test_data = test_data.drop(columns=[col for col in unnecessary_columns if col in test_data.columns])

    # Encode categorical features
    categorical_features = test_data.select_dtypes(include=['object']).columns
    for col in categorical_features:
        le = LabelEncoder()
        test_data[col] = le.fit_transform(test_data[col])

    # Selecting numerical columns
    num_features = test_data.select_dtypes(include=[np.number]).columns

    # ✅ Scale using pre-trained scaler
    test_scaled = scaler.transform(test_data[num_features])

    # Autoencoder prediction
    reconstructed = autoencoder.predict(test_scaled)

    # Compute reconstruction error
    reconstruction_error = np.mean(np.square(test_scaled - reconstructed), axis=1)

    # ✅ Define dynamic anomaly threshold
   # threshold = np.percentile(reconstruction_error, 95)
#    threshold = 0.055
    print('error',np.mean(reconstruction_error))
    print(reconstruction_error)

    threshold = threshold_tukey(reconstruction_error)
#    threshold = 0.1

    # Find anomalies
    anomalies = test_data[reconstruction_error > threshold]

    # ✅ Extract flagged user IDs safely
    flagged_users = user_ids[reconstruction_error > threshold].tolist() if user_ids is not None else []

    '''
    flagged_errors = reconstruction_error[reconstruction_error > threshold]
    unflagged_errors = reconstruction_error[reconstruction_error <= threshold]

    mean_flagged = np.mean(flagged_errors) if len(flagged_errors) > 0 else None
    mean_unflagged = np.mean(unflagged_errors) if len(unflagged_errors) > 0 else None

    print("Mean Reconstruction Error (Flagged Users):", mean_flagged)
    print("Mean Reconstruction Error (Unflagged Users):", mean_unflagged)
    '''
    print(len(flagged_users))
    
    return {"flagged_users": flagged_users}

def mad(data):
    """Calculate Median Absolute Deviation."""
    median = np.median(data)
    return np.median(np.abs(data - median))

def threshold_mad(reconstruction_error, multiplier=3.0):
    """Define threshold using MAD."""
    med = np.median(reconstruction_error)
    mad_val = mad(reconstruction_error)
    threshold = med + multiplier * mad_val
    return threshold

def threshold_tukey(reconstruction_error, multiplier=1.5):
    """Define threshold using Tukey's fences."""
    q1 = np.percentile(reconstruction_error, 25)
    q3 = np.percentile(reconstruction_error, 75)
    iqr = q3 - q1
    threshold_upper = q3 + multiplier * iqr
    return threshold_upper

def threshold_adjusted_percentile(reconstruction_error):
    """Adjust percentile based on skewness."""
    skewness = np.abs(pd.Series(reconstruction_error).skew())
    percentile = 90 + skewness * 5
    percentile = min(99, percentile)
    threshold = np.percentile(reconstruction_error, percentile)
    return threshold

def threshold_hybrid(reconstruction_error):
    """Hybrid threshold using MAD and percentile."""
    mad_threshold = threshold_mad(reconstruction_error)
    percentile_threshold = np.percentile(reconstruction_error, 97)
    threshold = min(mad_threshold, percentile_threshold)
    return threshold

# Start the FastAPI server
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001) #or w


