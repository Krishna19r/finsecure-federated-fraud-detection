from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import pandas as pd
import pickle
import io
from pymongo import MongoClient
from sklearn.preprocessing import LabelEncoder
import uvicorn

app = FastAPI()

# Load the trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Connect to MongoDB
client = MongoClient("mongodb://localhost:27017/")
db = client["fraud_detection"]
collection = db["transactions"]

# Label encoders for categorical features
label_encoders = {}

def preprocess_data(df: pd.DataFrame):
    print("Before Preprocessing:\n", df.head())
    """Encode categorical features and prepare data for model prediction."""
    categorical_cols = ["transaction_type", "transaction_status", "account_type", "payment_method"]
    
    numeric_cols = ["amount", "customer_age", "account_balance", "customer_income", "account_age_days"]  
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")

    
    for col in categorical_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            label_encoders[col] = le

    # Drop non-feature columns before model prediction
    drop_cols = ["transaction_id", "account_number", "transaction_date", "merchant_id", "is_fraud"]
    df = df.drop(columns=[col for col in drop_cols if col in df.columns], errors="ignore")

    return df


# Column names based on your dataset structure
FEATURE_COLUMNS = [
    "transaction_id", "account_number", "transaction_date", "transaction_type",
    "amount", "transaction_status", "customer_age", "customer_income",
    "account_balance", "account_type", "merchant_id", "payment_method",
    "account_age_days", "is_fraud"
]

@app.post("/predict-qr")
async def predict_qr(data: dict):
    try:
        csv_string = data.get("csv_data")
        if not csv_string:
            raise HTTPException(status_code=400, detail="Missing CSV data")

        # Debugging print
        print("Received CSV String:", csv_string)

        # Split CSV string and check length
        csv_values = csv_string.split(",")
        print("Split CSV Values:", csv_values)
        print("Expected Columns:", len(FEATURE_COLUMNS))
        print("Received Columns:", len(csv_values))

        if len(csv_values) != len(FEATURE_COLUMNS):
            raise HTTPException(status_code=400, detail=f"Column mismatch: Expected {len(FEATURE_COLUMNS)}, got {len(csv_values)}")

        # Convert CSV to DataFrame
        df = pd.DataFrame([csv_values], columns=FEATURE_COLUMNS)

        # Step 1: Store original data before preprocessing
        original_data = df.copy()

        # Step 2: Preprocess data (which drops unnecessary columns)
        processed_df = preprocess_data(df)

        # Step 3: Get fraud prediction
        prediction = model.predict(processed_df)[0]

        # Step 4: Reconstruct the final response JSON
        response_json = original_data.iloc[0].to_dict()  # Get original data as a dictionary
        response_json["is_fraud_prediction"] = int(prediction)  # Add prediction
        
        response_json["transaction_status"] = "failed" if prediction == 1 else "success"

        # Step 5: Store in MongoDB
        inserted_doc = db.transactions.insert_one(response_json.copy())
        print("Insert successful:", inserted_doc.inserted_id)

        # Step 6: Remove `_id` before sending response
        response_json.pop("_id", None)

        return JSONResponse(content=response_json)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    

@app.post("/predict")
async def predict_fraud(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))

        if df.shape[0] != 1:
            return {"error": "Only one transaction should be sent at a time."}

        transaction_data = df.to_dict(orient="records")[0]
        processed_df = preprocess_data(df)

        # Make fraud prediction
        prediction = model.predict(processed_df)[0]
        transaction_data["is_fraud_prediction"] = int(prediction)

        # Store transaction in MongoDB
        inserted_doc = collection.insert_one(transaction_data)

        print(f"✅ Stored transaction: {transaction_data}")  

        # Remove `_id` before returning the response
        transaction_data["_id"] = str(inserted_doc.inserted_id)  # Convert ObjectId to string

        return {"transaction": transaction_data}  

    except Exception as e:
        return {"error": str(e)}

# Uvicorn entry point to run FastAPI app
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8002)
