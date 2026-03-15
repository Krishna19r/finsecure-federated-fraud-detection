import requests
import pandas as pd
import io
import time
import json
import os
import random

# API Endpoint (Update with actual IP)
url = "http://10.21.26.46:8000/predict"

# Read CSV file
csv_file = "fraud_detection_dataset.csv"
df = pd.read_csv(csv_file)

# Create a directory to store responses
output_dir = "fraud_predictions"
os.makedirs(output_dir, exist_ok=True)

# Loop through each transaction (real-time simulation)
for index, row in df.iterrows():
    single_row_csv = row.to_frame().T.to_csv(index=False)

    # Send single row as a file
    files = {"file": ("single_transaction.csv", io.BytesIO(single_row_csv.encode()))}
    response = requests.post(url, files=files)

    # ✅ Print full response for debugging
    print(f"🔹 Response {index + 1}: {response.text}")

    try:
        response_json = response.json()
        if "predictions" in response_json:  # ✅ FIXED LINE
            prediction_data = response_json["predictions"]
            
            # Save each response separately
            output_file = os.path.join(output_dir, f"transaction_{index + 1}.json")
            with open(output_file, "w") as f:
                json.dump(prediction_data, f, indent=4)
            
            print(f"✅ Saved: {output_file}")
        else:
            print(f"⚠️ Warning: 'predictions' key missing for transaction {index + 1}")
    except Exception as e:
        print(f"❌ Error parsing JSON response for transaction {index + 1}: {e}")

    # Introduce a random delay between 2 to 30 seconds
    delay = random.randint(2, 30)
    print(f"⏳ Waiting {delay} seconds before sending the next transaction...\n")
    time.sleep(delay)


print(f"✅ All transactions processed! JSON responses saved in '{output_dir}' folder.")