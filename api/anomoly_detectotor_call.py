import requests

def send_anomaly_detection_request(file_path, api_url="http://localhost:8001/detect_anomalies/"):
    """
    Sends a POST request to the FastAPI anomaly detection endpoint with a CSV file.

    Args:
        file_path (str): The path to the CSV file.
        api_url (str, optional): The URL of the FastAPI endpoint. Defaults to "http://0.0.0.0:8000/detect_anomalies/".

    Returns:
        dict: The JSON response from the API, or None if an error occurs.
    """
    try:
        with open(file_path, "rb") as file:
            files = {"file": file}
            response = requests.post(api_url, files=files)
            response.raise_for_status()  # Raise HTTPError for bad responses (4xx or 5xx)
            return response.json()
    except requests.exceptions.RequestException as e:
        print(f"Error sending request: {e}")
        return None
    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
        return None
    except ValueError as e:
        print(f"Error decoding json: {e}")
        return None

# Example usage:
csv_file_path = "users_5_per.csv" #Replace with your test csv file name/path
api_response = send_anomaly_detection_request(csv_file_path)

if api_response:
    print("API Response:")
    print(api_response)
    print(len(api_response['flagged_users']))
    