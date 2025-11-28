import requests
import json

# curl -X POST "http://127.0.0.1:8080/predict" -H "Content-Type: application/json" -d '{"anesthesia":"全麻","shift":"日班","weekday_str":"星期一","surgery_type":"一般外科","operation_text":"腹腔鏡膽囊切除術"}'

# Define the API endpoint
url = "http://localhost:8080/predict"
# url = "http://medical-predictor.kserve/predict"
# url = "http://litserve-transformer-predictor.kserve/predict" #Kserve 使用

# Payload matching the SurgeryTimeAPI input format
payload = {
    "anesthesia": "全麻",
    "shift": "日班",
    "weekday_str": "星期一",
    "surgery_type": "一般外科",
    "operation_text": "腹腔鏡膽囊切除術",
    "explain": True,
    "mc_samples": 0
}

try:
    # Send POST request
    response = requests.post(url, json=payload, headers={"Content-Type": "application/json"})
    
    # Check if the request was successful
    response.raise_for_status()  # Raises an HTTPError for bad responses (4xx, 5xx)
    
    # Print the response
    print("Status:", response.status_code)
    print("Response:", json.dumps(response.json(), indent=2, ensure_ascii=False))

except requests.exceptions.ConnectionError:
    print(f"Error: Failed to connect to {url}. Ensure the server is running.")
except requests.exceptions.HTTPError as http_err:
    print(f"HTTP Error: {http_err}")
except requests.exceptions.RequestException as err:
    print(f"Error: {err}")