import requests
import os

# URL for the new Faiss server (api_prefix="/api/v1")
# NOTE: Read from environment variable for flexibility
url = os.environ.get("RETRIEVAL_URL", "http://127.0.0.1:8000/api/v1/batch_search")

# Example payload (new Faiss server field names)
payload = {
    "queries": ["What is the capital of France?", "Explain neural networks."] * 200,
    "num": 5,
    "return_score": True
}

# Send POST request
response = requests.post(url, json=payload)

# Raise an exception if the request failed
response.raise_for_status()

# Get the JSON response
retrieved_data = response.json()

print("Response from server:")
print(retrieved_data)
