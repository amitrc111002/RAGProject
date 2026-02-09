import requests
import time
import os

BASE_URL = "http://localhost:8001"

def test_ingest():
    print("--- Testing Ingestion ---")
    # Using a small subset of data if possible, or just the main pdf
    # For testing, we'll assume there's a small pdf or we use the existing one with small chunk range (logic is in server)
    payload = {
        "file_path": "/home/innofied/Desktop/python_proj/laravel.pdf",
        "topic": "technology"
    }
    response = requests.post(f"{BASE_URL}/ingest", json=payload)
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")

def test_query():
    print("\n--- Testing Query ---")
    payload = {
        "question": "What is Laravel?"
    }
    response = requests.post(f"{BASE_URL}/query", json=payload)
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")

if __name__ == "__main__":
    # Note: Server must be running for this to work
    # We'll just run them if the server is up
    try:
        test_query()
        # Ingestion might be slow, so maybe skip by default or use a tiny file
        # test_ingest()
    except Exception as e:
        print(f"Error connecting to server: {e}")
