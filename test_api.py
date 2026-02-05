import requests
import base64
import os
import json

# Setup
API_URL = "http://localhost:5000"
API_KEY = "sk_test_123456789"

def encode_file(file_path):
    with open(file_path, "rb") as f:
        return base64.b64encode(f.read()).decode('utf-8')

def test_health():
    print("\n[Testing Health Endpoint]")
    try:
        response = requests.get(f"{API_URL}/health")
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
    except Exception as e:
        print(f"Health test failed: {e}")

def test_voice_detection(audio_path, language="English", api_key=API_KEY):
    print(f"\n[Testing Voice Detection: {os.path.basename(audio_path)}]")
    
    if not os.path.exists(audio_path):
        print(f"Error: File {audio_path} not found.")
        return

    try:
        payload = {
            "language": language,
            "audioFormat": "mp3",
            "audioBase64": encode_file(audio_path)
        }
        
        headers = {
            "x-api-key": api_key,
            "Content-Type": "application/json"
        }
        
        response = requests.post(f"{API_URL}/api/voice-detection", json=payload, headers=headers)
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
    except Exception as e:
        print(f"Detection test failed: {e}")

def test_invalid_key(audio_path):
    print("\n[Testing Invalid API Key]")
    test_voice_detection(audio_path, api_key="wrong_key_123")

if __name__ == "__main__":
    print("AI Voice Detection API Testing Script")
    print("=" * 40)
    
    # test_health()
    
    # Examples (uncomment and provide path to test)
    # TEST_FILE = "sample_audio.mp3"
    # test_voice_detection(TEST_FILE)
    # test_invalid_key(TEST_FILE)
    
    print("\nInstructions:")
    print("1. Start the Flask server: python app.py")
    print("2. Ensure you have an MP3 file ready for testing.")
    print("3. Update 'TEST_FILE' in this script and uncomment the test calls.")
    print("4. Run this script: python test_api.py")
