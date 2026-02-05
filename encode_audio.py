import base64
import sys
import os

def encode_audio_to_base64(file_path):
    """Read an MP3 file and return its base64 encoded string."""
    try:
        with open(file_path, "rb") as audio_file:
            encoded_string = base64.b64encode(audio_file.read()).decode('utf-8')
            return encoded_string
    except Exception as e:
        print(f"Error encoding file: {e}")
        return None

def main():
    if len(sys.argv) < 2:
        print("Usage: python encode_audio.py <path_to_mp3_file>")
        return

    file_path = sys.argv[1]
    if not os.path.exists(file_path):
        print(f"Error: File not found at {file_path}")
        return

    if not file_path.lower().endswith('.mp3'):
        print("Warning: File does not have .mp3 extension. API expects MP3.")

    encoded_str = encode_audio_to_base64(file_path)
    if encoded_str:
        # Save to text file
        output_file = "encoded_audio.txt"
        with open(output_file, "w") as f:
            f.write(encoded_str)
        
        print(f"\nSuccess! Base64 string saved to: {output_file}")
        print("-" * 50)
        print(f"Preview (first 100 chars): {encoded_str[:100]}...")
        print("-" * 50)
        
        # Display example cURL command
        print("\nExample cURL command for testing:")
        print(f'curl -X POST http://localhost:5000/api/voice-detection \\')
        print(f'  -H "Content-Type: application/json" \\')
        print(f'  -H "x-api-key: sk_test_123456789" \\')
        print(f'  -d "{{\\"language\\": \\"English\\", \\"audioFormat\\": \\"mp3\\", \\"audioBase64\\": \\"{encoded_str[:20]}...[TRUNCATED]..."}}"')
        print("\nNote: Replace the truncated base64 string with the full content of encoded_audio.txt")

if __name__ == "__main__":
    main()
