# AI Voice Detection API

A complete REST API system for detecting AI-generated voices using advanced digital signal processing (DSP) and feature analysis.

## Features
- **Sophisticated Feature Extraction**: Analyzes Spectral Centroid, MFCCs, Zero Crossing Rate, Pitch/F0, Energy, Harmonic-to-Noise Ratio, Temporal Onset, and Chroma.
- **Rule-Based Classification**: Uses expert-designed heuristics to differentiate between synthetic and natural human speech.
- **Secure API**: Protected by API key authentication.
- **Multi-language Support**: Designed to handle Tamil, English, Hindi, Malayalam, and Telugu.
- **Production Ready**: Includes Gunicorn support and Dockerization.

## Installation

### Prerequisites
- Python 3.10+
- FFmpeg (required for librosa audio processing)

### Local Setup
1. Clone the repository and navigate to the folder:
   ```bash
   cd ai-voice-detection
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Configure environment variables in `.env`:
   ```env
   API_KEY=your_secret_key_here
   FLASK_ENV=production
   FLASK_DEBUG=False
   ```

4. Run the server:
   ```bash
   python app.py
   ```

## API Documentation

### Authentication
Include the following header in all requests to `/api/voice-detection`:
`x-api-key: <YOUR_API_KEY>`

### Endpoints

#### 1. POST `/api/voice-detection`
Detects if the provided audio is AI-generated or human.

**Request Body:**
```json
{
  "language": "English",
  "audioFormat": "mp3",
  "audioBase64": "..."
}
```

**Response Example:**
```json
{
  "status": "success",
  "language": "English",
  "classification": "AI_GENERATED",
  "confidenceScore": 0.89,
  "explanation": "Unnatural pitch consistency; Synthetic frequency patterns; Unnaturally clean audio signal"
}
```

#### 2. GET `/health`
Check system status.

**Response:**
```json
{
  "status": "healthy",
  "supported_languages": ["Tamil", "English", "Hindi", "Malayalam", "Telugu"]
}
```

## Testing
1. Use `encode_audio.py` to convert an MP3 file to Base64:
   ```bash
   python encode_audio.py my_voice.mp3
   ```
2. Use `test_api.py` to run automated tests against the running server.

## Deployment on Railway.app
1. Create a new project on Railway.
2. Connect your GitHub repository.
3. Railway will automatically detect the `Dockerfile` and deploy the service.
4. Add your `API_KEY` in the project variables.

## Troubleshooting
- **Librosa Loading Error**: Ensure FFmpeg is installed on your system (`sudo apt install ffmpeg` or `brew install ffmpeg`).
- **401 Unauthorized**: Check that the `x-api-key` header matches the `API_KEY` in your `.env` file.
- **Memory Issues**: Audio processing can be memory-intensive. For large files, ensure the server has at least 1GB of RAM.
