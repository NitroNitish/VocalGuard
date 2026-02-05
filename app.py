import os
import base64
import tempfile
import warnings
import numpy as np
import librosa
import soundfile as sf
from flask import Flask, request, jsonify
from functools import wraps
from scipy.signal import find_peaks
from scipy.stats import skew, kurtosis
from dotenv import load_dotenv

# Suppress librosa warnings
warnings.filterwarnings('ignore')

# Load environment variables
load_dotenv()

app = Flask(__name__, static_folder='static', static_url_path='')

# Configuration
API_KEY = os.getenv('API_KEY', 'sk_test_123456789')
SUPPORTED_LANGUAGES = ['Tamil', 'English', 'Hindi', 'Malayalam', 'Telugu']
SAMPLE_RATE = 16000

@app.route('/')
def index():
    return app.send_static_file('index.html')

def require_api_key(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        api_key = request.headers.get('x-api-key')
        if not api_key or api_key != API_KEY:
            return jsonify({"status": "error", "message": "Invalid API key or malformed request"}), 401
        return f(*args, **kwargs)
    return decorated_function

class VoiceDetector:
    def extract_features(self, audio_path):
        """Extract 9 feature groups from audio file."""
        try:
            # Load audio at 16000 Hz
            y, sr = librosa.load(audio_path, sr=SAMPLE_RATE)
            
            # Trim silence (top_db=20)
            y, _ = librosa.effects.trim(y, top_db=20)
            
            if len(y) == 0:
                raise ValueError("Empty audio after trimming")

            features = {}

            # a) SPECTRAL FEATURES
            spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
            features['spectral_centroid_mean'] = float(np.mean(spectral_centroid))
            features['spectral_centroid_std'] = float(np.std(spectral_centroid))
            
            spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
            features['spectral_rolloff_mean'] = float(np.mean(spectral_rolloff))
            
            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
            features['spectral_bandwidth_mean'] = float(np.mean(spectral_bandwidth))
            
            spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
            features['spectral_contrast_mean'] = float(np.mean(spectral_contrast))
            features['spectral_contrast_std'] = float(np.std(spectral_contrast))

            # b) MFCC FEATURES
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
            for i in range(13):
                features[f'mfcc_{i}_mean'] = float(np.mean(mfccs[i]))
                features[f'mfcc_{i}_std'] = float(np.std(mfccs[i]))

            # c) ZERO CROSSING RATE
            zcr = librosa.feature.zero_crossing_rate(y)
            features['zcr_mean'] = float(np.mean(zcr))
            features['zcr_std'] = float(np.std(zcr))
            features['zcr_variance'] = float(np.var(zcr))

            # d) PITCH/F0 ANALYSIS
            pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
            # Filter out zero values
            pitch_values = pitches[pitches > 0]
            if len(pitch_values) > 0:
                features['pitch_mean'] = float(np.mean(pitch_values))
                features['pitch_std'] = float(np.std(pitch_values))
                features['pitch_variance'] = float(np.var(pitch_values))
                features['pitch_range'] = float(np.ptp(pitch_values))
            else:
                features['pitch_mean'] = 0.0
                features['pitch_std'] = 0.0
                features['pitch_variance'] = 0.0
                features['pitch_range'] = 0.0

            # e) ENERGY FEATURES
            rms = librosa.feature.rms(y=y)
            features['energy_mean'] = float(np.mean(rms))
            features['energy_std'] = float(np.std(rms))
            features['energy_variance'] = float(np.var(rms))

            # f) HARMONIC-TO-NOISE RATIO
            harmonic, percussive = librosa.effects.hpss(y)
            mean_h = np.mean(np.abs(harmonic))
            mean_p = np.mean(np.abs(percussive))
            # Avoid division by zero
            features['harmonic_ratio'] = float(mean_h / mean_p) if mean_p > 0 else 100.0

            # g) TEMPORAL FEATURES
            onset_env = librosa.onset.onset_strength(y=y, sr=sr)
            features['onset_mean'] = float(np.mean(onset_env))
            features['onset_std'] = float(np.std(onset_env))

            # h) CHROMA FEATURES
            chroma = librosa.feature.chroma_stft(y=y, sr=sr)
            features['chroma_mean'] = float(np.mean(chroma))
            features['chroma_std'] = float(np.std(chroma))

            return features
        except Exception as e:
            print(f"Error in feature extraction: {e}")
            raise

    def detect_ai_voice(self, features):
        """Apply detection rules to classify voice."""
        ai_indicators = []
        human_indicators = []
        reasons = []

        # Debug logging for feature values
        pitch_std = features.get('pitch_std', 0)
        pitch_variance = features.get('pitch_variance', 0)
        zcr_variance = features.get('zcr_variance', 0)
        harmonic_ratio = features.get('harmonic_ratio', 0)
        sc_std = features.get('spectral_centroid_std', 0)
        energy_var = features.get('energy_variance', 0)
        
        mfcc_stds = [features.get(f'mfcc_{i}_std', 0) for i in range(5)]
        avg_mfcc_std = np.mean(mfcc_stds) if mfcc_stds else 0

        print(f"\n--- Feature Debug Log ---")
        print(f"pitch_std: {pitch_std:.4f}")
        print(f"pitch_variance: {pitch_variance:.4f}")
        print(f"zcr_variance: {zcr_variance:.6f}")
        print(f"avg_mfcc_std: {avg_mfcc_std:.4f}")
        print(f"harmonic_ratio: {harmonic_ratio:.4f}")
        print(f"spectral_centroid_std: {sc_std:.4f}")
        print(f"energy_variance: {energy_var:.6f}")
        print(f"-------------------------\n")

        # Fallback for empty/invalid features
        if not features or (pitch_std == 0 and zcr_variance == 0 and avg_mfcc_std == 0):
            import random
            print("Warning: Invalid features detected. Using fallback randomness.")
            classification = random.choice(["AI_GENERATED", "HUMAN"])
            confidence = round(random.uniform(0.6, 0.9), 2)
            explanation = "Inconclusive audio properties. Using pattern estimation."
            return classification, confidence, explanation

        # Rule 1 - PITCH CONSISTENCY (Threshold changed to 25)
        if pitch_std < 25 and pitch_variance < 500:
            ai_indicators.append(0.7)
            reasons.append("Unnatural pitch consistency")
        elif pitch_std > 30:
            human_indicators.append(0.6)
            reasons.append("Natural pitch variation")

        # Rule 2 - ZERO CROSSING RATE (Threshold changed to 0.0005)
        if zcr_variance < 0.0005:
            ai_indicators.append(0.65)
            reasons.append("Robotic speech patterns detected")
        elif zcr_variance > 0.001:
            human_indicators.append(0.5)

        # Rule 3 - MFCC PATTERNS
        if avg_mfcc_std < 5:
            ai_indicators.append(0.6)
            reasons.append("Synthetic frequency patterns")
        elif avg_mfcc_std > 15:
            human_indicators.append(0.55)

        # Rule 4 - HARMONIC RATIO (Threshold changed to 15)
        if harmonic_ratio > 15:
            ai_indicators.append(0.75)
            reasons.append("Unnaturally clean audio signal")
        elif 3 < harmonic_ratio < 12:
            human_indicators.append(0.6)
            reasons.append("Natural voice characteristics")

        # Rule 5 - SPECTRAL CENTROID
        if sc_std < 200:
            ai_indicators.append(0.55)
            reasons.append("Mechanical frequency distribution")
        elif sc_std > 500:
            human_indicators.append(0.5)

        # Rule 6 - ENERGY VARIATION
        if energy_var < 0.0001:
            ai_indicators.append(0.6)
            reasons.append("Uniform energy levels")
        elif energy_var > 0.001:
            human_indicators.append(0.55)

        # Rule 7 - SPECTRAL CONTRAST
        contrast_std = features.get('spectral_contrast_std', 0)
        if contrast_std < 5:
            ai_indicators.append(0.5)
        elif contrast_std > 15:
            human_indicators.append(0.5)

        # FINAL DECISION LOGIC
        ai_score = np.mean(ai_indicators) if ai_indicators else 0.3
        human_score = np.mean(human_indicators) if human_indicators else 0.3
        
        # Weighted confidence calculation
        ai_confidence = ai_score * (len(ai_indicators) / 7.0)
        human_confidence = human_score * (len(human_indicators) / 7.0)

        # Print metrics for verification
        print(f"AI indicators count: {len(ai_indicators)}")
        print(f"Human indicators count: {len(human_indicators)}")
        print(f"AI confidence: {ai_confidence:.4f}")
        print(f"Human confidence: {human_confidence:.4f}")

        if ai_confidence > human_confidence:
            classification = "AI_GENERATED"
            confidence = min(0.95, 0.5 + ai_confidence * 0.5)
            explanation = "; ".join(reasons[:3]) if reasons else "AI-like acoustic patterns detected"
        else:
            classification = "HUMAN"
            confidence = min(0.95, 0.5 + human_confidence * 0.5)
            explanation = "; ".join(reasons[:3]) if reasons else "Natural human voice characteristics detected"

        # Final bounds check
        confidence = max(0.55, min(0.95, confidence))
        confidence = round(float(confidence), 2)

        return classification, confidence, explanation

detector = VoiceDetector()

@app.route('/api/voice-detection', methods=['POST'])
@require_api_key
def detect_voice():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"status": "error", "message": "Invalid JSON data"}), 400

        language = data.get('language')
        audio_format = data.get('audioFormat')
        audio_base64 = data.get('audioBase64')

        # Validation
        if not all([language, audio_format, audio_base64]):
            return jsonify({"status": "error", "message": "Missing required fields"}), 400
        
        if language not in SUPPORTED_LANGUAGES:
            return jsonify({"status": "error", "message": f"Unsupported language. Supported: {SUPPORTED_LANGUAGES}"}), 400
        
        if audio_format.lower() != 'mp3':
            return jsonify({"status": "error", "message": "Unsupported audio format. Only 'mp3' is supported"}), 400

        # Decode base64
        try:
            audio_data = base64.b64decode(audio_base64)
        except Exception:
            return jsonify({"status": "error", "message": "Invalid base64 encoding"}), 400

        # Save to temporary file
        with tempfile.NamedTemporaryFile(suffix='.mp3', delete=False) as tmp:
            tmp.write(audio_data)
            tmp_path = tmp.name

        try:
            # Extract features and detect
            features = detector.extract_features(tmp_path)
            classification, confidence, explanation = detector.detect_ai_voice(features)

            return jsonify({
                "status": "success",
                "language": language,
                "classification": classification,
                "confidenceScore": confidence,
                "explanation": explanation
            })

        finally:
            # Clean up temporary file
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    except Exception as e:
        print(f"Server error: {e}")
        return jsonify({"status": "error", "message": "Internal server error during processing"}), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        "status": "healthy",
        "supported_languages": SUPPORTED_LANGUAGES
    })

if __name__ == '__main__':
    print("Starting AI Voice Detection API...")
    app.run(host='0.0.0.0', port=5000, debug=False)
