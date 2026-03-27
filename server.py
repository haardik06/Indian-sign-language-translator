"""Flask + SocketIO server for ISL Sign Language Translator."""

import eventlet
eventlet.monkey_patch()

from flask import Flask, render_template, jsonify, request
import numpy as np
import os
from deep_translator import GoogleTranslator
from flask_socketio import SocketIO, emit
from app.predictor import ISLPredictor

app = Flask(__name__)
app.config['SECRET_KEY'] = 'isl-translator-2024-secret'

socketio = SocketIO(app, cors_allowed_origins='*', async_mode='eventlet')

# ── Load model once at startup ────────────────────────────────────────────────
print("🤖 Loading ISL model...")
predictor = ISLPredictor()


# ── HTTP Routes ───────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'classes': len(predictor.labels)})


@app.route('/translate', methods=['POST'])
def translate_text():
    data = request.json
    text = data.get('text', '')
    target = data.get('target', 'en')
    if not text or target == 'en':
        return jsonify({'translated': text})
    try:
        translated = GoogleTranslator(source='en', target=target).translate(text)
        return jsonify({'translated': translated})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/record_sequence', methods=['POST'])
def record_sequence():
    data = request.json
    label = data.get('label', 'unknown')
    sequence = data.get('sequence', [])
    if not sequence:
        return jsonify({'error': 'No sequence data provided'}), 400
        
    out_dir = os.path.join(os.path.dirname(__file__), 'model', 'dataset', label)
    os.makedirs(out_dir, exist_ok=True)
    
    files = [f for f in os.listdir(out_dir) if f.endswith('.npy')]
    idx = len(files) + 1
    out_path = os.path.join(out_dir, f'{label}_{idx}.npy')
    
    arr = np.array(sequence, dtype=np.float32)
    np.save(out_path, arr)
    return jsonify({'status': 'ok', 'frames': len(arr), 'path': out_path})


# ── SocketIO Events ───────────────────────────────────────────────────────────
@socketio.on('connect')
def handle_connect():
    print("🔗 Client connected")
    emit('status', {'model_ready': predictor.is_ready, 'classes': len(predictor.labels)})


@socketio.on('disconnect')
def handle_disconnect():
    print("🔌 Client disconnected")


@socketio.on('landmarks')
def handle_landmarks(data):
    """Receive 63-value normalised landmark list → return prediction."""
    try:
        lms = data.get('landmarks', [])
        if len(lms) != 63:
            emit('prediction', {'error': f'Expected 63 values, got {len(lms)}'})
            return
        result = predictor.predict(lms)
        emit('prediction', result)
    except Exception as exc:
        emit('prediction', {'error': str(exc)})


# ── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("🚀 ISL Sign Language Translator running at http://localhost:5000")
    socketio.run(app, host='0.0.0.0', port=5000, debug=False)
