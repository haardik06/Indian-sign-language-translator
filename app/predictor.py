"""ISL Predictor — loads trained model and runs inference on landmark vectors."""

import os
import pickle
import numpy as np


class ISLPredictor:
    def __init__(self):
        base = os.path.join(os.path.dirname(__file__), '..', 'model')
        model_path  = os.path.abspath(os.path.join(base, 'isl_model.pkl'))
        labels_path = os.path.abspath(os.path.join(base, 'labels.pkl'))

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at {model_path}. "
                "Please run: python model/train.py"
            )

        with open(model_path,  'rb') as f:
            self.model = pickle.load(f)
        with open(labels_path, 'rb') as f:
            self.labels = pickle.load(f)

        self.is_ready = True
        print(f"✅ ISLPredictor ready — {len(self.labels)} classes")

    def predict(self, flat_landmarks: list) -> dict:
        """
        flat_landmarks: list of 63 floats (21 landmarks × 3 coords),
                        already normalised relative to wrist.
        Returns dict: {letter, confidence, top3}
        """
        X = np.array(flat_landmarks, dtype=np.float32).reshape(1, -1)
        proba = self.model.predict_proba(X)[0]
        idx   = int(np.argmax(proba))

        # Top-3 predictions
        top3_idx = np.argsort(proba)[::-1][:3]
        top3 = [
            {'letter': self.labels[i], 'conf': round(float(proba[i]), 3)}
            for i in top3_idx
        ]

        return {
            'letter':     self.labels[idx],
            'confidence': round(float(proba[idx]), 3),
            'top3':       top3,
        }
