"""
ISL Sign Language Model Trainer
Generates synthetic ISL landmark data and trains a Random Forest classifier.
"""

import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# ── ISL Gesture Configurations ────────────────────────────────────────────────
# finger_states: [thumb, index, middle, ring, pinky]  0=closed, 1=extended
# wrist_rot: rotation offset, spread: finger spread, z_off: depth offset
ISL_GESTURES = {
    'A':      {'fs': [0.8, 0.0, 0.0, 0.0, 0.0], 'rot': 0.0,  'spd': 0.00, 'z': 0.00},
    'B':      {'fs': [0.0, 1.0, 1.0, 1.0, 1.0], 'rot': 0.0,  'spd': 0.08, 'z': 0.00},
    'C':      {'fs': [0.5, 0.5, 0.5, 0.5, 0.5], 'rot': 0.3,  'spd': 0.15, 'z': 0.05},
    'D':      {'fs': [0.4, 1.0, 0.0, 0.0, 0.0], 'rot':-0.1,  'spd': 0.00, 'z': 0.00},
    'E':      {'fs': [0.0, 0.2, 0.2, 0.2, 0.2], 'rot': 0.0,  'spd': 0.00, 'z': 0.06},
    'F':      {'fs': [0.4, 0.4, 1.0, 1.0, 1.0], 'rot': 0.1,  'spd': 0.12, 'z': 0.02},
    'G':      {'fs': [0.5, 1.0, 0.0, 0.0, 0.0], 'rot': 1.57, 'spd': 0.00, 'z': 0.00},
    'H':      {'fs': [0.0, 1.0, 1.0, 0.0, 0.0], 'rot': 1.57, 'spd': 0.00, 'z': 0.00},
    'I':      {'fs': [0.0, 0.0, 0.0, 0.0, 1.0], 'rot': 0.0,  'spd': 0.00, 'z': 0.00},
    'J':      {'fs': [0.0, 0.0, 0.0, 0.0, 1.0], 'rot':-0.35, 'spd': 0.00, 'z': 0.06},
    'K':      {'fs': [0.8, 1.0, 1.0, 0.0, 0.0], 'rot': 0.1,  'spd': 0.18, 'z': 0.00},
    'L':      {'fs': [1.0, 1.0, 0.0, 0.0, 0.0], 'rot': 0.0,  'spd': 0.45, 'z': 0.00},
    'M':      {'fs': [0.0, 0.3, 0.3, 0.3, 0.0], 'rot':-0.2,  'spd': 0.00, 'z': 0.09},
    'N':      {'fs': [0.0, 0.3, 0.3, 0.0, 0.0], 'rot':-0.1,  'spd': 0.00, 'z': 0.09},
    'O':      {'fs': [0.4, 0.4, 0.4, 0.4, 0.4], 'rot': 0.0,  'spd':-0.05, 'z': 0.10},
    'P':      {'fs': [0.7, 1.0, 1.0, 0.0, 0.0], 'rot': 3.14, 'spd': 0.10, 'z': 0.00},
    'Q':      {'fs': [0.8, 1.0, 0.0, 0.0, 0.0], 'rot': 3.14, 'spd': 0.00, 'z': 0.00},
    'R':      {'fs': [0.0, 1.0, 1.0, 0.0, 0.0], 'rot':-0.15, 'spd':-0.10, 'z': 0.02},
    'S':      {'fs': [0.3, 0.0, 0.0, 0.0, 0.0], 'rot': 0.0,  'spd': 0.00, 'z': 0.04},
    'T':      {'fs': [0.5, 0.3, 0.0, 0.0, 0.0], 'rot': 0.2,  'spd': 0.00, 'z': 0.04},
    'U':      {'fs': [0.0, 1.0, 1.0, 0.0, 0.0], 'rot': 0.0,  'spd': 0.02, 'z': 0.00},
    'V':      {'fs': [0.0, 1.0, 1.0, 0.0, 0.0], 'rot': 0.0,  'spd': 0.30, 'z': 0.00},
    'W':      {'fs': [0.0, 1.0, 1.0, 1.0, 0.0], 'rot': 0.0,  'spd': 0.20, 'z': 0.00},
    'X':      {'fs': [0.0, 0.6, 0.0, 0.0, 0.0], 'rot': 0.0,  'spd': 0.00, 'z': 0.07},
    'Y':      {'fs': [1.0, 0.0, 0.0, 0.0, 1.0], 'rot': 0.0,  'spd': 0.50, 'z': 0.00},
    'Z':      {'fs': [0.0, 1.0, 0.0, 0.0, 0.0], 'rot': 0.4,  'spd': 0.00, 'z': 0.03},
    'SPACE':  {'fs': [1.0, 1.0, 1.0, 1.0, 1.0], 'rot': 0.0,  'spd': 0.22, 'z': 0.00},
    'DEL':    {'fs': [0.0, 0.0, 0.0, 0.0, 0.0], 'rot': 0.5,  'spd': 0.00, 'z': 0.00},
}

# Finger base X positions (right hand, palm facing camera)
FINGER_X = [-0.15, -0.05, 0.02, 0.08, 0.13]  # thumb, index, middle, ring, pinky
FINGER_LEN = [0.0, 0.09, 0.10, 0.09, 0.07]    # lengths (thumb handled separately)
MCP_Y = -0.18


def config_to_landmarks(cfg, noise_std=0.012):
    """Convert a gesture config dict to a 63-dim normalized landmark vector."""
    fs   = cfg['fs']
    rot  = cfg['rot']
    spd  = cfg['spd']
    z_off = cfg['z']
    pts = []

    # ── Landmark 0: Wrist ──
    pts.append([0.0, 0.0, 0.0])

    # ── Landmarks 1-4: Thumb ──
    ts = fs[0]
    tx = FINGER_X[0]
    pts.append([tx,        -0.05,  0.010])   # 1 CMC
    pts.append([tx - 0.02, -0.12,  0.000])   # 2 MCP
    if ts > 0.5:
        pts.append([tx - 0.06, -0.22, -0.020])  # 3 IP  (extended)
        pts.append([tx - 0.09, -0.31, -0.030])  # 4 TIP (extended)
    else:
        curl = (1 - ts) * 0.08
        pts.append([tx - 0.02, -0.15 + curl,       0.040])  # 3 IP  (curled)
        pts.append([ 0.00,     -0.15 + curl * 1.5, 0.060])  # 4 TIP (curled)

    # ── Landmarks 5-20: Index → Pinky ──
    for fi in range(1, 5):   # fi: 1=index, 2=middle, 3=ring, 4=pinky
        finger_st = fs[fi]
        fx = FINGER_X[fi] + spd * (fi - 1) * 0.03
        length = FINGER_LEN[fi]

        # Slight sideways rotation effect
        fx_rot = fx + rot * 0.01 * (fi - 2)

        mcp = [fx_rot, MCP_Y, 0.0]
        pts.append(mcp)   # MCP

        if finger_st >= 0.7:   # Extended
            pts.append([fx_rot, MCP_Y - length * 0.30, -0.010])  # PIP
            pts.append([fx_rot, MCP_Y - length * 0.65, -0.020])  # DIP
            pts.append([fx_rot + spd * 0.01, MCP_Y - length, -0.030])  # TIP
        elif finger_st >= 0.3:  # Partially bent
            c = 1 - finger_st
            pts.append([fx_rot,            MCP_Y - length * 0.20, 0.010])  # PIP
            pts.append([fx_rot + c * 0.03, MCP_Y - length * 0.40, 0.030])  # DIP
            pts.append([fx_rot + c * 0.05, MCP_Y - length * 0.50, 0.050])  # TIP
        else:   # Closed / curled
            pts.append([fx_rot,       MCP_Y - length * 0.10, 0.020])  # PIP
            pts.append([fx_rot + 0.02, MCP_Y - length * 0.15, 0.040])  # DIP
            pts.append([fx_rot + 0.03, MCP_Y - length * 0.10, 0.060])  # TIP

    arr = np.array(pts, dtype=np.float32)   # (21, 3)
    arr[:, 2] += z_off                       # apply depth offset
    arr += np.random.normal(0, noise_std, arr.shape)  # add noise
    return arr.flatten()                     # (63,)


def augment_landmarks(arr_flat):
    """Apply random scaling and 2D rotation to landmarks for data augmentation."""
    arr = arr_flat.reshape((21, 3))
    
    # Random Scaling (hands can be closer or further from camera)
    scale = np.random.uniform(0.7, 1.3)
    arr = arr * scale
    
    # Random 2D Rotation (slight wrist tilts along Z-axis)
    theta = np.random.uniform(-0.35, 0.35)
    c, s = np.cos(theta), np.sin(theta)
    rot_matrix = np.array([
        [c, -s, 0],
        [s,  c, 0],
        [0,  0, 1]
    ])
    arr = np.dot(arr, rot_matrix.T)
    
    return arr.flatten()

def generate_dataset(samples_per_class=1200):
    """Generate synthetic ISL dataset with augmentation."""
    X, y = [], []
    labels = sorted(ISL_GESTURES.keys())

    for label in labels:
        cfg = ISL_GESTURES[label]
        for _ in range(samples_per_class):
            base_lm = config_to_landmarks(cfg, noise_std=0.015)
            aug_lm  = augment_landmarks(base_lm)
            X.append(aug_lm)
            y.append(label)

    return np.array(X), np.array(y), labels


def train():
    print("📦 Generating synthetic augmented ISL landmark dataset...")
    X, y, labels = generate_dataset(samples_per_class=1200)
    print(f"   Classes : {len(labels)}")
    print(f"   Samples : {len(X)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=42
    )

    print("🌲 Training Random Forest classifier...")
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        n_jobs=-1,
        random_state=42
    )
    clf.fit(X_train, y_train)

    acc = accuracy_score(y_test, clf.predict(X_test))
    print(f"✅ Validation accuracy: {acc:.2%}")
    print("\n" + classification_report(y_test, clf.predict(X_test), target_names=labels))

    os.makedirs(os.path.dirname(os.path.abspath(__file__)), exist_ok=True)
    model_path  = os.path.join(os.path.dirname(__file__), 'isl_model.pkl')
    labels_path = os.path.join(os.path.dirname(__file__), 'labels.pkl')

    with open(model_path,  'wb') as f: pickle.dump(clf,    f)
    with open(labels_path, 'wb') as f: pickle.dump(labels, f)

    print(f"\n💾 Model saved  → {model_path}")
    print(f"💾 Labels saved → {labels_path}")


if __name__ == '__main__':
    train()
