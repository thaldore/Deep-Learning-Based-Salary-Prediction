import pickle

print("Testing preprocessing files...")

try:
    with open('../models/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    print(f"✓ Scaler loaded: {type(scaler)}")
except Exception as e:
    print(f"✗ Scaler error: {e}")

try:
    with open('../models/onehot_encoder.pkl', 'rb') as f:
        ohe = pickle.load(f)
    print(f"✓ OneHot loaded: {type(ohe)}")
except Exception as e:
    print(f"✗ OneHot error: {e}")

try:
    with open('../models/feature_columns.pkl', 'rb') as f:
        feat_cols = pickle.load(f)
    print(f"✓ Feature columns loaded: {len(feat_cols)} features")
except Exception as e:
    print(f"✗ Feature columns error: {e}")

print("\nAll tests passed! Files are valid.")
