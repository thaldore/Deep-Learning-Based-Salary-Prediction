import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import os

# Yollar
RAW_CSV = 'data/raw/Salary_Data_Final.csv'  # Eğitimde kullanılan ham veri
MODEL_DIR = 'models'

print("Veri yükleniyor...")
df = pd.read_csv(RAW_CSV)

# Kategorik ve sayısal sütunlar (orijinal veri formatı)
cat_cols = ['Gender', 'Education Level', 'Job Title']
num_cols = ['Age', 'Years of Experience']

# OneHotEncoder (scikit-learn sürümüne göre parametre)
print("OneHotEncoder oluşturuluyor...")
try:
    ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
except TypeError:
    ohe = OneHotEncoder(sparse=False, handle_unknown='ignore')

# Fit işlemi
ohe.fit(df[cat_cols])
ohe_features = ohe.transform(df[cat_cols])

# Özellikleri birleştir
X_numeric = df[num_cols].values
X_full = np.concatenate([X_numeric, ohe_features], axis=1)

# StandardScaler
print("StandardScaler oluşturuluyor...")
scaler = StandardScaler()
scaler.fit(X_full)

# Özellik isimleri (modelin beklediği sıra ve uzunlukta olmalı)
ohe_feature_names = ohe.get_feature_names_out(cat_cols)
feature_columns = num_cols + list(ohe_feature_names)

# Kaydetme işlemleri (pickle ile, binary mode)
print("Dosyalar kaydediliyor...")
os.makedirs(MODEL_DIR, exist_ok=True)

import pickle

with open(os.path.join(MODEL_DIR, "scaler.pkl"), 'wb') as f:
    pickle.dump(scaler, f)

with open(os.path.join(MODEL_DIR, "onehot_encoder.pkl"), 'wb') as f:
    pickle.dump(ohe, f)

with open(os.path.join(MODEL_DIR, "feature_columns.pkl"), 'wb') as f:
    pickle.dump(feature_columns, f)

print("\nTüm preprocessing objeleri başarıyla kaydedildi:")
print(f"- {os.path.join(MODEL_DIR, 'scaler.pkl')}")
print(f"- {os.path.join(MODEL_DIR, 'onehot_encoder.pkl')}")
print(f"- {os.path.join(MODEL_DIR, 'feature_columns.pkl')}")
print(f"\nToplam özellik sayısı: {len(feature_columns)}")
print(f"Numerik özellikler: {num_cols}")
print(f"OneHot özellik sayısı: {len(ohe_feature_names)}")

