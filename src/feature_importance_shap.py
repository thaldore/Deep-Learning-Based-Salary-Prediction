"""
SHAP Feature Importance Analizi
Kullanıcı dostu ve yüzde katkı bar grafiği ile.
"""

import os
# suppress TF info logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)

import numpy as np
import shap
import matplotlib.pyplot as plt
import joblib
import tensorflow as tf


# Temel özellikler
base_features = [
	'Age',
	'Gender',
	'Education Level',
	'Job Title',
	'Years of Experience'
]

# Model ve veri yükle
model = tf.keras.models.load_model('models/checkpoints/best_model.keras')
feature_columns = joblib.load('models/feature_columns.pkl')
X_val = np.load('data/processed/X_val.npy')

# Klasör oluştur
os.makedirs('results/plots', exist_ok=True)

# SHAP değerlerini hesapla - tutarlı alt küme kullan
N = min(7500, X_val.shape[0])
X_subset = X_val[:N]
try:
	explainer = shap.Explainer(model, X_subset)
	shap_values = explainer(X_subset)
except Exception:
	# fallback: build explainer on full X_val (may be slower)
	explainer = shap.Explainer(model, X_val)
	shap_values = explainer(X_subset)


# --- SADECE TEMEL ÖZELLİKLERİ FİLTRELE ---

# --- SADECE TEMEL ÖZELLİKLERİ GRUPLA ---
shap_vals = shap_values.values
if shap_vals.ndim == 3:
	shap_vals = shap_vals[:, 0, :]

# Her ana başlık için ilgili feature'ların indekslerini bul
group_indices = {
	'Age': [i for i, f in enumerate(feature_columns) if f == 'Age'],
	'Gender': [i for i, f in enumerate(feature_columns) if f.startswith('Gender')],
	'Education Level': [i for i, f in enumerate(feature_columns) if f.startswith("Education Level")],
	'Job Title': [i for i, f in enumerate(feature_columns) if f.startswith("Job Title")],
	'Years of Experience': [i for i, f in enumerate(feature_columns) if f == 'Years of Experience']
}

# Her grup için SHAP değerlerinin toplamının ortalamasını al
mean_abs_shap_grouped = []
for key in base_features:
	idxs = group_indices[key]
	if idxs:
		vals = np.abs(shap_vals[:, idxs]).sum(axis=1)  # her örnek için o grubun toplamı
		mean_abs_shap_grouped.append(vals.mean())
	else:
		mean_abs_shap_grouped.append(0)
mean_abs_shap_grouped = np.array(mean_abs_shap_grouped)
percent_contrib = 100 * mean_abs_shap_grouped / mean_abs_shap_grouped.sum()

# Kullanıcı dostu yüzde katkı bar grafiği (sadece ana başlıklar)
sorted_idx = np.argsort(percent_contrib)[::-1]
sorted_features = np.array(base_features)[sorted_idx]
sorted_percent = percent_contrib[sorted_idx]

plt.figure(figsize=(8,5))
bars = plt.barh(sorted_features, sorted_percent, color='skyblue')
plt.xlabel('Özellik Katkısı (%)')
plt.title('Özelliklerin Maaş Tahminine Yüzdesel Katkısı (SHAP)')
plt.gca().invert_yaxis()
for i, v in enumerate(sorted_percent):
	plt.text(min(v + 0.5, 99.5), i, f"%{v:.1f}", va='center')
plt.xlim(0, 100)
plt.tight_layout()
plt.savefig('results/plots/feature_importance_percent_bar.png')
plt.close()

# Sadeleştirilmiş SHAP summary plot (her ana başlık için toplam SHAP)
try:
	# Her ana başlık için toplam SHAP değerlerinden yeni bir matris oluştur
	grouped_shap_matrix = np.zeros((shap_vals.shape[0], len(base_features)))
	for j, key in enumerate(base_features):
		idxs = group_indices[key]
		if idxs:
			grouped_shap_matrix[:, j] = shap_vals[:, idxs].sum(axis=1)
	shap.summary_plot(grouped_shap_matrix, features=None, feature_names=base_features, show=False)
	plt.savefig('results/plots/feature_importance_shap.png')
	plt.close()
except Exception as e:
	print(f"SHAP summary plot başarısız: {e}")

print("SHAP feature importance grafikleri kaydedildi: results/plots/")
