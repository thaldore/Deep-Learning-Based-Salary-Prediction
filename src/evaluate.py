
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from datetime import datetime


"""
Simplified evaluator:
- Suppresses TensorFlow info logs
- Prints clear, descriptive test metrics
- Prints 10 diverse test scenarios (full input fields + prediction + error)
Only these outputs are shown.
"""


def format_currency(v):
    return f"${v:,.0f}"


def describe_metric(name, value):
    if name in ('MAE', 'RMSE'):
        return f"{name}: {format_currency(value)}"
    if name == 'R2':
        return f"{name}: {value:.4f}"
    if name == 'MAPE':
        return f"{name}: %{value:.2f}"
    return f"{name}: {value}"


def main():
    # load model and preprocessors
    from keras.models import load_model
    model = load_model('models/checkpoints/best_model.keras')
    scaler = joblib.load('models/scaler.pkl')
    label_encoders = joblib.load('models/label_encoders.pkl')
    feature_columns = joblib.load('models/feature_columns.pkl')

    # load test set
    X_test = np.load('data/test/X_test.npy')
    y_test = np.load('data/test/y_test.npy')
    y_pred = model.predict(X_test, verbose=0).flatten()

    # metrics
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / (y_test + 1e-10))) * 100


    # Print header with timestamp
    print(f"Test Değerlendirmesi - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    print("\n-- Test Seti Metrikleri (Açıklamalı) --")
    print(f"Test örnek sayısı: {len(y_test)}")
    print()

    print(f"MAE  : {format_currency(mae)}")
    print("  Açıklama: Ortalama mutlak hata. Tahminler ortalama bu kadar $ uzaklıkta.")
    print(f"  Örnek: MAE = {format_currency(mae)} → ortalama olarak modelin tahmini bu kadar sapıyor.")

    print(f"MSE  : {format_currency(mse)}")
    print("  Açıklama: Ortalama kare hata. Büyük hatalar MSE'yi artırır.")

    print(f"RMSE : {format_currency(rmse)}")
    print("  Açıklama: Kök ortalama kare hata. Büyük yanlış tahminler RMSE'yi artırır.")
    print("  Yorum: Eğer RMSE çok daha yüksekse, bazı örneklerde büyük sapmalar var demektir.")

    print(f"R2   : {r2:.4f}")
    print("  Açıklama: Belirlilik katsayısı. 1 = mükemmel, 0 = sabit ortalama kadar iyi.")
    print(f"  Yorum: R2 = {r2:.4f} → model verideki varyansın %{r2*100:.1f}'ini açıklıyor.")

    print(f"MAPE : %{mape:.2f}")
    print("  Açıklama: Ortalama mutlak yüzde hata. Tahminin göreli doğruluğunu verir.")
    print("  Yorum: Örneğin MAPE = 15% ise tahminler ortalama %15 hata yapıyor demektir.")

    print("\nKısa öneriler:")
    print(" • MAE küçükse günlük hata kabul edilebilir düzeydedir.")
    print(" • RMSE büyükse uç (outlier) örnekleri gözden geçirin veya kaydı temizleyin.")
    print(" • R2 ile birlikte MAE/RMSE'e bakarak model performansını değerlendirin.")
    print("\n" + "=" * 60)

    # --- TEST METRICS JSON GÜNCELLEME ---
    test_metrics = {
        "MAE": float(mae),
        "MSE": float(mse),
        "RMSE": float(rmse),
        "R2": float(r2),
        "MAPE": float(mape),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "test"
    }
    os.makedirs("results/metrics", exist_ok=True)
    with open("results/metrics/test_metrics.json", "w", encoding="utf-8") as f:
        import json
        json.dump(test_metrics, f, ensure_ascii=False, indent=4)
    print("\n💾 Test metrikleri güncellendi: results/metrics/test_metrics.json")




    # Test setinden rastgele 10 örnek seçip, orijinal (decode) özelliklerle göster (splits/test.csv'den)
    print("\n-- Test Setinden 10 Gerçek Senaryo (Orijinal Özellikler + Tahmin) --")
    import random
    test_df = pd.read_csv('data/splits/test.csv')
    n_samples = min(10, len(test_df))
    indices = random.sample(range(len(test_df)), n_samples)
    for i, idx in enumerate(indices, 1):
        row = test_df.iloc[idx]
        age = row['Age']
        gender = row['Gender']
        education = row['Education Level']
        job = row['Job Title']
        exp = row['Years of Experience']
        true = row['Salary']
        pred = y_pred[idx]
        hata = abs(pred - true) / (true + 1e-10) * 100
        print(f"\nSenaryo {i}")
        print(f"Yaş: {age}")
        print(f"Cinsiyet: {gender}")
        print(f"Eğitim: {education}")
        print(f"İş İsmi: {job}")
        print(f"Deneyim Yılı: {exp}")
        print(f"Tahmin Edilen Maaş: {format_currency(pred)}")
        print(f"Gerçek Maaş: {format_currency(true)}")
        print(f"Hata Oranı: %{hata:.2f}")

    # --- Test setinin tamamı için detaylı tahmin ve CSV çıktısı ---
    detailed = []
    for i, row in test_df.iterrows():
        true = row['Salary']
        pred = y_pred[i]
        abs_err = abs(pred - true)
        pct_err = abs_err / (true + 1e-10) * 100
        detailed.append({
            'Örnek_No': i+1,
            'Gerçek_Maaş_($)': true,
            'Tahmin_Edilen_Maaş_($)': pred,
            'Mutlak_Hata_($)': abs_err,
            'Hata_Yüzdesi_(%)': pct_err
        })
    pd.DataFrame(detailed).to_csv('results/metrics/test_predictions_detailed.csv', index=False)
    print(f"Detaylı test tahminleri kaydedildi: results/metrics/test_predictions_detailed.csv")


if __name__ == '__main__':
    main()

