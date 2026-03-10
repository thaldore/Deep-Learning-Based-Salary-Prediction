"""
Model Eğitim Scripti
Bu script DNN modelini eğitir, metrikleri takip eder ve grafikleri oluşturur.
"""

import json

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
import pandas as pd
import csv
from datetime import datetime
import tensorflow as tf
from keras.callbacks import Callback

# Kendi modüllerimizi import et
import sys
import sys
import os
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from model import build_dnn_model, get_callbacks


class TurkishEpochLogger(Callback):
    """Her epoch'taki metrikleri Türkçe ve anlaşılır formatta gösteren callback"""
    
    def __init__(self, csv_path='results/metrics/epoch_history.csv'):
        super().__init__()
        self.csv_path = csv_path
        self.csv_file = None
        self.csv_writer = None
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        
    def on_train_begin(self, logs=None):
        # CSV dosyasını aç ve başlıkları yaz
        self.csv_file = open(self.csv_path, 'w', newline='', encoding='utf-8')
        fieldnames = ['Epoch', 'Train_Loss', 'Train_MAE', 'Train_RMSE', 'Val_Loss', 'Val_MAE', 'Val_RMSE', 'Learning_Rate']
        self.csv_writer = csv.DictWriter(self.csv_file, fieldnames=fieldnames)
        self.csv_writer.writeheader()
        print("\n" + "="*60)
        print("📊 EĞİTİM METRİKLERİ (Her Epoch)")
        print("="*60)
    
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        epoch_num = epoch + 1
        train_loss = logs.get('loss', 0)
        train_mae = logs.get('mae', 0)
        train_rmse = logs.get('root_mean_squared_error', 0)
        val_loss = logs.get('val_loss', 0)
        val_mae = logs.get('val_mae', 0)
        val_rmse = logs.get('val_root_mean_squared_error', 0)
        lr = logs.get('lr', 0.001)
        # CSV'ye yaz
        self.csv_writer.writerow({
            'Epoch': epoch_num,
            'Train_Loss': f"{train_loss:.4f}",
            'Train_MAE': f"{train_mae:.4f}",
            'Train_RMSE': f"{train_rmse:.4f}",
            'Val_Loss': f"{val_loss:.4f}",
            'Val_MAE': f"{val_mae:.4f}",
            'Val_RMSE': f"{val_rmse:.4f}",
            'Learning_Rate': f"{lr:.6f}"
        })
        self.csv_file.flush()
        # Her epoch için metrikleri etiketli şekilde yazdır
        print(f"Epoch {epoch_num}: ", end='')
        print(f"TrLoss: {train_loss:.3f} | TrMAE: {train_mae:.3f} | TrRMSE: {train_rmse:.3f} | "
              f"VaLoss: {val_loss:.3f} | VaMAE: {val_mae:.3f} | VaRMSE: {val_rmse:.3f} | LR: {lr:.6f}")
    
    def on_train_end(self, logs=None):
        print("-"*100)
        print("✅ Eğitim tamamlandı! Metrikler kaydedildi: results/metrics/epoch_history.csv")
        print("="*100)
        if self.csv_file:
            self.csv_file.close()


class TrainingVisualizer:
    """Eğitim sürecini görselleştiren sınıf"""
    
    def __init__(self, save_dir='results/plots'):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        # Grafik stili
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
    
    def plot_training_history(self, history):
        """
        Eğitim geçmişini görselleştirir
        
        Args:
            history: Model.fit() tarafından döndürülen history objesi
        """
        print("\n📊 Eğitim grafikleri oluşturuluyor...")
        
        # Figure oluştur
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Model Eğitim Süreci - Deep Neural Network', fontsize=16, fontweight='bold')
        
        # 1. Loss (MSE) grafiği
        ax1 = axes[0, 0]
        ax1.plot(history.history['loss'], label='Training Loss (MSE)', linewidth=2, marker='o', markersize=3)
        ax1.plot(history.history['val_loss'], label='Validation Loss (MSE)', linewidth=2, marker='s', markersize=3)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss (MSE)', fontsize=12)
        ax1.set_title('Model Loss - Mean Squared Error', fontsize=13, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # 2. MAE grafiği
        ax2 = axes[0, 1]
        ax2.plot(history.history['mae'], label='Training MAE', linewidth=2, marker='o', markersize=3)
        ax2.plot(history.history['val_mae'], label='Validation MAE', linewidth=2, marker='s', markersize=3)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('MAE ($)', fontsize=12)
        ax2.set_title('Mean Absolute Error (Ortalama Mutlak Hata)', fontsize=13, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        # 3. RMSE grafiği
        ax3 = axes[1, 0]
        ax3.plot(history.history['root_mean_squared_error'], label='Training RMSE', linewidth=2, marker='o', markersize=3)
        ax3.plot(history.history['val_root_mean_squared_error'], label='Validation RMSE', linewidth=2, marker='s', markersize=3)
        ax3.set_xlabel('Epoch', fontsize=12)
        ax3.set_ylabel('RMSE ($)', fontsize=12)
        ax3.set_title('Root Mean Squared Error (Kök Ortalama Kare Hata)', fontsize=13, fontweight='bold')
        ax3.legend(fontsize=10)
        ax3.grid(True, alpha=0.3)
        
        # 4. Learning Rate grafiği (varsa)
        ax4 = axes[1, 1]
        if 'lr' in history.history:
            ax4.plot(history.history['lr'], label='Learning Rate', linewidth=2, marker='o', markersize=3, color='orange')
            ax4.set_xlabel('Epoch', fontsize=12)
            ax4.set_ylabel('Learning Rate', fontsize=12)
            ax4.set_title('Learning Rate Değişimi', fontsize=13, fontweight='bold')
            ax4.set_yscale('log')
            ax4.legend(fontsize=10)
            ax4.grid(True, alpha=0.3)
        else:
            # Learning rate yoksa, Validation vs Training karşılaştırması
            epochs = range(1, len(history.history['loss']) + 1)
            train_loss = history.history['loss']
            val_loss = history.history['val_loss']
            
            ax4.plot(epochs, train_loss, label='Training', linewidth=2)
            ax4.plot(epochs, val_loss, label='Validation', linewidth=2)
            ax4.fill_between(epochs, train_loss, val_loss, alpha=0.3)
            ax4.set_xlabel('Epoch', fontsize=12)
            ax4.set_ylabel('Loss Farkı', fontsize=12)
            ax4.set_title('Training vs Validation Loss Karşılaştırması', fontsize=13, fontweight='bold')
            ax4.legend(fontsize=10)
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Kaydet
        save_path = os.path.join(self.save_dir, 'training_history.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"   ✓ Grafik kaydedildi: {save_path}")
        plt.close()
    
    def plot_epoch_metrics(self, history):
        """Her epoch için detaylı metrik grafiği"""
        print("\n📈 Epoch bazlı metrik grafikleri oluşturuluyor...")
        
        epochs = range(1, len(history.history['loss']) + 1)
        
        # Metrics DataFrame oluştur
        metrics_data = {
            'Epoch': list(epochs),
            'Train Loss': history.history['loss'],
            'Val Loss': history.history['val_loss'],
            'Train MAE': history.history['mae'],
            'Val MAE': history.history['val_mae'],
            'Train RMSE': history.history['root_mean_squared_error'],
            'Val RMSE': history.history['val_root_mean_squared_error']
        }
        
        # Her 5 epoch'ta bir detay yazdır
        print("\n📊 Epoch Detayları (Her 5 Epoch):")
        print("-" * 100)
        print(f"{'Epoch':<8} {'Train Loss':<15} {'Val Loss':<15} {'Train MAE':<15} {'Val MAE':<15} {'Train RMSE':<15} {'Val RMSE':<15}")
        print("-" * 100)
        
        for i, epoch in enumerate(epochs):
            if i % 5 == 0 or i == len(epochs) - 1:
                print(f"{epoch:<8} "
                      f"{metrics_data['Train Loss'][i]:<15.2f} "
                      f"{metrics_data['Val Loss'][i]:<15.2f} "
                      f"{metrics_data['Train MAE'][i]:<15.2f} "
                      f"{metrics_data['Val MAE'][i]:<15.2f} "
                      f"{metrics_data['Train RMSE'][i]:<15.2f} "
                      f"{metrics_data['Val RMSE'][i]:<15.2f}")
        
        print("-" * 100)
        
        # Hata oranı grafiği
        fig, ax = plt.subplots(figsize=(14, 6))
        
        x = np.arange(len(epochs))
        width = 0.35
        
        ax.bar(x - width/2, metrics_data['Train MAE'], width, label='Training MAE', alpha=0.8)
        ax.bar(x + width/2, metrics_data['Val MAE'], width, label='Validation MAE', alpha=0.8)
        
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Mean Absolute Error ($)', fontsize=12)
        ax.set_title('Epoch Bazlı Hata Oranları (MAE)', fontsize=14, fontweight='bold')
        ax.set_xticks(x[::max(1, len(epochs)//20)])
        ax.set_xticklabels(epochs[::max(1, len(epochs)//20)])
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, 'epoch_mae_comparison.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"   ✓ Grafik kaydedildi: {save_path}")
        plt.close()
    
    def plot_predictions_vs_actual(self, y_true, y_pred, dataset_name='Validation'):
        """Gerçek vs Tahmin edilen değerler grafiği"""
        print(f"\n🎯 {dataset_name} seti için tahmin grafiği oluşturuluyor...")
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # 1. Scatter plot
        ax1 = axes[0]
        ax1.scatter(y_true, y_pred, alpha=0.5, s=30)
        
        # Perfect prediction line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Mükemmel Tahmin')
        
        ax1.set_xlabel('Gerçek Maaş ($)', fontsize=12)
        ax1.set_ylabel('Tahmin Edilen Maaş ($)', fontsize=12)
        ax1.set_title(f'{dataset_name} - Gerçek vs Tahmin', fontsize=13, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # 2. Hata dağılımı (Residuals)
        ax2 = axes[1]
        residuals = y_true - y_pred
        ax2.hist(residuals, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        ax2.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Sıfır Hata')
        ax2.set_xlabel('Hata (Gerçek - Tahmin) ($)', fontsize=12)
        ax2.set_ylabel('Frekans', fontsize=12)
        ax2.set_title('Hata Dağılımı (Residuals)', fontsize=13, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, f'{dataset_name.lower()}_predictions.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"   ✓ Grafik kaydedildi: {save_path}")
        plt.close()


def calculate_metrics(y_true, y_pred):
    """
    Detaylı metrikler hesaplar
    
    Args:
        y_true: Gerçek değerler
        y_pred: Tahmin edilen değerler
        
    Returns:
        dict: Metrik sonuçları
    """
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    
    # MAPE (Mean Absolute Percentage Error)
    # Sıfır değerlerden kaçınmak için epsilon ekliyoruz
    epsilon = 1e-10
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + epsilon))) * 100
    
    return {
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'R2': r2,
        'MAPE': mape
    }


def print_metrics(metrics, dataset_name='Dataset'):
    """Metrikleri güzel bir formatta yazdır"""
    print(f"\n{'='*60}")
    print(f"📊 {dataset_name} METRİKLERİ")
    print(f"{'='*60}")
    print(f"\n{'Metrik':<30} {'Değer':<20} {'Açıklama'}")
    print("-" * 80)
    
    metric_descriptions = {
        'MAE': 'Ortalama Mutlak Hata - Ortalama hata miktarı ($)',
        'MSE': 'Ortalama Kare Hata - Büyük hataları cezalandırır',
        'RMSE': 'Kök Ort. Kare Hata - MSE\'nin karekökü ($)',
        'R2': 'Belirlilik Katsayısı - Model başarısı (0-1)',
        'MAPE': 'Ort. Mutlak Yüzde Hata - Yüzdesel hata (%)'
    }
    
    for metric, value in metrics.items():
        if metric == 'R2':
            print(f"{metric:<30} {value:<20.4f} {metric_descriptions[metric]}")
        elif metric == 'MAPE':
            print(f"{metric:<30} {value:<20.2f} {metric_descriptions[metric]}")
        else:
            print(f"{metric:<30} ${value:<19,.2f} {metric_descriptions[metric]}")
    
    print("-" * 80)
    
    # Yorumlama
    print("\n💡 Metrik Yorumları:")
    print(f"   • MAE ${metrics['MAE']:,.2f}: Tahminler ortalama ${metrics['MAE']:,.2f} sapıyor")
    print(f"   • RMSE ${metrics['RMSE']:,.2f}: Büyük hataları da dikkate alarak ortalama ${metrics['RMSE']:,.2f} hata")
    print(f"   • R² {metrics['R2']:.4f}: Model varyansın %{metrics['R2']*100:.2f}'ini açıklıyor", end='')
    
    if metrics['R2'] > 0.9:
        print(" (Mükemmel! 🌟)")
    elif metrics['R2'] > 0.8:
        print(" (Çok İyi! ✅)")
    elif metrics['R2'] > 0.7:
        print(" (İyi 👍)")
    elif metrics['R2'] > 0.6:
        print(" (Orta 😐)")
    else:
        print(" (Geliştirilmeli 📈)")
    
    print(f"   • MAPE %{metrics['MAPE']:.2f}: Tahminler ortalama %{metrics['MAPE']:.2f} yüzde hatalı")


def save_metrics_to_file(metrics, save_dir='results/metrics', filename='training_metrics.json'):
    """Metrikleri JSON dosyasına kaydet"""
    os.makedirs(save_dir, exist_ok=True)
    filepath = os.path.join(save_dir, filename)
    
    # Timestamp ekle
    metrics['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)
    
    print(f"\n💾 Metrikler kaydedildi: {filepath}")


def main():
    """Ana eğitim fonksiyonu"""
    
    print("\n" + "="*60)
    print("🚀 MODEL EĞİTİMİ BAŞLIYOR")
    print("="*60)
    
    # GPU kontrolü
    print("\n🔧 Sistem Bilgileri:")
    print(f"   TensorFlow version: {tf.__version__}")
    print(f"   GPU kullanılabilir mi: {len(tf.config.list_physical_devices('GPU')) > 0}")
    if len(tf.config.list_physical_devices('GPU')) > 0:
        print(f"   GPU: {tf.config.list_physical_devices('GPU')}")
    
    # 1. Veriyi yükle
    print("\n📂 Eğitim ve validation verileri yükleniyor...")
    X_train = np.load('data/processed/X_train.npy')
    y_train = np.load('data/processed/y_train.npy')
    X_val = np.load('data/processed/X_val.npy')
    y_val = np.load('data/processed/y_val.npy')
    
    print(f"   ✓ Train: {X_train.shape[0]} örnek, {X_train.shape[1]} özellik")
    print(f"   ✓ Validation: {X_val.shape[0]} örnek, {X_val.shape[1]} özellik")
    
    # 2. Hiperparametreleri oku
    with open('src/model_hyperparams.json', 'r') as f:
        hyperparams = json.load(f)
    input_dim = X_train.shape[1]
    model = build_dnn_model(
        input_dim=input_dim,
        learning_rate=hyperparams.get('learning_rate', 0.001)
    )

    # Model mimarisi özetini daha açıklayıcı yazdır
    print("\nModel Mimarisi:")
    print("-" * 60)
    # Katman ve nöron sayısı
    hidden_layers = hyperparams.get('hidden_layers', [512, 256, 128, 64])
    print(f"Toplam Katman Sayısı: {len(hidden_layers)} (Gizli Katmanlar)")
    print("Katmanlardaki Nöron Sayıları: " + ", ".join(str(n) for n in hidden_layers))
    print("-" * 60)
    model.summary()

    # 3. Callback'leri hazırla
    callbacks = get_callbacks(
        checkpoint_path='models/checkpoints/best_model.keras',
        patience_early_stop=hyperparams.get('early_stopping_patience', 20),
        patience_reduce_lr=hyperparams.get('reduce_lr_patience', 10)
    )

    # Türkçe epoch logger ekle
    turkish_logger = TurkishEpochLogger(csv_path='results/metrics/epoch_history.csv')
    callbacks.append(turkish_logger)

    # 4. Model eğitimi
    print("\n" + "="*60)
    print("🎓 MODEL EĞİTİMİ BAŞLADI")
    print("="*60)

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=hyperparams.get('epochs', 150),
        batch_size=hyperparams.get('batch_size', 64),
        callbacks=callbacks,
        verbose=0  # TurkishEpochLogger kullanıyoruz
    )
    
    print("\n" + "="*60)
    print("✅ MODEL EĞİTİMİ TAMAMLANDI!")
    print("="*60)
    
    # 5. Eğitim sonuçlarını görselleştir
    visualizer = TrainingVisualizer()
    visualizer.plot_training_history(history)
    visualizer.plot_epoch_metrics(history)
    
    # 6. Validation setinde tahmin yap ve değerlendir
    print("\n🔮 Validation seti üzerinde tahmin yapılıyor...")
    y_val_pred = model.predict(X_val, verbose=0).flatten()
    
    # Metrikleri hesapla
    val_metrics = calculate_metrics(y_val, y_val_pred)
    print_metrics(val_metrics, 'Validation Seti')
    
    # Tahmin grafiklerini çiz
    visualizer.plot_predictions_vs_actual(y_val, y_val_pred, 'Validation')
    
    # 7. Training setinde de değerlendir
    print("\n🔮 Training seti üzerinde tahmin yapılıyor...")
    y_train_pred = model.predict(X_train, verbose=0).flatten()
    train_metrics = calculate_metrics(y_train, y_train_pred)
    print_metrics(train_metrics, 'Training Seti')
    
    visualizer.plot_predictions_vs_actual(y_train, y_train_pred, 'Training')
    
    # 8. Final modeli kaydet
    print("\n💾 Final model kaydediliyor...")
    final_model_path = 'models/salary_prediction_model.keras'
    model.save(final_model_path)
    print(f"✅ Model kaydedildi: {final_model_path}")
    
    # 9. Metrikleri kaydet
    all_metrics = {
        'training': train_metrics,
        'validation': val_metrics,
        'total_epochs': len(history.history['loss']),
        'input_features': int(input_dim)
    }
    save_metrics_to_file(all_metrics)
    
    # 10. Özet
    print("\n" + "="*60)
    print("🎉 EĞİTİM SÜRECİ BAŞARIYLA TAMAMLANDI!")
    print("="*60)
    print(f"\n📁 Oluşturulan Dosyalar:")
    print(f"   • Model: models/salary_prediction_model.keras")
    print(f"   • En İyi Model (Checkpoint): models/checkpoints/best_model.keras")
    print(f"   • Grafikler: results/plots/")
    print(f"   • Metrikler: results/metrics/training_metrics.json")
    print(f"\n🎯 Sonraki Adım:")
    print(f"   python src/evaluate.py komutu ile test setini değerlendirin!")
    

if __name__ == "__main__":
    main()
