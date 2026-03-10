def get_callbacks(checkpoint_path='models/checkpoints/best_model.keras', patience_early_stop=20, patience_reduce_lr=10):
    """
    Model eğitimi için gerekli callback'leri döndürür.
    Args:
        checkpoint_path (str): En iyi modelin kaydedileceği dosya yolu
        patience_early_stop (int): EarlyStopping için sabır
        patience_reduce_lr (int): ReduceLROnPlateau için sabır
    Returns:
        list: Keras callback listesi
    """
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=patience_early_stop,
        restore_best_weights=True,
        verbose=1,
        mode='min'
    )
    checkpoint = ModelCheckpoint(
        filepath=checkpoint_path,
        monitor='val_loss',
        save_best_only=True,
        verbose=1,
        mode='min',
        save_weights_only=False
    )
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=patience_reduce_lr,
        min_lr=1e-7,
        verbose=1,
        mode='min'
    )
    return [early_stopping, checkpoint, reduce_lr]

"""
Deep Neural Network (DNN) Model Tanımı
Bu modül maaş tahmini için derin öğrenme mimarisini içerir.
"""

import tensorflow as tf
from keras import layers, models, regularizers
from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from keras import optimizers



def build_dnn_model(input_dim, learning_rate=0.001, hyperparams_path='src/model_hyperparams.json'):
    """
    Deep Neural Network (DNN) modelini oluşturur
    
    Katman boyutları ve dropout oranı model_hyperparams.json'dan okunur.
    Regularization (L2) ve Dropout, overfitting'i azaltmak ve genelleme başarısını artırmak için kullanılır.
    
    Args:
        input_dim: Giriş özellik sayısı
        learning_rate: Öğrenme oranı
        hyperparams_path: Hiperparametre json dosya yolu
    Returns:
        keras.Model: Derlenmiş DNN modeli
    """
    import json
    # Hiperparametreleri oku
    with open(hyperparams_path, 'r') as f:
        hyperparams = json.load(f)
    hidden_layers = hyperparams.get('hidden_layers', [512, 256, 128, 64])
    dropout = hyperparams.get('dropout', 0.3)
    l2_reg = hyperparams.get('l2_reg', 0.0005)

    print("\n" + "="*60)
    print("🧠 DEEP NEURAL NETWORK (DNN) MODELİ OLUŞTURULUYOR")
    print("="*60)
    print(f"Katmanlar: {hidden_layers} | Dropout: {dropout} | L2: {l2_reg}")

    # Sequential model oluştur
    model = models.Sequential()
    model.add(layers.Input(shape=(input_dim,)))
    for i, units in enumerate(hidden_layers):
        model.add(layers.Dense(units, activation='relu', kernel_regularizer=regularizers.l2(l2_reg)))
        model.add(layers.BatchNormalization())
        # İlk iki katmanda daha yüksek dropout, sonrakilerde azaltılmış
        if i < 2:
            model.add(layers.Dropout(dropout))
        else:
            model.add(layers.Dropout(max(0.2, dropout/2)))
    model.add(layers.Dense(1, activation='linear'))

    # Optimizer
    optimizer = optimizers.Adam(learning_rate=learning_rate)

    # Model derleme
    model.compile(
        optimizer=optimizer,
        loss='mean_squared_error',  # MSE - Regresyon için standart
        metrics=[
            'mae',  # Mean Absolute Error
            'mse',  # Mean Squared Error
            'RootMeanSquaredError'  # RMSE
        ]
    )

    print("\n✅ Model oluşturuldu!")
    print(f"\n📊 Model Mimarisi:")
    print("-" * 60)
    model.summary()
    return model


def load_trained_model(model_path):
    """
    Eğitilmiş modeli yükler
    
    Args:
        model_path: Model dosya yolu
        
    Returns:
        keras.Model: Yüklenmiş model
    """
    print(f"📂 Model yükleniyor: {model_path}")
    from keras.models import load_model
    model = load_model(model_path)
    print("✅ Model başarıyla yüklendi!")
    return model


if __name__ == "__main__":
    # Test için model oluştur
    print("🔬 Model testi başlıyor...\n")
    
    # Örnek input dimension (9 özellik varsayalım)
    test_input_dim = 9
    
    # Model oluştur
    test_model = build_dnn_model(input_dim=test_input_dim)
    
    # Callback'leri oluştur
    # test_callbacks = get_callbacks()  # Kaldırıldı: get_callbacks fonksiyonu tanımlı değil
    
    print("\n✅ Model testi tamamlandı!")
    print("   Model başarıyla oluşturuldu ve kullanıma hazır.")
