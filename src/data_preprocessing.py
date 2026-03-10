
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os

def main():
    print("\n" + "="*60)
    print("🚀 VERİ ÖN İŞLEME SÜRECİ BAŞLIYOR (Salary_Data_Final.csv)")
    print("="*60)


    # 0. Hiperparametreleri oku
    import json
    with open('src/model_hyperparams.json', 'r') as f:
        hyperparams = json.load(f)
    train_size = hyperparams.get('train_size', None)
    test_size = hyperparams.get('test_size', 0.2)
    val_size = hyperparams.get('val_size', 0.2)
    encoding_type = hyperparams.get('encoding_type', 'onehot')
    scaler_type = hyperparams.get('scaler_type', 'standard')

    # Split oranlarının toplamı 1 mi kontrol et
    if train_size is not None:
        total = float(train_size) + float(val_size) + float(test_size)
        if not np.isclose(total, 1.0):
            raise ValueError(f"train_size + val_size + test_size = {total} (Toplam 1 olmalı!)")

    # 1. Veriyi yükle
    input_csv = 'data/raw/Salary_Data_final.csv'
    df = pd.read_csv(input_csv)
    # Yeni veri dosyasını data/raw klasörüne kopyala
    os.makedirs('data/raw', exist_ok=True)
    import shutil
    src_path = input_csv
    dst_path = os.path.join('data', 'raw', os.path.basename(input_csv))
    if os.path.abspath(src_path) != os.path.abspath(dst_path):
        shutil.copy(src_path, dst_path)


    # 2. Eksik ve duplicate kayıtları temizle
    df = df.dropna()
    df = df.drop_duplicates()

    # 2.5 Outlier temizliği (Salary, Age, Years of Experience)
    def remove_outliers_iqr(df, column):
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        return df[(df[column] >= lower) & (df[column] <= upper)]

    for col in ['Salary', 'Age', 'Years of Experience']:
        if col in df.columns:
            df = remove_outliers_iqr(df, col)


    # 3. Encoding (seçilebilir)
    from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
    categorical_cols = ['Gender', 'Education Level', 'Job Title']
    label_encoders = {}
    onehot_encoder = None
    df_encoded = df.copy()
    if encoding_type == 'onehot':
        try:
            onehot_encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        except TypeError:
            onehot_encoder = OneHotEncoder(sparse=False, handle_unknown='ignore')
        onehot_encoded = onehot_encoder.fit_transform(df_encoded[categorical_cols])
        onehot_feature_names = onehot_encoder.get_feature_names_out(categorical_cols)
        df_onehot = pd.DataFrame(onehot_encoded, columns=onehot_feature_names, index=df_encoded.index)
        df_encoded = pd.concat([df_encoded.drop(columns=categorical_cols), df_onehot], axis=1)
    else:
        for col in categorical_cols:
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df_encoded[col])
            label_encoders[col] = le

    # LabelEncoder'ları da kaydet (ileride gerekirse)
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le


    # 4. Özellik ve hedef ayır (hem encode edilmiş hem orijinal için)
    X = df_encoded.drop('Salary', axis=1).values
    y = df_encoded['Salary'].values
    feature_names = list(df_encoded.drop('Salary', axis=1).columns)

    # 5. Özellikleri ölçekle (seçilebilir)
    if scaler_type == 'minmax':
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
    else:
        scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # 6. Split (hem encode edilmiş hem orijinal için)
    # Orijinal dataframe'i de aynı şekilde böl
    if train_size is not None:
        # Encode edilmiş
        X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
        val_ratio = val_size / (train_size + val_size)
        X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=val_ratio, random_state=42)
        # Orijinal
        df_temp, df_test = train_test_split(df, test_size=test_size, random_state=42)
        df_train, df_val = train_test_split(df_temp, test_size=val_ratio, random_state=42)
    else:
        X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=test_size, random_state=42)
        val_relative = val_size / (1 - test_size)
        X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=1-val_relative, random_state=42)
        # Orijinal
        df_train, df_temp = train_test_split(df, test_size=test_size, random_state=42)
        df_val, df_test = train_test_split(df_temp, test_size=1-val_relative, random_state=42)

    # 7. Numpy olarak kaydet
    print("\n💾 Test seti kaydediliyor...")
    os.makedirs('data/test', exist_ok=True)
    np.save('data/test/X_test.npy', X_test)
    np.save('data/test/y_test.npy', y_test)
    print("✅ Test seti kaydedildi: data/test/")

    print("\n💾 Train ve validation setleri kaydediliyor...")
    os.makedirs('data/processed', exist_ok=True)
    np.save('data/processed/X_train.npy', X_train)
    np.save('data/processed/y_train.npy', y_train)
    np.save('data/processed/X_val.npy', X_val)
    np.save('data/processed/y_val.npy', y_val)
    print("✅ Train ve validation setleri kaydedildi: data/processed/")

    # 7.5. Orijinal csv splitlerini ENCODE EDİLMEMİŞ şekilde kaydet
    print("\n💾 Orijinal (encode edilmemiş) train/val/test csv dosyaları kaydediliyor...")
    splits_dir = os.path.join('data', 'splits')
    os.makedirs(splits_dir, exist_ok=True)
    # Kategorik sütunları tekrar orijinal string haline döndür
    categorical_cols = ['Gender', 'Education Level', 'Job Title']
    for df_split in [df_train, df_val, df_test]:
        for col in categorical_cols:
            if col in label_encoders:
                try:
                    df_split[col] = label_encoders[col].inverse_transform(df_split[col].astype(int))
                except Exception:
                    pass
    df_train.to_csv(os.path.join(splits_dir, 'train.csv'), index=False)
    df_val.to_csv(os.path.join(splits_dir, 'validation.csv'), index=False)
    df_test.to_csv(os.path.join(splits_dir, 'test.csv'), index=False)
    print(f"✅ CSV splitler kaydedildi: {splits_dir}/train.csv, validation.csv, test.csv (encode edilmemiş)")


    # 8. Preprocessing objelerini kaydet (pickle ile, uyumluluk için)
    import pickle
    os.makedirs('models', exist_ok=True)
    
    with open('models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    with open('models/onehot_encoder.pkl', 'wb') as f:
        pickle.dump(onehot_encoder, f)
    
    with open('models/feature_columns.pkl', 'wb') as f:
        pickle.dump(list(df_encoded.drop('Salary', axis=1).columns), f)
    
    print("✅ Preprocessing dosyaları kaydedildi (pickle format)")

    print("\n" + "="*60)
    print("✅ VERİ ÖN İŞLEME TAMAMLANDI!")
    print("="*60)
    print(f"\n📊 Özet:")
    print(f"   • Toplam özellik sayısı: {X.shape[1]}")
    print(f"   • Train örnekleri: {X_train.shape[0]}")
    print(f"   • Validation örnekleri: {X_val.shape[0]}")
    print(f"   • Test örnekleri: {X_test.shape[0]}")
    print(f"   • Hedef değişken: Salary")
    print(f"\n🎯 Şimdi 'train.py' scriptini çalıştırarak modeli eğitebilirsiniz!")

if __name__ == "__main__":
    main()
