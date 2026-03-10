import sys
import json
import pickle
import numpy as np
import os

def load_keras_model():
    """Keras modelini yükle"""
    try:
        # Model yolunu ayarla
        model_path = os.path.join('..', 'models', 'checkpoints', 'best_model.keras')
        
        if not os.path.exists(model_path):
            print(f"Model file not found: {model_path}", file=sys.stderr)
            return None
        
        from keras.models import load_model
        model = load_model(model_path)
        print(f"Keras model loaded successfully from {model_path}", file=sys.stderr)
        return model
        
    except Exception as e:
        print(f"Error loading Keras model: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)
        return None

def load_preprocessors():
    """Preprocessor dosyalarını yükle"""
    preprocessors = {}
    
    # Backend klasöründen çalışıyorsa üst dizine çık
    if os.path.basename(os.getcwd()) == 'backend':
        base_path = os.path.join('..', 'models')
    else:
        base_path = 'models'
    
    files_to_load = {
        'scaler': 'scaler.pkl',
        'feature_columns': 'feature_columns.pkl',
        'onehot_encoder': 'onehot_encoder.pkl'
    }
    
    for name, filename in files_to_load.items():
        filepath = os.path.join(base_path, filename)
        abs_filepath = os.path.abspath(filepath)
        try:
            if os.path.exists(abs_filepath):
                with open(abs_filepath, 'rb') as f:
                    import pickle
                    preprocessors[name] = pickle.load(f)
                print(f"✓ Loaded {name} from {abs_filepath}", file=sys.stderr)
            else:
                print(f"✗ File not found: {abs_filepath}", file=sys.stderr)
        except Exception as e:
            print(f"✗ Error loading {filename}: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc(file=sys.stderr)
    
    # Target transform bilgisini yükle
    target_transform_path = os.path.join(base_path, 'target_transform.json')
    abs_transform_path = os.path.abspath(target_transform_path)
    try:
        if os.path.exists(abs_transform_path):
            with open(abs_transform_path, 'r') as f:
                preprocessors['target_transform'] = json.load(f)
            print(f"✓ Loaded target_transform.json", file=sys.stderr)
        else:
            print(f"⚠ Warning: target_transform.json not found at {abs_transform_path}", file=sys.stderr)
    except Exception as e:
        print(f"✗ Error loading target_transform.json: {e}", file=sys.stderr)
    
    return preprocessors

def preprocess_input(input_data, preprocessors):
    """Girdiyi model için hazırla"""
    try:
        # Eğitimdekiyle birebir aynı preprocessing
        # 1. Inputları dataframe olarak hazırla
        import pandas as pd
        df_input = pd.DataFrame([{ 
            'Age': input_data.get('age', 30),
            'Gender': input_data.get('gender', 'Female'),
            'Education Level': input_data.get('educationLevel', "Bachelor's"),
            'Job Title': input_data.get('jobTitle', 'software engineerineer'),
            'Years of Experience': input_data.get('yearsOfExperience', 5)
        }])
        
        print(f"Input data: {df_input.to_dict('records')[0]}", file=sys.stderr)

        # 2. Kategorik sütunlar
        cat_cols = ['Gender', 'Education Level', 'Job Title']
        num_cols = ['Age', 'Years of Experience']

        # 3. OneHotEncoder ile encode et
        ohe = preprocessors.get('onehot_encoder', None)
        if ohe is None:
            raise Exception('OneHotEncoder bulunamadı!')
        ohe_features = ohe.transform(df_input[cat_cols])
        ohe_feature_names = ohe.get_feature_names_out(cat_cols)
        df_ohe = pd.DataFrame(ohe_features, columns=ohe_feature_names)

        # 4. Özellikleri birleştir
        X_numeric = df_input[num_cols].values
        X_full = np.concatenate([X_numeric, ohe_features], axis=1)

        # 5. Feature sırasını ayarla
        feature_columns = preprocessors.get('feature_columns', None)
        if feature_columns is None:
            raise Exception('feature_columns bulunamadı!')
        # DataFrame olarak sıralama
        all_feature_names = num_cols + list(ohe_feature_names)
        df_full = pd.DataFrame(X_full, columns=all_feature_names)
        # Sıralamayı feature_columns'a göre yap
        df_full = df_full.reindex(columns=feature_columns, fill_value=0)
        X_final = df_full.values

        # 6. Scaler uygula
        scaler = preprocessors.get('scaler', None)
        if scaler is None:
            raise Exception('scaler bulunamadı!')
        X_scaled = scaler.transform(X_final)

        return X_scaled
    except Exception as e:
        print(f"Error in preprocessing: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)
        return None

def predict_with_keras(input_data):
    """Keras modeli ile tahmin yap"""
    try:
        # Modeli yükle
        model = load_keras_model()
        if model is None:
            print("Model yüklenemedi, None döndürülüyor", file=sys.stderr)
            return None
        
        # Preprocessor'ları yükle
        preprocessors = load_preprocessors()
        if not preprocessors:
            print("Preprocessor'lar yüklenemedi", file=sys.stderr)
            return None
        
        # Girdiyi hazırla
        features = preprocess_input(input_data, preprocessors)
        if features is None:
            print("Feature preprocessing başarısız", file=sys.stderr)
            return None
        
        print(f"Features shape: {features.shape}", file=sys.stderr)
        
        # Tahmin yap
        prediction = model.predict(features, verbose=0)
        
        # Tahmini düzelt (model çıktısına göre)
        if prediction.ndim > 1:
            prediction = prediction[0][0]
        else:
            prediction = prediction[0]
        
        print(f"Raw model prediction: {prediction}", file=sys.stderr)
        
        # Model çıktısı ZATEN gerçek maaş değeri (train.py'de inverse transform yapılmış)
        # Ekstra transform gerekmez
        salary = float(prediction)
        print(f"Final prediction (no additional transform needed): {salary}", file=sys.stderr)
        
        return {
            "prediction": salary,
            "modelUsed": "Deep Learning Model (Keras)",
            "confidence": 0.92
        }
        
    except Exception as e:
        print(f"Error in Keras prediction: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)
        return None

def simple_predict(input_data):
    """Basit tahmin fonksiyonu (fallback)"""
    try:
        age = input_data.get('age', 30)
        years_exp = input_data.get('yearsOfExperience', 5)
        education = input_data.get('educationLevel', 'Lisans')
        job_title = input_data.get('jobTitle', 'software engineer')
        gender = input_data.get('gender', 'Erkek')
        
        # Daha gerçekçi bir hesaplama
        base_salary = 50000
        
        # Deneyim çarpanı (logaritmik artış)
        exp_multiplier = 1 + (np.log1p(years_exp) * 0.3)
        
        # Yaş bonusu (30-45 arası peak)
        age_factor = 1.0
        if 30 <= age <= 45:
            age_factor = 1.2
        elif age > 45:
            age_factor = 1.1
        
        # Eğitim bonusu
        education_multiplier = {
            'Lise': 1.0,
            'Ön Lisans': 1.1,
            'Lisans': 1.3,
            'Yüksek Lisans': 1.5,
            'Doktora': 1.8
        }.get(education, 1.3)
        
        # İş ünvanı çarpanı
        job_multiplier = {
            'software engineer': 1.2,
            'product manager': 1.4,
            'data scientist': 1.5,
            'machine learning engineer': 1.6,
            'frontend developer': 1.15,
            'backend developer': 1.25,
            'full stack developer': 1.35,
            'devops engineer': 1.45,
            'data analyst': 1.3,
            'business analyst': 1.25,
            'team lead': 1.6,
            'cto': 2.0
        }.get(job_title.lower(), 1.2)
        
        # Hesapla
        predicted = base_salary * exp_multiplier * age_factor * education_multiplier * job_multiplier
        
        return {
            "prediction": float(predicted),
            "modelUsed": "Advanced Fallback Model",
            "confidence": 0.85
        }
        
    except Exception as e:
        print(f"Error in simple prediction: {e}", file=sys.stderr)
        # En basit fallback
        return {
            "prediction": 75000.0,
            "modelUsed": "Basic Fallback",
            "confidence": 0.5
        }

if __name__ == "__main__":
    try:
        # Girdiyi al
        if len(sys.argv) > 1:
            input_str = sys.argv[1]
            input_data = json.loads(input_str)
        else:
            input_data = {}
        
        print(f"Received input: {input_data}", file=sys.stderr)
        
        # Önce Keras modelini dene
        result = predict_with_keras(input_data)
        
        # Keras çalışmazsa advanced fallback kullan
        if not result:
            print("Using advanced fallback model", file=sys.stderr)
            result = simple_predict(input_data)
        
        # Hata payını hesapla
        prediction = result["prediction"]
        confidence = result.get("confidence", 0.8)
        
        error_margin = prediction * (1 - confidence)  # Güven arttıkça hata payı azalır
        
        final_result = {
            "prediction": round(prediction),
            "range": {
                "lower": round(prediction - error_margin),
                "upper": round(prediction + error_margin),
                "errorMargin": round(error_margin)
            },
            "confidence": confidence,
            "message": f"Tahmini Maaş: ${round(prediction):,} (± ${round(error_margin):,})",
            "modelType": result["modelUsed"]
        }
        
        # Sonucu JSON olarak yazdır
        print(json.dumps(final_result))
        
    except Exception as e:
        print(f"Main error: {e}", file=sys.stderr)
        # Son çare: en basit fallback
        fallback_result = {
            "prediction": 75000,
            "range": {
                "lower": 67500,
                "upper": 82500,
                "errorMargin": 7500
            },
            "confidence": 0.5,
            "message": "Tahmini Maaş: $75,000 (± $7,500) [Emergency Fallback]",
            "modelType": "Emergency Fallback"
        }
        print(json.dumps(fallback_result))