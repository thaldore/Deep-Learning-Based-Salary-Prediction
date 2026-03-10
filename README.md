<p align="center">
  <img src="eternal-coders-green-transparent.png" alt="Project Logo" width="200"/>
</p>

<h1 align="center">Deep Learning-Based Salary Prediction</h1>

<p align="center">
  <strong>A Deep Neural Network (DNN) system for predicting employee salaries based on demographic and professional features</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/TensorFlow-2.10-orange?logo=tensorflow&logoColor=white" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=white" alt="React"/>
  <img src="https://img.shields.io/badge/Node.js-Express-339933?logo=node.js&logoColor=white" alt="Node.js"/>
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License"/>
</p>

---

<!-- ENGLISH VERSION -->

## 🇬🇧 English

### Overview

This project presents a full-stack deep learning application designed to predict employee salaries using a Deep Neural Network (DNN). The system ingests structured tabular data comprising demographic attributes (age, gender) and professional characteristics (education level, job title, years of experience), applies rigorous preprocessing and feature engineering, and outputs a continuous salary estimate. The end-to-end pipeline is complemented by a React-based interactive web interface and a Node.js API backend that serves real-time predictions.

### Problem Statement

Salary prediction is a regression task of practical significance in human resources analytics, workforce planning, and compensation benchmarking. Traditional statistical models often fall short in capturing the nonlinear interactions between categorical and numerical features that influence compensation. This project addresses that gap by leveraging the representational capacity of deep neural networks to model complex feature interactions and deliver accurate salary estimates.

### Architecture

The system follows a modular architecture comprising three principal layers:

```
Deep Learning-Based Salary Prediction/
├── src/                    # ML pipeline (preprocessing, model definition, training, evaluation)
│   ├── data_preprocessing.py       # Data cleaning, encoding, scaling, train/val/test split
│   ├── data_augmentation.py        # Synthetic data generation for training enrichment
│   ├── model.py                    # DNN architecture definition (Keras Sequential API)
│   ├── train.py                    # Training loop with callbacks, logging, visualization
│   ├── evaluate.py                 # Test set evaluation and metric reporting
│   ├── feature_importance_shap.py  # SHAP-based feature importance analysis
│   └── model_hyperparams.json      # Centralized hyperparameter configuration
├── scripts/                # Utility scripts for data cleaning and artifact generation
├── data/
│   ├── raw/                # Original dataset (Salary_Data_Final.csv)
│   ├── archive/            # Historical dataset versions
│   ├── processed/          # Scaled numpy arrays (X_train, X_val, y_train, y_val)
│   ├── splits/             # Human-readable CSV splits (train, validation, test)
│   └── test/               # Test set arrays (X_test, y_test)
├── models/
│   ├── salary_prediction_model.keras   # Final trained model
│   ├── checkpoints/                    # Best model checkpoint (EarlyStopping)
│   ├── scaler.pkl                      # StandardScaler serialized object
│   ├── onehot_encoder.pkl              # OneHotEncoder serialized object
│   └── feature_columns.pkl            # Feature column names
├── results/
│   ├── metrics/            # Training and test metrics (JSON, CSV)
│   └── plots/              # Visualization outputs (loss curves, SHAP plots)
├── backend/                # Node.js + Express REST API
│   ├── server.js           # API endpoints (/api/predict, /api/model-info, /api/test-scenarios)
│   └── python_predict.py   # Python bridge for Keras model inference
├── frontend/               # React + Vite single-page application
│   ├── src/
│   │   ├── components/     # UI components (ModelInfo, TestScenario, PredictionResult)
│   │   ├── App.jsx         # Main application with routing and theme management
│   │   └── App.css         # Application styling
│   └── vite.config.js      # Vite build configuration
└── requirements.txt        # Python dependencies
```

### Model Architecture

The core predictive model is a **Deep Neural Network (DNN)** built with the Keras Sequential API. Key design decisions include:

| Component | Specification |
|---|---|
| **Architecture** | Sequential DNN with 7 hidden layers |
| **Hidden Layer Sizes** | 32 → 64 → 128 → 256 → 512 → 1024 → 2048 |
| **Activation** | ReLU (hidden), Linear (output) |
| **Regularization** | L2 weight decay (λ = 0.0005) + Dropout (0.2) |
| **Normalization** | BatchNormalization after each dense layer |
| **Optimizer** | Adam (lr = 0.0005) |
| **Loss Function** | Mean Squared Error (MSE) |
| **Callbacks** | EarlyStopping (patience=20), ReduceLROnPlateau, ModelCheckpoint |
| **Input Features** | 148 (after OneHot encoding) |
| **Training Epochs** | 137 (with early stopping from 150 max) |

### Data Pipeline

1. **Raw Data**: Structured CSV with columns `Age`, `Gender`, `Education Level`, `Job Title`, `Years of Experience`, `Salary`. The original dataset is available on Kaggle: [Salary Dataset (50k+ Records)](https://www.kaggle.com/datasets/tolgacinar/salary-dataset-50k-records/data)
2. **Cleaning**: Missing value removal, duplicate elimination, IQR-based outlier filtering on `Salary`, `Age`, and `Years of Experience`
3. **Encoding**: OneHot encoding for categorical features (`Gender`, `Education Level`, `Job Title`)
4. **Scaling**: StandardScaler normalization of all input features
5. **Splitting**: Configurable train/validation/test split (default: 80/10/10)
6. **Augmentation**: Optional synthetic data generation preserving statistical distributions

### Performance Metrics

| Metric | Training | Validation | Test |
|---|---|---|---|
| **MAE** | $6,931 | $7,091 | $7,036 |
| **RMSE** | $9,587 | $9,729 | $9,722 |
| **R²** | 0.9526 | 0.9515 | 0.9511 |
| **MAPE** | 8.11% | 8.22% | 8.29% |

The model explains approximately **95.1%** of the variance in salary data, with an average prediction error of **$7,036** and a mean absolute percentage error of **8.29%** on the held-out test set. The close alignment between training, validation, and test metrics indicates that the model generalizes well without significant overfitting.

### Explainability

Feature importance is computed using **SHAP (SHapley Additive exPlanations)** values, providing interpretable contributions for each input feature to the model's predictions. Grouped SHAP analysis aggregates one-hot encoded subfeatures back to their original categorical variable level for intuitive visualization.

### Tech Stack

| Layer | Technology |
|---|---|
| **Deep Learning Framework** | TensorFlow 2.10, Keras |
| **Data Processing** | Pandas, NumPy, scikit-learn |
| **Visualization** | Matplotlib, Seaborn |
| **Explainability** | SHAP |
| **Backend API** | Node.js, Express.js |
| **Frontend** | React 18, Vite, Framer Motion |
| **Serialization** | Pickle, Joblib |

### Installation & Usage

#### Prerequisites
- Python 3.10+
- Node.js 18+
- npm

#### 1. Clone the Repository
```bash
git clone https://github.com/thaldore/Deep-Learning-Based-Salary-Prediction.git
cd Deep-Learning-Based-Salary-Prediction
```

#### 2. Install Python Dependencies
```bash
pip install -r requirements.txt
```

#### 3. Run the ML Pipeline
```bash
# Step 1: Preprocess data
python src/data_preprocessing.py

# Step 2: Train the model
python src/train.py

# Step 3: Evaluate on test set
python src/evaluate.py

# Step 4 (Optional): SHAP analysis
python src/feature_importance_shap.py
```

#### 4. Start the Backend Server
```bash
cd backend
npm install
npm start
```

#### 5. Start the Frontend
```bash
cd frontend
npm install
npm run dev
```

The application will be available at `http://localhost:5173` with the API running on `http://localhost:5000`.

---

<!-- TURKISH VERSION -->

## 🇹🇷 Türkçe

### Genel Bakış

Bu proje, Derin Sinir Ağı (DNN) kullanarak çalışan maaşlarını tahmin eden tam yığın (full-stack) bir derin öğrenme uygulamasını sunmaktadır. Sistem, demografik nitelikler (yaş, cinsiyet) ve mesleki özellikler (eğitim düzeyi, iş unvanı, deneyim yılı) içeren yapılandırılmış tabular verileri girdi olarak almakta, kapsamlı ön işleme ve özellik mühendisliği uygulamakta ve sürekli bir maaş tahmini çıktısı üretmektedir. Uçtan uca makine öğrenmesi hattı, gerçek zamanlı tahminler sunan bir Node.js API arka ucu ve React tabanlı etkileşimli bir web arayüzü ile desteklenmektedir.

### Problem Tanımı

Maaş tahmini, insan kaynakları analitiği, iş gücü planlaması ve ücret karşılaştırması alanlarında pratik öneme sahip bir regresyon problemidir. Geleneksel istatistiksel modeller, ücretlendirmeyi etkileyen kategorik ve sayısal özellikler arasındaki doğrusal olmayan etkileşimleri yakalamada genellikle yetersiz kalmaktadır. Bu proje, derin sinir ağlarının temsil kapasitesinden yararlanarak karmaşık özellik etkileşimlerini modellemekte ve doğru maaş tahminleri sunmaktadır.

### Mimari

Sistem, üç temel katmandan oluşan modüler bir mimari izlemektedir:

```
Deep Learning-Based Salary Prediction/
├── src/                    # ML hattı (ön işleme, model tanımı, eğitim, değerlendirme)
│   ├── data_preprocessing.py       # Veri temizleme, kodlama, ölçekleme, veri bölme
│   ├── data_augmentation.py        # Eğitim zenginleştirme için sentetik veri üretimi
│   ├── model.py                    # DNN mimarisi tanımı (Keras Sequential API)
│   ├── train.py                    # Callback, loglama ve görselleştirme ile eğitim döngüsü
│   ├── evaluate.py                 # Test seti değerlendirmesi ve metrik raporlaması
│   ├── feature_importance_shap.py  # SHAP tabanlı özellik önem analizi
│   └── model_hyperparams.json      # Merkezi hiperparametre yapılandırması
├── scripts/                # Veri temizleme ve artifact üretimi için yardımcı betikler
├── data/
│   ├── raw/                # Orijinal veri seti (Salary_Data_Final.csv)
│   ├── archive/            # Geçmiş veri seti versiyonları
│   ├── processed/          # Ölçeklenmiş numpy dizileri (X_train, X_val, y_train, y_val)
│   ├── splits/             # İnsan tarafından okunabilir CSV bölmeleri (train, validation, test)
│   └── test/               # Test seti dizileri (X_test, y_test)
├── models/
│   ├── salary_prediction_model.keras   # Eğitilmiş nihai model
│   ├── checkpoints/                    # En iyi model kontrol noktası (EarlyStopping)
│   ├── scaler.pkl                      # StandardScaler serileştirilmiş nesnesi
│   ├── onehot_encoder.pkl              # OneHotEncoder serileştirilmiş nesnesi
│   └── feature_columns.pkl            # Özellik sütun adları
├── results/
│   ├── metrics/            # Eğitim ve test metrikleri (JSON, CSV)
│   └── plots/              # Görselleştirme çıktıları (kayıp eğrileri, SHAP grafikleri)
├── backend/                # Node.js + Express REST API
│   ├── server.js           # API uç noktaları (/api/predict, /api/model-info, /api/test-scenarios)
│   └── python_predict.py   # Keras model çıkarımı için Python köprüsü
├── frontend/               # React + Vite tek sayfa uygulaması
│   ├── src/
│   │   ├── components/     # Arayüz bileşenleri (ModelInfo, TestScenario, PredictionResult)
│   │   ├── App.jsx         # Yönlendirme ve tema yönetimi ile ana uygulama
│   │   └── App.css         # Uygulama stil dosyası
│   └── vite.config.js      # Vite derleme yapılandırması
└── requirements.txt        # Python bağımlılıkları
```

### Model Mimarisi

Çekirdek tahmin modeli, Keras Sequential API ile oluşturulmuş bir **Derin Sinir Ağıdır (DNN)**. Temel tasarım kararları şunlardır:

| Bileşen | Tanım |
|---|---|
| **Mimari** | 7 gizli katmanlı sıralı DNN |
| **Gizli Katman Boyutları** | 32 → 64 → 128 → 256 → 512 → 1024 → 2048 |
| **Aktivasyon** | ReLU (gizli), Lineer (çıkış) |
| **Düzenlileştirme** | L2 ağırlık azalması (λ = 0.0005) + Dropout (0.2) |
| **Normalizasyon** | Her yoğun katmandan sonra BatchNormalization |
| **Eniyileyici** | Adam (öğrenme oranı = 0.0005) |
| **Kayıp Fonksiyonu** | Ortalama Kare Hata (MSE) |
| **Geri Çağırmalar** | EarlyStopping (sabır=20), ReduceLROnPlateau, ModelCheckpoint |
| **Girdi Özellik Sayısı** | 148 (OneHot kodlama sonrası) |
| **Eğitim Dönem Sayısı** | 137 (150 maksimumdan erken durdurma ile) |

### Veri Hattı

1. **Ham Veri**: `Age`, `Gender`, `Education Level`, `Job Title`, `Years of Experience`, `Salary` sütunlarına sahip yapılandırılmış CSV. Orijinal veri setine Kaggle üzerinden erişilebilir: [Salary Dataset (50k+ Records)](https://www.kaggle.com/datasets/tolgacinar/salary-dataset-50k-records/data)
2. **Temizleme**: Eksik değer kaldırma, tekrar eden kayıt eleme, `Salary`, `Age` ve `Years of Experience` üzerinde IQR tabanlı aykırı değer filtreleme
3. **Kodlama**: Kategorik özellikler için OneHot kodlama (`Gender`, `Education Level`, `Job Title`)
4. **Ölçekleme**: Tüm girdi özelliklerinin StandardScaler ile normalizasyonu
5. **Bölme**: Yapılandırılabilir eğitim/doğrulama/test bölmesi (varsayılan: 80/10/10)
6. **Veri Çoğaltma**: İstatistiksel dağılımları koruyan isteğe bağlı sentetik veri üretimi

### Performans Metrikleri

| Metrik | Eğitim | Doğrulama | Test |
|---|---|---|---|
| **MAE** | $6,931 | $7,091 | $7,036 |
| **RMSE** | $9,587 | $9,729 | $9,722 |
| **R²** | 0.9526 | 0.9515 | 0.9511 |
| **MAPE** | %8.11 | %8.22 | %8.29 |

Model, maaş verisindeki varyansın yaklaşık **%95.1**'ini açıklamakta olup, ayrılmış test setinde ortalama tahmin hatası **$7,036** ve ortalama mutlak yüzde hatası **%8.29** düzeyindedir. Eğitim, doğrulama ve test metrikleri arasındaki yakın uyum, modelin aşırı öğrenme (overfitting) yapmadan iyi genelleme yaptığını göstermektedir.

### Açıklanabilirlik

Özellik önem dereceleri, **SHAP (SHapley Additive exPlanations)** değerleri kullanılarak hesaplanmakta ve her girdi özelliğinin model tahminlerine yorumlanabilir katkılarını sağlamaktadır. Gruplanmış SHAP analizi, one-hot kodlanmış alt özellikleri sezgisel görselleştirme için orijinal kategorik değişken düzeyine geri toplamaktadır.

### Teknoloji Yığını

| Katman | Teknoloji |
|---|---|
| **Derin Öğrenme Çatısı** | TensorFlow 2.10, Keras |
| **Veri İşleme** | Pandas, NumPy, scikit-learn |
| **Görselleştirme** | Matplotlib, Seaborn |
| **Açıklanabilirlik** | SHAP |
| **Arka Uç API** | Node.js, Express.js |
| **Ön Yüz** | React 18, Vite, Framer Motion |
| **Serileştirme** | Pickle, Joblib |

### Kurulum ve Kullanım

#### Ön Koşullar
- Python 3.10+
- Node.js 18+
- npm

#### 1. Depoyu Klonlayın
```bash
git clone https://github.com/thaldore/Deep-Learning-Based-Salary-Prediction.git
cd Deep-Learning-Based-Salary-Prediction
```

#### 2. Python Bağımlılıklarını Yükleyin
```bash
pip install -r requirements.txt
```

#### 3. ML Hattını Çalıştırın
```bash
# Adım 1: Veri ön işleme
python src/data_preprocessing.py

# Adım 2: Modeli eğitin
python src/train.py

# Adım 3: Test setinde değerlendirme
python src/evaluate.py

# Adım 4 (İsteğe bağlı): SHAP analizi
python src/feature_importance_shap.py
```

#### 4. Arka Uç Sunucusunu Başlatın
```bash
cd backend
npm install
npm start
```

#### 5. Ön Yüzü Başlatın
```bash
cd frontend
npm install
npm run dev
```

Uygulama `http://localhost:5173` adresinde, API ise `http://localhost:5000` adresinde çalışır durumda olacaktır.

---

## 📄 License / Lisans

This project is licensed under the MIT License. / Bu proje MIT Lisansı altında lisanslanmıştır.

## 👤 Author / Yazar

**[@thaldore](https://github.com/thaldore)**
