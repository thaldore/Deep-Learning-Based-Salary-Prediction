
import { useState, useEffect } from 'react';
import { motion } from 'framer-motion';
import {
  FaLayerGroup,
  FaChartLine,
  FaDatabase,
  FaCogs,
  FaShieldAlt,
  FaLightbulb,
  FaRobot,
  FaMicrochip
} from 'react-icons/fa';
import DeepLearningLogo from '../assets/deep-learning.png';
import './ModelInfo.css';


// Public klasöründen metrikleri oku (her zaman güncel veri için cache-busting parametresi ekle)
const fetchMetrics = async () => {
  try {
    const now = Date.now();
    const [test, train] = await Promise.all([
      fetch(`/test_metrics.json?cb=${now}`).then(r => r.json()),
      fetch(`/training_metrics.json?cb=${now}`).then(r => r.json())
    ]);
    return {
      test,
      validation: train.validation,
      training: train.training,
      epochs: train.total_epochs,
      features: train.input_features
    };
  } catch (e) {
    return null;
  }
};


const ModelInfo = () => {
  const [metrics, setMetrics] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetchMetrics().then((data) => {
      setMetrics(data);
      setLoading(false);
    });
  }, []);


  const features = [
    { icon: <FaLayerGroup />, label: 'Katman Sayısı', value: '7', color: '#3b82f6' },
    { icon: <FaChartLine />, label: 'Test R²', value: metrics?.test?.R2 ? metrics.test.R2.toFixed(3) : '-', color: '#10b981' },
    { icon: <FaDatabase />, label: 'Eğitim Verisi', value: '41,424 train / 5,179 val / 5,179 test', color: '#8b5cf6' },
    { icon: <FaCogs />, label: 'Optimizasyon', value: 'Adam Optimizer', color: '#f59e0b' },
    { icon: <FaShieldAlt />, label: 'Test MAPE', value: metrics?.test?.MAPE ? `%${metrics.test.MAPE.toFixed(2)}` : '-', color: '#ef4444' },
    { icon: <FaLightbulb />, label: 'Toplam Özellik', value: metrics?.features || '-', color: '#06b6d4' },
  ];

  const modelFeatures = [
    '7 katmanlı derin sinir ağı',
    'ReLU aktivasyon fonksiyonları',
    'Batch normalization katmanları',
    'Dropout ile aşırı öğrenme önleme',
    'Early stopping optimizasyonu',
    'TensorFlow/Keras backend',
  ];


  if (loading) {
    return (
      <motion.div 
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        className="loading-container"
      >
        <div className="spinner"></div>
        <p className="loading-text">Model metrikleri yükleniyor...</p>
      </motion.div>
    );
  }

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      transition={{ duration: 0.5 }}
      className="model-info-page"
    >
      <div className="page-header">
        <motion.div
          initial={{ scale: 0 }}
          animate={{ scale: 1 }}
          transition={{ duration: 0.5, type: "spring" }}
          className="model-icon-large"
        >
          <img src={DeepLearningLogo} alt="Deep Learning Logo" width={64} height={64} style={{ filter: 'invert(1)' }} />
        </motion.div>
        <h1 className="page-title gradient-text">
          Derin Öğrenme Maaş Tahmin Modeli
        </h1>
        <p className="page-subtitle">
          Gelişmiş sinir ağları ile doğru maaş tahminleri yapan yapay zeka modeli
        </p>
      </div>

      <div className="features-grid">
        {features.map((feature, index) => (
          <motion.div
            key={index}
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5, delay: index * 0.1 }}
            className="feature-card"
            style={{ '--feature-color': feature.color }}
          >
            <div className="feature-icon" style={{ backgroundColor: `${feature.color}20` }}>
              <div style={{ color: feature.color }}>{feature.icon}</div>
            </div>
            <div className="feature-content">
              <h3 className="feature-label">{feature.label}</h3>
              <p className="feature-value">{feature.value}</p>
            </div>
          </motion.div>
        ))}
      </div>

      <div className="content-grid">
        <motion.div
          initial={{ opacity: 0, x: -20 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.5, delay: 0.2 }}
          className="content-card"
        >
          <div className="card-header">
            <FaRobot className="card-icon" />
            <h2 className="card-title">Model Özellikleri</h2>
          </div>
          <ul className="feature-list">
            {modelFeatures.map((feature, index) => (
              <motion.li
                key={index}
                initial={{ opacity: 0, x: -10 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ duration: 0.3, delay: index * 0.1 }}
                className="feature-list-item"
              >
                <span className="feature-marker"></span>
                <span>{feature}</span>
              </motion.li>
            ))}
          </ul>
        </motion.div>

        <motion.div
          initial={{ opacity: 0, x: 20 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.5, delay: 0.3 }}
          className="content-card"
        >
          <div className="card-header">
            <FaMicrochip className="card-icon" />
            <h2 className="card-title">Performans Metrikleri</h2>
          </div>
          <div className="metrics-container">
            <div className="metric">
              <div className="metric-header">
                <span className="metric-label">Test MAE</span>
                <span className="metric-value">{metrics?.test?.MAE ? `$${metrics.test.MAE.toLocaleString(undefined, {maximumFractionDigits:0})}` : '-'}</span>
              </div>
              <div className="progress-bar">
                <motion.div 
                  initial={{ width: 0 }}
                  animate={{ width: metrics?.test?.MAE ? '70%' : '0%' }}
                  transition={{ duration: 1, delay: 0.2 }}
                  className="progress-fill"
                  style={{ width: metrics?.test?.MAE ? '70%' : '0%' }}
                />
              </div>
            </div>
            <div className="metric">
              <div className="metric-header">
                <span className="metric-label">Test RMSE</span>
                <span className="metric-value">{metrics?.test?.RMSE ? `$${metrics.test.RMSE.toLocaleString(undefined, {maximumFractionDigits:0})}` : '-'}</span>
              </div>
              <div className="progress-bar">
                <motion.div 
                  initial={{ width: 0 }}
                  animate={{ width: metrics?.test?.RMSE ? '65%' : '0%' }}
                  transition={{ duration: 1, delay: 0.3 }}
                  className="progress-fill"
                  style={{ width: metrics?.test?.RMSE ? '65%' : '0%' }}
                />
              </div>
            </div>
            <div className="metric">
              <div className="metric-header">
                <span className="metric-label">Test R²</span>
                <span className="metric-value">{metrics?.test?.R2 ? metrics.test.R2.toFixed(3) : '-'}</span>
              </div>
              <div className="progress-bar">
                <motion.div 
                  initial={{ width: 0 }}
                  animate={{ width: metrics?.test?.R2 ? `${Math.round((metrics.test.R2)*100)}%` : '0%' }}
                  transition={{ duration: 1, delay: 0.4 }}
                  className="progress-fill"
                  style={{ width: metrics?.test?.R2 ? `${Math.round((metrics.test.R2)*100)}%` : '0%' }}
                />
              </div>
            </div>
            <div className="metric">
              <div className="metric-header">
                <span className="metric-label">Test MAPE</span>
                <span className="metric-value">{metrics?.test?.MAPE ? `%${metrics.test.MAPE.toFixed(2)}` : '-'}</span>
              </div>
              <div className="progress-bar">
                <motion.div 
                  initial={{ width: 0 }}
                  animate={{ width: metrics?.test?.MAPE ? '60%' : '0%' }}
                  transition={{ duration: 1, delay: 0.5 }}
                  className="progress-fill"
                  style={{ width: metrics?.test?.MAPE ? '60%' : '0%' }}
                />
              </div>
            </div>
            <div className="metric">
              <div className="metric-header">
                <span className="metric-label">Validation MAE</span>
                <span className="metric-value">{metrics?.validation?.MAE ? `$${metrics.validation.MAE.toLocaleString(undefined, {maximumFractionDigits:0})}` : '-'}</span>
              </div>
              <div className="progress-bar">
                <motion.div 
                  initial={{ width: 0 }}
                  animate={{ width: metrics?.validation?.MAE ? '68%' : '0%' }}
                  transition={{ duration: 1, delay: 0.6 }}
                  className="progress-fill"
                  style={{ width: metrics?.validation?.MAE ? '68%' : '0%' }}
                />
              </div>
            </div>
            <div className="metric">
              <div className="metric-header">
                <span className="metric-label">Eğitim MAE</span>
                <span className="metric-value">{metrics?.training?.MAE ? `$${metrics.training.MAE.toLocaleString(undefined, {maximumFractionDigits:0})}` : '-'}</span>
              </div>
              <div className="progress-bar">
                <motion.div 
                  initial={{ width: 0 }}
                  animate={{ width: metrics?.training?.MAE ? '65%' : '0%' }}
                  transition={{ duration: 1, delay: 0.7 }}
                  className="progress-fill"
                  style={{ width: metrics?.training?.MAE ? '65%' : '0%' }}
                />
              </div>
            </div>
          </div>
        </motion.div>
      </div>
    </motion.div>
  );
};

export default ModelInfo;