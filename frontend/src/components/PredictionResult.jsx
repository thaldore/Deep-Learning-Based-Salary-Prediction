import { motion } from 'framer-motion';
import { 
  FaDollarSign, 
  FaChartBar, 
  FaPercentage, 
  FaInfoCircle,
  FaCheckCircle,
  FaExclamationTriangle,
  FaBalanceScale
} from 'react-icons/fa';
import './PredictionResult.css';

const PredictionResult = ({ prediction }) => {
  const { prediction: predictedSalary, range, message, actualData, actualSalary } = prediction;

  // Hata yüzdesi hesaplama (eğer gerçek maaş varsa)
  const errorPercentage = actualSalary 
    ? Math.abs(((predictedSalary - actualSalary) / actualSalary) * 100).toFixed(2)
    : null;

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5 }}
      className="prediction-result"
    >
      <div className="result-header">
        <div className="header-left">
          <h2 className="result-title">
            <FaChartBar className="title-icon" />
            Tahmin Sonucu
          </h2>
          <p className="result-subtitle">Model tahmini başarıyla tamamlandı</p>
        </div>
      </div>

      <div className="result-grid">
        <motion.div
          initial={{ scale: 0.9 }}
          animate={{ scale: 1 }}
          transition={{ duration: 0.5, type: "spring" }}
          className="prediction-card highlight"
        >
          <div className="prediction-icon">
            <FaDollarSign />
          </div>
          <div className="prediction-content">
            <h3 className="prediction-label">Tahmini Maaş</h3>
            <motion.p
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              className="prediction-value"
            >
              ${predictedSalary.toLocaleString()}
            </motion.p>
            <p className="prediction-note">Yıllık Brüt Maaş</p>
            
            {actualSalary && (
              <div className="comparison-info">
                <div className="actual-salary">
                  <span className="comparison-label">Gerçek Maaş:</span>
                  <span className="comparison-value">${actualSalary.toLocaleString()}</span>
                </div>
                <div className={`error-rate ${parseFloat(errorPercentage) <= 10 ? 'good' : parseFloat(errorPercentage) <= 20 ? 'medium' : 'high'}`}>
                  <FaBalanceScale />
                  <span>Hata Oranı: %{errorPercentage}</span>
                  <span className="error-status">
                    {parseFloat(errorPercentage) <= 10 ? '(Mükemmel ✓)' : parseFloat(errorPercentage) <= 20 ? '(İyi)' : '(Yüksek)'}
                  </span>
                </div>
              </div>
            )}
          </div>
        </motion.div>

        <div className="range-card">
          <div className="range-header">
            <FaPercentage className="range-icon" />
            <h3 className="range-title">Hesaplama Aralığı</h3>
          </div>
          <div className="range-content">
            <div className="range-item">
              <div className="range-info">
                <span className="range-label">Minimum</span>
                <span className="range-value">${range.lower.toLocaleString()}</span>
              </div>
              <div className="range-bar">
                <div className="range-fill" style={{ width: '33%' }}></div>
              </div>
            </div>
            
            <div className="range-item">
              <div className="range-info">
                <span className="range-label">Maksimum</span>
                <span className="range-value">${range.upper.toLocaleString()}</span>
              </div>
              <div className="range-bar">
                <div className="range-fill" style={{ width: '66%' }}></div>
              </div>
            </div>
            
            <div className="range-item">
              <div className="range-info">
                <span className="range-label">Hata Payı</span>
                <span className="range-value">±${range.errorMargin.toLocaleString()}</span>
              </div>
              <div className="range-bar">
                <div className="range-fill" style={{ width: '100%' }}></div>
              </div>
            </div>
          </div>
        </div>

        <div className="details-card">
          <div className="details-header">
            <FaInfoCircle className="details-icon" />
            <h3 className="details-title">Girilen Bilgiler</h3>
          </div>
          <div className="details-content">
            <div className="detail-row">
              <span className="detail-label">Yaş:</span>
              <span className="detail-value">{actualData.age}</span>
            </div>
            <div className="detail-row">
              <span className="detail-label">Cinsiyet:</span>
              <span className="detail-value">{actualData.gender}</span>
            </div>
            <div className="detail-row">
              <span className="detail-label">Eğitim:</span>
              <span className="detail-value">{actualData.educationLevel}</span>
            </div>
            <div className="detail-row">
              <span className="detail-label">Deneyim:</span>
              <span className="detail-value">{actualData.yearsOfExperience} yıl</span>
            </div>
            <div className="detail-row">
              <span className="detail-label">İş Ünvanı:</span>
              <span className="detail-value">{actualData.jobTitle || 'Belirtilmedi'}</span>
            </div>
          </div>
        </div>
      </div>

      <motion.div
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ delay: 0.3 }}
        className="info-card"
      >
        <div className="info-header">
          <FaExclamationTriangle className="info-icon" />
          <h4 className="info-title">Önemli Bilgi</h4>
        </div>
        <div className="info-content">
          <p className="info-message">{message}</p>
          <p className="info-note">
            Bu tahmin modelin öğrenme verilerine dayanmaktadır. Gerçek maaşlar sektör, 
            şirket büyüklüğü ve lokasyona göre değişiklik gösterebilir.
          </p>
        </div>
      </motion.div>
    </motion.div>
  );
};

export default PredictionResult;
