import { useState, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import axios from 'axios';
import {
  FaUser,
  FaVenusMars,
  FaGraduationCap,
  FaBriefcase,
  FaCalendarAlt,
  FaBolt,
  FaChartLine,
  FaPlay,
  FaHistory,
  FaInfoCircle,
  FaDatabase,
  FaMagic,
  FaSync
} from 'react-icons/fa';
import PredictionResult from './PredictionResult';
import './TestScenario.css';


// İngilizce'den Türkçe'ye çeviri yardımcıları
const genderMap = { "Male": "Erkek", "Female": "Kadın" };
const educationMap = {
  "High School": "Lise",
  "Associate's": "Ön Lisans",
  "Bachelor's": "Lisans",
  "Master's": "Yüksek Lisans",
  "PhD": "Doktora"
};

// test_data.json'dan random 5 senaryo seçen fonksiyon
async function fetchRandomDatasetScenarios() {
  const res = await fetch('/test_data.json');
  const data = await res.json();
  // Random 5 seç, alanları Türkçeye çevir
  const shuffled = [...data].sort(() => Math.random() - 0.5).slice(0, 5);
  return shuffled.map((item, idx) => ({
    id: idx + 1,
    age: item["Age"],
    gender: genderMap[item["Gender"]] || item["Gender"],
    educationLevel: educationMap[item["Education Level"]] || item["Education Level"],
    jobTitle: item["Job Title"],
    yearsOfExperience: item["Years of Experience"],
    actualSalary: item["Salary"]
  }));
}

// Veri setinde olmayan 5 özel senaryo (örnek, gerçek veriyle çakışmayan)
const customScenarios = [
  {
    id: 101,
    age: 45,
    gender: "Kadın",
    educationLevel: "Doktora",
    jobTitle: "yapay zeka mühendisi",
    yearsOfExperience: 20.0
  },
  {
    id: 102,
    age: 22,
    gender: "Erkek",
    educationLevel: "Lisans",
    jobTitle: "oyun geliştirici",
    yearsOfExperience: 1.0
  },
  {
    id: 103,
    age: 39,
    gender: "Kadın",
    educationLevel: "Yüksek Lisans",
    jobTitle: "büyük veri analisti",
    yearsOfExperience: 13.0
  },
  {
    id: 104,
    age: 28,
    gender: "Erkek",
    educationLevel: "Ön Lisans",
    jobTitle: "teknik destek uzmanı",
    yearsOfExperience: 4.0
  },
  {
    id: 105,
    age: 34,
    gender: "Kadın",
    educationLevel: "Lise",
    jobTitle: "sosyal medya yöneticisi",
    yearsOfExperience: 8.0
  }
];


const TestScenario = () => {
  const [formData, setFormData] = useState({
    age: 25,
    gender: 'Erkek',
    educationLevel: 'Lisans',
    jobTitle: '',
    yearsOfExperience: 2
  });
  const [loading, setLoading] = useState(false);
  const [prediction, setPrediction] = useState(null);
  const [error, setError] = useState('');
  const [scenarioCategory, setScenarioCategory] = useState('dataset');
  const [datasetScenarios, setDatasetScenarios] = useState([]);

  // Sayfa ilk açıldığında ve yenilede veri çek
  const loadDatasetScenarios = async () => {
    const scenarios = await fetchRandomDatasetScenarios();
    setDatasetScenarios(scenarios);
  };

  useEffect(() => {
    loadDatasetScenarios();
  }, []);

  const refreshScenarios = () => {
    loadDatasetScenarios();
  };

  const handleInputChange = (e) => {
    const { name, value } = e.target;
    setFormData(prev => ({
      ...prev,
      [name]: name === 'age' || name === 'yearsOfExperience' ? parseInt(value) : value
    }));
  };

  const handleScenarioClick = (scenario) => {
    setFormData({
      age: scenario.age,
      gender: scenario.gender,
      educationLevel: scenario.educationLevel,
      jobTitle: scenario.jobTitle,
      yearsOfExperience: scenario.yearsOfExperience,
      actualSalary: scenario.actualSalary // Gerçek maaş varsa ekle
    });
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError('');
    setPrediction(null);
    try {
      const response = await axios.post('/api/predict', formData);
      setPrediction({
        ...response.data,
        actualData: formData,
        actualSalary: formData.actualSalary // Gerçek maaşı tahmin sonucuna ekle
      });
    } catch (error) {
      setError('Tahmin yapılırken bir hata oluştu. Lütfen tekrar deneyin.');
      console.error('Prediction error:', error);
    } finally {
      setLoading(false);
    }
  };

  const formFields = [
    {
      name: 'age',
      label: 'Yaş',
      icon: <FaUser />,
      type: 'number',
      min: 18,
      max: 70
    },
    {
      name: 'gender',
      label: 'Cinsiyet',
      icon: <FaVenusMars />,
      type: 'select',
      options: ['Erkek', 'Kadın']
    },
    {
      name: 'educationLevel',
      label: 'Eğitim Seviyesi',
      icon: <FaGraduationCap />,
      type: 'select',
      options: ['Lise', 'Ön Lisans', 'Lisans', 'Yüksek Lisans', 'Doktora']
    },
    {
      name: 'jobTitle',
      label: 'İş Ünvanı',
      icon: <FaBriefcase />,
      type: 'text',
      placeholder: 'Örn: Software Engineer, Product Manager'
    },
    {
      name: 'yearsOfExperience',
      label: 'Deneyim Yılı',
      icon: <FaCalendarAlt />,
      type: 'number',
      min: 0,
      max: 50
    }
  ];

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      transition={{ duration: 0.5 }}
      className="test-scenario-page"
    >
      <div className="page-header">
        <h1 className="page-title gradient-text">Model Test Senaryoları</h1>
        <p className="page-subtitle">
          Bilgilerinizi girerek tahmini maaşınızı öğrenin veya hazır senaryoları test edin
        </p>
      </div>

      <div className="test-layout">
        <motion.div
          initial={{ opacity: 0, x: -20 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.5 }}
          className="test-form-container"
        >
          <div className="form-card">
            <div className="form-header">
              <h2 className="form-title">
                <FaChartLine className="form-icon" />
                Maaş Tahmin Formu
              </h2>
              <p className="form-description">
                Lütfen aşağıdaki alanları doldurarak tahmini maaşınızı öğrenin
              </p>
            </div>

            <form onSubmit={handleSubmit} className="test-form">
              <div className="form-grid">
                {formFields.map((field) => (
                  <div key={field.name} className="form-group">
                    <label className="form-label">
                      <span className="label-icon">{field.icon}</span>
                      {field.label}
                    </label>
                    {field.type === 'select' ? (
                      <select
                        name={field.name}
                        value={formData[field.name]}
                        onChange={handleInputChange}
                        className="form-select"
                      >
                        {field.options.map(option => (
                          <option key={option} value={option}>{option}</option>
                        ))}
                      </select>
                    ) : (
                      <input
                        type={field.type}
                        name={field.name}
                        value={formData[field.name]}
                        onChange={handleInputChange}
                        placeholder={field.placeholder}
                        min={field.min}
                        max={field.max}
                        className="form-input"
                        required
                      />
                    )}
                  </div>
                ))}
              </div>

              <motion.button
                type="submit"
                disabled={loading}
                whileHover={{ scale: 1.02 }}
                whileTap={{ scale: 0.98 }}
                className="submit-button"
              >
                {loading ? (
                  <>
                    <div className="button-spinner"></div>
                    <span>Tahmin Ediliyor...</span>
                  </>
                ) : (
                  <>
                    <FaPlay />
                    <span>Maaş Tahmini Yap</span>
                  </>
                )}
              </motion.button>
            </form>

            <AnimatePresence>
              {error && (
                <motion.div
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: 'auto' }}
                  exit={{ opacity: 0, height: 0 }}
                  className="alert alert-error"
                >
                  <FaInfoCircle />
                  <span>{error}</span>
                </motion.div>
              )}
            </AnimatePresence>
          </div>

          <AnimatePresence>
            {prediction && <PredictionResult prediction={prediction} />}
          </AnimatePresence>
        </motion.div>

        <motion.div
          initial={{ opacity: 0, x: 20 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.5, delay: 0.2 }}
          className="sidebar"
        >
          <div className="scenarios-card">
            <div className="scenarios-header">
              <FaBolt className="scenarios-icon" />
              <h3 className="scenarios-title">Hazır Senaryolar</h3>
            </div>
            
            {/* Kategori Toggle Butonları */}
            <div className="scenario-toggle">
              <motion.button
                whileHover={{ scale: 1.05 }}
                whileTap={{ scale: 0.95 }}
                onClick={() => setScenarioCategory('dataset')}
                className={`toggle-button ${scenarioCategory === 'dataset' ? 'active' : ''}`}
              >
                <FaDatabase />
                <span>Veri Setinden</span>
              </motion.button>
              <motion.button
                whileHover={{ scale: 1.05 }}
                whileTap={{ scale: 0.95 }}
                onClick={() => setScenarioCategory('custom')}
                className={`toggle-button ${scenarioCategory === 'custom' ? 'active' : ''}`}
              >
                <FaMagic />
                <span>Özel Senaryolar</span>
              </motion.button>
              {scenarioCategory === 'dataset' && (
                <motion.button
                  whileHover={{ scale: 1.05 }}
                  whileTap={{ scale: 0.95 }}
                  onClick={refreshScenarios}
                  className="refresh-button"
                  title="Yeni senaryolar yükle"
                >
                  <FaSync />
                </motion.button>
              )}
            </div>

            <p className="scenarios-description">
              {scenarioCategory === 'dataset' 
                ? 'Gerçek veri setinden alınan 5 senaryo (Gerçek maaş ile karşılaştırma yapılacak)'
                : 'Veri setinde olmayan 5 özel test senaryosu'}
            </p>
            
            <AnimatePresence mode="wait">
              <motion.div 
                key={scenarioCategory}
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                transition={{ duration: 0.3 }}
                className="scenarios-list"
              >
                {(scenarioCategory === 'dataset' ? datasetScenarios : customScenarios).map((scenario) => (
                <motion.button
                  key={scenario.id}
                  whileHover={{ scale: 1.02 }}
                  whileTap={{ scale: 0.98 }}
                  onClick={() => handleScenarioClick(scenario)}
                  className="scenario-button"
                >
                  <div className="scenario-content">
                    <div className="scenario-main">
                      <h4 className="scenario-name">{scenario.name}</h4>
                      <div className="scenario-details">
                        <span className="scenario-detail">
                          {scenario.age} yaş
                        </span>
                        <span className="scenario-detail">
                          {scenario.educationLevel}
                        </span>
                      </div>
                    </div>
                    <div className="scenario-meta">
                      <div className="scenario-experience">
                        {scenario.yearsOfExperience} yıl deneyim
                      </div>
                    </div>
                  </div>
                  <FaHistory className="scenario-arrow" />
                </motion.button>
              ))}
              </motion.div>
            </AnimatePresence>
          </div>

          <div className="tips-card">
            <div className="tips-header">
              <FaInfoCircle className="tips-icon" />
              <h3 className="tips-title">İpucu 💡</h3>
            </div>
            <ul className="tips-list">
              <li className="tip-item">
                <span className="tip-marker"></span>
                <span>Deneyim yılı arttıkça maaş beklentisi katlanarak artar</span>
              </li>
              <li className="tip-item">
                <span className="tip-marker"></span>
                <span>Yüksek lisans ve doktora eğitimi maaşı önemli ölçüde etkiler</span>
              </li>
              <li className="tip-item">
                <span className="tip-marker"></span>
                <span>Teknoloji sektöründeki iş ünvanları daha yüksek maaşlara sahiptir</span>
              </li>
            </ul>
          </div>
        </motion.div>
      </div>
    </motion.div>
  );
};

export default TestScenario;
