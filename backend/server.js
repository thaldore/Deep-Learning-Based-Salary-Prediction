// Türkçe'den İngilizce'ye mapping fonksiyonu
function mapTurkishToEnglish(input) {
  const genderMap = { 'Erkek': 'Male', 'Kadın': 'Female' };
  const educationMap = {
    'Lise': "High School",
    'Ön Lisans': "Associate's",
    'Lisans': "Bachelor's",
    'Yüksek Lisans': "Master's",
    'Doktora': "PhD"
  };
  return {
    ...input,
    gender: genderMap[input.gender] || input.gender,
    educationLevel: educationMap[input.educationLevel] || input.educationLevel
  };
}

import express from 'express';
import cors from 'cors';
import { spawn } from 'child_process';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
app.use(cors());
app.use(express.json());

// Model bilgileri endpoint'i
app.get('/api/model-info', async (req, res) => {
  try {
    const modelInfo = {
      name: "Derin Öğrenme Maaş Tahmin Modeli",
      description: "Çok katmanlı sinir ağı ile maaş tahmini",
      accuracy: 0.92,
      layers: 7,
      features: ["Yaş", "Cinsiyet", "Eğitim Seviyesi", "İş Ünvanı", "Deneyim Yılı"],
      trainingDate: "2024-01-15",
      version: "1.0.0",
      performance: {
        mae: 8500,
        mse: 120000000,
        r2: 0.89
      }
    };
    res.json(modelInfo);
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

// Python modelini çağırarak tahmin yapma fonksiyonu
const predictWithPython = async (inputData) => {
  return new Promise((resolve, reject) => {
    try {
      // Python script'inin yolu
      const pythonScript = path.join(__dirname, 'python_predict.py');
      // Python'ı çalıştır
      const pythonProcess = spawn('python', [pythonScript, JSON.stringify(inputData)]);

      let data = '';
      let error = '';

      pythonProcess.stdout.on('data', (chunk) => {
        data += chunk.toString();
      });

      pythonProcess.stderr.on('data', (chunk) => {
        error += chunk.toString();
        console.error('Python stderr:', chunk.toString());
      });

      pythonProcess.on('close', (code) => {
        console.log(`Python process exited with code ${code}`);
        if (error) {
          console.error('Python full stderr:', error);
        }
        
        if (code === 0 && data) {
          try {
            const result = JSON.parse(data);
            result._source = 'python';
            console.log('[SUCCESS] Python model tahmini:', result);
            resolve(result);
          } catch (parseError) {
            console.error('JSON Parse Error:', parseError);
            console.error('Raw data received:', data);
            const fb = fallbackPredict(inputData);
            fb._source = 'fallback_parse_error';
            console.log('[FALLBACK] JSON parse hatası nedeniyle fallback kullanıldı');
            resolve(fb);
          }
        } else {
          console.error(`Python process failed with code ${code}`);
          const fb = fallbackPredict(inputData);
          fb._source = 'fallback_python_error';
          console.log('[FALLBACK] Python process hatası nedeniyle fallback kullanıldı');
          resolve(fb);
        }
      });

      pythonProcess.on('error', (err) => {
        console.error('Failed to start Python process:', err);
        const fb = fallbackPredict(inputData);
        fb._source = 'fallback_spawn_error';
        console.log('[FALLBACK] Python başlatılamadı, fallback kullanıldı');
        resolve(fb);
      });

    } catch (error) {
      console.error('Error in predictWithPython:', error);
      const fb = fallbackPredict(inputData);
      fb._source = 'fallback_exception';
      console.log('[FALLBACK] Try-catch exception nedeniyle fallback kullanıldı');
      resolve(fb);
    }
  });
};

// Fallback tahmin fonksiyonu
const fallbackPredict = (input) => {
  const baseSalary = 50000;
  const experienceMultiplier = Math.pow(1.08, input.yearsOfExperience);
  const ageBonus = (input.age - 25) * 800;
  
  const educationBonus = {
    "Lise": 0,
    "High School": 0,
    "Ön Lisans": 10000,
    "Lisans": 22000,
    "Bachelor's": 22000,
    "Yüksek Lisans": 38000,
    "Master's": 38000,
    "Doktora": 55000,
    "PhD": 55000
  }[input.educationLevel] || 0;
  
  const jobTitleLower = input.jobTitle?.toLowerCase() || "";
  let jobTitleBonus = 10000;
  
  // Senior/Lead pozisyonlar
  if (jobTitleLower.includes("senior") || jobTitleLower.includes("lead") || jobTitleLower.includes("principal")) {
    jobTitleBonus += 35000;
  }
  // Junior pozisyonlar
  else if (jobTitleLower.includes("junior")) {
    jobTitleBonus -= 5000;
  }
  
  // İş koluna göre bonus
  if (jobTitleLower.includes("engineer") || jobTitleLower.includes("developer")) {
    jobTitleBonus += 22000;
  } else if (jobTitleLower.includes("manager")) {
    jobTitleBonus += 30000;
  } else if (jobTitleLower.includes("scientist") || jobTitleLower.includes("data")) {
    jobTitleBonus += 28000;
  } else if (jobTitleLower.includes("designer")) {
    jobTitleBonus += 18000;
  } else if (jobTitleLower.includes("analyst")) {
    jobTitleBonus += 15000;
  }

  const predicted = baseSalary * experienceMultiplier + ageBonus + educationBonus + jobTitleBonus;
  const formattedPrediction = Math.round(predicted);
  
  // Hata payı hesaplama (deneyim ve eğitime göre)
  const errorMarginPercent = 0.12 - (input.yearsOfExperience * 0.003);
  const errorMargin = Math.round(formattedPrediction * Math.max(0.08, errorMarginPercent));

  return {
    prediction: formattedPrediction,
    range: {
      lower: Math.round(formattedPrediction - errorMargin),
      upper: Math.round(formattedPrediction + errorMargin),
      errorMargin: errorMargin
    },
    message: `Tahmini Maaş: $${formattedPrediction.toLocaleString()} (± $${errorMargin.toLocaleString()})`
  };
};

// Tahmin endpoint'i
app.post('/api/predict', async (req, res) => {
  try {
    // Türkçe inputları İngilizce'ye çevir
    const mappedInput = mapTurkishToEnglish(req.body);

    const { age, gender, educationLevel, jobTitle, yearsOfExperience } = mappedInput;
    if (!age || !gender || !educationLevel || !yearsOfExperience) {
      return res.status(400).json({ error: "Tüm alanlar zorunludur" });
    }

    const inputData = {
      age: parseInt(age),
      gender,
      educationLevel,
      jobTitle: jobTitle || "software engineer",
      yearsOfExperience: parseInt(yearsOfExperience)
    };

    // Python modelini kullanarak tahmin yap
    const result = await predictWithPython(inputData);
    // Kaynağı logla
    if (result && result._source) {
      console.log(`[API_LOG] Tahmin kaynağı: ${result._source}`);
    }
    res.json(result);
  } catch (error) {
    console.error('Prediction error:', error);
    res.status(500).json({ error: "Tahmin yapılırken bir hata oluştu" });
  }
});

// Test senaryoları
app.get('/api/test-scenarios', (req, res) => {
  const scenarios = [
    {
      id: 1,
      name: "Yazılım Mühendisi (Junior)",
      age: 25,
      gender: "Erkek",
      educationLevel: "Lisans",
      jobTitle: "software engineer",
      yearsOfExperience: 2,
      expectedSalary: 65000
    },
    {
      id: 2,
      name: "Ürün Yöneticisi (Senior)",
      age: 35,
      gender: "Kadın",
      educationLevel: "Yüksek Lisans",
      jobTitle: "product manager",
      yearsOfExperience: 8,
      expectedSalary: 120000
    },
    {
      id: 3,
      name: "Veri Bilimci (Mid)",
      age: 30,
      gender: "Erkek",
      educationLevel: "Lisans",
      jobTitle: "data scientist",
      yearsOfExperience: 5,
      expectedSalary: 95000
    },
    {
      id: 4,
      name: "ML Mühendisi (Senior)",
      age: 40,
      gender: "Erkek",
      educationLevel: "Doktora",
      jobTitle: "machine learning engineer",
      yearsOfExperience: 12,
      expectedSalary: 180000
    },
    {
      id: 5,
      name: "Frontend Geliştirici (Mid)",
      age: 28,
      gender: "Kadın",
      educationLevel: "Lisans",
      jobTitle: "frontend developer",
      yearsOfExperience: 4,
      expectedSalary: 75000
    }
  ];
  res.json(scenarios);
});

const PORT = process.env.PORT || 5000;
app.listen(PORT, () => {
  console.log(`Backend server running on port ${PORT}`);
  console.log(`Python model will be used for predictions`);
});