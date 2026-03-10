// backend/utils/preprocessor.js
export class DataPreprocessor {
  constructor() {
    this.scaler = null;
    this.labelEncoders = {};
    this.featureColumns = [];
  }

  // Veriyi modele uygun formata çevir
  preprocessInput(input) {
    const {
      age,
      gender,
      educationLevel,
      jobTitle,
      yearsOfExperience
    } = input;

    // Sayısal özellikler
    const numericFeatures = {
      age: parseInt(age),
      years_of_experience: parseInt(yearsOfExperience)
    };

    // Kategorik özellikleri encode et
    const categoricalFeatures = {
      gender: this.encodeGender(gender),
      education_level: this.encodeEducation(educationLevel),
      job_title: this.encodeJobTitle(jobTitle)
    };

    // Tüm özellikleri birleştir
    const processedData = {
      ...numericFeatures,
      ...categoricalFeatures
    };

    return processedData;
  }

  // Cinsiyet encoding
  encodeGender(gender) {
    const mapping = {
      'Erkek': 0,
      'Kadın': 1,
      'Male': 0,
      'Female': 1
    };
    return mapping[gender] || 0;
  }

  // Eğitim seviyesi encoding
  encodeEducation(educationLevel) {
    const mapping = {
      'Lise': 0,
      'High School': 0,
      'Ön Lisans': 1,
      'Associate': 1,
      'Lisans': 2,
      "Bachelor's": 2,
      'Yüksek Lisans': 3,
      "Master's": 3,
      'Doktora': 4,
      'PhD': 4
    };
    return mapping[educationLevel] || 2;
  }

  // İş ünvanı encoding (basitleştirilmiş)
  encodeJobTitle(jobTitle) {
    const title = jobTitle.toLowerCase();
    
    if (title.includes('senior') || title.includes('lead') || title.includes('head')) {
      return 4;
    } else if (title.includes('manager') || title.includes('director')) {
      return 3;
    } else if (title.includes('mid') || title.includes('engineer') || title.includes('developer')) {
      return 2;
    } else if (title.includes('junior') || title.includes('associate') || title.includes('entry')) {
      return 1;
    } else {
      return 2; // Default: mid-level
    }
  }

  // Maaş tahmini için özellik ağırlıkları
  calculateFeatureWeights(input) {
    const weights = {
      experience: Math.min(input.yearsOfExperience * 0.15, 1.0),
      education: this.getEducationWeight(input.educationLevel),
      age: Math.min((input.age - 20) * 0.02, 0.3),
      position: this.getPositionWeight(input.jobTitle)
    };
    
    return weights;
  }

  getEducationWeight(educationLevel) {
    const weights = {
      'Lise': 0.1,
      'Ön Lisans': 0.3,
      'Lisans': 0.5,
      'Yüksek Lisans': 0.7,
      'Doktora': 0.9
    };
    return weights[educationLevel] || 0.5;
  }

  getPositionWeight(jobTitle) {
    const title = jobTitle.toLowerCase();
    
    if (title.includes('ceo') || title.includes('cto') || title.includes('vp')) {
      return 0.9;
    } else if (title.includes('director') || title.includes('head')) {
      return 0.8;
    } else if (title.includes('senior') || title.includes('lead')) {
      return 0.7;
    } else if (title.includes('manager')) {
      return 0.6;
    } else if (title.includes('engineer') || title.includes('developer')) {
      return 0.5;
    } else {
      return 0.4;
    }
  }

  // Base maaş hesaplama (ülkeye göre)
  getBaseSalary(country = 'US') {
    const baseSalaries = {
      'US': 50000,
      'UK': 45000,
      'EU': 40000,
      'TR': 30000
    };
    return baseSalaries[country] || 40000;
  }

  // Hata payı hesaplama
  calculateErrorMargin(predictedSalary, confidence = 0.85) {
    const baseError = 0.1; // %10 base error
    const confidenceFactor = 1 - confidence; // Confidence decreases error
    const experienceFactor = Math.max(0.05, 0.15 - (predictedSalary / 1000000)); // Higher salary = lower % error
    
    const totalError = baseError + confidenceFactor - experienceFactor;
    return Math.min(Math.max(totalError, 0.05), 0.2); // Min %5, max %20 error
  }
}

export default new DataPreprocessor();