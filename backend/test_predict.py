import json
from python_predict import predict_with_keras, load_preprocessors, load_keras_model

# Test senaryoları
test_scenarios = [
    {
        "name": "Marketing Manager (Female, Master's, 10 years)",
        "input": {
            "age": 37,
            "gender": "Female",
            "educationLevel": "Master's",
            "jobTitle": "marketing manager",
            "yearsOfExperience": 10
        },
        "expected": 101767.69
    },
    {
        "name": "Digital Marketing Specialist (Male, Bachelor's, 3 years)",
        "input": {
            "age": 29,
            "gender": "Male",
            "educationLevel": "Bachelor's",
            "jobTitle": "digital marketing specialist",
            "yearsOfExperience": 3
        },
        "expected": 59189.79
    },
    {
        "name": "Junior Sales Associate (Male, High School, 1 year)",
        "input": {
            "age": 30,
            "gender": "Male",
            "educationLevel": "High School",
            "jobTitle": "junior sales associate",
            "yearsOfExperience": 1
        },
        "expected": 24495.89
    }
]

print("=" * 80)
print("MODEL TAHMIN TESTİ")
print("=" * 80)

for scenario in test_scenarios:
    print(f"\n{scenario['name']}")
    print(f"Beklenen Maaş: ${scenario['expected']:,.2f}")
    
    result = predict_with_keras(scenario['input'])
    
    if result:
        predicted = result['prediction']
        error = abs(predicted - scenario['expected'])
        error_pct = (error / scenario['expected']) * 100
        
        print(f"Tahmin Edilen: ${predicted:,.2f}")
        print(f"Hata: ${error:,.2f} ({error_pct:.2f}%)")
        print(f"Model: {result['modelUsed']}")
        
        if error_pct < 15:
            print("✓ BAŞARILI - Düşük hata oranı")
        elif error_pct < 30:
            print("⚠ ORTA - Kabul edilebilir hata")
        else:
            print("✗ BAŞARISIZ - Yüksek hata oranı")
    else:
        print("✗ TAHMİN BAŞARISIZ - Model çalışmadı")
    
    print("-" * 80)
