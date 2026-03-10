# Gelişmiş, varyasyonlu ve çok aşamalı gerçek hayat uyum filtresi
import pandas as pd
import re

INPUT = 'Salary_Data_DeepLearning_Final.csv'
OUTPUT_OK = 'Salary_Data_final.csv'
OUTPUT_UNREAL = 'Salary_Data_realistic_UNREAL_advanced.csv'

# Pozisyon kategorileri ve maaş aralıkları (USD, ABD/Avrupa normları referans alınmıştır)
POSITION_RULES = [
    # (Pozisyon anahtar kelimeleri, min_tecrübe, max_tecrübe, min_maas, max_maas, min_egitim)
    (['intern', 'trainee'], 0, 2, 10000, 30000, 'High School'),
    (['junior', 'assistant'], 0, 4, 20000, 60000, 'High School'),
    (['engineer', 'developer', 'analyst', 'specialist', 'designer', 'coordinator', 'associate'], 0, 8, 30000, 120000, "Bachelor's"),
    (['senior', 'lead', 'principal'], 5, 40, 90000, 220000, "Bachelor's"),
    (['manager', 'head'], 7, 40, 100000, 250000, "Bachelor's"),
    (['director', 'chief', 'vp', 'vice president'], 10, 45, 130000, 350000, "Master's"),
    (['scientist', 'researcher'], 3, 40, 60000, 250000, 'PhD'),
    (['consultant'], 3, 40, 60000, 200000, "Bachelor's"),
    (['officer'], 5, 40, 80000, 200000, "Bachelor's"),
]

# Yaş ve tecrübe mantığı
MIN_AGE = 18
MAX_AGE = 70
MIN_EXP = 0
MAX_EXP = 45

# Eğitim sırası
EDU_ORDER = {'High School': 0, "Bachelor's": 1, "Master's": 2, 'PhD': 3}

def get_position_rule(job, exp, edu):
    job = str(job).lower()
    for keywords, min_exp, max_exp, min_salary, max_salary, min_edu in POSITION_RULES:
        if any(kw in job for kw in keywords):
            # Eğitim seviyesi yeterli mi?
            if EDU_ORDER.get(edu, 0) < EDU_ORDER.get(min_edu, 0):
                return None
            # Tecrübe aralığı uygun mu?
            if not (min_exp <= exp <= max_exp):
                return None
            return (min_salary, max_salary)
    # Hiçbir kategoriye uymuyorsa genel aralık uygula
    return (20000, 250000)

def row_is_realistic(row):
    try:
        age = float(row['Age'])
        exp = float(row['Years of Experience'])
        salary = float(row['Salary'])
        edu = row['Education Level']
        job = row['Job Title']
    except:
        return False
    # Yaş ve tecrübe sınırları
    if not (MIN_AGE <= age <= MAX_AGE):
        return False
    if not (MIN_EXP <= exp <= MAX_EXP):
        return False
    if not (age - exp >= 17 and age - exp <= 30):
        return False
    # Pozisyon, tecrübe, eğitim ve maaş uyumu
    rule = get_position_rule(job, exp, edu)
    if rule is None:
        return False
    min_salary, max_salary = rule
    if not (min_salary <= salary <= max_salary):
        return False
    # Outlier: Junior/High School için $60k üstü, Senior için $220k üstü, Director/Chief için $350k üstü
    return True

def main():
    df = pd.read_csv(INPUT)
    ok_rows = []
    unreal_rows = []
    for _, row in df.iterrows():
        if row_is_realistic(row):
            ok_rows.append(row)
        else:
            unreal_rows.append(row)
    pd.DataFrame(ok_rows).to_csv(OUTPUT_OK, index=False)
    pd.DataFrame(unreal_rows).to_csv(OUTPUT_UNREAL, index=False)
    print(f'Gelişmiş filtre sonrası: Gerçekçi: {len(ok_rows)} satır | Gerçek dışı: {len(unreal_rows)} satır')

if __name__ == '__main__':
    main()
