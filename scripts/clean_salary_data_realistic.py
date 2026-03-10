# Orijinal veriyi gerçek hayata yaklaştırmak için Python scripti
import pandas as pd
import numpy as np
import re

# Girdi ve çıktı dosyaları
INPUT = 'Salary_Data.csv'
OUTPUT = 'Salary_Data_realistic.csv'

# Pozisyonlara göre maaş eşikleri
SENIOR_KEYWORDS = ['Senior', 'Lead', 'Manager', 'Director', 'VP', 'Chief', 'Head', 'Principal', 'Research Director', 'CEO']
JUNIOR_KEYWORDS = ['Junior', 'Entry', 'Assistant', 'Intern', 'Trainee']

# Maaş eşikleri (USD)
MIN_SENIOR_SALARY = 90000
MAX_JUNIOR_SALARY = 70000
MIN_MID_SALARY = 40000
MAX_MID_SALARY = 150000

# Yaş ve tecrübe mantığı
MIN_AGE = 20
MAX_AGE = 65
MIN_EXP = 0
MAX_EXP = 45

# Okuma

df = pd.read_csv(INPUT)

# Temizlik: Boş veya eksik satırları at
cols_needed = ['Age', 'Gender', 'Education Level', 'Job Title', 'Years of Experience', 'Salary']
df = df.dropna(subset=cols_needed)

# Tip dönüşümleri
for col in ['Age', 'Years of Experience', 'Salary']:
    df[col] = pd.to_numeric(df[col], errors='coerce')
df = df.dropna(subset=['Age', 'Years of Experience', 'Salary'])

# Yaş ve tecrübe sınırları
mask = (df['Age'] >= MIN_AGE) & (df['Age'] <= MAX_AGE) & (df['Years of Experience'] >= MIN_EXP) & (df['Years of Experience'] <= MAX_EXP)
df = df[mask]

# Pozisyon bazlı maaş filtreleri
def is_senior(title):
    return any(re.search(rf'\b{k}\b', str(title), re.IGNORECASE) for k in SENIOR_KEYWORDS)
def is_junior(title):
    return any(re.search(rf'\b{k}\b', str(title), re.IGNORECASE) for k in JUNIOR_KEYWORDS)

def salary_valid(row):
    if is_senior(row['Job Title']):
        return row['Salary'] >= MIN_SENIOR_SALARY
    elif is_junior(row['Job Title']):
        return row['Salary'] <= MAX_JUNIOR_SALARY
    else:
        return (row['Salary'] >= MIN_MID_SALARY) and (row['Salary'] <= MAX_MID_SALARY)

# Uygula
df = df[df.apply(salary_valid, axis=1)]

# Yaş-tecrübe tutarlılığı (ör: tecrübe + 18 < yaş < tecrübe + 30)
df = df[(df['Age'] - df['Years of Experience'] >= 18) & (df['Age'] - df['Years of Experience'] <= 30)]

# Aykırı maaşları (z-score > 3) çıkar
def remove_salary_outliers(df):
    z = np.abs((df['Salary'] - df['Salary'].mean()) / df['Salary'].std())
    return df[z < 3]
df = remove_salary_outliers(df)

# Sonuçları kaydet
cols_out = ['Age', 'Gender', 'Education Level', 'Job Title', 'Years of Experience', 'Salary']
df[cols_out].to_csv(OUTPUT, index=False)

print(f'Temizlenmiş veri {OUTPUT} olarak kaydedildi. Satır sayısı: {len(df)}')
