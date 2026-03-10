import pandas as pd
import numpy as np
import random
import time
import re
import logging
from typing import Dict, List, Tuple

# --- LOGGING ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# Scipy Check
try:
    from scipy.stats import ks_2samp, skew
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    logger.warning("⚠️ Scipy yok - gelişmiş istatistikler atlanacak.")

# --- KONFİGÜRASYON ---
TARGET_COUNT = 80000
INPUT_PATH = 'Salary_Data_realistic.csv'
OUTPUT_PATH = 'Salary_Data_DeepLearning_Final.csv'
RANDOM_SEED = 42
EPSILON = 1e-9

# Eğitim Katsayıları
EDUCATION_SALARY_IMPACT = {
    "High School": 0.85,
    "Bachelor's": 1.0,
    "Master's": 1.15,
    "PhD": 1.30
}

# Cinsiyet Katsayıları
GENDER_MULTIPLIERS = {
    "Male": 1.0,
    "Female": 1.0
}

# Min Başlama Yaşları
MIN_START_AGE = {
    "High School": 18,
    "Bachelor's": 22,
    "Master's": 24,
    "PhD": 27
}

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)

def normalize_gender(g) -> str:
    if pd.isna(g): return "Other"
    s = str(g).lower().strip()
    if s in ['male', 'm', 'man']: return 'Male'
    if s in ['female', 'f', 'woman']: return 'Female'
    return 'Male' 

def normalize_job_title(title) -> str:
    if pd.isna(title): return "unknown"
    s = str(title).lower().strip()
    
    replacements = {
        r'\bsr\.?': 'senior', r'\bjr\.?': 'junior',
        r'\beng\.?': 'engineer', r'\bmgr\.?': 'manager',
        r'\bdir\.?': 'director', r'\bvp\b': 'vice president',
        r'\bceo\b': 'chief executive officer', r'\bhr\b': 'human resources'
    }
    for pattern, replacement in replacements.items():
        s = re.sub(pattern, replacement, s)
    
    s = re.sub(r'\s+(ii|iii|iv|v)\b', '', s)
    s = re.sub(r'\s+level\s+\d+', '', s)
    s = re.sub(r'[^a-z0-9\s]', '', s)
    return s.strip()

def normalize_education(edu) -> str:
    if pd.isna(edu): return "Bachelor's"
    s = str(edu).lower().strip()
    if 'phd' in s or 'doctor' in s: return 'PhD'
    if 'master' in s: return "Master's"
    if 'bachelor' in s or "bachelor's" in s: return "Bachelor's"
    if 'high' in s or 'school' in s: return 'High School'
    return "Bachelor's"

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("🧹 Veri temizleniyor...")
    start_len = len(df)
    
    for col in ['Age', 'Years of Experience', 'Salary']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    df['Job Title'] = df['Job Title'].apply(normalize_job_title)
    df['Gender'] = df['Gender'].apply(normalize_gender)
    df['Education Level'] = df['Education Level'].apply(normalize_education)
    
    df = df.dropna(subset=['Age', 'Years of Experience', 'Salary', 'Job Title']).copy()
    
    df['Age'] = df['Age'].clip(18, 70).astype(int)
    df['Years of Experience'] = df.apply(
        lambda x: min(x['Years of Experience'], max(0, x['Age'] - 18)), axis=1
    )
    df['Years of Experience'] = df['Years of Experience'].clip(lower=0)
    
    logger.info(f"   📉 {start_len} -> {len(df)} satır")
    return df

def calculate_job_stats(df: pd.DataFrame) -> pd.DataFrame:
    stats = df.groupby('Job Title')['Salary'].agg([
        ('mean', 'mean'),
        ('std', 'std'),
        ('min', 'min'),
        ('q95', lambda x: x.quantile(0.95)),
        ('count', 'count')
    ])
    
    stats['std'] = stats.apply(
        lambda row: row['std'] if row['count'] >= 3 else row['mean'] * 0.15,
        axis=1
    )
    stats['std'] = stats['std'].fillna(stats['mean'] * 0.15)
    
    if SCIPY_AVAILABLE:
        stats['skewness'] = df.groupby('Job Title')['Salary'].apply(skew)
    
    return stats

def generate_realistic_salary(seed_row: Dict, new_row: Dict, job_stats: pd.DataFrame,
                              new_age: int, new_exp: float) -> float:
    job = seed_row['Job Title']
    job_lower = str(job).lower()
    senior_keywords = ['senior', 'lead', 'chief', 'principal', 'head', 'manager', 'director', 'vp']
    junior_keywords = ['junior', 'entry', 'assistant', 'intern', 'trainee']
    is_senior = any(kw in job_lower for kw in senior_keywords)
    is_junior = any(kw in job_lower for kw in junior_keywords)

    if job in job_stats.index:
        stats = job_stats.loc[job]
        base_mean = stats['mean']
        base_std = stats['std']
        salary_min = stats['min']
        salary_max = stats['q95']
        use_skew = stats.get('skewness', 0) if SCIPY_AVAILABLE else 0
    else:
        base_mean = seed_row['Salary']
        base_std = base_mean * 0.20
        salary_min = base_mean * 0.70
        salary_max = base_mean * 1.40
        use_skew = 0

    # --- DELTA HESAPLAMALARI ---
    age_diff = new_age - seed_row['Age']
    age_bonus = age_diff * (base_mean * 0.005)
    exp_diff = new_exp - seed_row['Years of Experience']
    exp_bonus = exp_diff * (base_mean * 0.015)

    if new_row['Education Level'] != seed_row['Education Level']:
        old_edu_mult = EDUCATION_SALARY_IMPACT.get(seed_row['Education Level'], 1.0)
        new_edu_mult = EDUCATION_SALARY_IMPACT.get(new_row['Education Level'], 1.0)
        edu_bonus = base_mean * (new_edu_mult - old_edu_mult) * 0.5
    else:
        edu_bonus = 0

    if new_row['Gender'] != seed_row['Gender']:
        old_gender_mult = GENDER_MULTIPLIERS.get(seed_row['Gender'], 1.0)
        new_gender_mult = GENDER_MULTIPLIERS.get(new_row['Gender'], 1.0)
        gender_bonus = base_mean * (new_gender_mult - old_gender_mult) * 0.5
    else:
        gender_bonus = 0

    if use_skew > 0.5:
        noise = np.random.gamma(2, base_std * 0.15)
        noise -= (2 * base_std * 0.15)
    elif use_skew < -0.5:
        noise = -np.random.gamma(2, base_std * 0.15)
        noise += (2 * base_std * 0.15)
    else:
        noise = np.random.normal(0, base_std * 0.18)

    predicted_salary = (
        seed_row['Salary'] + 
        age_bonus + 
        exp_bonus + 
        edu_bonus + 
        gender_bonus + 
        noise
    )

    # Pozisyon ve deneyime göre daha sıkı maaş aralıkları
    if is_senior:
        min_salary = max(90000, salary_min * 0.95)
        max_salary = max(min_salary + 20000, salary_max * 1.25)
        if new_exp < 7:
            # Senior pozisyon için yetersiz tecrübe: sentetik üretimi engelle
            return None
    elif is_junior:
        min_salary = min(60000, salary_min * 0.85)
        max_salary = min(70000, salary_max * 1.05)
        if new_exp > 4:
            # Junior pozisyon için fazla tecrübe: sentetik üretimi engelle
            return None
    else:
        min_salary = max(35000, salary_min * 0.80)
        max_salary = min(150000, salary_max * 1.20)

    # Outlier engelleme
    if predicted_salary < min_salary or predicted_salary > max_salary:
        predicted_salary = np.clip(predicted_salary, min_salary, max_salary)

    return predicted_salary

def generate_row(seed_row: Dict, job_stats: pd.DataFrame, 
                 gender_probs: List, gender_vals: List,
                 edu_probs: List, edu_vals: List) -> Dict:
    new_row = seed_row.copy()

    # Sıfır Toplamlı Yaş Değişimi (Drift Önleyici)
    age_options = [-2, -1, 0, 0, 1, 2] 
    age_delta = random.choice(age_options)
    new_age = max(18, min(70, seed_row['Age'] + age_delta))

    if age_delta > 0:
        exp_delta = np.random.choice([0, 1], p=[0.3, 0.7]) 
    elif age_delta < 0:
        exp_delta = np.random.choice([-1, 0], p=[0.7, 0.3])
    else:
        exp_delta = 0 

    new_exp = max(0, seed_row['Years of Experience'] + exp_delta)

    # Eğitim seviyesi ile pozisyon uyumu (ör: Chief/Director/VP için en az Master's, Scientist için en az PhD)
    job_lower = str(new_row['Job Title']).lower()
    if any(kw in job_lower for kw in ['chief', 'director', 'vp', 'vice president']) and new_row['Education Level'] not in ["Master's", 'PhD']:
        new_row['Education Level'] = random.choices(["Master's", 'PhD'], weights=[0.7, 0.3])[0]
    if 'scientist' in job_lower and new_row['Education Level'] != 'PhD':
        new_row['Education Level'] = 'PhD'

    min_start = MIN_START_AGE.get(new_row['Education Level'], 18)
    max_possible_exp = max(0, new_age - min_start)
    new_exp = min(new_exp, max_possible_exp)

    if random.random() < 0.05:
        new_row['Gender'] = random.choices(gender_vals, weights=gender_probs)[0]

    if random.random() < 0.03:
        new_row['Education Level'] = random.choices(edu_vals, weights=edu_probs)[0]
        new_min = MIN_START_AGE.get(new_row['Education Level'], 18)
        if new_age < new_min:
            new_age = new_min
        new_exp = min(new_exp, max(0, new_age - new_min))

    new_salary = generate_realistic_salary(seed_row, new_row, job_stats, new_age, new_exp)
    if new_salary is None:
        # Pozisyon/tecrübe uyumsuzluğu veya outlier: sentetik üretimi atla
        return None

    new_row['Age'] = int(new_age)
    new_row['Years of Experience'] = round(new_exp, 1)
    new_row['Salary'] = round(new_salary, 2)

    return new_row

def get_row_hash(row: Dict) -> Tuple:
    salary_bucket = int(round(float(row.get('Salary', 0)) / 500.0))
    return (
        int(row['Age']),
        str(row['Gender']),
        str(row['Education Level']),
        str(row['Job Title']),
        round(float(row['Years of Experience']), 1),
        salary_bucket
    )

def quality_report(df_orig: pd.DataFrame, df_aug: pd.DataFrame):
    """DETAYLI RAPORLAMA FONKSİYONU"""
    logger.info("\n" + "="*90)
    logger.info("🔬 DETAYLI İSTATİSTİKSEL KALİTE RAPORU")
    logger.info("="*90)
    
    cols = ['Salary', 'Age', 'Years of Experience']
    print(f"\n{'Özellik':<20} | {'Metrik':<12} | {'Orijinal':<13} | {'Sentetik':<13} | {'Fark %':<8} | {'✓'}")
    print("-" * 95)
    
    for col in cols:
        orig, aug = df_orig[col], df_aug[col]
        
        # Tüm detaylı metrikler
        metrics = [
            ('Mean', np.mean), 
            ('Median', np.median), 
            ('Std', np.std), 
            ('Min', np.min), 
            ('Max', np.max)
        ]
        
        for name, func in metrics:
            v1, v2 = func(orig), func(aug)
            diff_pct = abs(v1 - v2) / (abs(v1) + EPSILON) * 100
            
            # Tolerans ayarları: Mean/Median için sıkı, Min/Max için esnek
            threshold = 10 if name in ['Min', 'Max'] else 5
            status = "✅" if diff_pct < threshold else "⚠️" if diff_pct < threshold*2 else "❌"
            
            print(f"{col:<20} | {name:<12} | {v1:<13.2f} | {v2:<13.2f} | {diff_pct:<8.2f} | {status}")
        
        if SCIPY_AVAILABLE:
            ks_stat, _ = ks_2samp(orig, aug)
            status = "✅" if ks_stat < 0.05 else "⚠️" if ks_stat < 0.15 else "❌"
            print(f"{col:<20} | {'KS Stat':<12} | {ks_stat:<13.4f} | {'':13} | {'':8} | {status}")
        
        print("-" * 95)

    print("\n🔗 KORELASYON ANALİZİ")
    print("-" * 70)
    pairs = [('Age', 'Salary'), ('Years of Experience', 'Salary'), ('Age', 'Years of Experience')]
    for c1, c2 in pairs:
        c_orig = df_orig[c1].corr(df_orig[c2])
        c_aug = df_aug[c1].corr(df_aug[c2])
        diff = abs(c_orig - c_aug)
        status = "✅" if diff < 0.05 else "⚠️"
        print(f"{c1} x {c2:<25} | Orijinal: {c_orig:.3f} | Sentetik: {c_aug:.3f} | {status}")

    print("\n📊 KATEGORİK DAĞILIM FARKLARI")
    for col in ['Gender', 'Education Level']:
        dist_orig = df_orig[col].value_counts(normalize=True)
        dist_aug = df_aug[col].value_counts(normalize=True)
        diff = 0
        for idx in dist_orig.index:
            diff += abs(dist_orig.get(idx, 0) - dist_aug.get(idx, 0))
        status = "✅" if diff < 0.05 else "⚠️" if diff < 0.1 else "❌"
        print(f"{col:<20} | Toplam Sapma: {diff:.3f} | {status}")

def main():
    set_seed(RANDOM_SEED)
    start = time.time()
    
    logger.info(f"📂 Veri yükleniyor: {INPUT_PATH}")
    try:
        df = pd.read_csv(INPUT_PATH)
    except FileNotFoundError:
        logger.error(f"❌ '{INPUT_PATH}' bulunamadı!")
        return
    
    df = clean_data(df)
    job_stats = calculate_job_stats(df)
    
    logger.info(f"📊 Orijinal: {len(df):,} satır | Hedef: {TARGET_COUNT:,}")
    
    # Dinamik Dağılımlar
    gender_counts = df['Gender'].value_counts(normalize=True)
    gender_vals = gender_counts.index.tolist()
    gender_probs = gender_counts.values.tolist()
    
    edu_counts = df['Education Level'].value_counts(normalize=True)
    edu_vals = edu_counts.index.tolist()
    edu_probs = edu_counts.values.tolist()
    
    job_probs = df['Job Title'].value_counts(normalize=True)
    job_groups = {job: grp.to_dict('records') for job, grp in df.groupby('Job Title')}
    
    counters = {'fallback': 0, 'duplicates': 0}
    augmented = []
    seen_hashes = set()
    
    for row in df.to_dict('records'):
        h = get_row_hash(row)
        if h not in seen_hashes:
            augmented.append(row)
            seen_hashes.add(h)
            
    if len(augmented) >= TARGET_COUNT:
        logger.info(f"✅ Orijinal veri yeterli")
        return
    
    logger.info(f"🚀 Üretim başlıyor...")
    needed = TARGET_COUNT - len(augmented)
    
    job_choices = np.random.choice(
        job_probs.index, 
        size=int(needed * 2.0),
        p=job_probs.values
    )
    idx = 0
    progress_interval = 5000
    
    while len(augmented) < TARGET_COUNT:
        if idx >= len(job_choices):
            job_choices = np.random.choice(job_probs.index, size=10000, p=job_probs.values)
            idx = 0
        
        job = job_choices[idx]
        idx += 1
        
        if job in job_groups:
            seed = random.choice(job_groups[job])
            
            for _ in range(10): 
                new_row = generate_row(seed, job_stats, gender_probs, gender_vals, edu_probs, edu_vals)
                if new_row is None:
                    continue
                h = get_row_hash(new_row)
                if h not in seen_hashes:
                    augmented.append(new_row)
                    seen_hashes.add(h)
                    break
            else:
                counters['duplicates'] += 1
            
            if len(augmented) % progress_interval == 0:
                logger.info(f"   ⏳ {len(augmented):,} / {TARGET_COUNT:,}")

    logger.info("💾 Kaydediliyor...")
    df_aug = pd.DataFrame(augmented)
    df_aug = df_aug.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    
    try:
        df_aug.to_csv(OUTPUT_PATH, index=False)
        elapsed = time.time() - start
        logger.info(f"\n✅ BAŞARILI! Süre: {elapsed:.1f}s")
        print("\n📊 METRİKLER")
        print(f"• Üretilen      : {len(df_aug):,}")
        print(f"• Duplicate Skip: {counters['duplicates']:,}")
        
        quality_report(df, df_aug)
        logger.info(f"\n📂 Dosya: {OUTPUT_PATH}")
    except Exception as e:
        logger.error(f"❌ Hata: {e}")

if __name__ == "__main__":
    main()