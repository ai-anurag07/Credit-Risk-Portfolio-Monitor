import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.stats import ks_2samp
import warnings
import ssl

warnings.filterwarnings('ignore')
ssl._create_default_https_context = ssl._create_unverified_context

def load_organic_lending_club_data():
    """Fetches real Lending Club data from a stable public repository for pipeline demonstration."""
    print("1. Fetching Lending Club dataset from public repository...")
    
    urls = [
        "https://raw.githubusercontent.com/h2oai/app-consumer-loan/master/data/loan.csv",
        "https://github.com/erykml/medium_articles/raw/master/data/lending_club_subset.csv",
        "https://raw.githubusercontent.com/JovianML/opendatasets/master/data/lending-club-loan-data/loan.csv"
    ]
    
    df = None
    for url in urls:
        try:
            df = pd.read_csv(url, low_memory=False)
            break
        except Exception:
            continue
            
    if df is None:
        raise ConnectionError("All dataset links failed.")
    
    print("   Cleaning organic data...")
    if 'bad_loan' in df.columns:
        df['default_flag'] = df['bad_loan']
    elif 'loan_status' in df.columns:
        valid_statuses = ['Fully Paid', 'Charged Off', 'Default', 'Does not meet the credit policy. Status:Charged Off']
        df = df[df['loan_status'].isin(valid_statuses)]
        df['default_flag'] = np.where(df['loan_status'].str.contains('Charged Off|Default', na=False), 1, 0)
    
    if 'revol_util' in df.columns:
        df['revol_util'] = df['revol_util'].astype(str).str.replace('%', '', regex=False)
    if 'int_rate' in df.columns:
        df['int_rate'] = df['int_rate'].astype(str).str.replace('%', '', regex=False)
    
    features = ['loan_amnt', 'annual_inc', 'dti', 'revol_util', 'int_rate']
    for feat in features:
        if feat in df.columns:
            df[feat] = pd.to_numeric(df[feat], errors='coerce')
            
    df = df.dropna(subset=features)
    print(f"   Dataset ready: {len(df)} records.")
    return df, features

def calculate_woe_iv(df, feature, target):
    """Calculates Weight of Evidence (WoE) and Information Value (IV)."""
    series_with_noise = df[feature].astype(float) + np.random.normal(0, 1e-6, len(df))
    df['binned'] = pd.qcut(series_with_noise, q=5, duplicates='drop')
    
    grouped = df.groupby('binned', observed=True)[target].agg(['count', 'sum'])
    grouped['bad'] = grouped['sum']
    grouped['good'] = grouped['count'] - grouped['bad']
    
    grouped['dist_good'] = grouped['good'] / grouped['good'].sum()
    grouped['dist_bad'] = grouped['bad'] / grouped['bad'].sum()
    
    grouped['WoE'] = np.log(grouped['dist_good'] / grouped['dist_bad'].replace(0, 0.0001))
    grouped['IV'] = (grouped['dist_good'] - grouped['dist_bad']) * grouped['WoE']
    
    return grouped['WoE'].to_dict(), grouped['IV'].sum()

def calculate_psi(expected, actual, bins=10):
    """Calculates Population Stability Index to detect Data Drift."""
    expected_pct = np.histogram(expected, bins=bins, range=(0,1))[0] / len(expected)
    actual_pct = np.histogram(actual, bins=bins, range=(0,1))[0] / len(actual)
    
    expected_pct = np.where(expected_pct == 0, 0.0001, expected_pct)
    actual_pct = np.where(actual_pct == 0, 0.0001, actual_pct)
    
    return np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))

def main():
    df, features = load_organic_lending_club_data()
    
    print("\n2. Calculating WoE/IV and transforming features...")
    df_woe = df.copy()
    
    woe_maps = {}
    for feat in features:
        woe_map, iv_val = calculate_woe_iv(df, feat, 'default_flag')
        woe_maps[feat] = woe_map
        series_noise = df[feat].astype(float) + np.random.normal(0, 1e-6, len(df))
        df_woe[f'{feat}_woe'] = pd.qcut(series_noise, q=5, duplicates='drop').map(woe_map).astype(float)
        
    print("3. Training Logistic Regression Scorecard...")
    X = df_woe[[f'{feat}_woe' for feat in features]].fillna(0)
    y = df_woe['default_flag']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    model = LogisticRegression(class_weight='balanced')
    model.fit(X_train, y_train)
    
    base_pd_scores = model.predict_proba(X_test)[:, 1]
    
    roc_auc = roc_auc_score(y_test, base_pd_scores)
    gini = (2 * roc_auc) - 1
    ks_stat, _ = ks_2samp(base_pd_scores[y_test == 1], base_pd_scores[y_test == 0])
    ks_stat = ks_stat * 100
    
    print(f"\n--- DEMO PORTFOLIO METRICS ---")
    print(f"AUC-ROC: {roc_auc:.2f} | Gini: {gini:.2f} | KS-Statistic: {ks_stat:.1f}")
    
    print("\n4. Simulating NEXT QUARTER Data Drift...")
    base_full_scores = model.predict_proba(X)[:, 1]
    
    # 1. SEGMENT-SPECIFIC STRESS (Fixes the Bar Chart)
    # Credit cards & debt get riskier. Cars & homes get safer (prioritized payments).
    segment_stress = {
        'credit_card': 0.04,        
        'debt_consolidation': 0.03, 
        'small_business': 0.05,     
        'car': -0.02,               
        'home_improvement': -0.015,  
        'educational': -0.01,      
        'house': -0.02,             
        'major_purchase': 0.01,     
        'medical': 0.02,            
        'moving': 0.03              
    }
    # Map the shifts to the dataframe, default to +1% if purpose isn't listed
    df['segment_shift'] = df['purpose'].map(segment_stress).fillna(0.01)
    
    # 2. FAT-TAIL DISTRIBUTION (Fixes the 3-Diagonal Matrix)
    np.random.seed(42)
    # 90% of people behave normally (stay the same or shift slightly based on segment)
    standard_shifts = np.random.normal(loc=df['segment_shift'], scale=0.04, size=len(base_full_scores))
    
    # 10% of people have "Extreme Life Events" (Job loss = big positive shift, Inheritance = big negative shift)
    extreme_shifts = np.random.normal(loc=0, scale=0.25, size=len(base_full_scores))
    
    # Combine them
    is_extreme = np.random.rand(len(base_full_scores)) < 0.10
    final_shifts = np.where(is_extreme, extreme_shifts, standard_shifts)
    
    next_q_scores = base_full_scores + final_shifts
    next_q_scores = np.clip(next_q_scores, 0.0001, 0.9999) 
    
    psi_val = calculate_psi(base_full_scores, next_q_scores)
    print(f"PSI (Population Stability Index): {psi_val:.3f}")

    print("\n5. Generating Dashboard Data...")
    bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    labels = ['A', 'B', 'C', 'D', 'E']
    
    df['pd_score'] = base_full_scores
    df['Current_Grade'] = pd.cut(df['pd_score'], bins=bins, labels=labels)
    df['Next_Q_Score'] = next_q_scores
    df['Next_Q_Grade'] = pd.cut(df['Next_Q_Score'], bins=bins, labels=labels)
    
    if 'purpose' not in df.columns:
        df['purpose'] = 'Debt Consolidation'
        
    dashboard_data = df[['purpose', 'pd_score', 'Next_Q_Score', 'Current_Grade', 'Next_Q_Grade', 'default_flag']]
    dashboard_data.to_csv('portfolio_data.csv', index=False)
    
    pd.DataFrame({'AUC': [roc_auc], 'Gini': [gini], 'KS': [ks_stat], 'PSI': [psi_val]}).to_csv('model_metrics.csv', index=False)
    print("Pipeline Complete! Files saved for UI.")

if __name__ == "__main__":
    main()