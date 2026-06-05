"""
Data Preprocessing Module - com one-hot encoding e remoção de colunas de texto
"""

import pandas as pd
import numpy as np
import os
import pickle
from sklearn.preprocessing import StandardScaler, LabelEncoder

# ============================================================================
# 1. CARREGAR DADOS
# ============================================================================
def load_data(csv_path='data/raw/traffic_data.csv'):
    print(f"📁 Carregando {csv_path}...")
    df = pd.read_csv(csv_path)
    df['date_time'] = pd.to_datetime(df['date_time'])
    print(f"✅ {len(df):,} registros carregados\n")
    return df

# ============================================================================
# 2. FEATURE ENGINEERING
# ============================================================================
def engineer_features(df):
    print("🔧 Criando features temporais e climáticas...")
    df = df.copy().sort_values('date_time')
    
    # Temporais
    df['hour'] = df['date_time'].dt.hour
    df['day_of_week'] = df['date_time'].dt.dayofweek
    df['month'] = df['date_time'].dt.month
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['is_rush_hour'] = (
        ((df['hour'] >= 7) & (df['hour'] <= 9)) |
        ((df['hour'] >= 16) & (df['hour'] <= 19))
    ).astype(int)
    
    # Categóricas (serão one-hot depois)
    df['time_of_day'] = pd.cut(df['hour'], bins=[-1, 6, 12, 18, 24],
                               labels=['Night', 'Morning', 'Afternoon', 'Evening'])
    df['season'] = pd.cut(df['month'], bins=[0, 3, 6, 9, 12],
                          labels=['Winter', 'Spring', 'Summer', 'Fall'])
    
    # Temperatura e clima
    df['temp_celsius'] = df['temp'] - 273.15
    df['bad_weather'] = ((df['rain_1h'] > 2) | (df['snow_1h'] > 1)).astype(int)
    
    # Feriado: cria flag binária e remove a coluna original de texto
    df['is_holiday'] = (df['holiday'] != 'None').astype(int)
    
    # Remove colunas de texto que não serão usadas
    df = df.drop(['holiday', 'weather_description'], axis=1)
    
    # Lags e médias móveis
    print("   - Criando lags e médias móveis...")
    df['traffic_prev_hour'] = df['traffic_volume'].shift(1)
    df['traffic_prev_day'] = df['traffic_volume'].shift(24)
    df['traffic_rolling_mean_24h'] = df['traffic_volume'].rolling(window=24, min_periods=1).mean()
    
    for col in ['traffic_prev_hour', 'traffic_prev_day', 'traffic_rolling_mean_24h']:
        df[col] = df[col].ffill().fillna(0)
    
    print(f"   ✓ Total de features antes do one-hot: {df.shape[1]}")
    return df

# ============================================================================
# 3. TARGET DE CLASSIFICAÇÃO
# ============================================================================
def create_target(df):
    print("\n🏷️ Criando rótulos de congestionamento...")
    q33 = df['traffic_volume'].quantile(0.33)
    q67 = df['traffic_volume'].quantile(0.67)
    df['congestion_level'] = pd.cut(df['traffic_volume'],
                                    bins=[-np.inf, q33, q67, np.inf],
                                    labels=['Low', 'Medium', 'High'])
    dist = df['congestion_level'].value_counts(normalize=True) * 100
    print("\n📊 Distribuição do congestionamento:")
    for level, pct in dist.items():
        print(f"   {level}: {pct:.1f}%")
    return df

# ============================================================================
# 4. ONE-HOT ENCODING (apenas colunas categóricas restantes)
# ============================================================================
def apply_onehot(df):
    categorical_cols = ['weather_main', 'time_of_day', 'season']
    print(f"\n🔢 Aplicando one-hot encoding em: {categorical_cols}")
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    print(f"   ✓ Total de colunas após one-hot: {df.shape[1]}")
    return df

# ============================================================================
# 5. DIVISÃO TEMPORAL
# ============================================================================
def temporal_split(df, train_ratio=0.7, val_ratio=0.15):
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    train = df.iloc[:train_end].copy()
    val = df.iloc[train_end:val_end].copy()
    test = df.iloc[val_end:].copy()
    print(f"\n📅 Divisão temporal:")
    print(f"   Treino: {len(train):,} ({len(train)/n*100:.0f}%)")
    print(f"   Validação: {len(val):,} ({len(val)/n*100:.0f}%)")
    print(f"   Teste: {len(test):,} ({len(test)/n*100:.0f}%)")
    return train, val, test

# ============================================================================
# 6. LABEL ENCODING DO TARGET
# ============================================================================
def label_encode_target(train, val, test):
    le = LabelEncoder()
    train['congestion_label'] = le.fit_transform(train['congestion_level'])
    val['congestion_label'] = le.transform(val['congestion_level'])
    test['congestion_label'] = le.transform(test['congestion_level'])
    # Remover coluna original categórica
    train = train.drop('congestion_level', axis=1)
    val = val.drop('congestion_level', axis=1)
    test = test.drop('congestion_level', axis=1)
    return train, val, test, le

# ============================================================================
# 7. NORMALIZAÇÃO
# ============================================================================
def normalize_features(train, val, test, exclude_cols):
    num_cols = train.select_dtypes(include=[np.number]).columns
    num_cols = [c for c in num_cols if c not in exclude_cols]
    scaler = StandardScaler()
    train[num_cols] = scaler.fit_transform(train[num_cols])
    val[num_cols] = scaler.transform(val[num_cols])
    test[num_cols] = scaler.transform(test[num_cols])
    print(f"\n📏 Normalização aplicada em {len(num_cols)} features numéricas.")
    return train, val, test, scaler

# ============================================================================
# 8. SALVAR
# ============================================================================
def save_processed(train, val, test, scaler, label_encoder, output_dir='data/processed'):
    os.makedirs(output_dir, exist_ok=True)
    train.to_csv(f'{output_dir}/train.csv', index=False)
    val.to_csv(f'{output_dir}/val.csv', index=False)
    test.to_csv(f'{output_dir}/test.csv', index=False)
    with open(f'{output_dir}/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    with open(f'{output_dir}/label_encoder.pkl', 'wb') as f:
        pickle.dump(label_encoder, f)
    print(f"\n💾 Arquivos salvos em '{output_dir}/'")

# ============================================================================
# MAIN
# ============================================================================
def main():
    print("\n" + "="*70)
    print("  PREPROCESSING COMPLETO (COM ONE-HOT ENCODING)")
    print("="*70 + "\n")
    
    df = load_data()
    df = engineer_features(df)
    df = create_target(df)
    df = apply_onehot(df)
    
    train, val, test = temporal_split(df)
    train, val, test, le = label_encode_target(train, val, test)
    
    exclude = ['date_time', 'traffic_volume', 'congestion_label']
    train, val, test, scaler = normalize_features(train, val, test, exclude)
    
    save_processed(train, val, test, scaler, le)
    
    print("\n" + "="*70)
    print("  ✓ PREPROCESSING CONCLUÍDO")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()