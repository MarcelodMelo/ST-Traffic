"""
Model Training Module - STraffic Project
Com timer para SVR (relógio atualizando a cada segundo)
"""

import pandas as pd
import numpy as np
import os
import pickle
import time
import sys
import threading
import warnings
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns

# Prophet
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    print("⚠️ Prophet não instalado. Instale com: pip install prophet")

# XGBoost
try:
    from xgboost import XGBRegressor, XGBClassifier
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("⚠️ XGBoost não instalado. Instale com: pip install xgboost")

warnings.filterwarnings('ignore')

DATA_DIR = 'data/processed'
MODELS_DIR = 'models'
VIZ_DIR = 'visualizations'
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(VIZ_DIR, exist_ok=True)

# ============================================================================
# CARREGAR DADOS
# ============================================================================
def load_data():
    print("\n" + "="*70)
    print("  CARREGANDO DADOS PROCESSADOS")
    print("="*70)
    train = pd.read_csv(f'{DATA_DIR}/train.csv')
    val = pd.read_csv(f'{DATA_DIR}/val.csv')
    test = pd.read_csv(f'{DATA_DIR}/test.csv')
    print(f"  ✓ Treino: {len(train):,}")
    print(f"  ✓ Validação: {len(val):,}")
    print(f"  ✓ Teste: {len(test):,}")
    return train, val, test

def prepare_features_target(train, val, test, target_col):
    """Retorna features (todas numéricas) e target."""
    exclude = ['date_time', 'congestion_label']
    if target_col == 'traffic_volume':
        pass
    else:
        exclude.append('traffic_volume')
    
    feature_cols = [c for c in train.columns if c not in exclude and c != target_col]
    X_train = train[feature_cols]
    X_val = val[feature_cols]
    X_test = test[feature_cols]
    y_train = train[target_col]
    y_val = val[target_col]
    y_test = test[target_col]
    
    print(f"  Features: {len(feature_cols)}")
    print(f"  Target: {target_col}")
    return X_train, y_train, X_val, y_val, X_test, y_test, feature_cols

# ============================================================================
# SVR COM TIMER (relógio rodando)
# ============================================================================
def train_svr_with_timer(model, X_train, y_train, kernel_name):
    """Treina SVR e mostra tempo decorrido a cada segundo."""
    stop_timer = False
    start_time = time.perf_counter()
    
    def timer_printer():
        while not stop_timer:
            elapsed = time.perf_counter() - start_time
            # \r para sobrescrever a mesma linha
            print(f"\r    ⏳ Treinando SVR ({kernel_name})... tempo decorrido: {elapsed:.1f} s", end="", flush=True)
            time.sleep(1)
    
    thread = threading.Thread(target=timer_printer)
    thread.start()
    
    try:
        model.fit(X_train, y_train)
    finally:
        stop_timer = True
        thread.join()
        elapsed = time.perf_counter() - start_time
        # Limpa a linha e mostra conclusão
        print(f"\r    ✅ Treinamento SVR ({kernel_name}) concluído em {elapsed:.2f} s.          ")
    
    return elapsed

def train_svr_kernels(X_train, y_train, X_val, y_val, feature_names):
    """Treina SVR com kernels linear, poly, rbf, mostrando timer."""
    kernels = ['linear', 'poly', 'rbf']
    results = []
    trained = {}
    
    for kernel in kernels:
        print(f"\n  Treinando SVR com kernel='{kernel}'...")
        sys.stdout.flush()
        
        model = SVR(kernel=kernel, C=1.0, epsilon=0.1, cache_size=500, max_iter=-1)
        
        # Treina com timer
        train_time = train_svr_with_timer(model, X_train, y_train, kernel)
        
        print(f"    Calculando predições...")
        pred_start = time.perf_counter()
        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)
        pred_time = time.perf_counter() - pred_start
        total_time = train_time + pred_time
        
        train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
        val_rmse = np.sqrt(mean_squared_error(y_val, val_pred))
        train_r2 = r2_score(y_train, train_pred)
        val_r2 = r2_score(y_val, val_pred)
        val_mae = mean_absolute_error(y_val, val_pred)
        
        print(f"    Train RMSE: {train_rmse:.2f} | Val RMSE: {val_rmse:.2f}")
        print(f"    Train R²: {train_r2:.4f} | Val R²: {val_r2:.4f}")
        print(f"    ⏱️  Tempo total: {total_time:.2f} s (treino: {train_time:.2f} s, pred: {pred_time:.2f} s)")
        
        model_name = f"SVR_{kernel}"
        results.append({
            'Model': model_name,
            'Train RMSE': train_rmse,
            'Val RMSE': val_rmse,
            'Train R²': train_r2,
            'Val R²': val_r2,
            'Val MAE': val_mae,
            'Train Time (s)': round(train_time, 2),
            'Pred Time (s)': round(pred_time, 2),
            'Total Time (s)': round(total_time, 2)
        })
        
        with open(f'{MODELS_DIR}/svr_{kernel}_reg.pkl', 'wb') as f:
            pickle.dump(model, f)
        trained[model_name] = model
    
    return results, trained

# ============================================================================
# PROPHET (univariate)
# ============================================================================
def train_prophet(train_df, val_df, test_df):
    print("\n" + "="*70)
    print("  TREINAMENTO - PROPHET (Série Temporal Univariada)")
    print("="*70)
    
    if not PROPHET_AVAILABLE:
        print("  ⚠️ Prophet não instalado. Pulando...")
        return None
    
    train_prophet = train_df[['date_time', 'traffic_volume']].rename(
        columns={'date_time': 'ds', 'traffic_volume': 'y'})
    val_prophet = val_df[['date_time', 'traffic_volume']].rename(
        columns={'date_time': 'ds', 'traffic_volume': 'y'})
    test_prophet = test_df[['date_time', 'traffic_volume']].rename(
        columns={'date_time': 'ds', 'traffic_volume': 'y'})
    
    print("  Treinando Prophet... (pode levar alguns segundos)")
    start = time.perf_counter()
    model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=True)
    model.fit(train_prophet)
    train_time = time.perf_counter() - start
    
    pred_start = time.perf_counter()
    train_pred = model.predict(train_prophet[['ds']])['yhat'].values
    val_pred = model.predict(val_prophet[['ds']])['yhat'].values
    pred_time = time.perf_counter() - pred_start
    total_time = train_time + pred_time
    
    train_rmse = np.sqrt(mean_squared_error(train_prophet['y'], train_pred))
    val_rmse = np.sqrt(mean_squared_error(val_prophet['y'], val_pred))
    train_r2 = r2_score(train_prophet['y'], train_pred)
    val_r2 = r2_score(val_prophet['y'], val_pred)
    val_mae = mean_absolute_error(val_prophet['y'], val_pred)
    
    print(f"    Train RMSE: {train_rmse:.2f} | Val RMSE: {val_rmse:.2f}")
    print(f"    Train R²: {train_r2:.4f} | Val R²: {val_r2:.4f}")
    print(f"    ⏱️  Tempo total: {total_time:.2f} s (treino: {train_time:.2f} s, pred: {pred_time:.2f} s)")
    
    with open(f'{MODELS_DIR}/prophet_reg.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    return {
        'name': 'Prophet',
        'train_rmse': train_rmse,
        'val_rmse': val_rmse,
        'train_r2': train_r2,
        'val_r2': val_r2,
        'val_mae': val_mae,
        'total_time': total_time
    }

# ============================================================================
# MODELOS DE REGRESSÃO (tradicionais + SVR + Prophet)
# ============================================================================
def train_regression_models(X_train, y_train, X_val, y_val, feature_names, train_df, val_df, test_df):
    print("\n" + "="*70)
    print("  TREINAMENTO - MODELOS DE REGRESSÃO")
    print("="*70)
    
    # Modelos tradicionais
    base_models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=20, 
                                               min_samples_split=5, random_state=42, n_jobs=-1),
    }
    if XGB_AVAILABLE:
        base_models['XGBoost'] = XGBRegressor(n_estimators=100, max_depth=6, 
                                              learning_rate=0.1, random_state=42, verbosity=0)
    
    results = []
    trained = {}
    
    # Treina modelos tradicionais
    for name, model in base_models.items():
        print(f"\n  Treinando {name}...")
        start = time.perf_counter()
        model.fit(X_train, y_train)
        train_time = time.perf_counter() - start
        
        pred_start = time.perf_counter()
        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)
        pred_time = time.perf_counter() - pred_start
        total_time = train_time + pred_time
        
        train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
        val_rmse = np.sqrt(mean_squared_error(y_val, val_pred))
        train_r2 = r2_score(y_train, train_pred)
        val_r2 = r2_score(y_val, val_pred)
        val_mae = mean_absolute_error(y_val, val_pred)
        
        results.append({
            'Model': name,
            'Train RMSE': train_rmse,
            'Val RMSE': val_rmse,
            'Train R²': train_r2,
            'Val R²': val_r2,
            'Val MAE': val_mae,
            'Train Time (s)': round(train_time, 2),
            'Pred Time (s)': round(pred_time, 2),
            'Total Time (s)': round(total_time, 2)
        })
        print(f"    Train RMSE: {train_rmse:.2f} | Val RMSE: {val_rmse:.2f}")
        print(f"    Train R²: {train_r2:.4f} | Val R²: {val_r2:.4f}")
        print(f"    ⏱️  Tempo total: {total_time:.2f} s")
        
        with open(f'{MODELS_DIR}/{name.lower().replace(" ", "_")}_reg.pkl', 'wb') as f:
            pickle.dump(model, f)
        trained[name] = model
    
    # SVR kernels (com timer)
    svr_results, svr_models = train_svr_kernels(X_train, y_train, X_val, y_val, feature_names)
    results.extend(svr_results)
    trained.update(svr_models)
    
    # Prophet
    prophet_res = train_prophet(train_df, val_df, test_df)
    if prophet_res:
        results.append({
            'Model': 'Prophet',
            'Train RMSE': prophet_res['train_rmse'],
            'Val RMSE': prophet_res['val_rmse'],
            'Train R²': prophet_res['train_r2'],
            'Val R²': prophet_res['val_r2'],
            'Val MAE': prophet_res['val_mae'],
            'Train Time (s)': round(prophet_res['total_time'], 2),
            'Pred Time (s)': 0,
            'Total Time (s)': round(prophet_res['total_time'], 2)
        })
    
    results_df = pd.DataFrame(results)
    print("\n" + "="*70)
    print("  COMPARAÇÃO REGRESSÃO (validação) com tempos")
    print("="*70)
    print(results_df.to_string(index=False))
    results_df.to_csv(f'{MODELS_DIR}/regression_results.csv', index=False)
    
    # Feature importance
    if 'Random Forest' in trained:
        plot_feature_importance(trained['Random Forest'], feature_names, 'RandomForest_Reg')
    if XGB_AVAILABLE and 'XGBoost' in trained:
        plot_feature_importance(trained['XGBoost'], feature_names, 'XGBoost_Reg')
    
    return trained

# ============================================================================
# CLASSIFICAÇÃO
# ============================================================================
def train_classification_models(X_train, y_train, X_val, y_val, feature_names):
    print("\n" + "="*70)
    print("  TREINAMENTO - MODELOS DE CLASSIFICAÇÃO")
    print("="*70)
    
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=20,
                                                min_samples_split=5, random_state=42, n_jobs=-1)
    }
    if XGB_AVAILABLE:
        models['XGBoost'] = XGBClassifier(n_estimators=100, max_depth=6,
                                          learning_rate=0.1, random_state=42, verbosity=0)
    
    results = []
    trained = {}
    
    for name, model in models.items():
        print(f"\n  Treinando {name}...")
        start = time.perf_counter()
        model.fit(X_train, y_train)
        train_time = time.perf_counter() - start
        
        pred_start = time.perf_counter()
        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)
        pred_time = time.perf_counter() - pred_start
        total_time = train_time + pred_time
        
        train_acc = accuracy_score(y_train, train_pred)
        val_acc = accuracy_score(y_val, val_pred)
        val_prec = precision_score(y_val, val_pred, average='weighted', zero_division=0)
        val_rec = recall_score(y_val, val_pred, average='weighted', zero_division=0)
        val_f1 = f1_score(y_val, val_pred, average='weighted', zero_division=0)
        
        results.append({
            'Model': name,
            'Train Acc': train_acc,
            'Val Acc': val_acc,
            'Val Precision': val_prec,
            'Val Recall': val_rec,
            'Val F1': val_f1,
            'Train Time (s)': round(train_time, 2),
            'Pred Time (s)': round(pred_time, 2),
            'Total Time (s)': round(total_time, 2)
        })
        
        print(f"    Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")
        print(f"    ⏱️  Tempo total: {total_time:.2f} s")
        
        filename = f"{name.lower().replace(' ', '_')}_clf.pkl"
        with open(f'{MODELS_DIR}/{filename}', 'wb') as f:
            pickle.dump(model, f)
        trained[name] = model
    
    results_df = pd.DataFrame(results)
    print("\n" + "="*70)
    print("  COMPARAÇÃO CLASSIFICAÇÃO (validação) com tempos")
    print("="*70)
    print(results_df.to_string(index=False))
    results_df.to_csv(f'{MODELS_DIR}/classification_results.csv', index=False)
    
    if 'Random Forest' in trained:
        plot_feature_importance(trained['Random Forest'], feature_names, 'RandomForest_Clf')
    if XGB_AVAILABLE and 'XGBoost' in trained:
        plot_feature_importance(trained['XGBoost'], feature_names, 'XGBoost_Clf')
    return trained

# ============================================================================
# FEATURE IMPORTANCE
# ============================================================================
def plot_feature_importance(model, feature_names, model_name, top_n=20):
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
        feat_imp = pd.DataFrame({'feature': feature_names, 'importance': importance})
        feat_imp = feat_imp.sort_values('importance', ascending=False).head(top_n)
        plt.figure(figsize=(12, 8))
        sns.barplot(data=feat_imp, y='feature', x='importance', palette='viridis')
        plt.title(f'Top {top_n} Feature Importances - {model_name}')
        plt.xlabel('Importance Score')
        plt.ylabel('Feature')
        plt.tight_layout()
        plt.savefig(f'{VIZ_DIR}/feature_importance_{model_name}.png', dpi=300)
        plt.close()
        print(f"  ✓ Importância salva para {model_name}")

# ============================================================================
# MAIN
# ============================================================================
def main():
    print("\n" + "="*70)
    print("  TREINAMENTO DE MODELOS - PREVISÃO DE CONGESTIONAMENTO")
    print("="*70)
    
    train, val, test = load_data()
    
    # Regressão
    print("\n" + "="*70)
    print("  TAREFA 1: REGRESSÃO - Volume de Tráfego")
    print("="*70)
    X_tr, y_tr, X_val, y_val, X_te, y_te, feats = prepare_features_target(
        train, val, test, target_col='traffic_volume'
    )
    reg_models = train_regression_models(X_tr, y_tr, X_val, y_val, feats, train, val, test)
    
    # Classificação
    print("\n" + "="*70)
    print("  TAREFA 2: CLASSIFICAÇÃO - Nível de Congestionamento")
    print("="*70)
    X_tr_clf, y_tr_clf, X_val_clf, y_val_clf, X_te_clf, y_te_clf, feats_clf = prepare_features_target(
        train, val, test, target_col='congestion_label'
    )
    clf_models = train_classification_models(X_tr_clf, y_tr_clf, X_val_clf, y_val_clf, feats_clf)
    
    print("\n" + "="*70)
    print("  ✅ TREINAMENTO CONCLUÍDO")
    print(f"  Modelos salvos em: {MODELS_DIR}/")
    print(f"  Gráficos salvos em: {VIZ_DIR}/")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()