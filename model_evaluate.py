"""
Model Evaluation Module - STraffic Project
Avalia modelos treinados no conjunto de teste.
Gera métricas, tabelas e gráficos.
"""

import pandas as pd
import numpy as np
import os
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# Configurações
DATA_DIR = 'data/processed'
MODELS_DIR = 'models'
VIZ_DIR = 'visualizations'
os.makedirs(VIZ_DIR, exist_ok=True)

# ============================================================================
# 1. CARREGAR DADOS DE TESTE
# ============================================================================
def load_test_data():
    print("\n" + "="*70)
    print("  CARREGANDO DADOS DE TESTE")
    print("="*70)
    test_df = pd.read_csv(f'{DATA_DIR}/test.csv')
    # Garantir que date_time seja datetime (útil para Prophet)
    test_df['date_time'] = pd.to_datetime(test_df['date_time'])
    print(f"  ✓ Test set: {len(test_df):,} registros")
    return test_df

# ============================================================================
# 2. PREPARAR FEATURES (exceto Prophet)
# ============================================================================
def prepare_features(test_df, target_col):
    """Retorna X_test (features) e y_test (target)."""
    exclude = ['date_time', 'congestion_label']
    if target_col == 'traffic_volume':
        pass
    else:
        exclude.append('traffic_volume')
    feature_cols = [c for c in test_df.columns if c not in exclude and c != target_col]
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]
    return X_test, y_test, feature_cols

# ============================================================================
# 3. AVALIAÇÃO DOS MODELOS DE REGRESSÃO
# ============================================================================
def evaluate_regression_models(test_df):
    print("\n" + "="*70)
    print("  AVALIAÇÃO - MODELOS DE REGRESSÃO (TESTE)")
    print("="*70)

    # Lista de arquivos de regressão (ignorar classificadores)
    reg_files = [f for f in os.listdir(MODELS_DIR) if f.endswith('_reg.pkl')]
    # Ordem específica para exibição
    reg_files.sort()

    results = []
    predictions = {}

    # Para modelos comuns (usam X_test)
    X_test, y_test, _ = prepare_features(test_df, target_col='traffic_volume')

    for model_file in reg_files:
        model_path = os.path.join(MODELS_DIR, model_file)
        model_name = model_file.replace('_reg.pkl', '').replace('_', ' ').title()

        # Carregar modelo
        with open(model_path, 'rb') as f:
            model = pickle.load(f)

        print(f"\n  Avaliando {model_name}...")

        # Se for Prophet, precisa usar apenas datas
        if 'Prophet' in model_name:
            # Preparar dados para Prophet
            prophet_test = test_df[['date_time', 'traffic_volume']].rename(
                columns={'date_time': 'ds', 'traffic_volume': 'y'})
            y_pred = model.predict(prophet_test[['ds']])['yhat'].values
            y_true = prophet_test['y'].values
        else:
            # Demais modelos: usar X_test
            y_pred = model.predict(X_test)
            y_true = y_test.values

        predictions[model_name] = y_pred

        # Métricas
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)

        # MAPE (evitar divisão por zero)
        mask = y_true != 0
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

        results.append({
            'Model': model_name,
            'RMSE': rmse,
            'MAE': mae,
            'R² Score': r2,
            'MAPE (%)': mape
        })

        print(f"    RMSE: {rmse:.2f}")
        print(f"    MAE: {mae:.2f}")
        print(f"    R²: {r2:.4f}")
        print(f"    MAPE: {mape:.2f}%")

    # Tabela comparativa
    results_df = pd.DataFrame(results)
    print("\n" + "="*70)
    print("  REGRESSÃO - PERFORMANCE NO TESTE")
    print("="*70)
    print(results_df.to_string(index=False))
    results_df.to_csv(os.path.join(MODELS_DIR, 'test_regression_results.csv'), index=False)

    # Gráficos
    plot_regression_comparison(results_df)
    plot_predictions_vs_actual(y_true, predictions)
    plot_residuals(y_true, predictions)

# ============================================================================
# 4. AVALIAÇÃO DOS MODELOS DE CLASSIFICAÇÃO
# ============================================================================
def evaluate_classification_models(test_df):
    print("\n" + "="*70)
    print("  AVALIAÇÃO - MODELOS DE CLASSIFICAÇÃO (TESTE)")
    print("="*70)

    clf_files = [f for f in os.listdir(MODELS_DIR) if f.endswith('_clf.pkl')]
    clf_files.sort()

    # Preparar features e target para classificação
    X_test, y_test, _ = prepare_features(test_df, target_col='congestion_label')

    results = []
    predictions = {}

    for model_file in clf_files:
        model_path = os.path.join(MODELS_DIR, model_file)
        model_name = model_file.replace('_clf.pkl', '').replace('_', ' ').title()

        with open(model_path, 'rb') as f:
            model = pickle.load(f)

        print(f"\n  Avaliando {model_name}...")
        y_pred = model.predict(X_test)
        predictions[model_name] = y_pred

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

        results.append({
            'Model': model_name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1
        })

        print(f"    Accuracy: {acc:.4f}")
        print(f"    Precision: {prec:.4f}")
        print(f"    Recall: {rec:.4f}")
        print(f"    F1-Score: {f1:.4f}")

        # Classification report (opcional)
        print("\n    Classification Report:")
        print(classification_report(y_test, y_pred,
                                    target_names=['Low', 'Medium', 'High'],
                                    zero_division=0))

    results_df = pd.DataFrame(results)
    print("\n" + "="*70)
    print("  CLASSIFICAÇÃO - PERFORMANCE NO TESTE")
    print("="*70)
    print(results_df.to_string(index=False))
    results_df.to_csv(os.path.join(MODELS_DIR, 'test_classification_results.csv'), index=False)

    plot_classification_comparison(results_df)
    plot_confusion_matrices(y_test, predictions)

# ============================================================================
# 5. FUNÇÕES DE VISUALIZAÇÃO (adaptadas)
# ============================================================================
def plot_regression_comparison(results_df):
    print("\n  Gerando gráfico de comparação de regressão...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    metrics = ['RMSE', 'MAE', 'R² Score', 'MAPE (%)']
    colors = ['steelblue', 'coral', 'green', 'purple']

    for idx, (metric, color) in enumerate(zip(metrics, colors)):
        ax = axes[idx // 2, idx % 2]
        data = results_df.sort_values(metric, ascending=(metric != 'R² Score'))
        ax.barh(data['Model'], data[metric], color=color, edgecolor='black')
        ax.set_xlabel(metric, fontsize=11, fontweight='bold')
        ax.set_ylabel('Model', fontsize=11, fontweight='bold')
        ax.set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
        for i, v in enumerate(data[metric]):
            ax.text(v, i, f' {v:.2f}', va='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{VIZ_DIR}/regression_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("    ✓ Saved: regression_comparison.png")

def plot_predictions_vs_actual(y_test, predictions):
    print("\n  Gerando gráfico predito vs real...")
    n_models = len(predictions)
    cols = min(3, n_models)
    rows = (n_models + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6*cols, 5*rows))
    if n_models == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for idx, (model_name, y_pred) in enumerate(predictions.items()):
        ax = axes[idx]
        ax.scatter(y_test, y_pred, alpha=0.3, s=10)
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect')
        r2 = r2_score(y_test, y_pred)
        ax.text(0.05, 0.95, f'R² = {r2:.4f}', transform=ax.transAxes, fontsize=11,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        ax.set_xlabel('Actual Traffic Volume')
        ax.set_ylabel('Predicted Traffic Volume')
        ax.set_title(model_name)
        ax.legend()
        ax.grid(True, alpha=0.3)

    # Esconder eixos extras
    for idx in range(n_models, len(axes)):
        axes[idx].set_visible(False)
    plt.tight_layout()
    plt.savefig(f'{VIZ_DIR}/predictions_vs_actual.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("    ✓ Saved: predictions_vs_actual.png")

def plot_residuals(y_test, predictions):
    print("\n  Gerando gráfico de resíduos...")
    n_models = len(predictions)
    cols = min(3, n_models)
    rows = (n_models + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6*cols, 5*rows))
    if n_models == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for idx, (model_name, y_pred) in enumerate(predictions.items()):
        ax = axes[idx]
        residuals = y_test - y_pred
        ax.scatter(y_pred, residuals, alpha=0.3, s=10)
        ax.axhline(y=0, color='r', linestyle='--', linewidth=2)
        ax.set_xlabel('Predicted Values')
        ax.set_ylabel('Residuals')
        ax.set_title(f'{model_name} - Residual Plot')
        ax.grid(True, alpha=0.3)

    for idx in range(n_models, len(axes)):
        axes[idx].set_visible(False)
    plt.tight_layout()
    plt.savefig(f'{VIZ_DIR}/residual_plots.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("    ✓ Saved: residual_plots.png")

def plot_classification_comparison(results_df):
    print("\n  Gerando gráfico de comparação de classificação...")
    fig, ax = plt.subplots(figsize=(14, 8))
    x = np.arange(len(results_df))
    width = 0.2
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    colors = ['steelblue', 'coral', 'green', 'purple']

    for i, (metric, color) in enumerate(zip(metrics, colors)):
        offset = width * (i - 1.5)
        ax.bar(x + offset, results_df[metric], width, label=metric, color=color, edgecolor='black')

    ax.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Classification Models Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(results_df['Model'])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1.1])
    plt.tight_layout()
    plt.savefig(f'{VIZ_DIR}/classification_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("    ✓ Saved: classification_comparison.png")

def plot_confusion_matrices(y_test, predictions):
    print("\n  Gerando matrizes de confusão...")
    n_models = len(predictions)
    fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 5))
    if n_models == 1:
        axes = [axes]
    class_labels = ['Low', 'Medium', 'High']

    for idx, (model_name, y_pred) in enumerate(predictions.items()):
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_labels, yticklabels=class_labels, ax=axes[idx], cbar=True)
        axes[idx].set_xlabel('Predicted', fontsize=11, fontweight='bold')
        axes[idx].set_ylabel('Actual', fontsize=11, fontweight='bold')
        axes[idx].set_title(f'{model_name}\nConfusion Matrix', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{VIZ_DIR}/confusion_matrices.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("    ✓ Saved: confusion_matrices.png")

# ============================================================================
# 6. MAIN
# ============================================================================
def main():
    print("\n" + "="*70)
    print("  AVALIAÇÃO DE MODELOS NO CONJUNTO DE TESTE")
    print("="*70)

    test_df = load_test_data()

    # Avaliação regressão
    evaluate_regression_models(test_df)

    # Avaliação classificação
    evaluate_classification_models(test_df)

    print("\n" + "="*70)
    print("  ✅ AVALIAÇÃO CONCLUÍDA")
    print(f"  Resultados salvos em: {MODELS_DIR}/")
    print(f"  Gráficos salvos em: {VIZ_DIR}/")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()