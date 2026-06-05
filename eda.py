"""
Exploratory Data Analysis - Versão Corrigida
Cria congestion_level dinamicamente se necessário.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from scipy import stats

# Configurações de estilo
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (14, 6)
plt.rcParams['font.size'] = 10

OUTPUT_DIR = 'visualizations'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================================
# CARREGAR DADOS (e criar congestion_level se ausente)
# ============================================================================
def load_data(filepath='data/processed/full_data_for_eda.csv'):
    print("\n" + "="*70)
    print("  CARREGANDO DADOS PARA EDA")
    print("="*70)
    df = pd.read_csv(filepath)
    df['date_time'] = pd.to_datetime(df['date_time'])
    print(f"  ✓ Carregados {len(df):,} registros")
    print(f"  ✓ Período: {df['date_time'].min()} a {df['date_time'].max()}")
    
    # Se a coluna 'congestion_level' não existir, criá-la
    if 'congestion_level' not in df.columns:
        print("  ⚠️ Coluna 'congestion_level' não encontrada. Criando com base nos percentis...")
        q33 = df['traffic_volume'].quantile(0.33)
        q67 = df['traffic_volume'].quantile(0.67)
        df['congestion_level'] = pd.cut(df['traffic_volume'],
                                        bins=[-np.inf, q33, q67, np.inf],
                                        labels=['Low', 'Medium', 'High'])
        print(f"     Percentis: 33% = {q33:.0f}, 67% = {q67:.0f}")
    return df

# ============================================================================
# 1. DISTRIBUIÇÃO DO TRÁFEGO
# ============================================================================
def plot_traffic_distribution(df):
    print("\n  Gerando: Distribuição do tráfego...")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    axes[0].hist(df['traffic_volume'], bins=50, alpha=0.7, color='steelblue', edgecolor='black', density=True)
    kde = stats.gaussian_kde(df['traffic_volume'])
    x_range = np.linspace(df['traffic_volume'].min(), df['traffic_volume'].max(), 100)
    axes[0].plot(x_range, kde(x_range), 'r-', linewidth=2, label='Densidade')
    axes[0].axvline(df['traffic_volume'].mean(), color='green', linestyle='--', label=f'Média: {df["traffic_volume"].mean():.0f}')
    axes[0].axvline(df['traffic_volume'].median(), color='orange', linestyle='--', label=f'Mediana: {df["traffic_volume"].median():.0f}')
    axes[0].set_xlabel('Volume de Tráfego')
    axes[0].set_ylabel('Densidade')
    axes[0].set_title('Distribuição do Volume de Tráfego')
    axes[0].legend()
    
    stats.probplot(df['traffic_volume'], dist="norm", plot=axes[1])
    axes[1].set_title('Q-Q Plot (comparação com normal)')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/traffic_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()

# ============================================================================
# 2. TRÁFEGO POR HORA DO DIA
# ============================================================================
def plot_traffic_by_hour(df):
    print("  Gerando: Tráfego por hora...")
    hourly_avg = df.groupby('hour')['traffic_volume'].agg(['mean', 'std'])
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(hourly_avg.index, hourly_avg['mean'], marker='o', linewidth=2.5, markersize=8, label='Média')
    ax.fill_between(hourly_avg.index,
                    hourly_avg['mean'] - hourly_avg['std'],
                    hourly_avg['mean'] + hourly_avg['std'],
                    alpha=0.3, label='± 1 Desvio')
    for h in [7,8,9]:
        ax.axvspan(h-0.5, h+0.5, color='orange', alpha=0.2)
    for h in [16,17,18,19]:
        ax.axvspan(h-0.5, h+0.5, color='red', alpha=0.2)
    ax.set_xlabel('Hora do dia')
    ax.set_ylabel('Volume de tráfego médio')
    ax.set_title('Tráfego por hora (laranja: rush matutino, vermelho: rush vespertino)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/traffic_by_hour.png', dpi=300)
    plt.close()

# ============================================================================
# 3. TRÁFEGO POR DIA DA SEMANA (sintaxe seaborn atualizada)
# ============================================================================
def plot_traffic_by_weekday(df):
    print("  Gerando: Tráfego por dia da semana...")
    df['day_name'] = df['date_time'].dt.day_name()
    order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
    fig, ax = plt.subplots(figsize=(14, 6))
    # Nova sintaxe: hue=day_name com legend=False
    sns.boxplot(data=df, x='day_name', y='traffic_volume', order=order, palette='Set2', hue='day_name', legend=False, ax=ax)
    ax.axvspan(4.5, 6.5, color='lightblue', alpha=0.2, label='Fim de semana')
    ax.set_xlabel('Dia da semana')
    ax.set_ylabel('Volume de tráfego')
    ax.set_title('Distribuição do tráfego por dia da semana')
    ax.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/traffic_by_weekday.png', dpi=300)
    plt.close()

# ============================================================================
# 4. MAPA DE CALOR
# ============================================================================
def plot_hourly_heatmap(df):
    print("  Gerando: Mapa de calor hora vs dia...")
    pivot = df.pivot_table(values='traffic_volume', index='day_of_week', columns='hour', aggfunc='mean')
    day_labels = ['Seg', 'Ter', 'Qua', 'Qui', 'Sex', 'Sáb', 'Dom']
    fig, ax = plt.subplots(figsize=(16, 8))
    sns.heatmap(pivot, cmap='YlOrRd', annot=False, cbar_kws={'label': 'Tráfego médio'},
                yticklabels=day_labels, ax=ax)
    ax.set_xlabel('Hora do dia')
    ax.set_ylabel('Dia da semana')
    ax.set_title('Tráfego médio por hora e dia da semana')
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/hourly_heatmap.png', dpi=300)
    plt.close()

# ============================================================================
# 5. IMPACTO DE FERIADOS
# ============================================================================
def plot_holiday_impact(df):
    print("  Gerando: Impacto de feriados...")
    df['is_holiday'] = (df['holiday'] != 'None').astype(bool)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.boxplot(data=df, x='is_holiday', y='traffic_volume', palette='Set1', hue='is_holiday', legend=False, ax=axes[0])
    axes[0].set_xticks([0,1])
    axes[0].set_xticklabels(['Dia normal', 'Feriado'])
    axes[0].set_xlabel('Tipo de dia')
    axes[0].set_ylabel('Tráfego')
    axes[0].set_title('Comparação: feriado vs dia normal')
    
    df[~df['is_holiday']]['traffic_volume'].hist(bins=50, alpha=0.6, label='Dia normal', ax=axes[1], color='blue')
    df[df['is_holiday']]['traffic_volume'].hist(bins=50, alpha=0.6, label='Feriado', ax=axes[1], color='red')
    axes[1].set_xlabel('Tráfego')
    axes[1].set_ylabel('Frequência')
    axes[1].set_title('Distribuição do tráfego')
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/holiday_comparison.png', dpi=300)
    plt.close()

# ============================================================================
# 6. MATRIZ DE CORRELAÇÃO
# ============================================================================
def plot_correlation_matrix(df):
    print("  Gerando: Matriz de correlação...")
    num_cols = ['traffic_volume', 'temp', 'rain_1h', 'snow_1h', 'clouds_all',
                'hour', 'day_of_week', 'month', 'is_weekend', 'is_rush_hour',
                'temp_celsius', 'bad_weather', 'traffic_prev_hour',
                'traffic_prev_day', 'traffic_rolling_mean_24h']
    num_cols = [c for c in num_cols if c in df.columns]
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, square=True, linewidths=1, ax=ax)
    ax.set_title('Matriz de correlação (tráfego e features)')
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/correlation_matrix.png', dpi=300)
    plt.close()

# ============================================================================
# 7. IMPACTO CLIMÁTICO
# ============================================================================
def plot_weather_impact(df):
    print("  Gerando: Impacto do clima...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    temp_c = df['temp'] - 273.15
    axes[0,0].scatter(temp_c, df['traffic_volume'], alpha=0.3, s=10, color='orange')
    axes[0,0].set_xlabel('Temperatura (°C)')
    axes[0,0].set_ylabel('Tráfego')
    axes[0,0].set_title('Temperatura vs Tráfego')
    z = np.polyfit(temp_c, df['traffic_volume'], 1)
    p = np.poly1d(z)
    axes[0,0].plot(np.sort(temp_c), p(np.sort(temp_c)), "r--", linewidth=2, label='Tendência')
    axes[0,0].legend()
    
    df['rain_cat'] = pd.cut(df['rain_1h'], bins=[-0.1, 0, 1, 5, 100], labels=['Sem chuva', 'Leve', 'Moderada', 'Forte'])
    sns.boxplot(data=df, x='rain_cat', y='traffic_volume', palette='Blues', hue='rain_cat', legend=False, ax=axes[0,1])
    axes[0,1].set_xlabel('Intensidade da chuva')
    axes[0,1].set_ylabel('Tráfego')
    axes[0,1].set_title('Impacto da chuva')
    axes[0,1].tick_params(axis='x', rotation=45)
    
    df['snow_cat'] = pd.cut(df['snow_1h'], bins=[-0.1, 0, 0.5, 2, 100], labels=['Sem neve', 'Leve', 'Moderada', 'Forte'])
    sns.boxplot(data=df, x='snow_cat', y='traffic_volume', palette='winter', hue='snow_cat', legend=False, ax=axes[1,0])
    axes[1,0].set_xlabel('Intensidade da neve')
    axes[1,0].set_ylabel('Tráfego')
    axes[1,0].set_title('Impacto da neve')
    axes[1,0].tick_params(axis='x', rotation=45)
    
    weather_avg = df.groupby('weather_main')['traffic_volume'].mean().sort_values()
    weather_avg.plot(kind='barh', ax=axes[1,1], color='skyblue', edgecolor='black')
    axes[1,1].set_xlabel('Tráfego médio')
    axes[1,1].set_ylabel('Condição climática')
    axes[1,1].set_title('Tráfego por condição climática')
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/weather_impact.png', dpi=300)
    plt.close()

# ============================================================================
# 8. ESTATÍSTICAS RESUMO
# ============================================================================
def print_summary(df):
    print("\n" + "="*70)
    print("  ESTATÍSTICAS RESUMO")
    print("="*70)
    print(f"\n  Período dos dados: {df['date_time'].min()} a {df['date_time'].max()}")
    print(f"  Total de registros: {len(df):,}")
    print(f"\n  Volume de tráfego:")
    print(f"    Média: {df['traffic_volume'].mean():.0f}")
    print(f"    Mediana: {df['traffic_volume'].median():.0f}")
    print(f"    Desvio padrão: {df['traffic_volume'].std():.0f}")
    print(f"    Mínimo: {df['traffic_volume'].min()}")
    print(f"    Máximo: {df['traffic_volume'].max()}")
    
    print(f"\n  Top 5 horas com maior tráfego médio:")
    hourly = df.groupby('hour')['traffic_volume'].mean().nlargest(5)
    for h, vol in hourly.items():
        print(f"    {h:02d}:00 - {vol:.0f} veículos/hora")
    
    print(f"\n  Distribuição do congestionamento:")
    dist = df['congestion_level'].value_counts(normalize=True) * 100
    for level, pct in dist.items():
        print(f"    {level}: {pct:.1f}%")

# ============================================================================
# MAIN
# ============================================================================
def main():
    print("\n" + "="*70)
    print("  ANÁLISE EXPLORATÓRIA DE DADOS (UCI)")
    print("="*70)
    
    df = load_data()
    
    print("\n  Gerando visualizações...")
    plot_traffic_distribution(df)
    plot_traffic_by_hour(df)
    plot_traffic_by_weekday(df)
    plot_hourly_heatmap(df)
    plot_holiday_impact(df)
    plot_correlation_matrix(df)
    plot_weather_impact(df)
    
    print_summary(df)
    
    print("\n" + "="*70)
    print(f"  ✓ EDA concluído. Gráficos salvos em '{OUTPUT_DIR}/'")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()