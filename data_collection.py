"""
Data Collection Module - Versão Resumida
Baixa dados de tráfego do UCI e salva localmente em CSV
"""

import pandas as pd
import os

def load_or_download_traffic_data(csv_path='data/raw/traffic_data.csv'):
    """
    Carrega dados de tráfego do CSV local ou baixa do UCI se não existir
    """
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    
    # Tenta carregar do CSV
    if os.path.exists(csv_path):
        print(f"📁 Carregando dados do arquivo: {csv_path}")
        df = pd.read_csv(csv_path)
        print(f"✅ {len(df):,} registros carregados")
        return df
    
    # Se não existe, baixa do UCI
    print("🌐 Baixando dados do UCI Repository...")
    from ucimlrepo import fetch_ucirepo
    
    metro = fetch_ucirepo(id=492)
    df = pd.concat([metro.data.features, metro.data.targets], axis=1)
    
    # Formata a coluna de data/hora
    df['date_time'] = pd.to_datetime(df['date_time'])
    
    # Salva CSV para uso futuro
    df.to_csv(csv_path, index=False)
    print(f"💾 Dados salvos em: {csv_path}")
    
    # Prints rápidos sobre os dados
    print(f"\n📊 RESUMO DOS DADOS:")
    print(f"   • Registros: {len(df):,}")
    print(f"   • Período: {df['date_time'].min()} a {df['date_time'].max()}")
    print(f"   • Tráfego: {df['traffic_volume'].min():,} a {df['traffic_volume'].max():,} veículos/hora")
    print(f"   • Colunas: {', '.join(df.columns)}")
    
    return df

if __name__ == "__main__":
    df = load_or_download_traffic_data()