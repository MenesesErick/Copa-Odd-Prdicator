import pandas as pd
import os

def preparar_dados_base():
    print("Iniciando a extração e limpeza dos dados...")
    
    # Descobre a pasta 'src' e sobe um nível para achar a raiz do projeto
    diretorio_src = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(diretorio_src)
    
    # Constrói os caminhos absolutos exatos
    caminho_raw = os.path.join(base_dir, 'data', 'raw', 'results.csv')
    caminho_processed = os.path.join(base_dir, 'data', 'processed', 'base_jogos.csv')
    
    if not os.path.exists(caminho_raw):
        print(f"Erro: Arquivo não encontrado no caminho absoluto:\n{caminho_raw}")
        return

    # Carregar os dados
    df = pd.read_csv(caminho_raw)
    
    # Filtrar apenas Eliminatórias e Copa do Mundo
    torneios_alvo = ['FIFA World Cup qualification', 'FIFA World Cup']
    df_filtrado = df[df['tournament'].isin(torneios_alvo)].copy()
    
    # Converter a coluna de data para o formato datetime e ordenar
    df_filtrado['date'] = pd.to_datetime(df_filtrado['date'])
    df_filtrado = df_filtrado.sort_values(by='date')
    
    # Selecionar colunas
    colunas_selecionadas = [
        'date', 'home_team', 'away_team', 'home_score', 'away_score', 'tournament', 'neutral'
    ]
    df_final = df_filtrado[colunas_selecionadas]
    
    # Limpeza e tipagem
    df_final = df_final.dropna(subset=['home_score', 'away_score'])
    df_final['home_score'] = df_final['home_score'].astype(int)
    df_final['away_score'] = df_final['away_score'].astype(int)
    
    # Salvar o arquivo processado
    os.makedirs(os.path.dirname(caminho_processed), exist_ok=True)
    df_final.to_csv(caminho_processed, index=False)
    
    print(f"Sucesso! Dados processados salvos em:\n{caminho_processed}")
    print(f"Total de partidas prontas para análise: {len(df_final)}")

if __name__ == "__main__":
    preparar_dados_base()