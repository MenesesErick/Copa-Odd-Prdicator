import pandas as pd
import os

def criar_features():
    print("Iniciando a Engenharia de Variáveis (Feature Engineering)...")
    
    # 1. Configurar caminhos absolutos (à prova de falhas!)
    diretorio_src = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(diretorio_src)
    
    caminho_entrada = os.path.join(base_dir, 'data', 'processed', 'base_com_elo.csv')
    caminho_saida = os.path.join(base_dir, 'data', 'processed', 'dataset_treino.csv')
    
    if not os.path.exists(caminho_entrada):
        print(f"Erro: Arquivo não encontrado em:\n{caminho_entrada}")
        return
        
    # 2. Carregar a base com os Elos
    df = pd.read_csv(caminho_entrada)
    
    # 3. Criar a variável Alvo (Target: 2 = Home Win, 1 = Draw, 0 = Away Win)
    def definir_resultado(row):
        if row['home_score'] > row['away_score']:
            return 2
        elif row['home_score'] == row['away_score']:
            return 1
        else:
            return 0
            
    df['resultado'] = df.apply(definir_resultado, axis=1)
    
    # 4. Criar a Feature principal: Diferença de Elo
    # Um número positivo alto significa que o mandante é muito favorito.
    # Um número negativo significa que o visitante é o favorito (zebra em casa).
    df['diferenca_elo'] = df['elo_home'] - df['elo_away']
    
    # Transformar a coluna 'neutral' (campo neutro) de booleano para número (1 ou 0)
    df['is_neutral'] = df['neutral'].astype(int)
    
    # 5. Selecionar apenas as colunas numéricas que a IA vai usar para aprender
    # Nós guardamos os nomes dos times e datas apenas para referência humana, a IA não os lerá
    colunas_finais = [
        'date', 'home_team', 'away_team', # Referência
        'elo_home', 'elo_away', 'diferenca_elo', 'is_neutral', # Features (O que a IA usa para prever)
        'resultado' # Target (O que a IA tenta acertar)
    ]
    
    df_final = df[colunas_finais].copy()
    
    # Eliminar qualquer linha que tenha ficado com dados nulos por precaução
    df_final = df_final.dropna()
    
    # 6. Salvar o dataset final de treino
    df_final.to_csv(caminho_saida, index=False)
    
    print(f"Sucesso! Dataset de treinamento gerado em:\n{caminho_saida}")
    print("\nAmostra das variáveis criadas:")
    print(df_final[['home_team', 'away_team', 'diferenca_elo', 'resultado']].tail())

if __name__ == "__main__":
    criar_features()