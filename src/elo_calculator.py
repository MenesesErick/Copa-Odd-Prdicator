import pandas as pd
import os

def calcular_elo(df, k_factor=40):
    elo_ratings = {}
    elo_home_pre = []
    elo_away_pre = []
    
    for index, row in df.iterrows():
        home = row['home_team']
        away = row['away_team']
        
        if home not in elo_ratings:
            elo_ratings[home] = 1500
        if away not in elo_ratings:
            elo_ratings[away] = 1500
            
        r_home = elo_ratings[home]
        r_away = elo_ratings[away]
        
        elo_home_pre.append(r_home)
        elo_away_pre.append(r_away)
        
        expect_home = 1 / (1 + 10 ** ((r_away - r_home) / 400))
        expect_away = 1 - expect_home
        
        if row['home_score'] > row['away_score']:
            actual_home, actual_away = 1, 0
        elif row['home_score'] == row['away_score']:
            actual_home, actual_away = 0.5, 0.5
        else:
            actual_home, actual_away = 0, 1
            
        elo_ratings[home] = r_home + k_factor * (actual_home - expect_home)
        elo_ratings[away] = r_away + k_factor * (actual_away - expect_away)
        
    df['elo_home'] = [round(x, 2) for x in elo_home_pre]
    df['elo_away'] = [round(x, 2) for x in elo_away_pre]
    
    return df

def processar_elos():
    print("Iniciando cálculo do Ranking Elo histórico...")
    
    # Descobre a raiz do projeto dinamicamente
    diretorio_src = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(diretorio_src)
    
    caminho_processed = os.path.join(base_dir, 'data', 'processed', 'base_jogos.csv')
    caminho_com_elo = os.path.join(base_dir, 'data', 'processed', 'base_com_elo.csv')
    
    if not os.path.exists(caminho_processed):
        print(f"Erro: Arquivo base_jogos.csv não encontrado em:\n{caminho_processed}")
        print("Rode o arquivo data_collection.py primeiro para gerar esta base.")
        return
        
    df = pd.read_csv(caminho_processed)
    df_com_elo = calcular_elo(df)
    df_com_elo.to_csv(caminho_com_elo, index=False)
    
    print(f"Sucesso! Nova base com o Ranking Elo salva em:\n{caminho_com_elo}")
    print(df_com_elo[['date', 'home_team', 'away_team', 'elo_home', 'elo_away']].tail(5))

if __name__ == "__main__":
    processar_elos()