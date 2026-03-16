import pandas as pd
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

def treinar_modelo():
    print("A iniciar o treino do modelo de Machine Learning...")
    
    # 1. Configurar caminhos absolutos
    diretorio_src = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(diretorio_src)
    
    caminho_entrada = os.path.join(base_dir, 'data', 'processed', 'dataset_treino.csv')
    caminho_modelo = os.path.join(base_dir, 'models', 'modelo_rf_copa.pkl')
    
    if not os.path.exists(caminho_entrada):
        print(f"Erro: Ficheiro não encontrado em:\n{caminho_entrada}")
        return
        
    # 2. Carregar os dados
    df = pd.read_csv(caminho_entrada)
    
    # 3. Separar Features (X) e Target (y)
    # X são as variáveis que a IA vai usar para estudar
    X = df[['elo_home', 'elo_away', 'diferenca_elo', 'is_neutral']]
    
    # y é a resposta correta (0 = Derrota em casa, 1 = Empate, 2 = Vitória em casa)
    y = df['resultado']
    
    # 4. Dividir os dados em Treino e Teste
    # shuffle=False é importante em desporto para não "prevermos o passado com dados do futuro"
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    # 5. Inicializar o algoritmo (Random Forest)
    # n_estimators=100 significa que vamos criar 100 "árvores de decisão" diferentes para votar no resultado
    modelo = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
    
    # 6. TREINAR A IA (É aqui que a magia acontece)
    print("A treinar a Floresta Aleatória...")
    modelo.fit(X_train, y_train)
    
    # 7. Avaliar a precisão da IA
    previsoes = modelo.predict(X_test)
    precisao = accuracy_score(y_test, previsoes)
    
    print(f"\nConcluído! Precisão global do modelo: {precisao * 100:.2f}%")
    print("\nRelatório de Classificação:")
    print(classification_report(y_test, previsoes, target_names=['Away Win (0)', 'Draw (1)', 'Home Win (2)']))
    
    # 8. Guardar o modelo treinado na pasta models
    os.makedirs(os.path.dirname(caminho_modelo), exist_ok=True)
    joblib.dump(modelo, caminho_modelo)
    
    print(f"\nSucesso! Cérebro da IA guardado em:\n{caminho_modelo}")
    
    # --- DEMONSTRAÇÃO PRÁTICA DE ODDS ---
    print("\n--- Teste Rápido de Odds ---")
    # Vamos simular um jogo: Mandante com 1900 de Elo (ex: Espanha) vs Visitante com 1300 (ex: Haiti)
    # Diferença de 600. Não é campo neutro (0).
    exemplo_jogo = pd.DataFrame({
        'elo_home': [1900], 'elo_away': [1300], 'diferenca_elo': [600], 'is_neutral': [0]
    })
    
    # predict_proba devolve as probabilidades em percentagem
    probabilidades = modelo.predict_proba(exemplo_jogo)[0]
    
    # A ordem de saída do sklearn é a ordem das classes: 0 (Away), 1 (Draw), 2 (Home)
    prob_away = probabilidades[0]
    prob_draw = probabilidades[1]
    prob_home = probabilidades[2]
    
    print(f"Probabilidade Espanha (Casa): {prob_home*100:.1f}% -> Odd: {1/prob_home:.2f}")
    print(f"Probabilidade Empate: {prob_draw*100:.1f}% -> Odd: {1/prob_draw:.2f}")
    print(f"Probabilidade Haiti (Fora): {prob_away*100:.1f}% -> Odd: {1/prob_away:.2f}")

if __name__ == "__main__":
    treinar_modelo()