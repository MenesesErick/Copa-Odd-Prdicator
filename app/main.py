import streamlit as st
import pandas as pd
import joblib
import os

# 1. Configuração da página Web
st.set_page_config(page_title="Previsor de Odds - IA", page_icon="⚽", layout="centered")

st.title("🏆 Previsor de Odds da Copa do Mundo")
st.markdown("Modelo preditivo baseado em Machine Learning (Random Forest) e Sistema de Força Elo.")

# 2. Configurar caminhos (à prova de falhas)
diretorio_app = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.dirname(diretorio_app)
caminho_modelo = os.path.join(base_dir, 'models', 'modelo_rf_copa.pkl')
caminho_dados = os.path.join(base_dir, 'data', 'processed', 'base_com_elo.csv')

# 3. Carregar o Modelo e os Dados em Cache (para a tela não ficar lenta)
@st.cache_resource
def carregar_modelo():
    return joblib.load(caminho_modelo)

@st.cache_data
def carregar_dados():
    return pd.read_csv(caminho_dados)

try:
    modelo = carregar_modelo()
    df = carregar_dados()
except Exception as e:
    st.error(f"Erro ao carregar arquivos. Verifique se você rodou as etapas anteriores. Erro: {e}")
    st.stop()

# 4. Encontrar o Elo mais recente de cada seleção
# Pega a última vez que o time apareceu como mandante para extrair seu Elo atual
ultimos_elos = df.drop_duplicates(subset=['home_team'], keep='last')[['home_team', 'elo_home']]
ultimos_elos = ultimos_elos.rename(columns={'home_team': 'selecao', 'elo_home': 'elo'}).set_index('selecao')
selecoes_disponiveis = sorted(ultimos_elos.index.tolist())

# 5. Construir a Barra Lateral de Controles
st.sidebar.header("🕹️ Configurar Partida")

# Coloquei Brasil e Argentina como padrão caso existam na base
idx_brasil = selecoes_disponiveis.index('Brazil') if 'Brazil' in selecoes_disponiveis else 0
idx_argentina = selecoes_disponiveis.index('Argentina') if 'Argentina' in selecoes_disponiveis else 1

time_casa = st.sidebar.selectbox("Seleção A (Mandante):", selecoes_disponiveis, index=idx_brasil)
time_fora = st.sidebar.selectbox("Seleção B (Visitante):", selecoes_disponiveis, index=idx_argentina)
campo_neutro = st.sidebar.checkbox("Jogo em Campo Neutro? (Copa do Mundo)", value=True)

# 6. Lógica Principal da Tela
if time_casa == time_fora:
    st.warning("⚠️ Por favor, selecione seleções diferentes.")
else:
    # Buscar a força das seleções escolhidas
    elo_casa = ultimos_elos.loc[time_casa, 'elo']
    elo_fora = ultimos_elos.loc[time_fora, 'elo']
    diferenca_elo = elo_casa - elo_fora
    
    st.write(f"### ⚔️ {time_casa} vs {time_fora}")
    
    # Mostrar os "Status" estilo videogame
    col1, col2 = st.columns(2)
    col1.metric(label=f"Pontuação Elo - {time_casa}", value=int(elo_casa))
    col2.metric(label=f"Pontuação Elo - {time_fora}", value=int(elo_fora), delta=int(-diferenca_elo), delta_color="inverse")

    # Botão de Ação
    if st.button("🔮 Calcular Probabilidades e Odds"):
        
        # Montar a tabela de 1 linha exatamente como a IA aprendeu
        entrada_ia = pd.DataFrame({
            'elo_home': [elo_casa],
            'elo_away': [elo_fora],
            'diferenca_elo': [diferenca_elo],
            'is_neutral': [1 if campo_neutro else 0]
        })
        
        # Pedir para a IA prever
        probabilidades = modelo.predict_proba(entrada_ia)[0]
        prob_fora = probabilidades[0]
        prob_empate = probabilidades[1]
        prob_casa = probabilidades[2]
        
        # Exibir o resultado final bonito
        st.markdown("---")
        st.subheader("📊 Resultados da IA")
        
        c1, c2, c3 = st.columns(3)
        with c1:
            st.info(f"**Vitória: {time_casa}**\n\nChance: {prob_casa*100:.1f}%\n\n### Odd: {1/prob_casa:.2f}")
        with c2:
            st.warning(f"**Empate**\n\nChance: {prob_empate*100:.1f}%\n\n### Odd: {1/prob_empate:.2f}")
        with c3:
            st.error(f"**Vitória: {time_fora}**\n\nChance: {prob_fora*100:.1f}%\n\n### Odd: {1/prob_fora:.2f}")

        st.caption("As Odds seguem o formato decimal europeu. Quanto menor a Odd, maior o favoritismo.")