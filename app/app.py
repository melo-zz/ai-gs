"""
Aplicação Streamlit — Previsão de Custo de Lançamentos Espaciais
Deploy: streamlit run app/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import matplotlib.pyplot as plt
import shap

# ─── Configuração da Página ───────────────────────────────────────────────────

st.set_page_config(
    page_title="🚀 Space Launch Cost Predictor",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS customizado
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 800;
        color: #0D47A1;
        text-align: center;
        padding: 1rem 0;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #546E7A;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #1565C0, #0D47A1);
        padding: 1.2rem;
        border-radius: 12px;
        color: white;
        text-align: center;
    }
    .prediction-box {
        background: linear-gradient(135deg, #00897B, #00695C);
        padding: 2rem;
        border-radius: 16px;
        color: white;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
        margin: 1rem 0;
    }
    .info-box {
        background: #E3F2FD;
        border-left: 4px solid #1565C0;
        padding: 1rem;
        border-radius: 0 8px 8px 0;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ─── Carregamento do Modelo ────────────────────────────────────────────────────

@st.cache_resource
def load_model():
    model_path = "models/best_model.pkl"
    if not os.path.exists(model_path):
        st.error("❌ Modelo não encontrado. Execute o pipeline.py primeiro.")
        st.stop()
    pipeline = joblib.load(model_path)
    with open("models/model_meta.json") as f:
        meta = json.load(f)
    return pipeline, meta


@st.cache_data
def load_data():
    path = "data/space_launches_processed.csv"
    if not os.path.exists(path):
        path = "data/space_launches.csv"
    return pd.read_csv(path)


pipeline, meta = load_model()
df = load_data()

# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/e/e5/NASA_logo.svg/200px-NASA_logo.svg.png", width=120)
    st.markdown("### 🛰️ Space Launch Cost Predictor")
    st.markdown("---")
    st.markdown(f"**Modelo ativo:** {meta.get('model_name', 'N/A')}")
    st.markdown(f"**Registros de treino:** {len(df)}")
    st.markdown("---")
    st.markdown("**Navegação**")
    page = st.radio("", ["🔮 Previsão", "📊 Análise dos Dados", "🔍 Interpretabilidade SHAP", "ℹ️ Sobre"])


# ─── Página: Previsão ─────────────────────────────────────────────────────────

if page == "🔮 Previsão":
    st.markdown('<div class="main-header">🚀 Previsão de Custo de Lançamento</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Preencha as características da missão para obter a estimativa de custo</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### 🏢 Informações da Empresa")
        empresa = st.selectbox("Empresa", ['SpaceX', 'ULA', 'Arianespace', 'Roscosmos', 'ISRO',
                                            'Blue Origin', 'Rocket Lab', 'Northrop Grumman', 'JAXA', 'CNSA'])
        pais_origem = st.selectbox("País de Origem", ['EUA', 'Russia', 'Europa', 'India', 'China',
                                                       'Nova Zelandia', 'Japao'])
        tipo_foguete = st.selectbox("Tipo de Foguete", ['Falcon 9', 'Falcon Heavy', 'Atlas V', 'Delta IV',
                                                         'Ariane 5', 'Soyuz', 'GSLV', 'Long March',
                                                         'Electron', 'Antares', 'New Shepard', 'H-IIA'])
        ano_lancamento = st.slider("Ano do Lançamento", 2000, 2030, 2024)

    with col2:
        st.markdown("#### 🛸 Características Técnicas")
        payload_kg = st.number_input("Payload (kg)", min_value=50, max_value=70000, value=5000, step=100)
        orbita_destino = st.selectbox("Órbita de Destino", ['LEO', 'MEO', 'GEO', 'SSO', 'Lunar', 'Interplanetaria', 'ISS'])
        num_motores = st.slider("Número de Motores", 1, 27, 9)
        reusavel = st.radio("Foguete Reutilizável?", [0, 1], format_func=lambda x: "✅ Sim" if x == 1 else "❌ Não")

    with col3:
        st.markdown("#### 📋 Informações da Missão")
        num_missoes_anteriores = st.slider("Missões Anteriores da Empresa", 0, 150, 50)
        seguro_missao_milhoes_usd = st.number_input("Seguro da Missão (M USD)", min_value=1.0, max_value=200.0, value=30.0, step=1.0)
        duracao_desenvolvimento_anos = st.number_input("Duração do Desenvolvimento (anos)", min_value=0.5, max_value=10.0, value=2.0, step=0.5)

    st.markdown("---")

    if st.button("🚀 Calcular Custo Estimado", use_container_width=True, type="primary"):
        # Engenharia de atributos (espelha pipeline.py)
        experiencia_empresa = num_missoes_anteriores / 151
        payload_por_motor = payload_kg / (num_motores + 1)
        missao_complexa = 1 if orbita_destino in ['Lunar', 'Interplanetaria'] else 0
        log_payload_kg = np.log1p(payload_kg)
        decada = (ano_lancamento // 10) * 10

        input_data = pd.DataFrame([{
            'empresa': empresa,
            'pais_origem': pais_origem,
            'tipo_foguete': tipo_foguete,
            'orbita_destino': orbita_destino,
            'ano_lancamento': ano_lancamento,
            'payload_kg': payload_kg,
            'log_payload_kg': log_payload_kg,
            'num_motores': num_motores,
            'reusavel': reusavel,
            'num_missoes_anteriores': num_missoes_anteriores,
            'seguro_missao_milhoes_usd': seguro_missao_milhoes_usd,
            'duracao_desenvolvimento_anos': duracao_desenvolvimento_anos,
            'experiencia_empresa': experiencia_empresa,
            'payload_por_motor': payload_por_motor,
            'missao_complexa': missao_complexa,
            'decada': decada,
            # ratio_seguro não pode ser calculado antes (precisa do custo), usa 0
            'ratio_seguro': 0.0
        }])

        # Remove ratio_seguro se o modelo não usar
        try:
            prediction = pipeline.predict(input_data)[0]
        except Exception:
            input_data = input_data.drop(columns=['ratio_seguro'], errors='ignore')
            prediction = pipeline.predict(input_data)[0]

        prediction = max(prediction, 1.0)

        # Exibe resultado
        col_res1, col_res2, col_res3 = st.columns(3)
        with col_res1:
            st.markdown(f'<div class="prediction-box">💰 USD {prediction:.1f}M<br><small>Custo Estimado</small></div>', unsafe_allow_html=True)
        with col_res2:
            st.metric("Intervalo Inferior (–15%)", f"USD {prediction * 0.85:.1f}M")
        with col_res3:
            st.metric("Intervalo Superior (+15%)", f"USD {prediction * 1.15:.1f}M")

        # Comparação com média histórica
        avg_cost = df['custo_lancamento_milhoes_usd'].mean()
        diff = ((prediction - avg_cost) / avg_cost) * 100
        direction = "acima" if diff > 0 else "abaixo"
        st.markdown(f'<div class="info-box">📊 Esta missão está <strong>{abs(diff):.1f}% {direction}</strong> da média histórica de USD {avg_cost:.1f}M</div>', unsafe_allow_html=True)


# ─── Página: Análise dos Dados ────────────────────────────────────────────────

elif page == "📊 Análise dos Dados":
    st.markdown('<div class="main-header">📊 Análise Exploratória dos Dados</div>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total de Registros", f"{len(df):,}")
    col2.metric("Custo Médio", f"USD {df['custo_lancamento_milhoes_usd'].mean():.1f}M")
    col3.metric("Custo Mínimo", f"USD {df['custo_lancamento_milhoes_usd'].min():.1f}M")
    col4.metric("Custo Máximo", f"USD {df['custo_lancamento_milhoes_usd'].max():.1f}M")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Distribuição de Custos por Empresa")
        fig, ax = plt.subplots(figsize=(8, 5))
        company_costs = df.groupby('empresa')['custo_lancamento_milhoes_usd'].median().sort_values(ascending=True)
        bars = ax.barh(company_costs.index, company_costs.values, color='#1565C0', alpha=0.85)
        ax.set_xlabel("Custo Mediano (M USD)")
        ax.set_title("Custo Mediano por Empresa")
        for bar, val in zip(bars, company_costs.values):
            ax.text(val + 1, bar.get_y() + bar.get_height()/2, f"${val:.0f}M", va='center', fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        st.subheader("Custo por Órbita de Destino")
        fig, ax = plt.subplots(figsize=(8, 5))
        orbit_costs = df.groupby('orbita_destino')['custo_lancamento_milhoes_usd'].median().sort_values(ascending=False)
        colors_orbit = ['#0D47A1', '#1565C0', '#1976D2', '#1E88E5', '#2196F3', '#42A5F5', '#64B5F6']
        ax.bar(orbit_costs.index, orbit_costs.values, color=colors_orbit[:len(orbit_costs)], edgecolor='white')
        ax.set_ylabel("Custo Mediano (M USD)")
        ax.set_title("Custo Mediano por Órbita")
        ax.tick_params(axis='x', rotation=15)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Reutilizável vs Não-Reutilizável")
        fig, ax = plt.subplots(figsize=(6, 4))
        df['Reutilizável'] = df['reusavel'].map({1: 'Sim', 0: 'Não'})
        reuse_costs = df.groupby('Reutilizável')['custo_lancamento_milhoes_usd'].median()
        ax.bar(reuse_costs.index, reuse_costs.values, color=['#43A047', '#E53935'], edgecolor='white', width=0.5)
        ax.set_ylabel("Custo Mediano (M USD)")
        ax.set_title("Impacto da Reutilização no Custo")
        for i, (label, val) in enumerate(reuse_costs.items()):
            ax.text(i, val + 1, f"${val:.0f}M", ha='center', fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col4:
        st.subheader("Payload vs Custo")
        fig, ax = plt.subplots(figsize=(6, 4))
        scatter = ax.scatter(df['payload_kg'], df['custo_lancamento_milhoes_usd'],
                             c=df['reusavel'], cmap='RdYlGn', alpha=0.5, s=20)
        ax.set_xlabel("Payload (kg)")
        ax.set_ylabel("Custo (M USD)")
        ax.set_title("Relação Payload × Custo")
        plt.colorbar(scatter, ax=ax, label="Reutilizável")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.subheader("Dados Brutos")
    st.dataframe(df.head(50), use_container_width=True)


# ─── Página: SHAP ─────────────────────────────────────────────────────────────

elif page == "🔍 Interpretabilidade SHAP":
    st.markdown('<div class="main-header">🔍 Interpretabilidade com SHAP</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Entenda como o modelo toma suas decisões</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
    <strong>O que é SHAP?</strong> SHAP (SHapley Additive exPlanations) é uma técnica baseada em teoria dos jogos 
    que atribui a cada feature uma contribuição justa para a previsão do modelo. 
    Valores SHAP positivos aumentam o custo previsto; negativos, diminuem.
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    shap_summary = "outputs/shap_summary.png"
    shap_bar = "outputs/shap_bar.png"

    with col1:
        if os.path.exists(shap_summary):
            st.subheader("Distribuição dos Valores SHAP")
            st.image(shap_summary, use_column_width=True)
            st.caption("Cada ponto representa uma observação. Cor: valor da feature (vermelho = alto, azul = baixo). Eixo X: impacto no custo.")
        else:
            st.warning("Execute pipeline.py para gerar o gráfico SHAP.")

    with col2:
        if os.path.exists(shap_bar):
            st.subheader("Importância Média das Features")
            st.image(shap_bar, use_column_width=True)
            st.caption("Importância média absoluta de cada feature. Quanto maior, mais influente na previsão.")
        else:
            st.warning("Execute pipeline.py para gerar o gráfico SHAP.")

    st.markdown("---")
    st.subheader("💡 Interpretação dos Resultados")
    st.markdown("""
    Com base nos valores SHAP calculados, as principais conclusões são:

    | Feature | Impacto | Explicação |
    |---------|---------|------------|
    | **payload_kg / log_payload_kg** | 🔴 Alto | Missões com mais carga custam mais |
    | **empresa** | 🔴 Alto | SpaceX reutilizável reduz custo; Arianespace aumenta |
    | **reusavel** | 🟡 Médio | Reutilização reduz o custo em ~20-40% |
    | **orbita_destino** | 🟡 Médio | Lunar/Interplanetária aumentam o custo |
    | **num_missoes_anteriores** | 🟢 Baixo | Mais experiência → leve redução de custo |
    | **seguro_missao_milhoes_usd** | 🟢 Baixo | Proxy de risco, correlação positiva com custo |
    """)


# ─── Página: Sobre ────────────────────────────────────────────────────────────

elif page == "ℹ️ Sobre":
    st.markdown('<div class="main-header">ℹ️ Sobre o Projeto</div>', unsafe_allow_html=True)

    st.markdown("""
    ## 🚀 Previsão de Custo de Lançamentos Espaciais

    ### Contexto
    A Economia Espacial movimenta bilhões de dólares anualmente, com empresas públicas e privadas 
    disputando contratos de lançamento. A precificação correta de uma missão espacial é crítica para 
    a sustentabilidade financeira dos operadores e para a tomada de decisão dos clientes.

    Este projeto aplica técnicas de Machine Learning para prever o custo de lançamentos espaciais 
    com base em características técnicas e operacionais da missão.

    ### Dados
    Dataset sintético gerado via IA Generativa (Claude API), contendo **1.000+ registros** com **12+ colunas**:
    - Empresa, país de origem, tipo de foguete
    - Payload, órbita de destino, número de motores
    - Reutilizabilidade, histórico de missões, seguro, duração de desenvolvimento
    - **Variável alvo**: custo de lançamento em milhões de USD

    ### Modelos Utilizados
    | Modelo | Descrição |
    |--------|-----------|
    | **Random Forest** | Ensemble de árvores com bagging |
    | **XGBoost** | Gradient boosting otimizado |
    | **Gradient Boosting** | Boosting sequencial sklearn |

    ### Métricas de Avaliação
    - **RMSE** (Root Mean Squared Error): penaliza erros grandes
    - **MAE** (Mean Absolute Error): erro médio absoluto
    - **R²** (Coeficiente de Determinação): variância explicada pelo modelo

    ### Tecnologias
    `Python` `Scikit-learn` `XGBoost` `SHAP` `Streamlit` `Pandas` `Matplotlib`

    ### Equipe
    Trabalho de conclusão — Disciplina de Inteligência Artificial e Machine Learning
    """)
