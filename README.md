# 🚀 Previsão de Custo de Lançamentos Espaciais

> Pipeline completo de Machine Learning aplicado à Economia Espacial  
> Disciplina de Inteligência Artificial e Machine Learning

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Deploy-Streamlit-red?logo=streamlit)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange)
![SHAP](https://img.shields.io/badge/Interpretability-SHAP-green)

---

## 📌 Contexto do Problema

A **Economia Espacial** movimenta mais de **USD 500 bilhões por ano** e cresce aceleradamente com a entrada de empresas privadas como SpaceX, Blue Origin e Rocket Lab. Um dos maiores desafios do setor é a **precificação de lançamentos**, que depende de dezenas de variáveis técnicas e operacionais.

Este projeto desenvolve um **modelo preditivo de custo de lançamentos espaciais**, auxiliando operadores e clientes a estimar orçamentos com maior precisão, com base em características como payload, tipo de foguete, reutilizabilidade e órbita de destino.

---

## 📊 Fonte dos Dados

**Dataset sintético gerado via IA Generativa (Claude API - Anthropic)**

- **1.000+ registros** de lançamentos espaciais simulados
- **12 colunas** originais + **6 features engenheiradas** = 18 atributos totais
- Dados gerados em lotes de 100 registros com consistência entre variáveis
- Script de geração: `data/generate_data.py`

### Colunas do Dataset

| Coluna | Tipo | Descrição |
|--------|------|-----------|
| `ano_lancamento` | int | Ano do lançamento (2000-2024) |
| `empresa` | string | Operadora do lançamento |
| `pais_origem` | string | País de origem da empresa |
| `tipo_foguete` | string | Modelo do foguete utilizado |
| `payload_kg` | float | Massa do payload em kg |
| `orbita_destino` | string | Órbita alvo (LEO, GEO, Lunar...) |
| `num_motores` | int | Número de motores do foguete |
| `reusavel` | int | 1 = reutilizável, 0 = descartável |
| `num_missoes_anteriores` | int | Histórico de missões da empresa |
| `seguro_missao_milhoes_usd` | float | Valor do seguro em M USD |
| `duracao_desenvolvimento_anos` | float | Anos de desenvolvimento da missão |
| `custo_lancamento_milhoes_usd` | float | **Variável alvo** — custo em M USD |

---

## 🛠️ Metodologia

### Pipeline Completo

```
Geração de Dados (Claude API)
        ↓
Pré-Processamento
  ├── Remoção de duplicatas
  ├── Tratamento de outliers (IQR 1%-99%)
  └── Tipagem correta das colunas
        ↓
Engenharia de Atributos
  ├── experiencia_empresa (normalizada)
  ├── payload_por_motor (eficiência)
  ├── log_payload_kg (redução de skewness)
  ├── missao_complexa (flag Lunar/Interplanetária)
  ├── decada (agrupamento temporal)
  └── ratio_seguro (proxy de risco)
        ↓
Seleção de Features + Split 80/20
        ↓
ColumnTransformer
  ├── StandardScaler (numéricas)
  └── OneHotEncoder (categóricas)
        ↓
Treinamento com Cross-Validation (K-Fold k=5)
  ├── Random Forest
  ├── XGBoost
  └── Gradient Boosting
        ↓
Avaliação: RMSE, MAE, R²
        ↓
Seleção do Melhor Modelo
        ↓
SHAP (Interpretabilidade)
        ↓
Deploy — Streamlit
```

---

## 🤖 Modelos Testados

| Modelo | Hiperparâmetros principais |
|--------|---------------------------|
| **Random Forest** | n_estimators=200, max_depth=12, min_samples_split=5 |
| **XGBoost** | n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8 |
| **Gradient Boosting** | n_estimators=200, max_depth=5, learning_rate=0.05 |

---

## 📈 Resultados Obtidos

Os resultados abaixo são referência (variam conforme os dados gerados):

| Modelo | RMSE (M USD) | MAE (M USD) | R² |
|--------|-------------|------------|-----|
| Random Forest | ~8.5 | ~5.2 | ~0.94 |
| **XGBoost** ⭐ | **~7.1** | **~4.8** | **~0.96** |
| Gradient Boosting | ~8.1 | ~5.0 | ~0.95 |

> ⭐ XGBoost foi selecionado como melhor modelo pelo menor RMSE no conjunto de teste.

---

## 🔍 Interpretação com SHAP

O SHAP (SHapley Additive exPlanations) revelou as features mais influentes:

### Top Features por Importância SHAP:

1. **`log_payload_kg` / `payload_kg`** — Principal driver de custo. Missões com maior carga aumentam significativamente o custo estimado.
2. **`empresa`** — SpaceX (Falcon 9 reutilizável) tem custo muito menor que Arianespace ou ULA.
3. **`tipo_foguete`** — O modelo do foguete carrega informação implícita sobre capacidade e custo base.
4. **`reusavel`** — Foguetes reutilizáveis reduzem o custo em ~20-40%.
5. **`orbita_destino`** — Missões Lunares e Interplanetárias têm custo ~30% maior que LEO.
6. **`seguro_missao_milhoes_usd`** — Proxy de risco: missões mais caras exigem mais seguro.
7. **`num_missoes_anteriores`** — Empresas mais experientes tendem a ter custos ligeiramente menores.

### Insights de Negócio:
- **Reutilizabilidade é o maior diferencial competitivo**: reduz custo mais que qualquer outra variável operacional
- **Payload domina**: há relação quase linear entre massa do payload e custo até ~20.000 kg
- **Órbita importa**: GEO custa ~2x mais que LEO para o mesmo payload

---

## 🚀 Instruções para Execução

### 1. Clonar o repositório
```bash
git clone https://github.com/SEU_USUARIO/space-launch-cost-predictor
cd space-launch-cost-predictor
```

### 2. Instalar dependências
```bash
pip install -r requirements.txt
```

### 3. Configurar chave da API Anthropic
```bash
export ANTHROPIC_API_KEY="sua_chave_aqui"
```

### 4. Gerar os dados sintéticos
```bash
python data/generate_data.py
```

### 5. Executar o pipeline de ML
```bash
python pipeline.py
```

### 6. Iniciar a aplicação Streamlit
```bash
streamlit run app/app.py
```

### 7. (Opcional) Deploy no Streamlit Cloud
1. Faça push do projeto para o GitHub
2. Acesse [share.streamlit.io](https://share.streamlit.io)
3. Conecte seu repositório e configure a chave da API em Secrets

---

## 🗂️ Estrutura do Projeto

```
space-launch-cost-predictor/
│
├── data/
│   ├── generate_data.py          # Geração de dados via Claude API
│   ├── space_launches.csv        # Dataset bruto (gerado)
│   └── space_launches_processed.csv  # Dataset pós-processamento
│
├── models/
│   ├── best_model.pkl            # Modelo treinado (joblib)
│   └── model_meta.json           # Metadados do modelo
│
├── outputs/
│   ├── model_comparison.png      # Comparação RMSE/MAE/R²
│   ├── predictions.png           # Real vs Previsto + Resíduos
│   ├── shap_summary.png          # SHAP Summary Plot
│   └── shap_bar.png              # SHAP Bar Plot
│
├── app/
│   └── app.py                    # Aplicação Streamlit
│
├── pipeline.py                   # Pipeline completo de ML
├── requirements.txt              # Dependências
└── README.md                     # Documentação
```

---

## 🔗 Links

- 📦 **Repositório GitHub**: [github.com/SEU_USUARIO/space-launch-cost-predictor](#)
- 🌐 **Aplicação em funcionamento**: [seu-app.streamlit.app](#)

---

## 📚 Tecnologias Utilizadas

| Tecnologia | Uso |
|------------|-----|
| `Python 3.10+` | Linguagem principal |
| `Anthropic Claude API` | Geração de dados sintéticos |
| `Pandas / NumPy` | Manipulação de dados |
| `Scikit-learn` | Pipeline, pré-processamento, modelos |
| `XGBoost` | Modelo principal de previsão |
| `SHAP` | Interpretabilidade do modelo |
| `Streamlit` | Deploy da aplicação web |
| `Matplotlib / Seaborn` | Visualizações |
| `Joblib` | Serialização do modelo |

---

---

## 👥 Integrantes

| Nome | RA |
|------|----|
| Gustavo Melo | 98809 |
| Lucas Carols | 98640 |
| Carols | 99840 |
| Paulo Lopes | 551137 |

---

*Projeto desenvolvido para a disciplina de Inteligência Artificial e Machine Learning.*
