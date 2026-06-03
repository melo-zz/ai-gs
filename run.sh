#!/bin/bash
# Setup e execução do projeto Space Launch Cost Predictor

echo "🚀 Space Launch Cost Predictor — Setup"
echo "========================================"

# 1. Instalar dependências
echo ""
echo "📦 Instalando dependências..."
pip install -r requirements.txt

# 2. Verificar chave da API
if [ -z "$ANTHROPIC_API_KEY" ]; then
    echo ""
    echo "⚠️  ATENÇÃO: Configure sua chave da Anthropic API:"
    echo "   export ANTHROPIC_API_KEY='sua_chave_aqui'"
    echo ""
    read -p "Cole sua API key aqui (ou Enter para pular): " api_key
    if [ -n "$api_key" ]; then
        export ANTHROPIC_API_KEY="$api_key"
        echo "✅ API key configurada!"
    fi
fi

# 3. Gerar dados
echo ""
echo "📊 Gerando dados sintéticos via Claude API..."
python data/generate_data.py

# 4. Executar pipeline
echo ""
echo "🤖 Executando pipeline de ML..."
python pipeline.py

# 5. Iniciar Streamlit
echo ""
echo "🌐 Iniciando aplicação Streamlit..."
echo "   Acesse: http://localhost:8501"
streamlit run app/app.py
