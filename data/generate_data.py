"""
Geração de Dados Sintéticos via IA Generativa (Claude API)
Tema: Previsão de Custo de Lançamentos Espaciais
"""

import anthropic
import pandas as pd
import json
import re

def generate_space_launch_data(n_batches: int = 10, rows_per_batch: int = 100) -> pd.DataFrame:
    """Gera dataset sintético de lançamentos espaciais usando Claude."""
    
    client = anthropic.Anthropic()
    all_records = []

    schema = """
    Gere EXATAMENTE {n} registros de lançamentos espaciais em formato JSON array.
    Cada registro deve ter EXATAMENTE estas 12 colunas:
    
    1. ano_lancamento: int (2000-2024)
    2. empresa: string (SpaceX, ULA, Arianespace, Roscosmos, ISRO, Blue Origin, Rocket Lab, Northrop Grumman, JAXA, CNSA)
    3. pais_origem: string (EUA, Russia, Europa, India, China, Nova Zelandia, Japao)
    4. tipo_foguete: string (Falcon 9, Falcon Heavy, Atlas V, Delta IV, Ariane 5, Soyuz, GSLV, Long March, Electron, Antares, New Shepard, H-IIA)
    5. payload_kg: float (100 a 70000, dependendo do foguete)
    6. orbita_destino: string (LEO, MEO, GEO, SSO, Lunar, Interplanetaria, ISS)
    7. num_motores: int (1 a 27)
    8. reusavel: int (0 ou 1, SpaceX mais propenso a 1)
    9. num_missoes_anteriores: int (0 a 150, experiência da empresa)
    10. seguro_missao_milhoes_usd: float (5 a 200)
    11. duracao_desenvolvimento_anos: float (0.5 a 10)
    12. custo_lancamento_milhoes_usd: float (2 a 500, variável alvo — correlacionada com payload, empresa e reusabilidade)
    
    REGRAS DE CONSISTÊNCIA:
    - SpaceX Falcon 9 reutilizável: custo entre 50-70M, payload até 22800kg
    - SpaceX Falcon Heavy: custo entre 90-150M, payload até 63800kg
    - Rocket Lab Electron: custo entre 7-12M, payload até 300kg
    - Arianespace Ariane 5: custo entre 150-200M, payload até 20000kg
    - ISRO GSLV: custo entre 15-50M, payload até 5000kg
    - Missões lunares/interplanetárias têm custo 30% maior
    - Foguetes não reutilizáveis têm custo 20-40% maior
    
    Retorne APENAS o JSON array, sem explicações, sem markdown, sem texto adicional.
    """

    print(f"Gerando {n_batches * rows_per_batch} registros sintéticos via Claude API...")
    
    for batch in range(n_batches):
        print(f"  Lote {batch + 1}/{n_batches}...")
        
        message = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=4000,
            messages=[
                {
                    "role": "user",
                    "content": schema.format(n=rows_per_batch)
                }
            ]
        )
        
        response_text = message.content[0].text.strip()
        
        # Limpa possíveis artefatos de markdown
        response_text = re.sub(r'^```json\s*', '', response_text)
        response_text = re.sub(r'\s*```$', '', response_text)
        response_text = response_text.strip()
        
        records = json.loads(response_text)
        all_records.extend(records)
        print(f"    ✓ {len(records)} registros adicionados")
    
    df = pd.DataFrame(all_records)
    
    # Validações básicas
    df = df.dropna()
    df['custo_lancamento_milhoes_usd'] = pd.to_numeric(df['custo_lancamento_milhoes_usd'], errors='coerce')
    df['payload_kg'] = pd.to_numeric(df['payload_kg'], errors='coerce')
    df = df.dropna(subset=['custo_lancamento_milhoes_usd', 'payload_kg'])
    df = df[df['custo_lancamento_milhoes_usd'] > 0]
    df = df[df['payload_kg'] > 0]
    df = df.reset_index(drop=True)
    
    print(f"\n✅ Dataset gerado: {len(df)} registros, {len(df.columns)} colunas")
    return df


if __name__ == "__main__":
    df = generate_space_launch_data(n_batches=10, rows_per_batch=100)
    
    output_path = "space_launches.csv"
    df.to_csv(output_path, index=False)
    print(f"\n💾 Dados salvos em: {output_path}")
    print("\n📊 Primeiras linhas:")
    print(df.head())
    print("\n📈 Estatísticas:")
    print(df.describe())
