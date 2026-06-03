"""
Pipeline Completo de Machine Learning
Previsão de Custo de Lançamentos Espaciais
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)


# ─────────────────────────────────────────────
# 1. CARREGAMENTO DOS DADOS
# ─────────────────────────────────────────────

def load_data(path: str = "data/space_launches.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"✅ Dados carregados: {df.shape[0]} linhas, {df.shape[1]} colunas")
    print(f"\n📋 Colunas: {list(df.columns)}")
    print(f"\n📊 Tipos:\n{df.dtypes}")
    print(f"\n🔍 Valores nulos:\n{df.isnull().sum()}")
    return df


# ─────────────────────────────────────────────
# 2. PRÉ-PROCESSAMENTO
# ─────────────────────────────────────────────

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    print("\n🔧 Iniciando pré-processamento...")
    df = df.copy()

    # Remove duplicatas
    before = len(df)
    df = df.drop_duplicates()
    print(f"  Duplicatas removidas: {before - len(df)}")

    # Trata outliers extremos com IQR
    num_cols = ['payload_kg', 'seguro_missao_milhoes_usd', 'custo_lancamento_milhoes_usd']
    for col in num_cols:
        Q1 = df[col].quantile(0.01)
        Q3 = df[col].quantile(0.99)
        df = df[(df[col] >= Q1) & (df[col] <= Q3)]

    # Garante tipos corretos
    df['ano_lancamento'] = df['ano_lancamento'].astype(int)
    df['reusavel'] = df['reusavel'].astype(int)
    df['num_motores'] = df['num_motores'].astype(int)
    df['num_missoes_anteriores'] = df['num_missoes_anteriores'].astype(int)

    print(f"  Shape após limpeza: {df.shape}")
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────
# 3. ENGENHARIA DE ATRIBUTOS
# ─────────────────────────────────────────────

def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    print("\n⚙️  Engenharia de atributos...")
    df = df.copy()

    # Experiência relativa da empresa (normalizada)
    df['experiencia_empresa'] = df['num_missoes_anteriores'] / (df['num_missoes_anteriores'].max() + 1)

    # Eficiência de carga (payload por motor)
    df['payload_por_motor'] = df['payload_kg'] / (df['num_motores'] + 1)

    # Custo do seguro como % estimada do custo total (proxy de risco)
    df['ratio_seguro'] = df['seguro_missao_milhoes_usd'] / (df['custo_lancamento_milhoes_usd'] + 1)

    # Década de lançamento
    df['decada'] = (df['ano_lancamento'] // 10) * 10

    # Flag de missão de alta complexidade
    df['missao_complexa'] = (df['orbita_destino'].isin(['Lunar', 'Interplanetaria'])).astype(int)

    # Log do payload (reduz skewness)
    df['log_payload_kg'] = np.log1p(df['payload_kg'])

    print(f"  Novas features: experiencia_empresa, payload_por_motor, ratio_seguro, decada, missao_complexa, log_payload_kg")
    print(f"  Shape final: {df.shape}")
    return df


# ─────────────────────────────────────────────
# 4. SELEÇÃO DE FEATURES E SPLIT
# ─────────────────────────────────────────────

def prepare_features(df: pd.DataFrame):
    TARGET = 'custo_lancamento_milhoes_usd'

    categorical_features = ['empresa', 'pais_origem', 'tipo_foguete', 'orbita_destino']
    numerical_features = [
        'ano_lancamento', 'payload_kg', 'log_payload_kg', 'num_motores',
        'reusavel', 'num_missoes_anteriores', 'seguro_missao_milhoes_usd',
        'duracao_desenvolvimento_anos', 'experiencia_empresa',
        'payload_por_motor', 'missao_complexa', 'decada'
    ]

    X = df[categorical_features + numerical_features]
    y = df[TARGET]

    # Pré-processador com OneHot + Scaler
    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\n📂 Split: {len(X_train)} treino | {len(X_test)} teste")
    return X_train, X_test, y_train, y_test, preprocessor, categorical_features, numerical_features


# ─────────────────────────────────────────────
# 5. TREINAMENTO DOS MODELOS
# ─────────────────────────────────────────────

def train_models(X_train, y_train, preprocessor):
    print("\n🤖 Treinando modelos...")

    models = {
        "Random Forest": Pipeline([
            ('prep', preprocessor),
            ('model', RandomForestRegressor(
                n_estimators=200, max_depth=12,
                min_samples_split=5, random_state=42, n_jobs=-1
            ))
        ]),
        "XGBoost": Pipeline([
            ('prep', preprocessor),
            ('model', XGBRegressor(
                n_estimators=300, max_depth=6,
                learning_rate=0.05, subsample=0.8,
                colsample_bytree=0.8, random_state=42,
                verbosity=0
            ))
        ]),
        "Gradient Boosting": Pipeline([
            ('prep', preprocessor),
            ('model', GradientBoostingRegressor(
                n_estimators=200, max_depth=5,
                learning_rate=0.05, random_state=42
            ))
        ])
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = {}

    for name, pipeline in models.items():
        cv_rmse = cross_val_score(
            pipeline, X_train, y_train,
            scoring='neg_root_mean_squared_error', cv=kf, n_jobs=-1
        )
        cv_r2 = cross_val_score(
            pipeline, X_train, y_train,
            scoring='r2', cv=kf, n_jobs=-1
        )
        cv_results[name] = {
            'rmse_mean': -cv_rmse.mean(),
            'rmse_std': cv_rmse.std(),
            'r2_mean': cv_r2.mean(),
            'r2_std': cv_r2.std()
        }
        pipeline.fit(X_train, y_train)
        print(f"  ✓ {name}: RMSE CV = {-cv_rmse.mean():.2f} ± {cv_rmse.std():.2f} | R² = {cv_r2.mean():.4f}")

    return models, cv_results


# ─────────────────────────────────────────────
# 6. AVALIAÇÃO NO CONJUNTO DE TESTE
# ─────────────────────────────────────────────

def evaluate_models(models, X_test, y_test):
    print("\n📊 Avaliação no conjunto de teste:")
    results = {}

    for name, pipeline in models.items():
        y_pred = pipeline.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        results[name] = {'RMSE': rmse, 'MAE': mae, 'R2': r2, 'y_pred': y_pred}
        print(f"  {name}: RMSE={rmse:.2f} | MAE={mae:.2f} | R²={r2:.4f}")

    best_model_name = min(results, key=lambda k: results[k]['RMSE'])
    print(f"\n🏆 Melhor modelo: {best_model_name} (menor RMSE no teste)")
    return results, best_model_name


# ─────────────────────────────────────────────
# 7. GRÁFICOS DE VALIDAÇÃO
# ─────────────────────────────────────────────

def plot_validation(results, y_test):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Comparação de Modelos — Custo de Lançamentos Espaciais', fontsize=14, fontweight='bold')

    model_names = list(results.keys())
    rmses = [results[m]['RMSE'] for m in model_names]
    maes = [results[m]['MAE'] for m in model_names]
    r2s = [results[m]['R2'] for m in model_names]
    colors = ['#2196F3', '#FF5722', '#4CAF50']

    axes[0].bar(model_names, rmses, color=colors, edgecolor='black')
    axes[0].set_title('RMSE (menor = melhor)')
    axes[0].set_ylabel('RMSE (M USD)')
    axes[0].tick_params(axis='x', rotation=15)

    axes[1].bar(model_names, maes, color=colors, edgecolor='black')
    axes[1].set_title('MAE (menor = melhor)')
    axes[1].set_ylabel('MAE (M USD)')
    axes[1].tick_params(axis='x', rotation=15)

    axes[2].bar(model_names, r2s, color=colors, edgecolor='black')
    axes[2].set_title('R² Score (maior = melhor)')
    axes[2].set_ylabel('R²')
    axes[2].set_ylim(0, 1)
    axes[2].tick_params(axis='x', rotation=15)

    plt.tight_layout()
    plt.savefig('outputs/model_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n  📈 Gráfico de comparação salvo: outputs/model_comparison.png")


def plot_predictions(results, y_test, best_model_name):
    y_pred = results[best_model_name]['y_pred']
    r2 = results[best_model_name]['R2']

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].scatter(y_test, y_pred, alpha=0.5, color='#2196F3', s=30)
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    axes[0].plot(lims, lims, 'r--', lw=2, label='Ideal')
    axes[0].set_xlabel('Valor Real (M USD)')
    axes[0].set_ylabel('Valor Previsto (M USD)')
    axes[0].set_title(f'{best_model_name} — Real vs Previsto (R²={r2:.3f})')
    axes[0].legend()

    residuals = y_test.values - y_pred
    axes[1].hist(residuals, bins=40, color='#FF5722', edgecolor='white', alpha=0.8)
    axes[1].axvline(0, color='black', linestyle='--')
    axes[1].set_xlabel('Resíduo (M USD)')
    axes[1].set_ylabel('Frequência')
    axes[1].set_title('Distribuição dos Resíduos')

    plt.tight_layout()
    plt.savefig('outputs/predictions.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  📈 Gráfico de previsões salvo: outputs/predictions.png")


# ─────────────────────────────────────────────
# 8. SHAP — INTERPRETABILIDADE
# ─────────────────────────────────────────────

def explain_with_shap(best_pipeline, X_test, categorical_features, numerical_features):
    print("\n🔍 Calculando SHAP values...")

    # Transforma os dados com o preprocessador
    X_test_transformed = best_pipeline.named_steps['prep'].transform(X_test)

    # Obtém nomes das features após OneHotEncoder
    ohe = best_pipeline.named_steps['prep'].named_transformers_['cat']
    cat_feature_names = list(ohe.get_feature_names_out(categorical_features))
    all_feature_names = numerical_features + cat_feature_names

    model = best_pipeline.named_steps['model']
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_transformed)

    # Summary Plot
    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values, X_test_transformed,
        feature_names=all_feature_names,
        show=False, max_display=15
    )
    plt.title('SHAP — Importância das Features', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('outputs/shap_summary.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  📈 SHAP summary plot salvo: outputs/shap_summary.png")

    # Bar Plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, X_test_transformed,
        feature_names=all_feature_names,
        plot_type='bar', show=False, max_display=15
    )
    plt.title('SHAP — Importância Média das Features', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('outputs/shap_bar.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  📈 SHAP bar plot salvo: outputs/shap_bar.png")

    # Retorna top features para uso no README
    mean_shap = np.abs(shap_values).mean(axis=0)
    top_features = sorted(zip(all_feature_names, mean_shap), key=lambda x: x[1], reverse=True)[:10]
    print("\n  🔝 Top 10 features mais importantes (SHAP):")
    for feat, val in top_features:
        print(f"    {feat}: {val:.4f}")

    return shap_values, all_feature_names


# ─────────────────────────────────────────────
# 9. SALVAR MODELO
# ─────────────────────────────────────────────

def save_model(best_pipeline, best_model_name):
    path = f"models/best_model.pkl"
    joblib.dump(best_pipeline, path)
    print(f"\n💾 Modelo salvo: {path} ({best_model_name})")

    # Salva metadados do modelo
    import json
    meta = {"model_name": best_model_name, "model_path": path}
    with open("models/model_meta.json", "w") as f:
        json.dump(meta, f)


# ─────────────────────────────────────────────
# 10. EXECUÇÃO COMPLETA DO PIPELINE
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("🚀 PIPELINE ML — PREVISÃO DE CUSTO DE LANÇAMENTOS ESPACIAIS")
    print("=" * 60)

    # Etapas do pipeline
    df = load_data()
    df = preprocess(df)
    df = feature_engineering(df)
    df.to_csv("data/space_launches_processed.csv", index=False)

    X_train, X_test, y_train, y_test, preprocessor, cat_feats, num_feats = prepare_features(df)
    models, cv_results = train_models(X_train, y_train, preprocessor)
    results, best_model_name = evaluate_models(models, X_test, y_test)

    plot_validation(results, y_test)
    plot_predictions(results, y_test, best_model_name)

    best_pipeline = models[best_model_name]
    explain_with_shap(best_pipeline, X_test, cat_feats, num_feats)
    save_model(best_pipeline, best_model_name)

    print("\n" + "=" * 60)
    print("✅ PIPELINE COMPLETO!")
    print("  Próximo passo: execute `streamlit run app/app.py`")
    print("=" * 60)
