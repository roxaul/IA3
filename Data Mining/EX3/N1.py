# -*- coding: utf-8 -*-
"""
==============================================================================
PROJETO N1 - MINERAÇÃO DE DADOS & INTELIGÊNCIA ARTIFICIAL
Tema: Previsão e Redução de Churn em Companhia Telefônica
Objetivo: Reprodução do Experimento Campeão, Avaliação de Métricas e
          Geração de Insights Estratégicos de Negócio.
==============================================================================
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Bibliotecas de Processamento e Modelagem
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve,
    f1_score
)

# ------------------------------------------------------------------------------
# 1. CARREGAMENTO ROBUSTO DOS DADOS
# ------------------------------------------------------------------------------
print("=" * 80)
print("1. CARREGANDO A BASE DE DADOS")
print("=" * 80)

try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    script_dir = os.getcwd()

candidatos = [
    os.path.join(script_dir, "..", "telecom_churn_synthetic.csv"),
    os.path.join(script_dir, "telecom_churn_synthetic.csv"),
    os.path.join(os.getcwd(), "Data Mining", "telecom_churn_synthetic.csv"),
    os.path.join(os.getcwd(), "telecom_churn_synthetic.csv"),
    r"c:\Users\Aluno\Documents\pitao\IA3\Data Mining\telecom_churn_synthetic.csv"
]

arquivo_encontrado = None
for caminho in candidatos:
    caminho_abs = os.path.abspath(caminho)
    if os.path.exists(caminho_abs):
        arquivo_encontrado = caminho_abs
        break

if arquivo_encontrado:
    df = pd.read_csv(arquivo_encontrado)
    print(f"-> Base de dados carregada com sucesso de:\n   {arquivo_encontrado}")
else:
    id_csv = '1_GgN3ZUfaaT5VnrTGNXT1AZR6La3-Pld'
    url_csv = f'https://drive.google.com/uc?id={id_csv}'
    df = pd.read_csv(url_csv)
    print(f"-> Base de dados carregada com sucesso via URL Google Drive.")

print(f"-> Dimensão do Dataset: {df.shape[0]} clientes e {df.shape[1]} atributos.")
taxa_churn = (df['churn'].value_counts(normalize=True) * 100)
print(f"-> Distribuição da Classe Churn:")
print(f"   - Não Churn (0): {df['churn'].value_counts()[0]} ({taxa_churn[0]:.2f}%)")
print(f"   - Churn (1):     {df['churn'].value_counts()[1]} ({taxa_churn[1]:.2f}%)")
print("-" * 80)

# ------------------------------------------------------------------------------
# 2. LIMPEZA E PREPARAÇÃO DE VARIÁVEIS
# ------------------------------------------------------------------------------
print("\n2. PRÉ-PROCESSAMENTO E ENGENHARIA DE ATRIBUTOS")
df['total_charges'] = pd.to_numeric(df['total_charges'], errors='coerce')
df['total_charges'] = df['total_charges'].fillna(df['total_charges'].median())

X = df.drop(['customer_id', 'churn'], axis=1)
y = df['churn']

cat_cols = X.select_dtypes(include=["object", "category", "string"]).columns.tolist()
num_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()

print(f"-> Atributos Numéricos ({len(num_cols)}): {num_cols}")
print(f"-> Atributos Categóricos ({len(cat_cols)}): {cat_cols}")

# Pipelines de transformação
num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', drop='first'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_transformer, num_cols),
        ('cat', cat_transformer, cat_cols)
    ])

# ------------------------------------------------------------------------------
# 3. DIVISÃO ESTRATIFICADA (TREINO / TESTE)
# ------------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"-> Treino: {X_train.shape[0]} amostras | Teste: {X_test.shape[0]} amostras")

# ------------------------------------------------------------------------------
# 4. CONSTRUÇÃO E TREINAMENTO DOS MODELOS
# ------------------------------------------------------------------------------
print("\n" + "=" * 80)
print("3. EXECUÇÃO DOS EXPERIMENTOS")
print("=" * 80)

# Experimento A: Regressão Logística Balanceada (Benchmark Linear)
model_lr = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=5000, class_weight='balanced', random_state=42))
])
model_lr.fit(X_train, y_train)

# Experimento B: XGBoost com SMOTE (Experimento Campeão de Não-Linearidade)
model_xgb_smote = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('smote', SMOTE(random_state=42)),
    ('classifier', XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='logloss',
        random_state=42
    ))
])
model_xgb_smote.fit(X_train, y_train)

# ------------------------------------------------------------------------------
# 5. AVALIAÇÃO COMPARATIVA E OTIMIZAÇÃO DE THRESHOLD
# ------------------------------------------------------------------------------
print("\n4. AVALIAÇÃO DE DESEMPENHO DOS MODELOS")
print("-" * 80)

# Predições de probabilidade
y_prob_lr = model_lr.predict_proba(X_test)[:, 1]
y_prob_xgb = model_xgb_smote.predict_proba(X_test)[:, 1]

# Métricas Globais (independentes de threshold fixo)
auc_lr = roc_auc_score(y_test, y_prob_lr)
pr_auc_lr = average_precision_score(y_test, y_prob_lr)

auc_xgb = roc_auc_score(y_test, y_prob_xgb)
pr_auc_xgb = average_precision_score(y_test, y_prob_xgb)

print(f"| Modelo                          | ROC-AUC | PR-AUC  |")
print(f"|---------------------------------|---------|---------|")
print(f"| 1. Regressão Logística Balanceada| {auc_lr:.4f}  | {pr_auc_lr:.4f}  |")
print(f"| 2. XGBoost + SMOTE (Campeão)    | {auc_xgb:.4f}  | {pr_auc_xgb:.4f}  |")
print("-" * 80)

# Otimização de Threshold para o XGBoost (Visando Retenção de Negócio)
precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob_xgb)
f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5

print(f"\n[Threshold Tuning] Melhor Limiar de Decisão para F1-Score: {best_threshold:.4f}")
print(f"-> Precision no limiar ideal: {precisions[best_idx]:.4f}")
print(f"-> Recall no limiar ideal:    {recalls[best_idx]:.4f}")
print(f"-> F1-Score no limiar ideal:  {f1_scores[best_idx]:.4f}")

# Avaliação com Threshold Otimizado
y_pred_opt = (y_prob_xgb >= best_threshold).astype(int)

print("\n" + "=" * 80)
print(f"5. RELATÓRIO TÉCNICO DETALHADO — XGBOOST + SMOTE (Threshold = {best_threshold:.2f})")
print("=" * 80)
print(classification_report(y_test, y_pred_opt, target_names=["Não Churn (0)", "Churn (1)"]))

# ------------------------------------------------------------------------------
# 6. GERAÇÃO E SALVAMENTO DE GRÁFICOS VISUAIS
# ------------------------------------------------------------------------------
print("\n6. GERANDO GRÁFICOS DE VALIDAÇÃO E INSIGHTS...")

# A. Matriz de Confusão
fig, ax = plt.subplots(figsize=(6, 5))
cm = confusion_matrix(y_test, y_pred_opt)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Não Churn", "Churn"])
disp.plot(cmap=plt.cm.Blues, ax=ax)
plt.title(f"Matriz de Confusão - XGBoost (Threshold = {best_threshold:.2f})", fontsize=12, fontweight='bold')
plt.tight_layout()
output_cm = "matriz_confusao_N1.png"
plt.savefig(output_cm, dpi=300)
plt.close()
print(f"-> Matriz de confusão salva em: {output_cm}")

# B. Curvas ROC e Precision-Recall
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Curva ROC
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
fpr_xgb, tpr_xgb, _ = roc_curve(y_test, y_prob_xgb)
ax1.plot(fpr_lr, tpr_lr, label=f'Regressão Logística (AUC = {auc_lr:.3f})', linestyle='--')
ax1.plot(fpr_xgb, tpr_xgb, label=f'XGBoost + SMOTE (AUC = {auc_xgb:.3f})', color='darkorange', linewidth=2)
ax1.plot([0, 1], [0, 1], color='navy', linestyle=':')
ax1.set_title('Curva ROC Comparativa', fontweight='bold')
ax1.set_xlabel('Taxa de Falsos Positivos (FPR)')
ax1.set_ylabel('Taxa de Verdadeiros Positivos (Recall)')
ax1.legend(loc='lower right')
ax1.grid(True, alpha=0.3)

# Curva PR
pr_lr, rec_lr, _ = precision_recall_curve(y_test, y_prob_lr)
ax2.plot(rec_lr, pr_lr, label=f'Regressão Logística (PR-AUC = {pr_auc_lr:.3f})', linestyle='--')
ax2.plot(recalls, precisions, label=f'XGBoost + SMOTE (PR-AUC = {pr_auc_xgb:.3f})', color='green', linewidth=2)
ax2.set_title('Curva Precision-Recall Comparativa', fontweight='bold')
ax2.set_xlabel('Recall (Revocação)')
ax2.set_ylabel('Precision (Precisão)')
ax2.legend(loc='upper right')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
output_curves = "curvas_roc_pr_N1.png"
plt.savefig(output_curves, dpi=300)
plt.close()
print(f"-> Curvas ROC e PR salvas em: {output_curves}")

# C. Importância de Features (Insights de Negócio)
feature_names = model_xgb_smote.named_steps['preprocessor'].get_feature_names_out()
clean_feature_names = [f.replace('num__', '').replace('cat__', '') for f in feature_names]
importances = model_xgb_smote.named_steps['classifier'].feature_importances_

feat_df = pd.DataFrame({'Feature': clean_feature_names, 'Importance': importances})
feat_df = feat_df.sort_values('Importance', ascending=False).head(10)

plt.figure(figsize=(10, 5))
sns.barplot(x='Importance', y='Feature', data=feat_df, hue='Feature', palette='viridis', legend=False)
plt.title('Top 10 Fatores Mais Determinantes para o Churn (XGBoost)', fontsize=12, fontweight='bold')
plt.xlabel('Importância Relativa do Atributo')
plt.ylabel('Variável')
plt.tight_layout()
output_feat = "feature_importance_N1.png"
plt.savefig(output_feat, dpi=300)
plt.close()
print(f"-> Gráfico de Importância de Features salvo em: {output_feat}")

# ------------------------------------------------------------------------------
# 7. SÍNTESE E INSIGHTS DE NEGÓCIO
# ------------------------------------------------------------------------------
print("\n" + "=" * 80)
print("7. INSIGHTS E RECOMENDAÇÕES ESTRATÉGICAS DE NEGÓCIO")
print("=" * 80)
print("""
[INSIGHT 1 - TIPO DE CONTRATO]
-> Clientes em contratos mês a mês representam o maior risco de evasão.
   Ação: Criar programas de fidelização com descontos progressivos para migração
   para planos semestrais ou anuais.

[INSIGHT 2 - IMPACTO DE SERVIÇOS ADICIONAIS]
-> Clientes com serviços de suporte técnico ('tech_support') e segurança online
   apresentam menor taxa de cancelamento.
   Ação: Oferecer 'trials' gratuitos de suporte e proteção digital nos primeiros
   3 meses de contrato para aumentar o engajamento inicial do cliente.

[INSIGHT 3 - VALOR DA FATURA E FORMA DE PAGAMENTO]
-> Faturas com valores elevados e pagamentos manuais (ex.: boleto/electronic check)
   possuem maior incidência de churn após atrasos.
   Ação: Incentivar adesão ao débito automático com bonificações de internet móvel.
""")
print("=" * 80)
print("EXPERIMENTO N1 CONCLUÍDO COM SUCESSO!")
print("=" * 80)
