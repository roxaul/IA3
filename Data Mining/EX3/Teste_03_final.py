# -*- coding: utf-8 -*-
"""
Redução de Churn de Companhia Telefônica
Fase 03 — Data Preparation & Modelagem (XGBoost + SMOTE)
"""

import os
import pandas as pd
import numpy as np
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
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score, confusion_matrix, ConfusionMatrixDisplay

# 1. Carregando os Dados
# Procura o arquivo telecom_churn_synthetic.csv de forma inteligente em qualquer pasta de execução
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
    print(f"Dataset carregado com sucesso de: {arquivo_encontrado}", flush=True)
else:
    # Tentativa via link se não encontrar localmente
    id_csv = '1_GgN3ZUfaaT5VnrTGNXT1AZR6La3-Pld'
    url_csv = f'https://drive.google.com/uc?id={id_csv}'
    df = pd.read_csv(url_csv)
    print("Dataset carregado com sucesso via URL.", flush=True)

print(f"Total de registros: {df.shape[0]} linhas, {df.shape[1]} colunas\n", flush=True)

# 2. Limpeza e Definição de Variáveis
df['total_charges'] = pd.to_numeric(df['total_charges'], errors='coerce')
df['total_charges'] = df['total_charges'].fillna(df['total_charges'].median())

X = df.drop(['customer_id', 'churn'], axis=1)
y = df['churn']

# Identificação de colunas para o Pipeline
cat_cols = X.select_dtypes(include=["object", "category", "string"]).columns.tolist()
num_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()

# 3. Construção do Processador (Engenharia de Atributos)
num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')), # Preenche NaNs com a Mediana
    ('scaler', StandardScaler())
])

cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')), # Preenche NaNs com o mais comum
    ('onehot', OneHotEncoder(handle_unknown='ignore', drop='first'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_transformer, num_cols),
        ('cat', cat_transformer, cat_cols)
    ])

# 4. Criação do Pipeline com SMOTE e XGBoost
model_pipeline = ImbPipeline(steps=[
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

# 5. Divisão Treino e Teste (Split estratificado)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Iniciando o treinamento do modelo XGBoost com SMOTE...", flush=True)
# 6. Treinamento
model_pipeline.fit(X_train, y_train)
print("Treinamento concluído com sucesso!\n", flush=True)

# 7. Avaliação de Resultados
y_pred = model_pipeline.predict(X_test)
y_probs = model_pipeline.predict_proba(X_test)[:, 1]

print("======= RELATÓRIO DE CLASSIFICAÇÃO - XGBoost =======", flush=True)
print(classification_report(y_test, y_pred), flush=True)

# Métricas de Elite
roc_auc = roc_auc_score(y_test, y_probs)
pr_auc = average_precision_score(y_test, y_probs)
acc = model_pipeline.score(X_test, y_test)

print(f"Acurácia: {acc:.4f}", flush=True)
print(f"ROC-AUC:  {roc_auc:.4f}", flush=True)
print(f"PR-AUC:   {pr_auc:.4f}\n", flush=True)

# 8. Visualização da Matriz de Confusão
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap=plt.cm.Blues)
plt.title("Matriz de Confusão - Churn Telecom")
plt.tight_layout()
plt.savefig("matriz_confusao.png")
print("Gráfico da matriz de confusão salvo em: matriz_confusao.png", flush=True)
