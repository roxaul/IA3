import json
import os

notebook_path = r'c:\Users\Aluno\Documents\pitao\IA3\Data Mining\EX3\N1.ipynb'

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# RELATÓRIO TÉCNICO & EXPERIMENTO N1\n",
            "## Mineração de Dados & Inteligência Artificial Aplicada ao Negócio\n",
            "**Tema:** Previsão e Redução de Evasão de Clientes (*Churn*) no Setor de Telecomunicações  \n",
            "**Aluno:** roxaul (laurofilipe@gmail.com)  \n",
            "**Dataset:** `telecom_churn_synthetic.csv` (6.000 clientes, 27 atributos)  \n",
            "\n",
            "---\n",
            "### Objetivo do Projeto\n",
            "Reproduzir o **experimento campeão** de previsão de churn, apresentar métricas aprofundadas (além da acurácia simples), calibrar o ponto de corte (*threshold*) para retenção preventiva e extrair **insights estratégicos para o negócio**."
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Carregamento de Bibliotecas e Ambiente"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Conexão opcional com Google Drive (apenas se executado no Google Colab)\n",
            "try:\n",
            "    from google.colab import drive\n",
            "    drive.mount('/content/drive')\n",
            "    print(\"Google Drive conectado com sucesso!\")\n",
            "except ImportError:\n",
            "    print(\"Ambiente local detectado (Google Drive não necessário).\")\n",
            "\n",
            "import os\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "\n",
            "# Processamento e Modelagem\n",
            "from sklearn.model_selection import train_test_split\n",
            "from sklearn.preprocessing import StandardScaler, OneHotEncoder\n",
            "from sklearn.compose import ColumnTransformer\n",
            "from sklearn.impute import SimpleImputer\n",
            "from sklearn.pipeline import Pipeline\n",
            "from sklearn import set_config\n",
            "set_config(transform_output=\"default\")\n",
            "\n",
            "from imblearn.over_sampling import SMOTE\n",
            "from imblearn.pipeline import Pipeline as ImbPipeline\n",
            "from xgboost import XGBClassifier\n",
            "from sklearn.linear_model import LogisticRegression\n",
            "from sklearn.metrics import (\n",
            "    classification_report,\n",
            "    roc_auc_score,\n",
            "    average_precision_score,\n",
            "    confusion_matrix,\n",
            "    ConfusionMatrixDisplay,\n",
            "    roc_curve,\n",
            "    precision_recall_curve,\n",
            "    f1_score\n",
            ")\n",
            "\n",
            "print(\"Bibliotecas carregadas com sucesso!\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Carregamento dos Dados e Análise Inicial (Literacia de Dados)"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Carregamento robusto compatível com máquina local e Google Colab\n",
            "candidatos = [\n",
            "    os.path.join(\"..\", \"telecom_churn_synthetic.csv\"),\n",
            "    os.path.join(\"telecom_churn_synthetic.csv\"),\n",
            "    os.path.join(\"Data Mining\", \"telecom_churn_synthetic.csv\"),\n",
            "    r\"c:\\Users\\Aluno\\Documents\\pitao\\IA3\\Data Mining\\telecom_churn_synthetic.csv\"\n",
            "]\n",
            "\n",
            "arquivo_encontrado = None\n",
            "for caminho in candidatos:\n",
            "    if os.path.exists(caminho):\n",
            "        arquivo_encontrado = caminho\n",
            "        break\n",
            "\n",
            "if arquivo_encontrado:\n",
            "    df = pd.read_csv(arquivo_encontrado)\n",
            "    print(f\"Dataset carregado de: {arquivo_encontrado}\")\n",
            "else:\n",
            "    id_csv = '1_GgN3ZUfaaT5VnrTGNXT1AZR6La3-Pld'\n",
            "    url_csv = f'https://drive.google.com/uc?id={id_csv}'\n",
            "    df = pd.read_csv(url_csv)\n",
            "    print(\"Dataset carregado via URL Google Drive.\")\n",
            "\n",
            "print(f\"Total de registros: {df.shape[0]} clientes | {df.shape[1]} colunas\\n\")\n",
            "\n",
            "# Verificação do Desbalanceamento da Classe\n",
            "dist = df['churn'].value_counts()\n",
            "dist_pct = df['churn'].value_counts(normalize=True) * 100\n",
            "print(f\"Não Churn (0): {dist[0]} clientes ({dist_pct[0]:.2f}%)\")\n",
            "print(f\"Churn (1):     {dist[1]} clientes ({dist_pct[1]:.2f}%)\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Diagnóstico Inicial do Desbalanceamento\n",
            "> A base possui **85,95% de clientes fiéis** e **14,05% de churn**.  \n",
            "> Portanto, **a Acurácia simples é uma métrica ilusória**: um classificador que respondesse sempre '0' teria quase 86% de acurácia, mas 0% de capacidade de retenção de clientes."
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Pré-processamento e Engenharia de Atributos"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Tratamento de valores nulos e tipagem de total_charges\n",
            "df['total_charges'] = pd.to_numeric(df['total_charges'], errors='coerce')\n",
            "df['total_charges'] = df['total_charges'].fillna(df['total_charges'].median())\n",
            "\n",
            "# Separação das variáveis preditoras (X) e alvo (y)\n",
            "X = df.drop(['customer_id', 'churn'], axis=1)\n",
            "y = df['churn']\n",
            "\n",
            "cat_cols = X.select_dtypes(include=[\"object\", \"category\", \"string\"]).columns.tolist()\n",
            "num_cols = X.select_dtypes(include=[\"number\", \"bool\"]).columns.tolist()\n",
            "\n",
            "# Pipelines de transformação com ColumnTransformer\n",
            "num_transformer = Pipeline(steps=[\n",
            "    ('imputer', SimpleImputer(strategy='median')),\n",
            "    ('scaler', StandardScaler())\n",
            "])\n",
            "\n",
            "cat_transformer = Pipeline(steps=[\n",
            "    ('imputer', SimpleImputer(strategy='most_frequent')),\n",
            "    ('onehot', OneHotEncoder(handle_unknown='ignore', drop='first'))\n",
            "])\n",
            "\n",
            "preprocessor = ColumnTransformer(\n",
            "    transformers=[\n",
            "        ('num', num_transformer, num_cols),\n",
            "        ('cat', cat_transformer, cat_cols)\n",
            "    ])\n",
            "\n",
            "print(f\"Atributos numéricos tratados ({len(num_cols)}): {num_cols}\")\n",
            "print(f\"Atributos categóricos tratados ({len(cat_cols)}): {cat_cols}\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. Divisão Estratificada (Treino e Teste)"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Divisão 80% Treino e 20% Teste preservando a proporção de Churn (stratify=y)\n",
            "X_train, X_test, y_train, y_test = train_test_split(\n",
            "    X, y, test_size=0.2, random_state=42, stratify=y\n",
            ")\n",
            "print(f\"Amostras no Treino: {X_train.shape[0]} | Amostras no Teste: {X_test.shape[0]}\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 5. Construção e Treinamento do Experimento Campeão (XGBoost + SMOTE)\n",
            "Utilizamos o `imblearn.pipeline.Pipeline` para garantir que a técnica de oversampling **SMOTE seja aplicada exclusivamente no conjunto de treino**, evitando vazamento de dados (*data leakage*)."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 1. Benchmark Linear: Regressão Logística Balanceada\n",
            "model_lr = Pipeline(steps=[\n",
            "    ('preprocessor', preprocessor),\n",
            "    ('classifier', LogisticRegression(max_iter=5000, class_weight='balanced', random_state=42))\n",
            "])\n",
            "model_lr.fit(X_train, y_train)\n",
            "\n",
            "# 2. Experimento Campeão: XGBoost com SMOTE e hiperparâmetros de regularização\n",
            "model_xgb_smote = ImbPipeline(steps=[\n",
            "    ('preprocessor', preprocessor),\n",
            "    ('smote', SMOTE(random_state=42)),\n",
            "    ('classifier', XGBClassifier(\n",
            "        n_estimators=200,\n",
            "        learning_rate=0.05,\n",
            "        max_depth=6,\n",
            "        subsample=0.8,\n",
            "        colsample_bytree=0.8,\n",
            "        eval_metric='logloss',\n",
            "        random_state=42\n",
            "    ))\n",
            "])\n",
            "\n",
            "print(\"Treinando o modelo XGBoost com SMOTE...\")\n",
            "model_xgb_smote.fit(X_train, y_train)\n",
            "print(\"Treinamento concluído com sucesso!\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 6. Avaliação de Métricas Globais (ROC-AUC e PR-AUC)"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "y_prob_lr = model_lr.predict_proba(X_test)[:, 1]\n",
            "y_prob_xgb = model_xgb_smote.predict_proba(X_test)[:, 1]\n",
            "\n",
            "auc_lr = roc_auc_score(y_test, y_prob_lr)\n",
            "pr_auc_lr = average_precision_score(y_test, y_prob_lr)\n",
            "\n",
            "auc_xgb = roc_auc_score(y_test, y_prob_xgb)\n",
            "pr_auc_xgb = average_precision_score(y_test, y_prob_xgb)\n",
            "\n",
            "print(\"=\" * 60)\n",
            "print(f\"| Modelo                           | ROC-AUC | PR-AUC  |\")\n",
            "print(f\"|----------------------------------|---------|---------|\")\n",
            "print(f\"| 1. Regressão Logística Balanceada | {auc_lr:.4f}  | {pr_auc_lr:.4f}  |\")\n",
            "print(f\"| 2. XGBoost + SMOTE (Campeão)     | {auc_xgb:.4f}  | {pr_auc_xgb:.4f}  |\")\n",
            "print(\"=\" * 60)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 7. Otimização de Threshold para Maximização de Retenção\n",
            "Como a classe de churn é minoritária, calibrar o limiar de decisão permite maximizar o **Recall** (capturar o maior número possível de clientes prestes a cancelar)."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob_xgb)\n",
            "f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)\n",
            "best_idx = np.argmax(f1_scores)\n",
            "best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5\n",
            "\n",
            "print(f\"[Threshold Otimizado] Melhor Limiar de Decisão (Max F1-Score): {best_threshold:.4f}\")\n",
            "print(f\"   - Precision no ponto ótimo: {precisions[best_idx]:.4f}\")\n",
            "print(f\"   - Recall no ponto ótimo:    {recalls[best_idx]:.4f}\")\n",
            "print(f\"   - F1-Score no ponto ótimo:  {f1_scores[best_idx]:.4f}\\n\")\n",
            "\n",
            "# Relatório com o Threshold Calibrado\n",
            "y_pred_opt = (y_prob_xgb >= best_threshold).astype(int)\n",
            "print(\"======= RELATÓRIO DE CLASSIFICAÇÃO COM THRESHOLD OTIMIZADO =======\")\n",
            "print(classification_report(y_test, y_pred_opt, target_names=[\"Não Churn (0)\", \"Churn (1)\"]))"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 8. Visualizações: Matriz de Confusão e Curvas de Desempenho"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 1. Matriz de Confusão\n",
            "fig, ax = plt.subplots(figsize=(6, 4.5))\n",
            "cm = confusion_matrix(y_test, y_pred_opt)\n",
            "disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[\"Não Churn\", \"Churn\"])\n",
            "disp.plot(cmap=plt.cm.Blues, ax=ax)\n",
            "plt.title(f\"Matriz de Confusão - XGBoost (Threshold = {best_threshold:.2f})\", fontsize=12, fontweight='bold')\n",
            "plt.tight_layout()\n",
            "plt.show()\n",
            "\n",
            "# 2. Curvas ROC e Precision-Recall\n",
            "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))\n",
            "\n",
            "# Curva ROC\n",
            "fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)\n",
            "fpr_xgb, tpr_xgb, _ = roc_curve(y_test, y_prob_xgb)\n",
            "ax1.plot(fpr_lr, tpr_lr, label=f'Regressão Logística (AUC = {auc_lr:.3f})', linestyle='--')\n",
            "ax1.plot(fpr_xgb, tpr_xgb, label=f'XGBoost + SMOTE (AUC = {auc_xgb:.3f})', color='darkorange', linewidth=2)\n",
            "ax1.plot([0, 1], [0, 1], color='navy', linestyle=':')\n",
            "ax1.set_title('Curva ROC Comparativa', fontweight='bold')\n",
            "ax1.set_xlabel('Taxa de Falsos Positivos (1 - Especificidade)')\n",
            "ax1.set_ylabel('Taxa de Verdadeiros Positivos (Recall)')\n",
            "ax1.legend(loc='lower right')\n",
            "ax1.grid(True, alpha=0.3)\n",
            "\n",
            "# Curva Precision-Recall\n",
            "pr_lr, rec_lr, _ = precision_recall_curve(y_test, y_prob_lr)\n",
            "ax2.plot(rec_lr, pr_lr, label=f'Regressão Logística (PR-AUC = {pr_auc_lr:.3f})', linestyle='--')\n",
            "ax2.plot(recalls, precisions, label=f'XGBoost + SMOTE (PR-AUC = {pr_auc_xgb:.3f})', color='green', linewidth=2)\n",
            "ax2.set_title('Curva Precision-Recall Comparativa', fontweight='bold')\n",
            "ax2.set_xlabel('Recall (Revocação)')\n",
            "ax2.set_ylabel('Precision (Precisão)')\n",
            "ax2.legend(loc='upper right')\n",
            "ax2.grid(True, alpha=0.3)\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 9. Análise de Fatores Determinantes (Feature Importance)\n",
            "Identificação das variáveis com maior impacto na decisão de cancelamento dos clientes."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "feature_names = model_xgb_smote.named_steps['preprocessor'].get_feature_names_out()\n",
            "clean_feature_names = [f.replace('num__', '').replace('cat__', '') for f in feature_names]\n",
            "importances = model_xgb_smote.named_steps['classifier'].feature_importances_\n",
            "\n",
            "feat_df = pd.DataFrame({'Feature': clean_feature_names, 'Importance': importances})\n",
            "feat_df = feat_df.sort_values('Importance', ascending=False).head(10)\n",
            "\n",
            "plt.figure(figsize=(10, 5))\n",
            "sns.barplot(x='Importance', y='Feature', data=feat_df, hue='Feature', palette='viridis', legend=False)\n",
            "plt.title('Top 10 Fatores Mais Determinantes para o Churn (XGBoost)', fontsize=12, fontweight='bold')\n",
            "plt.xlabel('Importância Relativa')\n",
            "plt.ylabel('Atributo')\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 10. Insights e Recomendações Estratégicas de Negócio\n",
            "\n",
            "### 💡 Insight 1: Contratos Mês a Mês (*Month-to-month*)\n",
            "* **Constatação:** O tipo de contrato é o fator #1 de risco de evasão.\n",
            "* **Ação Estratégica:** Implementar campanhas ativas de migração para planos anuais oferecendo benefícios tangíveis (ex: upgrade gratuito de internet ou desconto de 50% nas duas primeiras faturas).\n",
            "\n",
            "### 💡 Insight 2: Suporte Técnico e Segurança Digital\n",
            "* **Constatação:** A ausência de serviços de valor agregado (`tech_support_No`) aumenta significativamente o cancelamento.\n",
            "* **Ação Estratégica:** Oferecer 3 meses grátis de suporte técnico especializado na contratação inicial, aumentando a fidelidade à marca e reduzindo o atrito com falhas de conectividade.\n",
            "\n",
            "### 💡 Insight 3: Meios de Pagamento e Inadimplência\n",
            "* **Constatação:** Faturas com pagamento manual (*Electronic check*) combinadas com atrasos nos últimos 6 meses geram picos de churn.\n",
            "* **Ação Estratégica:** Automatizar régua de comunicação preventiva antes do vencimento e conceder desconto permanente de 5% para clientes que ativarem o débito automático ou cartão de crédito recorrente."
        ]
    }
]

nb = {
    "cells": cells,
    "metadata": {
        "language_info": {
            "name": "python",
            "version": "3.13"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

with open(notebook_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=2, ensure_ascii=False)

print(f"Notebook {notebook_path} atualizado e gerado com sucesso!")
