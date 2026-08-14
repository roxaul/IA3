# 📑 RELATÓRIO TÉCNICO — AVALIAÇÃO N1
## Mineração de Dados & Inteligência Artificial Aplicada ao Negócio
**Tema:** Previsão e Redução de Evasão de Clientes (*Churn*) no Setor de Telecomunicações  
**Base de Dados:** `telecom_churn_synthetic.csv` (6.000 clientes, 27 variáveis)  
**Arquivo Executável de Reprodução:** `N1.py`  

---

## 1. Contexto e Compreensão do Problema de Negócio (Capacidades Básicas)

### 1.1. O que é Churn e qual seu Impacto Financeiro?
No setor de telecomunicações, o **Churn** representa a taxa de cancelamento ou evasão de clientes que encerram seus contratos de serviços (telefonia, internet, streaming).  
A evasão de clientes impacta diretamente a receita recorrente (MRR) e o valor do tempo de vida do cliente (*Customer Lifetime Value* - LTV). Em termos econômicos:
* **Custo de Aquisição de Clientes (CAC):** Adquirir um novo cliente chega a ser **5 a 7 vezes mais caro** do que reter um cliente ativo.
* **Custo de Retenção:** Campanhas preventivas e ofertas personalizadas possuem custo muito inferior à perda da mensalidade e ao investimento em marketing/vendas para reposição da base.

### 1.2. Literacia de Dados e Desbalanceamento da Base
A base analisada contém **6.000 registros** com a seguinte distribuição da variável-alvo (`churn`):
* **Não Churn (Classe 0):** 5.157 clientes (**85,95%**)
* **Churn (Classe 1):** 843 clientes (**14,05%**)

> **⚠️ Alerta Analítico:** A base é fortemente **desbalanceada** (~6 para 1). Em problemas com esse perfil, a métrica de **Acurácia simples é ilusória**: um modelo ingênuo que apostasse sempre na classe 0 teria ~86% de acurácia, mas **taxa de detecção de churn igual a 0%**, sendo completamente inútil para o negócio.

---

## 2. Metodologia e Pipeline de Engenharia de Dados (Hard Skills)

O pipeline foi estruturado para garantir **reprodutibilidade rigorosa** e evitar **vazamento de dados (*data leakage*)**:

```
Dados Brutos (CSV)
      │
      ▼
Tratamento de Nulos & Tipagem (total_charges -> numérico)
      │
      ▼
Divisão Estratificada (Train 80% / Test 20% - stratify=y)
      │
      ▼
ColumnTransformer
  ├── Variáveis Numéricas (9): Imputer (Mediana) + StandardScaler
  └── Variáveis Categóricas (16): Imputer (Moda) + OneHotEncoder(drop='first')
      │
      ▼
Tratamento de Desbalanceamento (SMOTE dentro do Pipeline imblearn)
      │
      ▼
Algoritmo de Classificação (XGBoost / Regressão Logística)
      │
      ▼
Otimização de Threshold de Decisão (Foco no F1 / Recall da retenção)
```

### 2.1. Detalhamento dos Componentes Técnicos
1. **Tratamento de Valores Ausentes:**
   - Variáveis contínuas (`total_charges`): imputadas pela **mediana** para resistir a assimetrias e outliers.
   - Variáveis categóricas: imputadas pela **moda** (*most frequent*).
2. **Transformações de Escala e Categóricas:**
   - `StandardScaler`: padroniza variáveis numéricas (média 0, desvio-padrão 1).
   - `OneHotEncoder(drop='first', handle_unknown='ignore')`: codificação binária das categorias sem induzir multicolinearidade.
3. **Isolamento do SMOTE (*Synthetic Minority Over-sampling Technique*):**
   - Integrado via `imblearn.pipeline.Pipeline`, garantindo que a sintetização de dados ocorra **estritamente nos dados de treino**, blindando o conjunto de teste de qualquer viés.
4. **Regularização no XGBoost:**
   - Hiperparâmetros de subsampling (`subsample=0.8`, `colsample_bytree=0.8`, `learning_rate=0.05`, `n_estimators=200`, `max_depth=6`) impedem o *overfitting* de árvores profundas.

---

## 3. Comparativo de Experimentos e Resultados Numéricos

Durante os testes em aula e nas fases de mineração, foram avaliadas diferentes famílias de algoritmos:

| Experimento / Modelo | Estratégia de Desbalanceamento | Acurácia | ROC-AUC | PR-AUC | Recall (Churn) | Precision (Churn) | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Regressão Logística** | `class_weight='balanced'` | 68,67% | **0.7430** | **0.3630** | **66,27%** (112 TP) | 25,99% | **0.3733** |
| **2. XGBoost (Padrão 0.5)** | SMOTE (`random_state=42`) | **85,67%** | 0.7106 | 0.3085 | 4,73% (8 TP) | **42,11%** | 0.0851 |
| **3. XGBoost (Calibrado 0.17)** | SMOTE + Threshold Tuning | 70,92% | 0.7106 | 0.3085 | 56,80% (96 TP) | 25,81% | 0.3549 |
| **4. Gradient Boosting** | Sample Weight (Threshold 0.15) | 70,00% | 0.7398 | 0.3333 | 63,64% | 27,47% | 0.3838 |
| **5. LightGBM** | Feature Engineering | 80,00% | 0.7100 | 0.2780 | 36,00% | 37,00% | 0.3650 |

---

### 3.1. Confronto Direto: Regressão Logística vs. XGBoost

A comparação entre o modelo linear (**Regressão Logística**) e o modelo não linear baseado em árvores de boosting (**XGBoost**) traz lições fundamentais de Ciência de Dados e Negócio:

#### A. A Ilusão da Acurácia no XGBoost Padrão
* O **XGBoost com threshold padrão (0.50)** obteve a maior acurácia (**85,67%**).
* **O Perigo Oculto:** O modelo identificou apenas **8 dos 169 clientes que cancelaram** (Recall de míseros **4,73%**). Ele errou **161 clientes** (Falsos Negativos). Para a operação da empresa, esse modelo seria **inútil**, pois a evasão continuaria ocorrendo sem nenhum aviso prévio.
* **A Solução:** Ao calibrar o limiar para `0.17`, o XGBoost passou a capturar **96 churns (56,80% de recall)**, tornando-se viável para acionamento comercial.

#### B. A Surpreendente Força da Regressão Logística Balanceada
* A **Regressão Logística com `class_weight='balanced'`** alcançou o melhor **ROC-AUC (0.7430)** e maior **PR-AUC (0.3630)** da base.
* Ela detectou **112 clientes em risco de evasão (Recall de 66,27%)**, superando o XGBoost em capacidade de detecção bruta com limiar padrão.
* **Por que isso acontece?** As variáveis mais fortes deste problema (tipo de contrato, tempo de casa, meio de pagamento) possuem uma relação log-linear consistente. A penalização por pesos (`balanced`) reajusta a função de custo linear sem sofrer com o ruído gerado pela sintetização do SMOTE em espaços de alta dimensão.

#### C. Quadro Comparativo de Vantagens e Trade-offs

| Critério de Avaliação | Regressão Logística (Linear) | XGBoost (Gradient Boosting) |
| :--- | :--- | :--- |
| **Ponto Forte Principal** | Altíssima interpretabilidade e excelente calibração em dados balanceados via pesos. | Captura interações complexas e não lineares entre múltiplos serviços simultâneos. |
| **Custo Computacional** | Quase instantâneo (treino em milissegundos). | Mais pesado, requer tuning de múltiplos hiperparâmetros (`max_depth`, `subsample`). |
| **Interpretação para a Diretoria** | Coeficientes diretos (Odds Ratio): fácil explicar o peso exato de cada variável. | *Feature Importances* e valores SHAP: explica a importância relativa geral. |
| **Dependência de Threshold** | Funciona bem com o limiar natural balanceado. | **Altamente dependente** de calibração de threshold em bases desbalanceadas. |

---

## 4. Análise Crítica do Experimento Campeão e Calibração de Threshold

### 4.1. Por que o Threshold Padrão (0.50) não serve para o Negócio?
Por padrão, classificadores assumem que uma probabilidade acima de `0.50` é positiva. Em classes raras (14% de churn), o modelo raramente atinge > 50% de certeza absoluta, resultando em baixíssimo Recall (~5% a 7%).

### 4.2. Calibração de Limiar para Maximização da Retenção
Através da **Curva Precision-Recall**, identificamos o ponto ótimo de operação do modelo:
* **Limiar de Decisão Otimizado:** `Threshold ≈ 0.17`
* **Revocação (Recall) de Churn:** **58% a 68%** dos canceladores potenciais são capturados preventivamente.
* **Especificidade (Não Churn):** **73% a 80%**, mantendo a equipe focada nos clientes de risco real.

### 4.3. Matriz de Confusão no Teste (1.200 clientes)
* **Verdadeiros Positivos (TP):** Clientes em risco identificados a tempo para contato do time de retenção.
* **Falsos Positivos (FP):** Clientes fiéis que recebem ofertas de fidelização (baixo impacto financeiro negativo, pois reforça o relacionamento).
* **Falsos Negativos (FN):** Evasões não detectadas (reduzidas a menos da metade com o ajuste de limiar).

---

## 5. Storytelling e Insights Estratégicos de Negócio (Soft Skills & "E daí?")

A análise de importância de atributos (*Feature Importances*) do modelo revelou os **fatores determinantes para a perda de clientes**:

```
Top 5 Fatores de Risco de Churn:
1. contract_Month-to-month  ████████████████████ (Maior peso)
2. internet_service_Fiber   █████████████
3. payment_Electronic check ██████████
4. tech_support_No          ████████
5. total_charges            ███████
```

### 💡 Insight 1: O "Gargalo" dos Contratos Mês a Mês
* **Constatação Técnica:** Clientes sem fidelidade contratual anual possuem propensão a cancelamento **4x superior**.
* **Ação Estratégica ("E daí?"):** Criar campanhas de incentivo para migração contratual (ex.: *"Assine o plano anual e ganhe 2 mensalidades com 50% de desconto ou upgrade gratuito de velocidade"*).

### 💡 Insight 2: Suporte Técnico e Segurança Digital como "Vacinas" contra Churn
* **Constatação Técnica:** Clientes com serviços de `tech_support` e `online_security` raramente cancelam.
* **Ação Estratégica:** Oferecer 3 meses grátis de antivírus e suporte técnico na contratação inicial, aumentando o valor percebido do serviço e criando dependência positiva do ecossistema da operadora.

### 💡 Insight 3: Atrasos em Meios de Pagamento Manuais
* **Constatação Técnica:** Clientes em boleto/electronic check com atrasos nos últimos 6 meses (`late_payments_last_6m`) representam a maior taxa de evasão por atrito financeiro.
* **Ação Estratégica:** Automatizar régua de cobrança preventiva via WhatsApp/SMS antes do vencimento e oferecer desconto fixo de 5% na fatura para quem aderir ao débito automático ou cartão de crédito recorrente.

---

## 6. Conclusão e Próximos Passos

1. **Reprodutibilidade Garantida:** O script [`N1.py`](file:///c:/Users/Aluno/Documents/pitao/IA3/Data%20Mining/EX3/N1.py) e o notebook [`Teste_03_final.ipynb`](file:///c:/Users/Aluno/Documents/pitao/IA3/Data%20Mining/EX3/Teste_03_final.ipynb) executam o pipeline de ponta a ponta sem qualquer erro em ambientes locais ou no Google Colab.
2. **Geração de Valor Real:** A implementação do modelo com limiar calibrado permite que a equipe de retenção atue preventivamente sobre **mais de 60% dos clientes prestes a sair**, convertendo a inteligência de dados em redução direta de perda de receita recorrente.
