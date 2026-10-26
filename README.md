# Credit Card Fraud Detection

Projeto de ciência de dados para detecção de transações fraudulentas em cartões de crédito, tratado como um problema de classificação binária com forte desbalanceamento de classes. O projeto vai além da escolha do modelo: inclui a análise do **threshold de decisão** com base no trade-off entre fraudes perdidas e transações legítimas bloqueadas.

## 1. Problema de negócio

Instituições financeiras processam milhões de transações por dia e só uma pequena parcela é fraude, mas o impacto financeiro é grande. Há dois tipos de erro, com custos diferentes:

- **Falso negativo:** fraude não detectada, que gera prejuízo financeiro direto.
- **Falso positivo:** transação legítima bloqueada, que gera insatisfação do cliente.

O objetivo é construir um classificador capaz de identificar transações fraudulentas (`Class = 1`) e **entregar ao time de negócio os dados necessários para escolher o ponto de operação** (threshold) entre precision e recall.

## 2. Dataset

Dataset público [Credit Card Fraud Detection (Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 284.807 transações, das quais 492 são fraudes (~0,17%). Contém `V1` a `V28` (componentes de uma transformação PCA, anonimizados), `Time`, `Amount` e a variável resposta `Class`.

Split treino/teste estratificado 80/20: 394 fraudes no treino e 98 no teste.

## 3. O que mudou nesta versão

| Tema | Versão anterior | Versão atual |
|---|---|---|
| Decisão de classificação | Threshold fixo em 0,5 | Análise da curva precision × recall por threshold, com tabela de decisão para o negócio e threshold de 0,20 comparado ao padrão |
| Obtenção das probabilidades | Não se aplicava | `cross_val_predict` com `StratifiedKFold` **no treino**, de modo que o threshold é escolhido sem olhar o conjunto de teste |
| Linguagem de negócio | Apenas métricas | Tabela com fraudes perdidas, custo estimado das fraudes perdidas e transações normais bloqueadas por threshold |
| Métricas de avaliação | accuracy, precision, recall, F1, ROC AUC | Accuracy deixa de ser usada para decidir (viés da classe majoritária); foco em precision, recall, F1 e **PR AUC** |
| Diagnóstico de overfitting | Não havia | Comparação treino × validação por fold e checagem com `max_depth` menor |
| Resultado final | Reportado em termos aproximados ("8 em 10") | Matrizes de confusão no teste para os dois thresholds, com números exatos |

## 4. Estrutura do notebook

1. Bibliotecas
2. Importação do dataset e split treino/teste estratificado
3. Descrição dos dados: dimensões, tipos, nulos, estatística descritiva
4. Feature Engineering: `Time` (segundos) convertido em `Hour`
5. Filtragem de variáveis
6. EDA
   - Univariada: desbalanceamento entre normal e fraude
   - Bivariada: `Amount`, `Hour` e `V1`–`V28` por classe
   - Multivariada: correlação entre variáveis numéricas
7. Preparação dos dados: `log1p` em `Amount`; `Time`/`Hour` não entra nos modelos, pois não há informação para dar sentido à coluna além de ser o tempo desde a primeira transação
8. Seleção de features com Boruta (24 variáveis mantidas; `V15`, `V22`, `V23`, `V24` e `V25` foram descartadas)
9. Comparação de modelos com `StratifiedKFold` (5 folds) e `RobustScaler` dentro de `Pipeline` para evitar vazamento: Logistic Regression, Random Forest e XGBoost
10. Fine tuning do Random Forest com Random Search (9 combinações, 5 folds, scoring F1)
11. Modelo final
    - 11.1 Threshold padrão (0,5)
    - 11.2 Otimização do threshold: curva precision/recall, tabela para o negócio e avaliação no teste
12. Interpretação dos resultados

## 5. Principais resultados

### 5.1 Comparação de modelos (validação cruzada no treino, threshold 0,5)

| Modelo | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|
| Logistic Regression | 0,061 | 0,906 | 0,115 | 0,981 |
| Random Forest | 0,947 | 0,744 | 0,832 | 0,945 |
| XGBoost | 0,913 | 0,810 | 0,856 | 0,975 |

A Logistic Regression tem bom ROC AUC, mas precision de 6% no threshold padrão: bloquearia cerca de 16 transações legítimas para cada fraude capturada. O ROC AUC fica otimista em dados tão desbalanceados, e por isso o projeto passa a usar também **PR AUC** (average precision), que reflete melhor o desempenho na classe rara.

### 5.2 Threshold: tabela para o time de negócio

Probabilidades obtidas por validação cruzada no treino (394 fraudes). Custo médio por fraude usado na estimativa: o valor médio de `Amount` das fraudes no treino.

| Threshold | Precision | Recall | Fraudes perdidas | Normais bloqueadas |
|---|---|---|---|---|
| 0,10 | 0,74 | 0,84 | 65 | 117 |
| 0,20 | 0,87 | 0,82 | 72 | 49 |
| 0,30 | 0,90 | 0,79 | 81 | 35 |
| 0,40 | 0,92 | 0,77 | 91 | 25 |
| 0,50 | 0,94 | 0,75 | 100 | 19 |

Ao baixar o threshold de 0,50 para 0,20, recuperam-se 28 fraudes (cerca de 3,5 mil em valor médio) ao custo de 30 transações normais a mais bloqueadas. Abaixo de 0,20 o ganho encolhe: de 0,20 para 0,10 recuperam-se só 7 fraudes e bloqueiam-se 68 normais a mais.

### 5.3 Modelo final no conjunto de teste (98 fraudes)

| Threshold | TP | FN | FP | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| 0,50 | 75 | 23 | 4 | 0,95 | 0,77 | 0,85 |
| 0,20 | 85 | 13 | 20 | 0,81 | 0,87 | 0,84 |

Reduzir o threshold para 0,20 captura **10 fraudes a mais** e bloqueia **16 transações normais a mais**. A escolha final depende do custo real de cada tipo de erro para a operação.

## 6. Limitações e próximos passos

- O conjunto de teste tem só 98 fraudes; uma fraude a mais ou a menos move o recall em cerca de 1 ponto percentual. Vale reportar intervalo de confiança (bootstrap) ou repetir a validação.
- O Random Forest tem F1 de treino próximo de 1,0 contra ~0,83 na validação. Testar `max_depth` e `min_samples_leaf` mais restritivos e ampliar o espaço do Random Search.
- O XGBoost teve F1 e recall maiores que o Random Forest na validação cruzada, mas para o projeto definiu-se o Random Forest como modelo a ser trabalhado. Em uma nova versão, vale tunar os dois antes de fechar a escolha.
- Considerar `Time`/`Hour` como variável cíclica, calibração de probabilidades e monitoramento de drift em produção.

## 7. Tecnologias

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, XGBoost, Boruta
