**Credit Card Fraud Detection**

Projeto de ciência de dados voltado à detecção de transações fraudulentas em cartões de crédito, utilizando um problema de classificação binária com forte desbalanceamento de classes.

**1.Problema de negócio**

Diariamente, instituições financeiras processam milhões de transações de cartão de crédito, sendo apenas uma pequena parcela delas fraudulenta. Apesar de representarem uma pequena parcela, o impacto financeiro é significativo. 

O grande desafio está justamente nos falsos negativos, aquelas fraudes que não são detectadas e geram prejuízo financeiro, e nos falsos positivos, transações legais bloqueadas por engano, gerando insatisfação de clientes.

Diante disso, o objetivo deste projeto é construir um modelo de classificação capaz de identificar transações fraudulentas (Class = 1) em meio a um grande volume de transações legítimas, avaliando o trade-off entre precisão e recall característico de problemas de fraude.

**2.Dataset**

Dataset público de transações de cartão de crédito (creditcard.csv), contendo variáveis numéricas anonimizadas (V1 a V28, resultado de uma transformação PCA), além de Time, Amount e a variável resposta Class.

Link: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

**3.Estrutura do notebook**

1.	Bibliotecas
2.	Importação do dataset e separação treino/teste (train_test_split estratificado)
3.	Descrição dos dados — dimensões, tipos, valores nulos, estatística descritiva
4.	Feature Engineering — conversão da variável Time (segundos) para Hour
5.	Filtragem de variáveis
6.	Análise Exploratória de Dados (EDA) 
o	Univariada: forte desbalanceamento entre classes normal e fraude
o	Bivariada: relação entre Amount, Hour e Class, além da análise individual das variáveis V1 a V28
o	Multivariada: análise de correlação entre variáveis numéricas
7.	Preparação dos dados — RobustScaler para as variáveis V1-V28 e Amount (mais robusto a outliers), transformação logarítmica de Amount
8.	Seleção de features — seleção via Boruta
9.	Machine Learning — comparação entre Logistic Regression, Random Forest Classifier e XGBoost Classifier, avaliados por validação cruzada estratificada (StratifiedKFold) nas métricas accuracy, precision, recall, F1 e ROC AUC
10.	Fine Tuning — otimização de hiperparâmetros do Random Forest via Random Search
11.	Modelo final — treinamento do Random Forest com os melhores hiperparâmetros
12.	Interpretação dos resultados — análise da matriz de confusão do modelo final

**4.Principais resultados*

Após o estudo de vários modelos de classificação, escolheu-se o modelo de Random Forest Classifier para dar seguimento no projeto. De forma a aprimorar os resultados do modelo, utilizou-se o método de Random Search no fine tuning, definindo assim os melhores hiperparâmetros para o modelo. 
O modelo final, apresentou bom desempenho na detecção de fraudes, com aproximadamente 8 em cada 10 transações sinalizadas como fraude sendo verdadeiras fraudes (precision), e capturando cerca de 8 em cada 10 fraudes reais existentes na base de teste (recall).
Como próximo passo, o ideal seria alinhar com o time de negócio a definição do threshold de decisão mais adequado, ponderando o trade-off entre precision e recall de acordo com o custo real de falsos positivos (bloqueio de transações legais) e falsos negativos (fraudes não detectadas) para a operação.

**5.Tecnologias utilizadas**

•	Python
•	Pandas / NumPy
•	Matplotlib / Seaborn
•	Scikit-learn
•	XGBoost
•	Boruta
