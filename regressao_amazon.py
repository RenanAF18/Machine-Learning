"""
Random Forest Regression - Vendas da Amazon
Projeto iniciante em Machine Learning

Autor: [Sávio Renan Alves Furtado]
Data: Fevereiro 2026
"""


# IMPORTS

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


# CONFIGURAÇÕES

CAMINHO_DADOS = '/mnt/user-data/uploads/amazon_sales_dataset.csv'
CAMINHO_SAIDA = '/mnt/user-data/outputs/projeto_regressao/resultados.png'
RANDOM_STATE = 42
TAMANHO_TESTE = 0.2


# 1. CARREGAMENTO DOS DADOS

print("\n=== PREVISÃO DE VENDAS DA AMAZON ===\n")
print("1. Carregando dados...")

df = pd.read_csv(CAMINHO_DADOS)
print(f"Total de vendas: {len(df):,}\n")


# 2. EXPLORAÇÃO DOS DADOS

print("2. Explorando os dados...")

print("\nPrimeiras linhas:")
print(df.head())

print("\nInformações básicas:")
print(df.info())

print("\nEstatísticas:")
print(df[['price', 'quantity_sold', 'total_revenue']].describe())
print()


# 3. ANÁLISE DE CORRELAÇÃO

print("3. Analisando correlações...")

colunas = ['price', 'discount_percent', 'quantity_sold', 
           'rating', 'discounted_price', 'total_revenue']
correlacao = df[colunas].corr()['total_revenue'].sort_values(ascending=False)
print(correlacao)
print()


# 4. PREPARAÇÃO DOS DADOS

print("4. Preparando dados...")

# Definir features 
features = ['discounted_price', 'quantity_sold', 'price']
X = df[features]

# Definir target
y = df['total_revenue']

# Dividir em conjunto de treino e teste
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TAMANHO_TESTE, random_state=RANDOM_STATE
)

print(f"Treino: {len(X_train):,} vendas")
print(f"Teste: {len(X_test):,} vendas\n")


# 5. TREINAMENTO DO MODELO

print("5. Treinando modelo...")

modelo = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE)
modelo.fit(X_train, y_train)

print("Modelo treinado!")
print("\nImportância das features:")
for feature, importancia in zip(features, modelo.feature_importances_):
    print(f"  {feature}: {importancia:.1%}")
print()


# 6. PREVISÕES

print("6. Fazendo previsões...")

y_pred = modelo.predict(X_test)

print("\nExemplos de previsões:")
for i in range(10):
    print(f"Real: ${y_test.iloc[i]:7.2f} | Previsto: ${y_pred[i]:7.2f}")
print()


# 7. AVALIAÇÃO DO MODELO

print("7. Avaliando modelo...")

mae = mean_absolute_error(y_test, y_pred)
print(f"MAE: ${mae:.2f}")
print(f"(Erro médio de ${mae:.2f} por previsão)\n")


# 8. VISUALIZAÇÃO DOS RESULTADOS

print("8. Criando gráficos...")

plt.figure(figsize=(14, 5))

# Gráfico 1: Quantidade vs Receita
plt.subplot(1, 2, 1)
plt.scatter(X_test['quantity_sold'], y_test, alpha=0.5, label='Real')
plt.scatter(X_test['quantity_sold'], y_pred, alpha=0.3, s=10, label='Previsto')
plt.xlabel('Quantidade Vendida')
plt.ylabel('Receita Total ($)')
plt.title('Quantidade vs Receita')
plt.legend()
plt.grid(alpha=0.3)

# Gráfico 2: Real vs Previsto
plt.subplot(1, 2, 2)
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
         'r--', label='Previsão Perfeita')
plt.xlabel('Receita Real ($)')
plt.ylabel('Receita Prevista ($)')
plt.title('Real vs Previsto')
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(CAMINHO_SAIDA, dpi=300)
print("Gráfico salvo!\n")


# 9. TESTE COM NOVOS DADOS

print("9. Testando com dados novos...")

# Criar dados de exemplo
novos_dados = pd.DataFrame({
    'discounted_price': [100, 200, 300],
    'quantity_sold': [2, 3, 5],
    'price': [120, 240, 350]
})

# Fazer previsões
previsoes = modelo.predict(novos_dados)

print("\nPrevisões:")
for i in range(len(novos_dados)):
    preco = novos_dados.iloc[i]['discounted_price']
    qtd = novos_dados.iloc[i]['quantity_sold']
    prev = previsoes[i]
    print(f"Produto: ${preco:.0f}, Qtd: {qtd} → Receita prevista: ${prev:,.2f}")


# RESUMO FINAL

print("\n" + "="*50)
print("PROJETO CONCLUÍDO!")
print("="*50)
print(f"\nErro médio: ${mae:.2f}")
print(f"Total analisado: {len(df):,} vendas")