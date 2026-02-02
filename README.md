# Previsão de Vendas da Amazon com Random Forest

Projeto de Machine Learning iniciante que prevê a receita total de vendas usando Random Forest Regression.

# 📋 Requisitos

```bash
pip install pandas matplotlib scikit-learn
```

## 🚀 Como usar

1. Certifique-se de ter o arquivo `amazon_sales_dataset.csv` na mesma pasta
2. Execute o script:
```bash
python regressao_simples.py
```

## 📊 O que o projeto faz

1. **Carrega** 50.000 vendas da Amazon
2. **Explora** os dados (primeiras linhas, estatísticas, correlações)
3. **Prepara** os dados separando features (X) e target (y)
4. **Treina** um modelo Random Forest com 100 árvores
5. **Prevê** a receita total de novas vendas
6. **Avalia** o modelo usando MAE (Mean Absolute Error)
7. **Visualiza** os resultados em gráficos
8. **Testa** com dados novos

## 🎯 Features utilizadas

- `discounted_price`: Preço com desconto
- `quantity_sold`: Quantidade vendida
- `price`: Preço original

## 📈 Resultados

- **MAE**: $0.09 (erro médio de 9 centavos por previsão)
- **Importância das features**:
  - discounted_price: 54.8%
  - quantity_sold: 45.2%
  - price: 0.0%

## 📁 Arquivos gerados

- `resultados.png`: Gráficos de visualização das previsões

## 🧠 Conceitos de ML aplicados

- Train/Test Split (80/20)
- Random Forest Regression
- Feature Importance
- Mean Absolute Error (MAE)
- Cross-validation implícita no Random Forest

## 📝 Estrutura do código

```
regressao_simples.py
├── main()              # Função principal
├── criar_graficos()    # Visualização
└── testar_modelo()     # Testes com dados novos
```


---
Projeto desenvolvido para fins educacionais
