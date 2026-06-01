import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

print("=" * 50)
print("REGRESSÃO LINEAR")
print("=" * 50)

# 1. CARREGAR OS DADOS
print("\n1. CARREGANDO OS DADOS...")

df_treino = pd.read_csv('train.csv')
df_teste = pd.read_csv('test.csv')

print(f"Treino original: {df_treino.shape[0]} amostras")
print(f"Teste original: {df_teste.shape[0]} amostras")

# REMOVER LINHAS COM VALORES NAN (vazios)
df_treino = df_treino.dropna()
df_teste = df_teste.dropna()
                               
print(f"\nTreino após remover NaN: {df_treino.shape[0]} amostras")
print(f"Teste após remover NaN: {df_teste.shape[0]} amostras")

print("\nPrimeiras linhas do treino:")
print(df_treino.head())

# 2. SEPARAR X (x) e y (y)
X_train = df_treino[['x']]
y_train = df_treino['y']

X_test = df_teste[['x']]
y_test = df_teste['y']

print(f"\nX_train shape: {X_train.shape}")
print(f"y_train shape: {y_train.shape}")

# 3. CRIAR E TREINAR O MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)

print("\nModelo treinado!")

print(f"\nEQUAÇÃO DA RETA:")
print(f"   y = {modelo.coef_[0]:.4f}x + {modelo.intercept_:.4f}")

# 4. FAZER PREVISÕES
y_pred = modelo.predict(X_test)

# 5. CALCULAR ERROS
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"\nMÉTRICAS DE ERRO:")
print(f"   MAE: {mae:.4f}")
print(f"   RMSE: {rmse:.4f}")

# 6. GRÁFICO
plt.figure(figsize=(10, 6))
plt.scatter(X_test, y_test, color='blue', alpha=0.6, label='Dados Reais (Teste)')

X_sorted = np.sort(X_test.values.flatten())
y_line = modelo.predict(X_sorted.reshape(-1, 1))
plt.plot(X_sorted, y_line, color='red', linewidth=2, label='Reta de Regressão')

plt.xlabel('x', fontsize=12)
plt.ylabel('y', fontsize=12)
plt.title('Regressão Linear: x vs y', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('regressao_linear.png', dpi=150, bbox_inches='tight')
plt.show()

# 7. REFLEXÃO
print("\n" + "=" * 50)
print("REFLEXÃO")
print("=" * 50)

print(f"""
1. O erro foi alto ou baixo?
   → MAE = {mae:.4f}
   → Como y varia aproximadamente de 0 a 100, este erro é BAIXO.

2. A variável x explica bem o y? Por quê?
   → SIM! O coeficiente angular é {modelo.coef_[0]:.4f}
   → Mostra uma relação positiva forte entre x e y.

3. Fórmula final:
   → y = {modelo.coef_[0]:.4f} × x + {modelo.intercept_:.4f}
""")

print("=" * 50)
print("CONCLUÍDO!")