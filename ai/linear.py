import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Загружаем CSV
df = pd.read_csv('/Users/macbook/Downloads/house-prices-advanced-regression-techniques/train.csv')


# Выбираем признаки для модели
# Например: Overall Quality, Living Area, Year Built
X = df[['OverallQual', 'GrLivArea', 'YearBuilt']]
y = df['SalePrice']

# Разделяем на обучающую и тестовую выборки
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Обучаем модель линейной регрессии
model = LinearRegression()
model.fit(X_train, y_train)

# Предсказания
y_pred = model.predict(X_test)

# Метрики
mse = mean_squared_error(y_test, y_pred)
r2 = model.score(X_test, y_test)

print(f"Коэффициенты модели: {model.coef_}")
print(f"Свободный член (intercept): {model.intercept_}")
print(f"Среднеквадратичная ошибка (MSE): {mse}")
print(f"R^2 (коэффициент детерминации): {r2}")

# Визуализация фактических и предсказанных цен
plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred, color='blue', label='Предсказанные цены')
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='red', linestyle='--', label='Идеальная линия (y = x)')
plt.xlabel("Фактические цены")
plt.ylabel("Предсказанные цены")
plt.title("Сравнение фактических и предсказанных цен")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

