import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

# --- Настройки страницы ---
st.set_page_config(page_title="🏠 Прогноз цен на квартиры", layout="wide")
st.title("🏙️ Прогноз стоимости квартиры с LinearRegression (логарифмирование)")

# --- Сайдбар ---
st.sidebar.header("⚙️ Настройки модели")
test_size = st.sidebar.slider("Размер тестовой выборки (%)", 10, 50, 20) / 100

uploaded_file = st.file_uploader("📂 Загрузите CSV-файл с данными", type="csv")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    df = df.fillna(0)  # Заполнение пропусков

    # --- Удаляем экстремальные выбросы ---
    df = df[df['SalePrice'] < df['SalePrice'].quantile(0.99)]

    st.write("📋 **Первые строки данных:**")
    st.dataframe(df.head())

    # --- Feature Engineering ---
    df['Age'] = 2025 - df['YearBuilt']
    df['TotalSF'] = df['GrLivArea'] + df['TotalBsmtSF']

    # --- Выбор признаков и целевой переменной ---
    features = [
        'OverallQual', 'GrLivArea', 'YearBuilt', 'BedroomAbvGr', 'FullBath',
        'GarageCars', 'GarageArea', 'TotalBsmtSF', '1stFlrSF', '2ndFlrSF', 'LotArea',
        'Age', 'TotalSF', 'Neighborhood'
    ]
    X = df[features]
    y = np.log1p(df['SalePrice'])  # логарифмирование целевой переменной

    # --- One-Hot Encoding для Neighborhood ---
    X = pd.get_dummies(X, columns=['Neighborhood'], drop_first=True)

    # --- Разделение данных ---
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

    # --- Модель LinearRegression ---
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred_log = model.predict(X_test)
    y_pred = np.expm1(y_pred_log)  # возвращаем в исходный масштаб

    # --- Метрики ---
    mse = mean_squared_error(np.expm1(y_test), y_pred)
    r2 = r2_score(np.expm1(y_test), y_pred)
    st.subheader("📊 Метрики модели")
    col1, col2 = st.columns(2)
    col1.metric("Среднеквадратичная ошибка (MSE)", f"{mse:,.0f}")
    col2.metric("R²", f"{r2:.3f}")

    # --- Ввод данных пользователем ---
    st.subheader("🏘️ Введите характеристики квартиры для прогноза цены")
    col1, col2, col3 = st.columns(3)
    with col1:
        overall_qual = st.slider("Общее качество дома (1–10)", 1, 10, 7)
        year_built = st.number_input("Год постройки", min_value=1900, max_value=2025, value=2010)
    with col2:
        gr_liv_area = st.number_input("Жилая площадь (кв. футы)", min_value=500, max_value=5000, value=1500)
        bedroom = st.slider("Количество спален", 1, 10, 3)
    with col3:
        full_bath = st.slider("Количество ванных комнат", 1, 5, 2)
        garage_cars = st.slider("Количество машиномест в гараже", 0, 5, 1)

    if st.button("🔮 Предсказать стоимость"):
        input_data = pd.DataFrame({
            'OverallQual': [overall_qual],
            'GrLivArea': [gr_liv_area],
            'YearBuilt': [year_built],
            'BedroomAbvGr': [bedroom],
            'FullBath': [full_bath],
            'GarageCars': [garage_cars],
            'GarageArea': [0],
            'TotalBsmtSF': [0],
            '1stFlrSF': [gr_liv_area],
            '2ndFlrSF': [0],
            'LotArea': [0],
            'Age': [2025 - year_built],
            'TotalSF': [gr_liv_area + 0]
        })
        for col in X.columns:
            if col not in input_data.columns:
                input_data[col] = 0

        predicted_price = np.expm1(model.predict(input_data))[0]  # возвращаемся к исходной шкале
        st.success(f"💰 Примерная стоимость квартиры: **${predicted_price:,.0f}**")

    # --- Графики ---
    st.subheader("📈 Визуализация результатов")
    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("### 🎯 Фактические vs Предсказанные цены")
        fig1, ax1 = plt.subplots(figsize=(5, 4))
        sns.scatterplot(x=np.expm1(y_test), y=y_pred, alpha=0.7, color="royalblue", ax=ax1)
        ax1.plot([np.expm1(y_test).min(), np.expm1(y_test).max()],
                 [np.expm1(y_test).min(), np.expm1(y_test).max()],
                 color="red", linestyle="--", label="Идеальная линия")
        ax1.set_xlabel("Фактические цены")
        ax1.set_ylabel("Предсказанные цены")
        ax1.legend()
        ax1.grid(True)
        st.pyplot(fig1)
    with col_right:
        st.markdown("### 📉 Ошибки предсказаний (Residuals)")
        residuals = np.expm1(y_test) - y_pred
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        sns.histplot(residuals, bins=25, kde=True, color="tomato", ax=ax2)
        ax2.set_title("Распределение ошибок")
        ax2.set_xlabel("Ошибка (Фактическое - Предсказанное)")
        ax2.grid(True)
        st.pyplot(fig2)

else:
    st.info("⬆️ Пожалуйста, загрузите CSV-файл, чтобы начать.")
