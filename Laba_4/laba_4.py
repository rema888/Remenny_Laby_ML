import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# Читаем датасет
df = pd.read_csv('laba_4/boston.csv')
X = df.drop('MEDV', axis=1).astype(float)  # Признаки
y = df['MEDV'].astype(float)               # Целевая переменная (цена)

# Делим выборку на обучение и тест (80/20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Приводим признаки к одному масштабу
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# Функция отрисовки кривых обучения
def plot_learning_curve(estimator, title, X, y, scoring='r2', target_score=None, ax=None, invert_score=False):
    # Считаем метрики на кросс-валидации (5 частей) для 10 размеров выборки
    train_sizes, train_scores, val_scores = learning_curve(
        estimator, X, y, cv=5, scoring=scoring, n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 10), random_state=42
    )

    # Убираем минус у ошибки MSE
    if invert_score:
        train_scores = -train_scores
        val_scores = -val_scores

    # Находим среднее и разброс по частям
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)

    # Рисуем кривые обучения и валидации и их разброс
    ax.plot(train_sizes, train_mean, 'o-', color='blue', label='Train')
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
    ax.plot(train_sizes, val_mean, 'o-', color='green', label='Validation')
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.1, color='green')

    # Рисуем линию целевого показателя
    if target_score is not None:
        ax.axhline(target_score, color='red', linestyle='--', label=f'Target ({target_score})')

    # Настраиваем оси и легенду
    ax.set_title(title)
    ax.set_xlabel('Размер выборки')
    ax.set_ylabel('MSE' if invert_score else 'R2')
    ax.legend(loc='best')
    ax.grid(True)


# Создаем сетку под 3 графика
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Кривая R2 для линейной регрессии
plot_learning_curve(
    LinearRegression(), 'Linear Regression (R2)',
    X_train_scaled, y_train, scoring='r2', target_score=0.85, ax=axes[0]
)

# Кривая R2 для случайного леса
plot_learning_curve(
    RandomForestRegressor(random_state=42), 'Random Forest (R2)',
    X_train_scaled, y_train, scoring='r2', target_score=0.85, ax=axes[1]
)

# Кривая ошибки MSE для случайного леса
plot_learning_curve(
    RandomForestRegressor(random_state=42), 'Random Forest (MSE)',
    X_train_scaled, y_train, scoring='neg_mean_squared_error', ax=axes[2], invert_score=True
)

# Выравниваем отступы и выводим окно
plt.tight_layout()
plt.show()

# Создаем словарь с 3 моделями для сравнения
models = {
    'Linear Regression': LinearRegression(),
    'Ridge (alpha=10.0)': Ridge(alpha=10.0),
    'Lasso (alpha=0.5)': Lasso(alpha=0.5)
}

metrics_list = []                          # Список для хранения метрик качества
weights_df = pd.DataFrame(index=X.columns) # Таблица для хранения весов признаков

# Обучаем каждую модель по очереди и считаем показатели
for name, model in models.items():
    model.fit(X_train_scaled, y_train)     # Обучаем модель на масштабированных данных
    y_pred = model.predict(X_test_scaled)  # Делаем прогноз на тестовой выборке

    # Считаем и сохраняем 3 метрики качества
    metrics_list.append({
        'Модель': name,
        'R2': round(r2_score(y_test, y_pred), 4),
        'MSE': round(mean_squared_error(y_test, y_pred), 4),
        'MAE': round(mean_absolute_error(y_test, y_pred), 4)
    })

    # Сохраняем весовые коэффициенты признаков в таблицу
    weights_df[name] = np.round(model.coef_, 4)

# Выводим итоговую таблицу метрик в консоль
print("\nСравнение метрик моделей:")
print(pd.DataFrame(metrics_list).to_string(index=False))

# Выводим единую таблицу весовых коэффициентов
print("\nТаблица весовых коэффициентов:")
print(weights_df)