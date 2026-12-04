import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris, make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression


# Функция для разделения выборки, обучения и оценки логистической регрессии
def run_logistic_regression(X, y, dataset_name):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    clf = LogisticRegression(random_state=0)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    score = clf.score(X_test, y_test)

    print(f"\nРезультаты для {dataset_name}:")
    print("Предсказания на тестовой выборке:", y_pred)
    print(f"Точность модели (score): {score:.4f}")

    return clf


# Загрузка датасета Iris
iris = load_iris()

# Преобразование в DataFrame и добавление целевой переменной (сорта)
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['target'] = iris.target

print("Названия сортов:", iris.target_names)
print("Первые 5 строк датасета:")
print(df.head())

# Создаём два графика рядом для исследования признаков
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
colors = ['blue', 'green', 'red']

for target_idx, target_name, color in zip([0, 1, 2], iris.target_names, colors):
    subset = df[df['target'] == target_idx]

    # Зависимость sepal length - sepal width
    axes[0].scatter(
        subset['sepal length (cm)'],
        subset['sepal width (cm)'],
        color=color,
        label=target_name
    )

    # Зависимость petal length - petal width
    axes[1].scatter(
        subset['petal length (cm)'],
        subset['petal width (cm)'],
        color=color,
        label=target_name
    )

axes[0].set_xlabel('sepal length (cm)')
axes[0].set_ylabel('sepal width (cm)')
axes[0].set_title('Зависимость размеров чашелистика (Sepal)')
axes[0].legend()
axes[0].grid(True)

axes[1].set_xlabel('petal length (cm)')
axes[1].set_ylabel('petal width (cm)')
axes[1].set_title('Зависимость размеров лепестка (Petal)')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()

# Построение матрицы попарных графиков
df_plot = df.copy()
df_plot['species'] = df_plot['target'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})

sns.pairplot(df_plot.drop(columns=['target']), hue='species', palette=['blue', 'green', 'red'])
plt.suptitle('Попарные зависимости признаков Iris', y=1.02)
plt.show()

# Подготовка двух датасетов для бинарной классификации
# Первый датасет: setosa (0) и versicolor (1)
df_1 = df[df['target'].isin([0, 1])]

# Второй датасет: versicolor (1) и virginica (2)
df_2 = df[df['target'].isin([1, 2])]

print("\nРазмер 1-го датасета (setosa и versicolor):", df_1.shape)
print("Размер 2-го датасета (versicolor и virginica):", df_2.shape)

# Обучение и оценка модели для обоих датасетов
run_logistic_regression(df_1.drop(columns=['target']), df_1['target'], "1-го датасета (setosa и versicolor)")
run_logistic_regression(df_2.drop(columns=['target']), df_2['target'], "2-го датасета (versicolor и virginica)")

# Генерация случайного датасета для бинарной классификации
X_gen, y_gen = make_classification(
    n_samples=1000,
    n_features=2,
    n_redundant=0,
    n_informative=2,
    random_state=1,
    n_clusters_per_class=1
)

# Бинарная классификация для сгенерированного датасета
clf_gen = run_logistic_regression(X_gen, y_gen, "сгенерированного датасета")

# Отрисовка сгенерированного датасета и разделяющей прямой
plt.figure(figsize=(8, 6))
for class_value, color in zip([0, 1], ['blue', 'red']):
    plt.scatter(
        X_gen[y_gen == class_value, 0],
        X_gen[y_gen == class_value, 1],
        color=color,
        label=f'Класс {class_value}',
        alpha=0.7
    )

# Построение разделяющей прямой по коэффициентам модели
w1, w2 = clf_gen.coef_[0]
b = clf_gen.intercept_[0]
x_line = np.linspace(X_gen[:, 0].min(), X_gen[:, 0].max(), 100)
y_line = -(w1 * x_line + b) / w2

plt.plot(x_line, y_line, color='black', linestyle='--', linewidth=2, label='Разделяющая граница')

plt.xlabel('Признак 1')
plt.ylabel('Признак 2')
plt.title('Сгенерированный датасет и граница классификации')
plt.legend()
plt.grid(True)
plt.show()