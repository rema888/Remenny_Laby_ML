import time
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

df = pd.read_csv('Laba_5/Laba_5.1/diabetes.csv')
X = df.drop('Outcome', axis=1)  # Медицинские признаки
y = df['Outcome']               # Целевой класс (1 - диабет, 0 - здоров)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Обучаем базовый случайный лес со стандартными настройками и замеряем время
start_time = time.time()
rf_base = RandomForestClassifier(random_state=42)
rf_base.fit(X_train, y_train)
rf_base_time = time.time() - start_time

# Делаем прогноз и выводим стандартные метрики
y_pred = rf_base.predict(X_test)
print("Базовый Random Forest (стандартные настройки):")
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
print(f"F1-score:  {f1_score(y_test, y_pred):.4f}")
print(f"Время обучения: {rf_base_time:.4f} сек\n")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 1. Исследование качества от глубины деревьев (max_depth от 1 до 20)
depths = range(1, 21)
f1_depth = []

for d in depths:
    clf = RandomForestClassifier(max_depth=d, random_state=42)
    clf.fit(X_train, y_train)
    f1_depth.append(f1_score(y_test, clf.predict(X_test)))

axes[0].plot(depths, f1_depth, 'o-', color='blue')
axes[0].set_title('Качество (F1) от глубины деревьев')
axes[0].set_xlabel('Глубина (max_depth)')
axes[0].set_ylabel('F1-score')
axes[0].grid(True)

# 2. Исследование качества от количества признаков (max_features от 1 до 8)
features_range = range(1, X.shape[1] + 1)
f1_features = []

for f in features_range:
    clf = RandomForestClassifier(max_features=f, random_state=42)
    clf.fit(X_train, y_train)
    f1_features.append(f1_score(y_test, clf.predict(X_test)))

axes[1].plot(features_range, f1_features, 'o-', color='green')
axes[1].set_title('Качество (F1) от числа признаков')
axes[1].set_xlabel('Число признаков (max_features)')
axes[1].set_ylabel('F1-score')
axes[1].set_xticks(features_range)
axes[1].grid(True)

# 3. Исследование качества и времени от числа деревьев (n_estimators)
n_trees = [10, 25, 50, 100, 150, 200, 300, 400, 500]
f1_trees = []
times_trees = []

for n in n_trees:
    t0 = time.time()
    clf = RandomForestClassifier(n_estimators=n, random_state=42)
    clf.fit(X_train, y_train)
    times_trees.append(time.time() - t0)
    f1_trees.append(f1_score(y_test, clf.predict(X_test)))

# Рисуем кривую качества на левой оси
ax3_time = axes[2].twinx()  # Создаем вторую ось Y справа для времени
l1 = axes[2].plot(n_trees, f1_trees, 'o-', color='purple', label='F1-score')
l2 = ax3_time.plot(n_trees, times_trees, 's--', color='orange', label='Время (сек)')

axes[2].set_title('Качество и время от числа деревьев')
axes[2].set_xlabel('Число деревьев (n_estimators)')
axes[2].set_ylabel('F1-score', color='purple')
ax3_time.set_ylabel('Время обучения (сек)', color='orange')
axes[2].grid(True)

lines = l1 + l2
labels = [l.get_label() for l in lines]
axes[2].legend(lines, labels, loc='best')

plt.tight_layout()
plt.show()





from xgboost import XGBClassifier

# Перебираем несколько вариантов настроек XGBoost для сравнения
xgb_configs = [
    {
        'Название': '1. XGBoost (базовый)',
        'params': {'random_state': 42}
    },
    {
        'Название': '2. XGBoost (неглубокие деревья, max_depth=2)',
        'params': {'n_estimators': 100, 'max_depth': 2, 'learning_rate': 0.1, 'random_state': 42}
    },
    {
        'Название': '3. XGBoost (глубокие + высокий шаг, depth=6, lr=0.3)',
        'params': {'n_estimators': 200, 'max_depth': 6, 'learning_rate': 0.3, 'random_state': 42}
    },
    {
        'Название': '4. XGBoost (подвыборка + регуляризация)',
        'params': {'n_estimators': 100, 'max_depth': 3, 'learning_rate': 0.05, 'subsample': 0.8, 'reg_lambda': 5,
                   'random_state': 42}
    },
    {
        'Название': '5. XGBoost (оптимальный баланс)',
        'params': {'n_estimators': 150, 'max_depth': 3, 'learning_rate': 0.05, 'subsample': 0.8, 'reg_lambda': 2,
                   'random_state': 42}
    }
]

# Начинаем итоговую таблицу сравнения с результата Random Forest из 1-го пункта
comparison_results = [{
    'Модель': 'Random Forest (из п.1)',
    'Accuracy': round(accuracy_score(y_test, y_pred), 4),
    'Precision': round(precision_score(y_test, y_pred), 4),
    'Recall': round(recall_score(y_test, y_pred), 4),
    'F1-score': round(f1_score(y_test, y_pred), 4),
    'Время (сек)': round(rf_base_time, 4)
}]

# Обучаем каждый вариант XGBoost, замеряем время и считаем метрики
for cfg in xgb_configs:
    t0 = time.time()
    model = XGBClassifier(**cfg['params'])
    model.fit(X_train, y_train)
    train_time = time.time() - t0

    preds = model.predict(X_test)

    comparison_results.append({
        'Модель': cfg['Название'],
        'Accuracy': round(accuracy_score(y_test, preds), 4),
        'Precision': round(precision_score(y_test, preds), 4),
        'Recall': round(recall_score(y_test, preds), 4),
        'F1-score': round(f1_score(y_test, preds), 4),
        'Время (сек)': round(train_time, 4)
    })

print("\nИтоговое сравнение Random Forest и вариантов XGBoost:")
print(pd.DataFrame(comparison_results).to_string(index=False))