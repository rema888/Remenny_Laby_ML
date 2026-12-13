import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    precision_recall_curve, roc_curve, auc, average_precision_score
)

# Читаем датасет
df = pd.read_csv('Laba_5/Laba_5.1/diabetes.csv')
X = df.drop('Outcome', axis=1)  # Медицинские признаки
y = df['Outcome']               # Целевой класс (1 - диабет, 0 - здоров)

# Делим данные на обучение и тест (80/20) с сохранением пропорции классов
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Масштабируем признаки
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Создаем словарь моделей со стандартными настройками
models = {
    'Logistic Regression': LogisticRegression(random_state=42),
    'Decision Tree': DecisionTreeClassifier(random_state=42)
}

results = []  # Список для хранения метрик

# Обучаем обе модели и считаем стандартные метрики классификации
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    results.append({
        'Модель': name,
        'Accuracy': round(accuracy_score(y_test, y_pred), 4),
        'Precision': round(precision_score(y_test, y_pred), 4),
        'Recall': round(recall_score(y_test, y_pred), 4),
        'F1-score': round(f1_score(y_test, y_pred), 4)
    })

# Выводим сравнительную таблицу метрик
print("Сравнение моделей со стандартными настройками:")
print(pd.DataFrame(results).to_string(index=False))

# Задаем диапазон глубин дерева от 1 до 20
depths = range(1, 21)
train_f1 = []
test_f1 = []

# Обучаем деревья разной глубины и считаем метрику F1-score
for d in depths:
    clf = DecisionTreeClassifier(max_depth=d, random_state=42)
    clf.fit(X_train_scaled, y_train)

    train_f1.append(f1_score(y_train, clf.predict(X_train_scaled)))
    test_f1.append(f1_score(y_test, clf.predict(X_test_scaled)))

# Находим оптимальную глубину
best_depth = depths[test_f1.index(max(test_f1))]
best_f1 = max(test_f1)
print(f"\nОптимальная глубина дерева: max_depth = {best_depth} (F1-score на тесте = {best_f1:.4f})")

# Окно 1: График зависимости F1-score от глубины дерева
plt.figure(figsize=(10, 5))
plt.plot(depths, train_f1, 'o-', color='blue', label='Train (обучение)')
plt.plot(depths, test_f1, 'o-', color='green', label='Test (тест)')
plt.axvline(best_depth, color='red', linestyle='--', label=f'Оптимальная глубина ({best_depth})')
plt.title('Зависимость метрики F1-score от глубины решающего дерева')
plt.xlabel('Максимальная глубина дерева (max_depth)')
plt.ylabel('F1-score')
plt.xticks(depths)
plt.legend()
plt.grid(True)

# Обучаем решающее дерево с оптимальной глубиной на исходных признаках
best_tree = DecisionTreeClassifier(max_depth=best_depth, random_state=42)
best_tree.fit(X_train, y_train)

# Окно 2: Отрисовка самого решающего дерева
plt.figure(figsize=(22, 10))
plot_tree(
    best_tree,
    feature_names=X.columns,
    class_names=['Здоров (0)', 'Диабет (1)'],
    filled=True,
    rounded=True,
    fontsize=9
)
plt.title(f'Решающее дерево при оптимальной глубине (max_depth = {best_depth})')
plt.tight_layout()

# Окно 3: Столбчатая диаграмма важности признаков
importances = pd.Series(best_tree.feature_importances_, index=X.columns).sort_values()

plt.figure(figsize=(10, 5))
importances.plot(kind='barh', color='teal')
plt.title('Важность медицинских признаков (Feature Importances)')
plt.xlabel('Относительная важность')
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()

# Считаем вероятности и координаты для PR и ROC кривых
y_probs = best_tree.predict_proba(X_test)[:, 1]
precision, recall, _ = precision_recall_curve(y_test, y_probs)
pr_auc = average_precision_score(y_test, y_probs)
fpr, tpr, _ = roc_curve(y_test, y_probs)
roc_auc = auc(fpr, tpr)

# Окно 4: PR и ROC кривые рядом
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(recall, precision, color='darkorange', lw=2, label=f'PR-кривая (AP = {pr_auc:.3f})')
axes[0].set_title('PR-кривая (Precision-Recall)')
axes[0].set_xlabel('Recall (Полнота)')
axes[0].set_ylabel('Precision (Точность)')
axes[0].legend(loc='best')
axes[0].grid(True)

axes[1].plot(fpr, tpr, color='blue', lw=2, label=f'ROC-кривая (AUC = {roc_auc:.3f})')
axes[1].plot([0, 1], [0, 1], color='gray', linestyle='--', label='Случайное угадывание (0.5)')
axes[1].set_title('ROC-кривая')
axes[1].set_xlabel('False Positive Rate (Ложноположительные)')
axes[1].set_ylabel('True Positive Rate (Истинноположительные)')
axes[1].legend(loc='best')
axes[1].grid(True)

plt.tight_layout()

# Выводим все 4 окна с графиками одновременно
plt.show()