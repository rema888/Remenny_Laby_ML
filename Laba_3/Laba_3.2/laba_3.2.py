import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    precision_recall_curve,
    roc_curve,
    roc_auc_score,
    average_precision_score
)


# Функция для обучения модели, расчета метрик и построения графиков
def evaluate_model(model, X_train, X_test, y_train, y_test, model_name):
    # Обучение модели и получение предсказаний
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Вероятности положительного класса для построения PR и ROC кривых
    y_proba = model.predict_proba(X_test)[:, 1]

    # Расчет основных метрик классификации
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)

    print(f"\nМетрики для модели: {model_name}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"ROC AUC:   {roc_auc:.4f}")
    print("Матрица ошибок:\n", cm)

    # Графики: матрица ошибок, PR-кривая, ROC-кривая
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Тепловая карта матрицы ошибок
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
        xticklabels=['versicolor (0)', 'virginica (1)'],
        yticklabels=['versicolor (0)', 'virginica (1)']
    )
    axes[0].set_title(f'Матрица ошибок ({model_name})')
    axes[0].set_xlabel('Предсказанный класс')
    axes[0].set_ylabel('Истинный класс')

    # Кривая PR
    pr_prec, pr_rec, _ = precision_recall_curve(y_test, y_proba)
    ap_score = average_precision_score(y_test, y_proba)
    axes[1].plot(pr_rec, pr_prec, color='green', linewidth=2, label=f'AP = {ap_score:.4f}')
    axes[1].set_title(f'PR-кривая ({model_name})')
    axes[1].set_xlabel('Recall (Полнота)')
    axes[1].set_ylabel('Precision (Точность)')
    axes[1].legend()
    axes[1].grid(True)

    # Кривая ROC
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    axes[2].plot(fpr, tpr, color='red', linewidth=2, label=f'ROC AUC = {roc_auc:.4f}')
    axes[2].plot([0, 1], [0, 1], color='gray', linestyle='--', label='Случайная модель')
    axes[2].set_title(f'ROC-кривая ({model_name})')
    axes[2].set_xlabel('False Positive Rate (FPR)')
    axes[2].set_ylabel('True Positive Rate (TPR)')
    axes[2].legend()
    axes[2].grid(True)

    plt.tight_layout()
    plt.show()

    return {
        "Модель": model_name,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "ROC AUC": roc_auc
    }


# Загрузка датасета Iris и выбор двух сортов (versicolor и virginica)
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['target'] = iris.target

# Оставляем классы 1 (versicolor) и 2 (virginica) и переводим метки в 0 и 1
df_binary = df[df['target'].isin([1, 2])].copy()
df_binary['target'] = df_binary['target'].map({1: 0, 2: 1})

X = df_binary.drop(columns=['target'])
y = df_binary['target']

# Разделение на обучающую и тестовую выборки
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Список моделей для сравнения
models = {
    "Логистическая регрессия": LogisticRegression(random_state=0),
    "Метод опорных векторов (SVM)": SVC(probability=True, random_state=0),
    "Метод ближайших соседей (kNN)": KNeighborsClassifier()
}

# Оценка всех моделей и сбор результатов
results = []
for name, model in models.items():
    metrics = evaluate_model(model, X_train, X_test, y_train, y_test, name)
    results.append(metrics)

# Вывод итоговой сравнительной таблицы
print("\nИтоговое сравнение моделей:")
results_df = pd.DataFrame(results)
print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))