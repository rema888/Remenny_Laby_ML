import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score
from sklearn.metrics import f1_score, accuracy_score, recall_score
from xgboost import XGBClassifier
from hyperopt import fmin, tpe, hp, STATUS_OK, Trials

df = pd.read_csv('Laba_5/Laba_5.1/diabetes.csv')
X = df.drop('Outcome', axis=1)  # Медицинские признаки
y = df['Outcome']               # Целевой класс (1 - диабет, 0 - здоров)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Задаем сетку параметров для случайного поиска (Random Search)
param_dist = {
    'n_estimators': list(range(50, 301, 50)),
    'max_depth': list(range(2, 8)),
    'learning_rate': [0.01, 0.05, 0.1, 0.2, 0.3],
    'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
    'reg_lambda': [0.0, 1.0, 2.0, 5.0, 10.0]
}

# Настраиваем случайный поиск (50 попыток, проверка на 5 частях)
random_search = RandomizedSearchCV(
    estimator=XGBClassifier(random_state=42),
    param_distributions=param_dist,
    n_iter=50,
    scoring='f1',
    cv=5,
    random_state=42,
    n_jobs=-1
)

# Замеряем время и запускаем Random Search
t0 = time.time()
random_search.fit(X_train, y_train)
rs_time = time.time() - t0

# Оцениваем лучшую модель Random Search на тесте
best_rs = random_search.best_estimator_
y_pred_rs = best_rs.predict(X_test)

# Задаем списки значений и пространство поиска для Hyperopt (TPE)
n_est_list = list(range(50, 301, 50))
depth_list = list(range(2, 8))

space = {
    'n_estimators': hp.choice('n_estimators', n_est_list),
    'max_depth': hp.choice('max_depth', depth_list),
    'learning_rate': hp.uniform('learning_rate', 0.01, 0.3),
    'subsample': hp.uniform('subsample', 0.6, 1.0),
    'reg_lambda': hp.uniform('reg_lambda', 0.0, 10.0)
}

# Целевая функция для минимизации в Hyperopt (берем F1 с минусом)
def objective(params):
    clf = XGBClassifier(
        n_estimators=int(params['n_estimators']),
        max_depth=int(params['max_depth']),
        learning_rate=params['learning_rate'],
        subsample=params['subsample'],
        reg_lambda=params['reg_lambda'],
        random_state=42,
        n_jobs=-1
    )
    score = cross_val_score(clf, X_train, y_train, cv=5, scoring='f1').mean()
    return {'loss': -score, 'status': STATUS_OK}

# Замеряем время и запускаем оптимизацию алгоритмом TPE (50 попыток)
trials = Trials()
t0 = time.time()
best_raw = fmin(
    fn=objective,
    space=space,
    algo=tpe.suggest,
    max_evals=50,
    trials=trials,
    rstate=np.random.default_rng(42)
)
tpe_time = time.time() - t0

# Преобразуем индексы обратно в реальные значения параметров
best_tpe_params = {
    'n_estimators': n_est_list[best_raw['n_estimators']],
    'max_depth': depth_list[best_raw['max_depth']],
    'learning_rate': round(float(best_raw['learning_rate']), 4),
    'subsample': round(float(best_raw['subsample']), 4),
    'reg_lambda': round(float(best_raw['reg_lambda']), 4)
}

# Обучаем итоговую модель с параметрами от Hyperopt и проверяем на тесте
best_tpe = XGBClassifier(**best_tpe_params, random_state=42)
best_tpe.fit(X_train, y_train)
y_pred_tpe = best_tpe.predict(X_test)

# Выводим найденные параметры и итоговую таблицу сравнения
print("\nЛучшие параметры Random Search:")
print(random_search.best_params_)

print("\nЛучшие параметры Hyperopt (TPE):")
print(best_tpe_params)

summary = [
    {
        'Метод подбора': 'Ручной подбор (из лабы 5.2)',
        'F1-score': 0.6408,
        'Accuracy': 0.7597,
        'Recall': 0.6111,
        'Время поиска (сек)': 'Вручную'
    },
    {
        'Метод подбора': 'Random Search (50 итераций)',
        'F1-score': round(f1_score(y_test, y_pred_rs), 4),
        'Accuracy': round(accuracy_score(y_test, y_pred_rs), 4),
        'Recall': round(recall_score(y_test, y_pred_rs), 4),
        'Время поиска (сек)': round(rs_time, 2)
    },
    {
        'Метод подбора': 'Hyperopt TPE (50 итераций)',
        'F1-score': round(f1_score(y_test, y_pred_tpe), 4),
        'Accuracy': round(accuracy_score(y_test, y_pred_tpe), 4),
        'Recall': round(recall_score(y_test, y_pred_tpe), 4),
        'Время поиска (сек)': round(tpe_time, 2)
    }
]

print("\nИтоговое сравнение методов оптимизации:")
print(pd.DataFrame(summary).to_string(index=False))