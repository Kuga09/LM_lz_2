# Импорт необходимых билиотек
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt


# Основная функция
def process(csv_path="data.csv"):
    # Загрузка таблицы
    data = pd.read_csv(csv_path)

    # Кодируем категориальный признак
    encoder = OneHotEncoder()
    x_encoded = encoder.fit_transform(data[["транспорт"]])
    X = np.hstack([x_encoded.toarray(), data[["минуты"]].values])
    y = data["метка"]

    # Делим данные
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Обучение KNN
    knn = KNeighborsClassifier(n_neighbors=3)
    knn.fit(X_train, y_train)
    y_pred_knn = knn.predict(X_test)
    acc_knn = accuracy_score(y_test, y_pred_knn)
    cm_knn = confusion_matrix(y_test, y_pred_knn)
    print(f"KNN Accuracy: {acc_knn:.2f}")

    # Обучение DecisionTree
    tree = DecisionTreeClassifier()
    tree.fit(X_train, y_train)
    y_pred_tree = tree.predict(X_test)
    acc_tree = accuracy_score(y_test, y_pred_tree)
    cm_tree = confusion_matrix(y_test, y_pred_tree)
    print(f"DecisionTree Accuracy: {acc_tree:.2f}")

    # Отрисовка confusion matrix
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, cm, title, cmap in [
        (axes[0], cm_knn, f'KNN Accuracy: {acc_knn:.2f}', 'Blues'),
        (axes[1], cm_tree, f'DecisionTree Accuracy: {acc_tree:.2f}', 'Greens')
    ]:
        ax.imshow(cm, cmap=cmap)
        ax.set_title(title)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, v, ha='center', va='center')
    plt.tight_layout()
    plt.show()

    # Проверка предсказания на новых данных
    new = encoder.transform([["метро"]]).toarray()
    new_data = np.hstack([new, [[35]]])
    print("метро, 35 минут:")
    print("Предсказание KNN:", knn.predict(new_data)[0])
    print("Предсказание DecisionTree:", tree.predict(new_data)[0])