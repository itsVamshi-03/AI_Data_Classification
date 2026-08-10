import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


iris = load_iris()

X = iris.data
y = iris.target

df = pd.DataFrame(X, columns=iris.feature_names)
df["target"] = y

print("Dataset Shape:", df.shape)
print("\nClass Names:", iris.target_names)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))


models = {
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Logistic Regression": LogisticRegression(max_iter=200),
    "Decision Tree": DecisionTreeClassifier(random_state=42)
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    results[name] = accuracy

    print("\n" + "=" * 40)
    print(name)
    print("=" * 40)

    print("Accuracy:", accuracy)
    print("Accuracy Percentage:", accuracy * 100, "%")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=iris.target_names
    ))


best_model_name = max(results, key=results.get)

print("\n" + "=" * 40)
print("MODEL COMPARISON")
print("=" * 40)

for name, accuracy in results.items():
    print(f"{name}: {accuracy * 100:.2f}%")

print("\nBest Model:", best_model_name)


plt.figure(figsize=(8, 5))

plt.bar(results.keys(), [accuracy * 100 for accuracy in results.values()])

plt.xlabel("Classification Algorithm")
plt.ylabel("Accuracy (%)")
plt.title("Classification Algorithm Comparison")
plt.ylim(0, 110)

plt.tight_layout()
plt.savefig("results/model_comparison.png")
plt.show()


best_model = models[best_model_name]

best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_test)

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix - {best_model_name}")

plt.tight_layout()
plt.savefig("results/confusion_matrix.png")
plt.show()


plt.figure(figsize=(7, 5))

sns.scatterplot(
    x=iris.data[:, 2],
    y=iris.data[:, 3],
    hue=iris.target_names[iris.target]
)

plt.xlabel("Petal Length")
plt.ylabel("Petal Width")
plt.title("Iris Flower Dataset")

plt.tight_layout()
plt.savefig("results/iris_dataset.png")
plt.show()

print("\n" + "=" * 40)
print("NEW FLOWER PREDICTION")
print("=" * 40)

new_flower = [[5.1, 3.5, 1.4, 0.2]]

prediction = best_model.predict(new_flower)

predicted_class = iris.target_names[prediction[0]]

print("Input Features:", new_flower)
print("Predicted Flower:", predicted_class)