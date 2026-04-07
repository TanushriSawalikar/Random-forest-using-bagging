import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# 1. Load Data
data = load_breast_cancer()
X, y = data.data[:, :2], data.target # Using 2 features for clear visualization
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 2. Train Single Decision Tree (The Base Learner)
tree = DecisionTreeClassifier(random_state=42)
tree.fit(X_train, y_train)
tree_acc = tree.score(X_test, y_test)

# 3. Train Random Forest (Bagging) with OOB Score
# oob_score=True enables Out-of-Bag error estimation
rf = RandomForestClassifier(n_estimators=100, oob_score=True, random_state=42)
rf.fit(X_train, y_train)
rf_acc = rf.score(X_test, y_test)
oob_error = 1 - rf.oob_score_

# 4. Compare Results
print(f"--- Performance Comparison ---")
print(f"Single Decision Tree Accuracy: {tree_acc:.4f}")
print(f"Random Forest Accuracy:        {rf_acc:.4f}")
print(f"Random Forest OOB Error:      {oob_error:.4f}")

# 5. Unique Visualization: Decision Boundaries
def plot_boundary(clf, ax, title):
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1), np.arange(y_min, y_max, 0.1))
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.3, cmap='RdYlBu')
    ax.scatter(X[:, 0], X[:, 1], c=y, s=20, edgecolor='k', cmap='RdYlBu')
    ax.set_title(title)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
plot_boundary(tree, ax1, f"Single Tree (Acc: {tree_acc:.2f})")
plot_boundary(rf, ax2, f"Random Forest (Acc: {rf_acc:.2f})")
plt.tight_layout()
plt.show()
