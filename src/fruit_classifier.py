import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

# Load data
df = pd.read_csv('../data/fruit_classification_dataset.csv')
print("Dataset shape:", df.shape)
print(df.head())

# Encode labels
le = LabelEncoder()
df['fruit_encoded'] = le.fit_transform(df['fruit'])

# Features and target
X = df.drop(['fruit', 'fruit_encoded'], axis=1)
y = df['fruit_encoded']

# Scale features
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42)

# Train model
model = DecisionTreeClassifier(criterion='gini', random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {accuracy:.2f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Visualize tree
plt.figure(figsize=(12, 6))
plot_tree(model, feature_names=X.columns,
          class_names=le.classes_, filled=True)
plt.title('Decision Tree - Fruit Classifier')
plt.tight_layout()
plt.savefig('../images/decision_tree.png')
plt.show()