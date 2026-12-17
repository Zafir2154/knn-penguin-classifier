import joblib
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# 1. Load the Seaborn Penguins dataset
df = sns.load_dataset("penguins")

# 2. Remove rows containing missing values
df = df.dropna()

# 3. Select features and target
features = [
    "bill_length_mm",
    "bill_depth_mm",
    "flipper_length_mm",
    "body_mass_g",
]
X = df[features]
y = df["species"]

# 4. Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

# 5. Fit the scaler on training data only
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. Compare the requested K values
k_values = [3, 5, 7, 9]
best_k = None
best_accuracy = -1.0
best_model = None

print("KNN Model Comparison")
print("-" * 35)

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_scaled, y_train)
    predictions = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, predictions)

    print(f"K = {k}, Accuracy = {accuracy:.4f}")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_k = k
        best_model = model

# 7. Evaluate the selected model
final_predictions = best_model.predict(X_test_scaled)

print(f"\nBest K: {best_k}")
print(f"Test Accuracy: {accuracy_score(y_test, final_predictions):.4f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, final_predictions, labels=best_model.classes_))
print("\nClass order:", list(best_model.classes_))

# 8. Save the trained model and scaler
joblib.dump(best_model, "knn_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nSaved knn_model.pkl and scaler.pkl successfully.")
