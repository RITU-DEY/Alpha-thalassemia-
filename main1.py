import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

# Step 1: Load dataset
df = pd.read_csv("alphanorm.csv")

# Step 2: Drop missing values (NaN)
df = df.dropna()

# Step 3: Encode categorical labels
df['label'] = df['phenotype'].map({'normal': 0, 'alpha carrier': 1})
df['sex'] = df['sex'].map({'male': 1, 'female': 0})

# Step 4: Prepare input and output
X = df.drop(['phenotype', 'label'], axis=1)
y = df['label']

# Step 5: Scale the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 6: Handle class imbalance with SMOTE
smote = SMOTE(random_state=42)
X_balanced, y_balanced = smote.fit_resample(X_scaled, y)

# Step 7: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_balanced, y_balanced, test_size=0.2, random_state=42
)

# Step 8: Train Random Forest model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Step 9: Predict and evaluate
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
