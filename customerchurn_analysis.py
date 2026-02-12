import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# Load the data
data = pd.read_csv("Telco-Customer-Churn.csv")

# Display initial data
print("Initial data shape:", data.shape)
print(data.head())

# Data Cleaning
# Drop customerID
data = data.drop('customerID', axis=1)

# Convert TotalCharges to float, fill empty with 0
data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce').fillna(0)

# Convert SeniorCitizen to string (categorical)
data['SeniorCitizen'] = data['SeniorCitizen'].astype(str)

# Convert Churn to integer (0 for No, 1 for Yes)
data['Churn'] = data['Churn'].map({'No': 0, 'Yes': 1})

# Check for any other missing values
print("Missing values after cleaning:")
print(data.isnull().sum())

# Data Analysis

# 1. Churn Distribution
churn_counts = data['Churn'].value_counts()
churn_percent = data['Churn'].value_counts(normalize=True) * 100
print("\n1. Churn Distribution:")
print("Counts:")
print(churn_counts)
print("Percentage:")
print(churn_percent)

# Class imbalance check
if churn_percent[1] > 70 or churn_percent[1] < 30:
    print("Class imbalance detected: Churn rate is {:.2f}%".format(churn_percent[1]))
else:
    print("Balanced classes")

# 2. Contract Type vs Churn
contract_churn = pd.crosstab(data['Contract'], data['Churn'], normalize='index') * 100
print("\n2. Contract Type vs Churn (%):")
print(contract_churn)

contract_churn.plot(kind='bar', stacked=True, figsize=(10,6))
plt.title('Contract Type vs Churn')
plt.ylabel('Percentage')
plt.savefig('contract_churn.png')
plt.show()

# 3. Tenure vs Churn
plt.figure(figsize=(10,6))
sns.boxplot(x='Churn', y='tenure', data=data)
plt.title('Tenure vs Churn')
plt.xticks([0,1], ['No Churn', 'Churn'])
plt.savefig('tenure_churn.png')
plt.show()

# 4. Monthly Charges vs Churn
plt.figure(figsize=(10,6))
sns.boxplot(x='Churn', y='MonthlyCharges', data=data)
plt.title('Monthly Charges vs Churn')
plt.xticks([0,1], ['No Churn', 'Churn'])
plt.savefig('monthly_charges_churn.png')
plt.show()

# 5. Payment Method vs Churn
payment_churn = pd.crosstab(data['PaymentMethod'], data['Churn'], normalize='index') * 100
print("\n5. Payment Method vs Churn (%):")
print(payment_churn)

payment_churn.plot(kind='bar', stacked=True, figsize=(12,6))
plt.title('Payment Method vs Churn')
plt.ylabel('Percentage')
plt.xticks(rotation=45)
plt.savefig('payment_churn.png')
plt.show()

# 6. Cohort-style tenure grouping (0–12 months, 12–24, etc.)
bins = [0, 12, 24, 36, 48, 60, 72]
labels = ['0-12 months', '12-24 months', '24-36 months', '36-48 months', '48-60 months', '60-72 months']
data['Tenure_Group'] = pd.cut(data['tenure'], bins=bins, labels=labels, right=False)

print("6. Tenure Groups:")
print(data['Tenure_Group'].value_counts().sort_index())

# 7. Churn rate by tenure group
tenure_churn = pd.crosstab(data['Tenure_Group'], data['Churn'], normalize='index') * 100
print("\n7. Churn Rate by Tenure Group (%):")
print(tenure_churn)

tenure_churn.plot(kind='bar', stacked=True, figsize=(12,6))
plt.title('Churn Rate by Tenure Group')
plt.ylabel('Percentage')
plt.xticks(rotation=45)
plt.savefig('tenure_group_churn.png')
plt.show()

# 8. Revenue lost due to churn
churned_customers = data[data['Churn'] == 1]
revenue_lost = churned_customers['TotalCharges'].sum()
print(f"\n8. Revenue Lost Due to Churn: ${revenue_lost:,.2f}")

# Additional: Monthly revenue lost (assuming churned customers would have continued paying monthly)
monthly_revenue_lost = churned_customers['MonthlyCharges'].sum()
print(f"Monthly Revenue Lost Due to Churn: ${monthly_revenue_lost:,.2f}")

# PHASE 4: Machine Learning Models

# Encode categorical variables
categorical_cols = ['gender', 'SeniorCitizen', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
                    'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport',
                    'StreamingTV', 'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod', 'Tenure_Group']
data_encoded = pd.get_dummies(data, columns=categorical_cols, drop_first=True)

# Numerical features to scale
numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
scaler = StandardScaler()
data_encoded[numerical_cols] = scaler.fit_transform(data_encoded[numerical_cols])

# Features and target
X = data_encoded.drop('Churn', axis=1)
y = data_encoded['Churn']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Models
models = {
    'Logistic Regression': LogisticRegression(random_state=42),
    'Random Forest': RandomForestClassifier(random_state=42)
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    results[name] = {'Precision': precision, 'Recall': recall, 'F1': f1, 'ROC-AUC': roc_auc}

print("\nModel Evaluation Results:")
for model, metrics in results.items():
    print(f"{model}: Precision={metrics['Precision']:.3f}, Recall={metrics['Recall']:.3f}, F1={metrics['F1']:.3f}, ROC-AUC={metrics['ROC-AUC']:.3f}")

# PHASE 5: Deep Learning

# ANN using Keras
model_ann = Sequential()
model_ann.add(Dense(64, activation='relu', input_shape=(X_train.shape[1],)))
model_ann.add(Dropout(0.3))
model_ann.add(Dense(32, activation='relu'))
model_ann.add(Dropout(0.2))
model_ann.add(Dense(1, activation='sigmoid'))

# Compile the model
model_ann.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# Early stopping
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

# Class weights if imbalance
class_weights = compute_class_weight('balanced', classes=np.array([0, 1]), y=y_train)
class_weights = dict(enumerate(class_weights))

# Train
model_ann.fit(X_train, y_train, epochs=100, batch_size=32, validation_split=0.2, callbacks=[early_stopping], class_weight=class_weights, verbose=0)

# Evaluate
y_pred_proba_ann = model_ann.predict(X_test).flatten()
y_pred_ann = (y_pred_proba_ann > 0.5).astype(int)
precision_ann = precision_score(y_test, y_pred_ann)
recall_ann = recall_score(y_test, y_pred_ann)
f1_ann = f1_score(y_test, y_pred_ann)
roc_auc_ann = roc_auc_score(y_test, y_pred_proba_ann)

print(f"\nANN Results: Precision={precision_ann:.3f}, Recall={recall_ann:.3f}, F1={f1_ann:.3f}, ROC-AUC={roc_auc_ann:.3f}")

# Comparison
results['ANN'] = {'Precision': precision_ann, 'Recall': recall_ann, 'F1': f1_ann, 'ROC-AUC': roc_auc_ann}
print("\nComparison of All Models:")
for model, metrics in results.items():
    print(f"{model}: F1={metrics['F1']:.3f}, ROC-AUC={metrics['ROC-AUC']:.3f}")
