import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

csv_path = '02-14-2018.csv'
df = pd.read_csv(csv_path)
print("Dataset Loaded Successfully!")
print("Shape:", df.shape)
print("Columns:", df.columns)

missing_values = df.isnull().sum()
print("\nMissing values in each column:")
print(missing_values)

df_cleaned = df.dropna()
print("\nAfter dropping missing values, new shape:", df_cleaned.shape)

columns_to_drop = ['Flow ID', 'Source IP', 'Destination IP', 'Timestamp', 
                   'Source Port', 'Destination Port', 'Protocol']
columns_to_drop = [col for col in columns_to_drop if col in df_cleaned.columns]
df_cleaned.drop(columns=columns_to_drop, axis=1, inplace=True)

print("\nAfter dropping unnecessary columns, shape:", df_cleaned.shape)

df_cleaned.replace([np.inf, -np.inf], np.nan, inplace=True)
df_cleaned.dropna(inplace=True)

print("\nUnique labels before encoding:", df_cleaned['Label'].unique())
df_cleaned['Label'] = df_cleaned['Label'].apply(lambda x: 0 if str(x).lower() == 'benign' else 1)
print("Unique labels after encoding:", df_cleaned['Label'].unique())

print("\nCleaned dataset info:")
print(df_cleaned.info())

output_path = 'cleaned_dataset.csv'
df_cleaned.to_csv(output_path, index=False)
print(f"\nCleaned dataset saved at: {output_path}")

df = pd.read_csv('cleaned_dataset.csv')
plt.figure(figsize=(6,4))
sns.countplot(x='Label', data=df)
plt.title("Class Distribution (0=Benign, 1=Attack)")
plt.show()

print("\nClass distribution counts:")
print(df['Label'].value_counts())

total = len(df)
benign_count = df['Label'].value_counts()[0]
attack_count = df['Label'].value_counts()[1]
print(f"\nBenign: {benign_count} ({benign_count/total*100:.2f}%)")
print(f"Attack: {attack_count} ({attack_count/total*100:.2f}%)")

plt.figure(figsize=(20, 15))
corr = df.corr()
sns.heatmap(corr, cmap='coolwarm', linewidths=0.5)
plt.title("Feature Correlation Heatmap")
plt.show()

cor_target = corr['Label'].abs().sort_values(ascending=False)
print("\nTop 10 features correlated with Label:")
print(cor_target[1:11])

features_to_plot = ['Flow Duration', 'Tot Fwd Pkts', 'Tot Bwd Pkts', 
                    'Pkt Len Max', 'Fwd Pkts/s', 'Bwd Pkts/s']

for feature in features_to_plot:
    plt.figure(figsize=(6,4))
    sns.boxplot(x='Label', y=feature, data=df)
    plt.title(f"{feature} vs Label")
    plt.show()

print("\nSummary Statistics:")
print(df.describe())

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

df = pd.read_csv('cleaned_dataset.csv')
X = df.drop('Label', axis=1)
y = df['Label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)
print("\nAccuracy on Test Set: {:.2f}%".format(accuracy_score(y_test, y_pred)*100))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
joblib.dump(model, 'ai_threat_intelligence_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("\nModel and scaler saved successfully.")
