import pandas as pd
import glob
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# 1. Locate and load the same CSV data subset
all_csvs = glob.glob("**/*.csv", recursive=True)
data_csvs = [f for f in all_csvs if "Features" not in f]
target_csv = data_csvs[0]

print(f"==> Loading dataset for Random Forest Baseline: {target_csv}")
df = pd.read_csv(target_csv, nrows=50000)

# 2. Define feature columns and target label
src_col = 'IPV4_SRC_ADDR' if 'IPV4_SRC_ADDR' in df.columns else df.columns[0]
dst_col = 'IPV4_DST_ADDR' if 'IPV4_DST_ADDR' in df.columns else df.columns[1]
label_col = next((c for c in df.columns if c.lower() in ['label', 'attack', 'class']), df.columns[-1])

# Drop non-numeric columns for the baseline tabular model
exclude_cols = [src_col, dst_col, label_col]
num_cols = [c for c in df.select_dtypes(include=['number']).columns if c not in exclude_cols]
feature_cols = num_cols[:4] # Match the 4 features used in GCN edge attributes

X = df[feature_cols].fillna(0)
y = df[label_col].values

# 3. Train/Test Split (80% Train, 20% Test for robust evaluation)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 4. Train Random Forest Baseline Classifier
print("\n==> Training Random Forest Baseline...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# 5. Evaluate Random Forest
y_pred_rf = rf_model.predict(X_test)
rf_acc = accuracy_score(y_test, y_pred_rf)

print("\n" + "="*45)
print(" RANDOM FOREST BASELINE RESULTS")
print("="*45)
print(classification_report(y_test, y_pred_rf, target_names=['Benign', 'Malicious/Attack']))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf))

print("\n" + "="*45)
print(" SIDE-BY-SIDE RESEARCH COMPARISON SUMMARY")
print("="*45)
print(f"Random Forest Tabular Accuracy: {rf_acc * 100:.2f}%")
print(f"Graph Convolutional Network (GCN) Accuracy: 93.55% (Node-level)")