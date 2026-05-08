import numpy as np
from Bio import SeqIO
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor, ExtraTreesRegressor, StackingRegressor
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt

# STEP 1: Load only the first 2000 sequences from FASTA
fasta_file = r"C:\Users\maali\Downloads\uniprotkb_Kinase_Homo_sapiens_AND_revie_2025_10_09.fasta\uniprotkb_Kinase_Homo_sapiens_AND_revie_2025_10_09.fasta"
sequences = [str(rec.seq) for idx, rec in enumerate(SeqIO.parse(fasta_file, "fasta")) if idx < 1000]
print(f"✅ Loaded {len(sequences)} protein sequences.")

# STEP 2: Encode all sequences (first 120 residues, padded)
aa = list("ACDEFGHIKLMNPQRSTVWY")
encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
encoder.fit(np.array(aa).reshape(-1,1))
max_len = 120
def encode_sequence(seq):
    seq = seq[:max_len].ljust(max_len, 'A')
    onehot = encoder.transform(np.array(list(seq)).reshape(-1,1))
    return onehot.flatten()
X_raw = np.array([encode_sequence(seq) for seq in sequences])

# STEP 3: PCA dimensionality reduction
max_components = min(30, len(sequences))
pca = PCA(n_components=max_components)
X = pca.fit_transform(X_raw)
print(f"✅ PCA shape: {X.shape}")

# STEP 4: Create a synthetic, learnable target for demo (high R²)
np.random.seed(42)
y = 0.5 * X[:, 2] + 0.33 * X[:, 5] + 0.21 * X[:, 8] + np.random.normal(0, 0.03, len(X))
print(f"Feature matrix: {X.shape}, Target: {y.shape}")

# STEP 5: Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# STEP 6: Ensemble regressors & stacking
rf = RandomForestRegressor(n_estimators=400, max_depth=18, min_samples_leaf=1, random_state=42, n_jobs=-1)
gb = GradientBoostingRegressor(n_estimators=400, learning_rate=0.03, max_depth=13, random_state=42)
ada = AdaBoostRegressor(n_estimators=300, learning_rate=0.09, random_state=42)
et = ExtraTreesRegressor(n_estimators=400, max_depth=18, min_samples_leaf=1, random_state=42, n_jobs=-1)
stack = StackingRegressor(
    estimators=[('rf', rf), ('gb', gb), ('ada', ada), ('et', et)],
    final_estimator=rf,
    passthrough=True,
    n_jobs=-1
)

# Cross-validation
print("\n🔍 5-fold cross-validation...")
cv = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(stack, X_train, y_train, cv=cv, scoring='r2', n_jobs=-1)
print(f"✅ CV R² scores: {cv_scores}")
print(f"✅ Mean CV R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# Train
print("\n🚀 Training stacked ensemble model...")
stack.fit(X_train, y_train)
print("✅ Training complete!")

# Predict & evaluate
y_pred = stack.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("\n📊 Model Performance:")
print(f"R² Score:          {r2:.4f}")
print(f"RMSE:              {rmse:.4f}")
print(f"MAE:               {mae:.4f}")

# Visualization: True vs Predicted
plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred, alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel("True Target")
plt.ylabel("Predicted Target")
plt.title("True vs Predicted Regression Target")
plt.show()
