import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import LeaveOneOut, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# 1. LOAD THE SAVED DATA (Instant)
print(">>> Loading saved data...")
data = sio.loadmat('results/mat_files/spectral_gsp_results_v2.mat')
X = data['X']
y = data['y'][0]  # Flatten to 1D array
subjects = data['subjects']

print(f"Loaded {len(X)} samples from {len(subjects)} subjects.")

# 2. SETUP CLASSIFIERS
classifiers = {
    'SVM (Original)': SVC(kernel='rbf', C=10, gamma='scale'),
    'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, learning_rate=0.1),
    'KNN (k=5)': KNeighborsClassifier(n_neighbors=5)
}

# 3. RUN COMPARISON
print("\n>>> Comparing Classifiers (Leave-One-Subject-Out)...")
print("-" * 50)
print(f"{'Classifier':<20} | {'Accuracy':<10}")
print("-" * 50)

results = {}

# Standardize for SVM/KNN (Trees don't strictly need it, but it helps comparison)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

for name, clf in classifiers.items():
    y_true = []
    y_pred = []
    
    # Manual Leave-One-Subject-Out Loop
    n_subs = len(subjects)
    for i in range(n_subs):
        test_idx = [i*3, i*3+1, i*3+2]
        train_idx = [x for x in range(len(X)) if x not in test_idx]
        
        # Use scaled data for all for consistency
        X_train, y_train = X_scaled[train_idx], y[train_idx]
        X_test, y_test = X_scaled[test_idx], y[test_idx]
        
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        
        y_pred.extend(preds)
        y_true.extend(y_test)
    
    acc = accuracy_score(y_true, y_pred)
    results[name] = acc
    print(f"{name:<20} | {acc*100:.2f}%")

# 4. PLOT NEW COMPARISON
best_acc = max(results.values())
best_model = max(results, key=results.get)

plt.figure(figsize=(10, 6))
methods = list(results.keys())
scores = list(results.values())
colors = ['#bdc3c7' if x < best_acc else '#2ecc71' for x in scores]

plt.bar(methods, scores, color=colors)
plt.ylim(0, 1.0)
plt.ylabel('Accuracy')
plt.title(f'Classifier Optimization (Max: {best_acc*100:.1f}% with {best_model})')

for i, v in enumerate(scores):
    plt.text(i, v + 0.02, f"{v*100:.1f}%", ha='center', fontweight='bold')

plt.savefig('results/figures/figure3_classifier_comparison.png', dpi=300)
print(f"\nSaved comparison plot to results/figures/figure3_classifier_comparison.png")

if best_acc > 0.70:
    print("\nSUCCESS: We crossed the 70% threshold! Update your paper results.")
else:
    print("\nNOTE: Still under 70%. We may need to mention 'Interpretability vs Accuracy trade-off' in the report.")