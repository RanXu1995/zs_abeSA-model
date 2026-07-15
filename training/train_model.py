"""
================================================================================
Splenic Aneurysm Prediction Project - Final Version (195 cases: 101 non-aneurysm, 94 aneurysm)
Features: CdSA, γSA-pA, γSMA-aA, CpSA/CSMA, Tortuosity Index (5 features)
Data format: First 5 columns = features, 6th column = outcome, 7th column = location
================================================================================
"""

# ============================================================================
# Step 1: Import required libraries
# ============================================================================

print("=" * 60)
print("Step 1: Importing required libraries - Splenic Aneurysm Prediction (5 features)")
print("=" * 60)

import os
import time
import warnings

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

print(f"✓ numpy {np.__version__}")
print(f"✓ pandas {pd.__version__}")

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages

print(f"✓ matplotlib {plt.matplotlib.__version__}")
print(f"✓ seaborn {sns.__version__}")

from sklearn.model_selection import LeaveOneOut, learning_curve, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (roc_auc_score, confusion_matrix, roc_curve, brier_score_loss,
                             precision_score, recall_score, f1_score, accuracy_score)
from sklearn.calibration import calibration_curve, CalibratedClassifierCV

try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
    print("✓ xgboost available")
except ImportError:
    XGBOOST_AVAILABLE = False
    print("⚠ xgboost not installed")

try:
    from lightgbm import LGBMClassifier

    LIGHTGBM_AVAILABLE = True
    print("✓ lightgbm available")
except ImportError:
    LIGHTGBM_AVAILABLE = False

try:
    from catboost import CatBoostClassifier

    CATBOOST_AVAILABLE = True
    print("✓ catboost available")
except ImportError:
    CATBOOST_AVAILABLE = False

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
import matplotlib

matplotlib.use('Agg')

print("\n✅ Step 1 complete!")


# ============================================================================
# Step 2: Load data (5 feature columns + 1 outcome + 1 location)
# ============================================================================

print("\n" + "=" * 60)
print("Step 2: Loading data (195 cases: first 5 columns = features, 6th = outcome, 7th = location)")
print("=" * 60)

# Modify this path to your actual data file location
DATA_PATH = r"D:\课题\正在进行\脾动脉瘤血流动力学课题\第二次做（扩大数据）\图\Figure_8\For_deep_learning.txt"
save_dir = os.path.dirname(DATA_PATH)
pdf_path = os.path.join(save_dir, f"all_figures_morphology_{time.strftime('%Y%m%d_%H%M%S')}.pdf")

print(f"Data path: {DATA_PATH}")

# Load data with encoding detection
encodings_to_try = ['gbk', 'gb2312', 'gb18030', 'utf-8', 'latin1']
df = None
for enc in encodings_to_try:
    try:
        df = pd.read_csv(DATA_PATH, sep='\t', header=0, encoding=enc)
        if df.shape[1] >= 6:
            print(f"✓ Successfully loaded (encoding: {enc})")
            break
    except:
        continue

if df is None:
    print("✗ Failed to load data. Please check the file path.")
    exit()

print(f"Raw data shape: {df.shape}")

# Data cleaning
df = df.dropna(how='all')

# ========== Data format: first 5 columns = features, 6th = outcome, 7th = location ==========
feature_columns = df.columns[:5].tolist()
target_column = df.columns[5]

print(f"Feature columns (first 5): {feature_columns}")
print(f"Outcome column (6th): '{target_column}'")

# Check for location column (7th column)
has_site_column = len(df.columns) >= 7
if has_site_column:
    site_column = df.columns[6]
    print(f"Location column (7th): '{site_column}'")
else:
    site_column = None
    print("⚠ Location column (7th) not found. Location prediction will be skipped.")

# Keep only necessary columns
if len(df.columns) > 6:
    keep_cols = feature_columns + [target_column]
    if has_site_column:
        keep_cols.append(site_column)
    df = df[keep_cols]

# Convert outcome variable to numeric
if df[target_column].dtype == 'object':
    unique_vals = df[target_column].dropna().unique()
    mapping = {}
    for val in unique_vals:
        val_lower = str(val).lower()
        if '0' in val_lower or '未' in val_lower or 'no' in val_lower:
            mapping[val] = 0
        elif '1' in val_lower or '发' in val_lower or 'yes' in val_lower:
            mapping[val] = 1
        else:
            mapping[val] = 0
    df[target_column] = df[target_column].map(mapping)
    print(f"Outcome mapping: {mapping}")

# Convert to numeric
for col in feature_columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df = df.dropna(subset=feature_columns + [target_column])
print(f"Final effective sample size: {len(df)}")

# Outcome distribution
target_counts = df[target_column].value_counts()
positive_rate = target_counts.get(1, 0) / len(df)
print(f"Positive cases (aneurysm): {target_counts.get(1, 0)} ({positive_rate:.2%})")
print(f"Negative cases (non-aneurysm): {target_counts.get(0, 0)} ({(1 - positive_rate):.2%})")

# Location distribution
if has_site_column and site_column in df.columns:
    df[site_column] = df[site_column].replace({'NA': -1, 0: 0, 1: 1, '0': 0, '1': 1})
    df[site_column] = pd.to_numeric(df[site_column], errors='coerce')
    site_counts = df[df[target_column] == 1][site_column].value_counts()
    print(f"\nLocation distribution (aneurysm cases only):")
    print(f"  Proximal (0): {site_counts.get(0, 0)}")
    print(f"  Distal (1): {site_counts.get(1, 0)}")
    print(f"  Unlabeled (-1): {site_counts.get(-1, 0)}")

# Save cleaned data
output_path = os.path.join(save_dir, "cleaned_data_195.csv")
df.to_csv(output_path, index=False, encoding='utf-8-sig')
print(f"✓ Cleaned data saved to: {output_path}")

print("\n✅ Step 2 complete!")


# ============================================================================
# Step 3: Data preparation + PCA
# ============================================================================

print("\n" + "=" * 60)
print("Step 3: Data preparation + PCA (5 features)")
print("=" * 60)

print(f"Feature list ({len(feature_columns)} features):")
for i, f in enumerate(feature_columns, 1):
    print(f"  {i}. {f}")

X = df[feature_columns].copy()
y = df[target_column].copy()

print(f"Number of features: {len(feature_columns)}")
print(f"Feature-to-sample ratio: {len(feature_columns)}/{len(df)} = {len(feature_columns) / len(df):.3f}")

# Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled_np = X_scaled
y_np = y.values

print("✓ Data standardization complete")
print(f"Data shape: X={X_scaled_np.shape}, y={y_np.shape}")

# PCA
pca = PCA()
X_pca_full = pca.fit_transform(X_scaled_np)
explained_variance = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)

print(f"\nCumulative variance explained by first 2 PCs: {cumulative_variance[1]:.2%}")
print(f"Cumulative variance explained by first 3 PCs: {cumulative_variance[2]:.2%}")

n_components_90 = np.argmax(cumulative_variance >= 0.9) + 1
print(f"Number of PCs required for 90% variance: {n_components_90}")

pca_reduced = PCA(n_components=n_components_90)
X_pca = pca_reduced.fit_transform(X_scaled_np)
print(f"PCA-reduced feature count: {X_pca.shape[1]}")
print(f"Cumulative variance explained: {np.sum(pca_reduced.explained_variance_ratio_):.2%}")

print("\n✅ Step 3 complete!")


# ============================================================================
# Step 4: Define evaluation functions
# ============================================================================

print("\n" + "=" * 60)
print("Step 4: Defining evaluation functions")
print("=" * 60)


def calc_ci_auc(y_true, y_proba, alpha=0.95, n_bootstrap=2000):
    """Calculate bootstrap confidence interval for AUC"""
    auc_scores = []
    rng = np.random.RandomState(42)
    n = len(y_true)
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, n)
        yt = np.array(y_true)[idx]
        yp = np.array(y_proba)[idx]
        if len(np.unique(yt)) == 2:
            auc_scores.append(roc_auc_score(yt, yp))
    if len(auc_scores) == 0:
        return 0, 0
    return np.percentile(auc_scores, (1 - alpha) / 2 * 100), np.percentile(auc_scores, (1 + alpha) / 2 * 100)


def evaluate_model_loocv(model, X, y):
    """Evaluate a single model using Leave-One-Out Cross-Validation"""
    loo = LeaveOneOut()
    yt_list, yp_list, yd_list = [], [], []
    for train_idx, test_idx in loo.split(X):
        Xt, Xv = X[train_idx], X[test_idx]
        yt, yv = y[train_idx], y[test_idx]
        clf = model.__class__(**model.get_params())
        clf.fit(Xt, yt)
        if hasattr(clf, "predict_proba"):
            yp = clf.predict_proba(Xv.reshape(1, -1))[0, 1]
        else:
            yp = 1 / (1 + np.exp(-clf.decision_function(Xv.reshape(1, -1))[0]))
        yd = 1 if yp >= 0.5 else 0
        yt_list.append(yv)
        yp_list.append(yp)
        yd_list.append(yd)

    tn, fp, fn, tp = confusion_matrix(yt_list, yd_list).ravel()
    acc = (tp + tn) / len(yt_list)
    sen = tp / (tp + fn) if (tp + fn) > 0 else 0
    spe = tn / (tn + fp) if (tn + fp) > 0 else 0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    auc = roc_auc_score(yt_list, yp_list)
    auc_ci = calc_ci_auc(yt_list, yp_list)

    return {
        'auc': auc, 'auc_ci': auc_ci,
        'accuracy': acc, 'sensitivity': sen, 'specificity': spe,
        'ppv': ppv, 'npv': npv,
        'y_true': yt_list, 'y_proba': yp_list,
        'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp
    }


print("✓ Evaluation functions defined")
print("\n✅ Step 4 complete!")


# ============================================================================
# Step 5: Model training and evaluation (5 features)
# ============================================================================

print("\n" + "=" * 60)
print("Step 5: Model training and evaluation (5 features)")
print("=" * 60)

models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000, C=0.05),
    'Random Forest': RandomForestClassifier(n_estimators=50, max_depth=5, min_samples_split=10, random_state=42),
    'SVM': SVC(kernel='linear', C=0.05, probability=True, random_state=42),
    'KNN': KNeighborsClassifier(n_neighbors=5),
    'Decision Tree': DecisionTreeClassifier(max_depth=5, min_samples_split=10, random_state=42),
    'GBDT': GradientBoostingClassifier(n_estimators=50, max_depth=3, learning_rate=0.05, random_state=42),
    'Naive Bayes': GaussianNB(),
    'LDA': LinearDiscriminantAnalysis()
}

if XGBOOST_AVAILABLE:
    models['XGBoost'] = XGBClassifier(n_estimators=50, max_depth=3, learning_rate=0.05,
                                      subsample=0.7, colsample_bytree=0.7, random_state=42,
                                      use_label_encoder=False, eval_metric='logloss')

if LIGHTGBM_AVAILABLE:
    models['LightGBM'] = LGBMClassifier(n_estimators=50, max_depth=3, learning_rate=0.05,
                                        subsample=0.7, colsample_bytree=0.7, random_state=42, verbose=-1)

if CATBOOST_AVAILABLE:
    models['CatBoost'] = CatBoostClassifier(n_estimators=50, max_depth=3, learning_rate=0.05,
                                            random_state=42, verbose=False)

print(f"Total {len(models)} models included for comparison")

# Train on original features
original_results = {}
roc_data_original = {}

print("\n【Original Features (LOOCV)】")
for name, model in models.items():
    print(f"  {name}...", end=" ")
    r = evaluate_model_loocv(model, X_scaled_np, y_np)
    original_results[name] = r
    fpr, tpr, _ = roc_curve(r['y_true'], r['y_proba'])
    roc_data_original[name] = {'fpr': fpr, 'tpr': tpr, 'auc': r['auc']}
    print(f"AUC={r['auc']:.4f} (95%CI: {r['auc_ci'][0]:.4f}-{r['auc_ci'][1]:.4f})")

# Train on PCA features
pca_results = {}
roc_data_pca = {}

print("\n【PCA Features (LOOCV)】")
for name, model in models.items():
    print(f"  {name}...", end=" ")
    m = model.__class__(**model.get_params())
    r = evaluate_model_loocv(m, X_pca, y_np)
    pca_results[name] = r
    fpr, tpr, _ = roc_curve(r['y_true'], r['y_proba'])
    roc_data_pca[name] = {'fpr': fpr, 'tpr': tpr, 'auc': r['auc']}
    print(f"AUC={r['auc']:.4f} (95%CI: {r['auc_ci'][0]:.4f}-{r['auc_ci'][1]:.4f})")

# Summary
print("\n【Performance Summary】")
print("-" * 120)
print(f"{'Model':<18} {'Original AUC':<14} {'PCA AUC':<14} {'Original Acc':<14} {'PCA Acc':<14} {'Original Sen':<14} {'PCA Sen':<14}")
print("-" * 120)
for name in models.keys():
    o = original_results[name]
    p = pca_results[name]
    print(
        f"{name:<18} {o['auc']:<14.4f} {p['auc']:<14.4f} {o['accuracy']:<14.4f} {p['accuracy']:<14.4f} {o['sensitivity']:<14.4f} {p['sensitivity']:<14.4f}")

# Select best model
all_results = [(name, 'Original', original_results[name]['auc']) for name in models] + \
              [(name, 'PCA', pca_results[name]['auc']) for name in models]
best = max(all_results, key=lambda x: x[2])
best_name, best_type, best_auc = best
best_results = original_results[best_name] if best_type == 'Original' else pca_results[best_name]
best_model = models[best_name]
X_best = X_scaled_np if best_type == 'Original' else X_pca

print(f"\n🏆 Best model: {best_name} ({best_type}) AUC={best_auc:.4f}")

# Retrain
best_model.fit(X_best, y_np)
print("✓ Model retraining complete")

print("\n✅ Step 5 complete!")


# ============================================================================
# Step 6: Generate PDF report with figures (5 features)
# ============================================================================

print("\n" + "=" * 60)
print("Step 6: Generating figures (5 features)")
print("=" * 60)

pdf_pages = PdfPages(pdf_path)
print(f"Creating PDF: {pdf_path}")

y_true = np.array(best_results['y_true']).ravel()
y_proba = np.array(best_results['y_proba']).ravel()

# ========== Probability calibration ==========
print("\n【Probability calibration】")
try:
    cal = CalibratedClassifierCV(best_model, method='sigmoid', cv=5)
    cal.fit(X_best, y_np)
    y_proba_cal = cal.predict_proba(X_best)[:, 1]
    brier_orig = brier_score_loss(y_true, y_proba)
    brier_cal = brier_score_loss(y_np, y_proba_cal)
    print(f"  Pre-calibration Brier: {brier_orig:.4f} → Post-calibration: {brier_cal:.4f}")
    cal_method = "Platt Scaling"
except:
    y_proba_cal = y_proba
    brier_orig = brier_score_loss(y_true, y_proba)
    brier_cal = brier_orig
    cal_method = "None"

# ========== Figure 1: Boxplot ==========
print("\nGenerating Figure 1: Boxplot of morphological parameters")
fig1, ax1 = plt.subplots(figsize=(12, 6))
data_melted = df.melt(id_vars=[target_column], value_vars=feature_columns, var_name='Feature', value_name='Value')
sns.boxplot(data=data_melted, x='Feature', y='Value', hue=target_column, ax=ax1)
ax1.set_title('Distribution of morphological parameters by aneurysm status', fontsize=14, fontweight='bold')
ax1.set_xlabel('Morphological parameters', fontsize=12)
ax1.set_ylabel('Value', fontsize=12)
ax1.set_xticklabels(ax1.get_xticklabels(), rotation=45, ha='right')
ax1.legend(title='Aneurysm', labels=['Non-aneurysm', 'Aneurysm'])
ax1.grid(True, alpha=0.3)
plt.tight_layout()
pdf_pages.savefig(fig1)
plt.savefig(os.path.join(save_dir, "figure1_boxplot.png"), dpi=150, bbox_inches='tight')
plt.close()
print("✓ Figure 1 saved")

# ========== Figure 2: Correlation heatmap ==========
print("\nGenerating Figure 2: Correlation heatmap")
from matplotlib.colors import LinearSegmentedColormap

colors_custom = ['#006B5F', '#2A8A7A', '#5AAB9A', '#8FCBC0', '#B5D9D4', '#D4E8E8', '#C4DCE8', '#8AB8D4', '#4A8DB8',
                 '#1A6A9A', '#01476F']
cmap_custom = LinearSegmentedColormap.from_list('green_blue', colors_custom, N=256)
corr_matrix = df[feature_columns].corr()
fig2, ax2 = plt.subplots(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap=cmap_custom, ax=ax2, square=True,
            cbar_kws={'shrink': 0.8, 'label': 'Correlation coefficient'})
ax2.set_title('Correlation heatmap of morphological parameters', fontsize=14, fontweight='bold')
plt.tight_layout()
pdf_pages.savefig(fig2)
plt.savefig(os.path.join(save_dir, "figure2_corrheatmap.png"), dpi=150, bbox_inches='tight')
plt.close()
print("✓ Figure 2 saved")

# ========== Figure 3: PCA ==========
print("\nGenerating Figure 3: PCA analysis")
fig3, axes3 = plt.subplots(1, 2, figsize=(14, 5))
axes3[0].bar(range(1, len(explained_variance) + 1), explained_variance, alpha=0.7, color='steelblue')
axes3[0].plot(range(1, len(cumulative_variance) + 1), cumulative_variance, 'ro-', linewidth=2, label='Cumulative variance')
axes3[0].axhline(y=0.8, color='g', linestyle='--', label='80% threshold')
axes3[0].axhline(y=0.9, color='orange', linestyle='--', label='90% threshold')
axes3[0].set_xlabel('Principal component', fontsize=12)
axes3[0].set_ylabel('Variance explained (%)', fontsize=12)
axes3[0].set_title('Scree plot (5 features)', fontsize=14, fontweight='bold')
axes3[0].legend()
axes3[0].grid(True, alpha=0.3)

colors_pca = ['#2ecc71' if yi == 0 else '#e74c3c' for yi in y_np]
axes3[1].scatter(X_pca_full[:, 0], X_pca_full[:, 1], c=colors_pca, alpha=0.7, s=60, edgecolors='k', linewidth=0.5)
axes3[1].set_xlabel(f'PC1 ({explained_variance[0]:.1%})', fontsize=12)
axes3[1].set_ylabel(f'PC2 ({explained_variance[1]:.1%})', fontsize=12)
axes3[1].set_title('PC1 vs PC2 scatter plot', fontsize=14, fontweight='bold')
axes3[1].legend(['Non-aneurysm', 'Aneurysm'])
axes3[1].grid(True, alpha=0.3)
plt.tight_layout()
pdf_pages.savefig(fig3)
plt.savefig(os.path.join(save_dir, "figure3_pca.png"), dpi=150, bbox_inches='tight')
plt.close()
print("✓ Figure 3 saved")

# ========== Figure 4: ROC comparison ==========
print("\nGenerating Figure 4: ROC curve comparison")
fig4, ax4 = plt.subplots(figsize=(10, 7))
top_models = list(models.keys())[:8]
for name in top_models:
    if name in roc_data_original:
        d = roc_data_original[name]
        ax4.plot(d['fpr'], d['tpr'], '--', lw=1.5, alpha=0.7, label=f'{name} (Original, AUC={d["auc"]:.3f})')
    if name in roc_data_pca:
        d = roc_data_pca[name]
        ax4.plot(d['fpr'], d['tpr'], '-', lw=2, alpha=0.8, label=f'{name} (PCA, AUC={d["auc"]:.3f})')
ax4.plot([0, 1], [0, 1], 'k--', lw=1, label='Random guess')
ax4.set_xlabel('False Positive Rate (FPR)', fontsize=12)
ax4.set_ylabel('True Positive Rate (TPR)', fontsize=12)
ax4.set_title('ROC curves: Original vs PCA-reduced features', fontsize=14, fontweight='bold')
ax4.legend(loc='lower right', fontsize=7, ncol=2)
ax4.grid(True, alpha=0.3)
plt.tight_layout()
pdf_pages.savefig(fig4)
plt.savefig(os.path.join(save_dir, "figure4_roc_comparison.png"), dpi=150, bbox_inches='tight')
plt.close()
print("✓ Figure 4 saved")

# ========== Figure 5: Learning curve ==========
print("\nGenerating Figure 5: Learning curve")
train_sizes, train_scores, test_scores = learning_curve(
    best_model, X_best, y_np, cv=5, n_jobs=-1,
    train_sizes=np.linspace(0.3, 1.0, 8), scoring='accuracy'
)
train_mean, train_std = np.mean(train_scores, axis=1), np.std(train_scores, axis=1)
test_mean, test_std = np.mean(test_scores, axis=1), np.std(test_scores, axis=1)

fig5, ax5 = plt.subplots(figsize=(8, 6))
ax5.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
ax5.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.1, color='orange')
ax5.plot(train_sizes, train_mean, 'o-', color='blue', label='Training set')
ax5.plot(train_sizes, test_mean, 'o-', color='orange', label='Validation set')
ax5.set_xlabel('Number of training samples', fontsize=12)
ax5.set_ylabel('Accuracy', fontsize=12)
ax5.set_title(f'Learning curve - {best_name}', fontsize=14, fontweight='bold')
ax5.legend(loc='best')
ax5.grid(True, alpha=0.3)

gap = train_mean[-1] - test_mean[-1]
if gap > 0.15:
    ax5.text(0.6, 0.2, f'⚠ Overfitting risk\nGap: {gap:.3f}', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='salmon', alpha=0.5))
else:
    ax5.text(0.6, 0.2, f'✓ Good fit\nGap: {gap:.3f}', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
plt.tight_layout()
pdf_pages.savefig(fig5)
plt.savefig(os.path.join(save_dir, "figure5_learning_curve.png"), dpi=150, bbox_inches='tight')
plt.close()
print("✓ Figure 5 saved")

# ========== Figure 6: Threshold optimization ==========
print("\nGenerating Figure 6: Threshold optimization")
thresholds = np.arange(0.1, 0.9, 0.05)
prec_scores, rec_scores, f1_scores = [], [], []
for thresh in thresholds:
    yp = (y_proba >= thresh).astype(int)
    prec_scores.append(precision_score(y_true, yp, zero_division=0))
    rec_scores.append(recall_score(y_true, yp))
    f1_scores.append(f1_score(y_true, yp))

best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx]

fig6, axes6 = plt.subplots(1, 2, figsize=(12, 5))
axes6[0].plot(thresholds, prec_scores, 'o-', label='Precision', linewidth=2)
axes6[0].plot(thresholds, rec_scores, 's-', label='Recall', linewidth=2)
axes6[0].plot(thresholds, f1_scores, '^-', label='F1 score', linewidth=2)
axes6[0].axvline(x=best_threshold, color='red', linestyle='--', label=f'Optimal threshold={best_threshold:.2f}')
axes6[0].axvline(x=0.5, color='gray', linestyle=':', label='Default threshold=0.5')
axes6[0].set_xlabel('Threshold', fontsize=12)
axes6[0].set_ylabel('Score', fontsize=12)
axes6[0].set_title('Threshold optimization', fontsize=12, fontweight='bold')
axes6[0].legend()
axes6[0].grid(True, alpha=0.3)

axes6[1].hist(y_proba[y_true == 0], bins=10, alpha=0.5, label='Non-aneurysm', color='#2ecc71', density=True)
axes6[1].hist(y_proba[y_true == 1], bins=10, alpha=0.5, label='Aneurysm', color='#e74c3c', density=True)
axes6[1].axvline(x=best_threshold, color='red', linestyle='--', label=f'Optimal threshold={best_threshold:.2f}')
axes6[1].axvline(x=0.5, color='gray', linestyle=':', label='Default threshold=0.5')
axes6[1].set_xlabel('Predicted probability', fontsize=12)
axes6[1].set_ylabel('Density', fontsize=12)
axes6[1].set_title('Predicted probability distribution', fontsize=12, fontweight='bold')
axes6[1].legend()
axes6[1].grid(True, alpha=0.3)
plt.tight_layout()
pdf_pages.savefig(fig6)
plt.savefig(os.path.join(save_dir, "figure6_threshold.png"), dpi=150, bbox_inches='tight')
plt.close()
print("✓ Figure 6 saved")

# ========== Figure 7: Best model ROC ==========
print("\nGenerating Figure 7: Best model ROC curve")
fpr, tpr, _ = roc_curve(y_true, y_proba)

fig7, ax7 = plt.subplots(figsize=(8, 6))
ax7.plot(fpr, tpr, 'b-', lw=2, label=f'{best_name} (AUC={best_results["auc"]:.3f})')
ax7.plot([0, 1], [0, 1], 'k--', label='Random guess')
ax7.fill_between(fpr, tpr, alpha=0.2, color='steelblue')
ax7.set_xlabel('False Positive Rate (FPR)', fontsize=12)
ax7.set_ylabel('True Positive Rate (TPR)', fontsize=12)
ax7.set_title(f'ROC curve - {best_name}', fontsize=14, fontweight='bold')
ax7.legend(loc='lower right', fontsize=10)
ax7.grid(True, alpha=0.3)

auc_text = f"AUC = {best_results['auc']:.4f}\n95% CI: {best_results['auc_ci'][0]:.3f}-{best_results['auc_ci'][1]:.3f}"
ax7.text(0.05, 0.05, auc_text, fontsize=10, verticalalignment='bottom',
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
plt.tight_layout()
pdf_pages.savefig(fig7)
plt.savefig(os.path.join(save_dir, "figure7_best_roc.png"), dpi=150, bbox_inches='tight')
plt.close()
print("✓ Figure 7 saved")

# ========== Figure 8: Calibration curve ==========
print("\nGenerating Figure 8: Calibration curve")
prob_true_orig, prob_pred_orig = calibration_curve(y_true, y_proba, n_bins=10, strategy='quantile')
prob_true_cal, prob_pred_cal = calibration_curve(y_true, y_proba_cal, n_bins=10, strategy='quantile')

fig8, ax8 = plt.subplots(figsize=(8, 6))
ax8.plot(prob_pred_orig, prob_true_orig, 'o-', lw=2, label=f'Pre-calibration (Brier={brier_orig:.4f})', color='red')
ax8.plot(prob_pred_cal, prob_true_cal, 's-', lw=2, label=f'Post-calibration (Brier={brier_cal:.4f})', color='steelblue')
ax8.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Perfect calibration')
ax8.set_xlim([-0.05, 1.05])
ax8.set_ylim([-0.05, 1.05])
ax8.set_xlabel('Predicted probability', fontsize=12)
ax8.set_ylabel('Observed frequency', fontsize=12)
ax8.set_title(f'Calibration curve - {best_name}', fontsize=14, fontweight='bold')
ax8.legend(loc='lower right')
ax8.grid(True, alpha=0.3)

imp = brier_orig - brier_cal
if imp > 0:
    ax8.text(0.05, 0.85, f'Calibration improvement: {imp:.4f}', fontsize=11, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
plt.tight_layout()
pdf_pages.savefig(fig8)
plt.savefig(os.path.join(save_dir, "figure8_calibration.png"), dpi=150, bbox_inches='tight')
plt.close()
print("✓ Figure 8 saved")

# ========== Figure 9: Decision curve ==========
print("\nGenerating Figure 9: Decision curve")


def calc_nb(y_true, y_proba, thresholds):
    nb_model, nb_all, nb_none = [], [], []
    n = len(y_true)
    ev = np.mean(y_true)
    for th in thresholds:
        yp = (y_proba >= th).astype(int)
        tp = np.sum((yp == 1) & (y_true == 1))
        fp = np.sum((yp == 1) & (y_true == 0))
        if 0 < th < 1:
            nb_model.append(tp / n - fp / n * (th / (1 - th)))
            nb_all.append(ev - (1 - ev) * (th / (1 - th)))
        else:
            nb_model.append(0)
            nb_all.append(0)
        nb_none.append(0)
    return nb_model, nb_all, nb_none


th_dca = np.linspace(0.01, 0.99, 200)
nb_orig, nb_all, nb_none = calc_nb(y_true, y_proba, th_dca)
nb_cal, _, _ = calc_nb(y_true, y_proba_cal, th_dca)

fig9, ax9 = plt.subplots(figsize=(10, 6))
ax9.plot(th_dca, nb_orig, 'r-', lw=2, label=f'{best_name} (Pre-calibration)')
ax9.plot(th_dca, nb_cal, 'b-', lw=2, label=f'{best_name} (Post-calibration)')
ax9.plot(th_dca, nb_all, 'g--', lw=2, label='Treat all')
ax9.plot(th_dca, nb_none, 'r--', lw=2, label='Treat none')
ax9.set_xlim([-0.01, 1.01])
ymax = max(max(nb_orig), max(nb_cal), max(nb_all)) + 0.05
ax9.set_ylim([-0.05, ymax])
ax9.set_xlabel('Threshold probability', fontsize=12)
ax9.set_ylabel('Net benefit', fontsize=12)
ax9.set_title(f'Decision curve - {best_name}', fontsize=14, fontweight='bold')
ax9.legend(loc='upper right', fontsize=10)
ax9.grid(True, alpha=0.3)
ax9.axhline(y=0, color='gray', linestyle='-', alpha=0.5)

ax9.axvspan(0, 0.2, alpha=0.1, color='green')
ax9.text(0.1, ymax * 0.85, 'Clinically relevant range\n(0-0.2)', fontsize=9, ha='center',
         bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))

plt.tight_layout()
pdf_pages.savefig(fig9)
plt.savefig(os.path.join(save_dir, "figure9_decision_curve.png"), dpi=150, bbox_inches='tight')
plt.close()
print("✓ Figure 9 saved")

# ========== Figure 10: SHAP ==========
print("\nGenerating Figure 10: SHAP feature importance")

try:
    import shap

    print("✓ shap library imported successfully")

    background = X_best[:min(50, len(X_best))]
    explainer = shap.KernelExplainer(best_model.predict_proba, background)

    n_samples_to_explain = min(100, len(X_best))
    shap_values = explainer.shap_values(X_best[:n_samples_to_explain])

    if isinstance(shap_values, list):
        shap_values_class = shap_values[1]
    else:
        shap_values_class = shap_values

    # Figure 10a: SHAP summary plot
    print("\nGenerating Figure 10a: SHAP summary plot")
    fig10a, ax10a = plt.subplots(figsize=(10, 7))
    shap.summary_plot(
        shap_values_class,
        X_best[:n_samples_to_explain],
        feature_names=feature_columns,
        show=False,
        max_display=len(feature_columns)
    )
    plt.title(f'SHAP summary plot - {best_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    pdf_pages.savefig(fig10a)
    plt.savefig(os.path.join(save_dir, "figure10a_shap_summary.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Figure 10a saved (SHAP summary plot)")

    # Figure 10b: SHAP bar plot
    print("\nGenerating Figure 10b: SHAP bar plot")
    shap_importance = np.abs(shap_values_class).mean(axis=0)
    shap_std = np.std(shap_values_class, axis=0)

    shap_importance = np.array(shap_importance).flatten()
    shap_std = np.array(shap_std).flatten()

    min_len = min(len(shap_importance), len(feature_columns))
    shap_importance = shap_importance[:min_len]
    shap_std = shap_std[:min_len]
    features_used = feature_columns[:min_len]

    imp_df = pd.DataFrame({
        'Feature': features_used,
        'Importance': shap_importance,
        'Std': shap_std
    }).sort_values('Importance', ascending=True)

    fig10b, ax10b = plt.subplots(figsize=(10, 6))
    colors_imp = plt.cm.Blues(np.linspace(0.4, 0.9, len(imp_df)))
    ax10b.barh(imp_df['Feature'], imp_df['Importance'], color=colors_imp)
    ax10b.set_xlabel('Mean |SHAP value| (feature contribution)', fontsize=12)
    ax10b.set_ylabel('Morphological parameter', fontsize=12)
    ax10b.set_title(f'SHAP feature importance - {best_name}', fontsize=14, fontweight='bold')
    ax10b.grid(True, alpha=0.3, axis='x')

    for i, (idx, row) in enumerate(imp_df.iterrows()):
        ax10b.text(row['Importance'] + row['Importance'] * 0.05, i,
                   f'{row["Importance"]:.4f}', va='center', fontsize=9)

    plt.tight_layout()
    pdf_pages.savefig(fig10b)
    plt.savefig(os.path.join(save_dir, "figure10b_shap_bar.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Figure 10b saved (SHAP bar plot)")

    print("\n【SHAP Feature Importance Ranking】")
    print("-" * 50)
    for i, (idx, row) in enumerate(imp_df.sort_values('Importance', ascending=False).iterrows(), 1):
        print(f"  {i}. {row['Feature']}: {row['Importance']:.4f} ± {row['Std']:.4f}")

except ImportError:
    print("⚠ shap library not installed. Please run: pip install shap")
except Exception as e:
    print(f"⚠ SHAP computation failed: {e}")

# ========== Close PDF ==========
pdf_pages.close()
print(f"\n✓ All figures saved to: {pdf_path}")

# ============================================================================
# Step 7: Save aneurysm prediction model
# ============================================================================

print("\n" + "=" * 60)
print("Step 7: Saving aneurysm prediction model")
print("=" * 60)

import joblib
import json

final_model_path = os.path.join(save_dir, 'splenic_aneurysm_model_morphology.pkl')
final_scaler_path = os.path.join(save_dir, 'splenic_aneurysm_scaler_morphology.pkl')
final_features_path = os.path.join(save_dir, 'morphology_features.pkl')

joblib.dump(best_model, final_model_path)
joblib.dump(scaler, final_scaler_path)
joblib.dump(feature_columns, final_features_path)

print(f"✓ Final model saved to: {final_model_path}")
print(f"✓ Standard scaler saved to: {final_scaler_path}")
print(f"✓ Feature list saved to: {final_features_path}")

# ========== Confusion matrix ==========
y_true_cm = np.array(best_results['y_true']).ravel()
y_proba_cm = np.array(best_results['y_proba']).ravel()

try:
    threshold_cm = best_threshold
except NameError:
    threshold_cm = 0.5

y_pred_cm = (y_proba_cm >= threshold_cm).astype(int)
tn, fp, fn, tp = confusion_matrix(y_true_cm, y_pred_cm).ravel()

print(f"\nConfusion matrix (threshold={threshold_cm:.2f}):")
print(f"              Predicted")
print(f"            Negative  Positive")
print(f"Actual  Negative    {tn:3d}     {fp:3d}")
print(f"        Positive    {fn:3d}     {tp:3d}")

# ========== Save model information ==========
model_info = {
    'model_name': best_name,
    'feature_type': best_type,
    'feature_count': len(feature_columns),
    'best_threshold': float(threshold_cm),
    'n_samples': len(X),
    'n_models': len(models),
    'features': feature_columns,
    'performance': {
        'auc': float(best_results['auc']),
        'auc_ci_lower': float(best_results['auc_ci'][0]),
        'auc_ci_upper': float(best_results['auc_ci'][1]),
        'accuracy': float(best_results['accuracy']),
        'sensitivity': float(best_results['sensitivity']),
        'specificity': float(best_results['specificity']),
        'ppv': float(best_results['ppv']),
        'npv': float(best_results['npv']),
        'brier_score': float(brier_orig)
    },
    'confusion_matrix': {
        'tp': int(tp), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn)
    }
}

info_path = os.path.join(save_dir, 'model_info_morphology.json')
with open(info_path, 'w', encoding='utf-8') as f:
    json.dump(model_info, f, ensure_ascii=False, indent=2)
print(f"✓ Model information saved to: {info_path}")


# ============================================================================
# Step 7 Supplement: Train location prediction model (multi-class: proximal vs distal)
# ============================================================================

print("\n" + "=" * 60)
print("Step 7 Supplement: Training location prediction model (5 features)")
print("=" * 60)

# Reload original data (with location column)
DATA_PATH_ORIGINAL = DATA_PATH

# Reload original data (keep all columns)
df_original = None
for enc in encodings_to_try:
    try:
        df_original = pd.read_csv(DATA_PATH_ORIGINAL, sep='\t', header=0, encoding=enc)
        if df_original.shape[1] >= 7:
            print(f"✓ Successfully loaded original data (encoding: {enc})")
            break
    except:
        continue

if df_original is None:
    print("⚠ Failed to load original data. Skipping location prediction model.")
    site_model = None
    scaler_site = None
else:
    # Data cleaning
    df_original = df_original.dropna(how='all')

    # First 5 columns = features, 6th = outcome, 7th = location
    feature_cols = df_original.columns[:5].tolist()
    target_col = df_original.columns[5]
    site_col = df_original.columns[6]

    print(f"Feature columns: {feature_cols}")
    print(f"Outcome column: {target_col}")
    print(f"Location column: {site_col}")

    # Convert to numeric
    for col in feature_cols:
        df_original[col] = pd.to_numeric(df_original[col], errors='coerce')

    # Convert outcome to numeric
    if df_original[target_col].dtype == 'object':
        mapping = {}
        for val in df_original[target_col].dropna().unique():
            val_lower = str(val).lower()
            if '0' in val_lower or '未' in val_lower or 'no' in val_lower:
                mapping[val] = 0
            elif '1' in val_lower or '发' in val_lower or 'yes' in val_lower:
                mapping[val] = 1
            else:
                mapping[val] = 0
        df_original[target_col] = df_original[target_col].map(mapping)

    # Location label processing
    df_original[site_col] = df_original[site_col].replace({'NA': -1, 0: 0, 1: 1, '0': 0, '1': 1})
    df_original[site_col] = pd.to_numeric(df_original[site_col], errors='coerce')

    # Keep only aneurysm cases (outcome=1) with valid location labels (0 or 1)
    df_site = df_original[(df_original[target_col] == 1) & (df_original[site_col] >= 0)].copy()

    if len(df_site) < 10:
        print(f"⚠ Insufficient location-labeled aneurysm cases ({len(df_site)}). Skipping location model.")
        site_model = None
        scaler_site = None
    else:
        X_site = df_site[feature_cols].values
        y_site = df_site[site_col].values.astype(int)

        print(f"✅ Location-labeled aneurysm cases: {len(df_site)}")
        print(f"  Proximal (0): {(y_site == 0).sum()}")
        print(f"  Distal (1): {(y_site == 1).sum()}")

        # Standardization
        from sklearn.preprocessing import StandardScaler

        scaler_site = StandardScaler()
        X_site_scaled = scaler_site.fit_transform(X_site)

        # Train multi-class model (Random Forest)
        from sklearn.ensemble import RandomForestClassifier

        site_model = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
        site_model.fit(X_site_scaled, y_site)

        print("✅ Location prediction model training complete")

        # Save location model
        joblib.dump(site_model, os.path.join(save_dir, 'site_prediction_model.pkl'))
        joblib.dump(scaler_site, os.path.join(save_dir, 'scaler_site.pkl'))
        print(f"✓ Location model saved to: {os.path.join(save_dir, 'site_prediction_model.pkl')}")
        print(f"✓ Location scaler saved to: {os.path.join(save_dir, 'scaler_site.pkl')}")


# ============================================================================
# Step 8: Auto-generate performance comparison tables
# ============================================================================

print("\n" + "=" * 60)
print("Step 8: Auto-generating performance comparison tables (5 features)")
print("=" * 60)

# Sort models by original AUC
model_names_ordered = sorted(original_results.keys(), key=lambda x: original_results[x]['auc'], reverse=True)

# Prepare table rows
table_rows_original = []
table_rows_pca = []

for name in model_names_ordered:
    o = original_results[name]
    p = pca_results[name]

    table_rows_original.append({
        'Model': name,
        'AUROC': f"{o['auc']:.4f}",
        'AUROC_CI': f"{o['auc_ci'][0]:.3f}–{o['auc_ci'][1]:.3f}",
        'Accuracy': f"{o['accuracy']:.4f}",
        'Sensitivity': f"{o['sensitivity']:.4f}",
        'Specificity': f"{o['specificity']:.4f}",
        'PPV': f"{o['ppv']:.4f}",
        'NPV': f"{o['npv']:.4f}"
    })

    table_rows_pca.append({
        'Model': name,
        'AUROC': f"{p['auc']:.4f}",
        'AUROC_CI': f"{p['auc_ci'][0]:.3f}–{p['auc_ci'][1]:.3f}",
        'Accuracy': f"{p['accuracy']:.4f}",
        'Sensitivity': f"{p['sensitivity']:.4f}",
        'Specificity': f"{p['specificity']:.4f}",
        'PPV': f"{p['ppv']:.4f}",
        'NPV': f"{p['npv']:.4f}"
    })

# ===== 1. Console table =====
print("\n【Console Table】")
print("=" * 130)
print(
    f"{'Model':<16} {'AUROC (95% CI)':<26} {'Accuracy':<12} {'Sensitivity':<12} {'Specificity':<12} {'PPV':<12} {'NPV':<12}")
print("-" * 130)

print("Original Features:")
for row in table_rows_original:
    marker = " (best)" if row['Model'] == best_name and best_type == 'Original' else ""
    print(
        f"{row['Model'] + marker:<16} {row['AUROC'] + ' (' + row['AUROC_CI'] + ')':<26} {row['Accuracy']:<12} {row['Sensitivity']:<12} {row['Specificity']:<12} {row['PPV']:<12} {row['NPV']:<12}")

print("-" * 130)

print("PCA-reduced Features:")
for row in table_rows_pca:
    marker = " (best)" if row['Model'] == best_name and best_type == 'PCA' else ""
    print(
        f"{row['Model'] + marker:<16} {row['AUROC'] + ' (' + row['AUROC_CI'] + ')':<26} {row['Accuracy']:<12} {row['Sensitivity']:<12} {row['Specificity']:<12} {row['PPV']:<12} {row['NPV']:<12}")

print("=" * 130)

# ===== 2. Export CSV =====
csv_path = os.path.join(save_dir, "model_performance_table.csv")
csv_rows = []
for row in table_rows_original:
    csv_rows.append({
        'Feature_Type': 'Original',
        'Model': row['Model'],
        'AUROC': row['AUROC'],
        'AUROC_CI': row['AUROC_CI'],
        'Accuracy': row['Accuracy'],
        'Sensitivity': row['Sensitivity'],
        'Specificity': row['Specificity'],
        'PPV': row['PPV'],
        'NPV': row['NPV']
    })
for row in table_rows_pca:
    csv_rows.append({
        'Feature_Type': 'PCA-reduced',
        'Model': row['Model'],
        'AUROC': row['AUROC'],
        'AUROC_CI': row['AUROC_CI'],
        'Accuracy': row['Accuracy'],
        'Sensitivity': row['Sensitivity'],
        'Specificity': row['Specificity'],
        'PPV': row['PPV'],
        'NPV': row['NPV']
    })
pd.DataFrame(csv_rows).to_csv(csv_path, index=False, encoding='utf-8-sig')
print(f"\n✓ CSV table saved to: {csv_path}")

# ===== 3. Export Markdown =====
md_path = os.path.join(save_dir, "model_performance_table.md")
with open(md_path, 'w', encoding='utf-8') as f:
    f.write("# Model Performance Comparison\n\n")
    f.write("## Original Features\n\n")
    f.write("| Model | AUROC (95% CI) | Accuracy | Sensitivity | Specificity | PPV | NPV |\n")
    f.write("|-------|----------------|----------|-------------|-------------|-----|-----|\n")
    for row in table_rows_original:
        f.write(
            f"| {row['Model']} | {row['AUROC']} ({row['AUROC_CI']}) | {row['Accuracy']} | {row['Sensitivity']} | {row['Specificity']} | {row['PPV']} | {row['NPV']} |\n")
    f.write("\n## PCA-reduced Features\n\n")
    f.write("| Model | AUROC (95% CI) | Accuracy | Sensitivity | Specificity | PPV | NPV |\n")
    f.write("|-------|----------------|----------|-------------|-------------|-----|-----|\n")
    for row in table_rows_pca:
        f.write(
            f"| {row['Model']} | {row['AUROC']} ({row['AUROC_CI']}) | {row['Accuracy']} | {row['Sensitivity']} | {row['Specificity']} | {row['PPV']} | {row['NPV']} |\n")
print(f"✓ Markdown table saved to: {md_path}")

# ===== 4. Export LaTeX =====
tex_path = os.path.join(save_dir, "model_performance_table.tex")
with open(tex_path, 'w', encoding='utf-8') as f:
    f.write("\\begin{table}[htbp]\n")
    f.write("\\centering\n")
    f.write("\\caption{Performance comparison of machine learning models (5 features)}\n")
    f.write("\\label{tab:model_performance}\n")
    f.write("\\begin{tabular}{lcccccc}\n")
    f.write("\\toprule\n")
    f.write(
        "\\textbf{Model} & \\textbf{AUROC (95\\% CI)} & \\textbf{Accuracy} & \\textbf{Sensitivity} & \\textbf{Specificity} & \\textbf{PPV} & \\textbf{NPV} \\\\\n")
    f.write("\\midrule\n")
    f.write("\\multicolumn{7}{c}{\\textit{Original Features}} \\\\\n")
    f.write("\\midrule\n")
    for row in table_rows_original:
        is_best = row['Model'] == best_name and best_type == 'Original'
        name_str = f"\\textbf{{{row['Model']}}}" if is_best else row['Model']
        f.write(
            f"{name_str} & {row['AUROC']} ({row['AUROC_CI']}) & {row['Accuracy']} & {row['Sensitivity']} & {row['Specificity']} & {row['PPV']} & {row['NPV']} \\\\\n")
    f.write("\\midrule\n")
    f.write("\\multicolumn{7}{c}{\\textit{PCA-reduced Features}} \\\\\n")
    f.write("\\midrule\n")
    for row in table_rows_pca:
        is_best = row['Model'] == best_name and best_type == 'PCA'
        name_str = f"\\textbf{{{row['Model']}}}" if is_best else row['Model']
        f.write(
            f"{name_str} & {row['AUROC']} ({row['AUROC_CI']}) & {row['Accuracy']} & {row['Sensitivity']} & {row['Specificity']} & {row['PPV']} & {row['NPV']} \\\\\n")
    f.write("\\bottomrule\n")
    f.write("\\end{tabular}\n")
    f.write("\\end{table}\n")
print(f"✓ LaTeX table saved to: {tex_path}")

print("\n✅ Step 8 complete! Tables exported")


# ============================================================================
# Step 9: Final summary
# ============================================================================

print("\n" + "=" * 60)
print("✅ Project complete!")
print("=" * 60)

print(f"""
┌─────────────────────────────────────────────────────────────────────────────┐
│                    Splenic Aneurysm Prediction Summary                      │
│                              (5 features)                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│ Data information                                                            │
│   ├─ Sample size: {len(df)} (non-aneurysm: {target_counts.get(0, 0)}, aneurysm: {target_counts.get(1, 0)})
│   ├─ Feature count: {len(feature_columns)}
│   └─ Model count: {len(models)}
├─────────────────────────────────────────────────────────────────────────────┤
│ Feature list                                                                │""")

for i, f in enumerate(feature_columns, 1):
    print(f"│   {i}. {f}")

print(f"""├─────────────────────────────────────────────────────────────────────────────┤
│ Best model                                                                  │
│   ├─ Model: {best_name}
│   ├─ Feature type: {best_type}
│   ├─ Optimal threshold: {best_threshold:.2f}
│   └─ AUC: {best_results['auc']:.4f} (95%CI: {best_results['auc_ci'][0]:.4f}-{best_results['auc_ci'][1]:.4f})
├─────────────────────────────────────────────────────────────────────────────┤
│ Performance                                                                 │
│   ├─ Accuracy: {best_results['accuracy']:.4f}
│   ├─ Sensitivity: {best_results['sensitivity']:.4f}
│   ├─ Specificity: {best_results['specificity']:.4f}
│   ├─ PPV: {best_results['ppv']:.4f}
│   ├─ NPV: {best_results['npv']:.4f}
│   └─ Brier Score: {brier_orig:.4f} → {brier_cal:.4f}
├─────────────────────────────────────────────────────────────────────────────┤
│ Location model                                                              │
│   ├─ Status: {'✅ Trained' if 'site_model' in dir() and site_model is not None else '❌ Not trained'}
│   └─ Samples: {len(df_site) if 'site_model' in dir() and site_model is not None else 'N/A'}
├─────────────────────────────────────────────────────────────────────────────┤
│ Top 5 models (by AUC)                                                       │""")

sorted_orig_top5 = sorted(original_results.items(), key=lambda x: x[1]['auc'], reverse=True)[:5]
for i, (name, res) in enumerate(sorted_orig_top5, 1):
    print(f"│   {i}. {name}: {res['auc']:.4f}")

print(f"""├─────────────────────────────────────────────────────────────────────────────┤
│ Output files                                                                │
│   ├─ {os.path.basename(pdf_path)}  (10 figures, PDF)
│   ├─ {os.path.basename(final_model_path)}  (Aneurysm prediction model)
│   ├─ {os.path.basename(final_scaler_path)}  (Standard scaler)
│   ├─ morphology_features.pkl  (Feature list)
│   ├─ site_prediction_model.pkl  (Location prediction model)
│   ├─ scaler_site.pkl  (Location scaler)
│   └─ model_info_morphology.json  (Model information)
└─────────────────────────────────────────────────────────────────────────────┘
""")

print("🎉 Splenic aneurysm prediction model (5-feature) successfully built!")
