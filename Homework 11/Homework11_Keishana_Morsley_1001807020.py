"""INSY 5339 Homework 11: Support Vector Machines.

Run from this folder using Python 3.11:
    python Homework11_Keishana_Morsley_UTAID.py

The requested baseline comparisons use the test data because Parts 4 to 7
explicitly demand test metrics. Hyperparameter selection, however, is based
exclusively on 5-fold training cross-validation to prevent test-set tuning.
"""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay,
)
from sklearn.model_selection import GridSearchCV, train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / 'SVM_Homework_Dataset.xlsx'
FEATURES = [
    'Age', 'Annual_Income_K', 'Credit_Score',
    'Digital_Engagement_Score', 'Monthly_Spend',
    'Account_Tenure_Years', 'Prior_Product_Count',
]
TARGET = 'Premium_Service_Adopted'
SEED = 42


def save_csv(data, name, index=False):
    data.to_csv(ROOT / name, index=index, float_format='%.8f')


def calculate_metrics(y_actual, y_pred, prob_adopt):
    return {
        'Accuracy': accuracy_score(y_actual, y_pred),
        'Precision': precision_score(y_actual, y_pred, zero_division=0),
        'Recall': recall_score(y_actual, y_pred, zero_division=0),
        'F1_Score': f1_score(y_actual, y_pred, zero_division=0),
        'ROC_AUC': roc_auc_score(y_actual, prob_adopt),
    }


def model_test_metrics(model, x, y):
    pred = model.predict(x)
    prob = model.predict_proba(x)[:, list(model.classes_).index(1)]
    return calculate_metrics(y, pred, prob)


def main():
    # Part 1: Inspect the supplied data.
    df = pd.read_excel(DATASET, sheet_name='Customer_Data')
    needed = ['Customer_ID', *FEATURES, TARGET]
    missing_columns = [name for name in needed if name not in df.columns]
    if missing_columns:
        raise ValueError(f'Missing required columns: {missing_columns}')
    if df[needed].isna().any().any():
        raise ValueError('Required columns contain missing data. Review before fitting.')
    if set(df[TARGET].unique()) != {0, 1}:
        raise ValueError('The target must contain both classes 0 and 1.')

    print('\nPART 1 - FIRST FIVE ROWS\n', df.head(5).to_string(index=False))
    print('\nDATASET SHAPE:', df.shape)
    print('\nCOLUMN NAMES:', df.columns.tolist())
    print('\nDATA TYPES\n', df.dtypes.to_string())
    print('\nMISSING VALUES\n', df.isna().sum().to_string())
    target_counts = df[TARGET].value_counts().sort_index()
    print('\nCLASS COUNTS AND PERCENTAGES\n', pd.DataFrame({
        'Count': target_counts, 'Percent': target_counts / len(df) * 100,
    }).to_string())
    print('\nDESCRIPTIVE STATISTICS\n', df[FEATURES].describe().to_string())

    # Part 2: Only required predictors. Preserve corresponding IDs for results.
    X = df[FEATURES].copy()
    y = df[TARGET].astype(int).copy()
    train_idx, test_idx = train_test_split(
        np.arange(len(df)), test_size=0.20, random_state=SEED, stratify=y,
    )
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    print('\nTRAIN SIZE:', len(train_idx), 'TEST SIZE:', len(test_idx))

    # Part 3: Fit scaler on training rows only, then transform both partitions.
    scaler = StandardScaler()
    xtr = scaler.fit_transform(X_train)
    xte = scaler.transform(X_test)
    scaling_summary = pd.DataFrame({
        'Predictor': FEATURES,
        'Original_Training_Mean': X_train.mean().values,
        'Original_Training_Std_Population': X_train.std(ddof=0).values,
        'Standardized_Training_Mean': xtr.mean(axis=0),
        'Standardized_Training_Std_Population': xtr.std(axis=0, ddof=0),
    })
    save_csv(scaling_summary, 'svm_scaling_summary.csv')
    print('\nPART 3 - SCALING CHECK\n', scaling_summary.to_string(index=False))
    assert np.allclose(xtr.mean(axis=0), 0, atol=1e-10)
    assert np.allclose(xtr.std(axis=0, ddof=0), 1, atol=1e-10)

    # Part 4: Exact requested linear baseline.
    linear = SVC(kernel='linear', C=1, probability=True, random_state=SEED)
    linear.fit(xtr, y_train)
    base = model_test_metrics(linear, xte, y_test)
    base.update({
        'Support_Vectors_Class_0': int(linear.n_support_[0]),
        'Support_Vectors_Class_1': int(linear.n_support_[1]),
        'Total_Support_Vectors': int(linear.n_support_.sum()),
    })
    save_csv(pd.DataFrame([base]), 'linear_svm_metrics.csv')
    print('\nPART 4 - LINEAR BASELINE\n', base)

    # Parts 5 and 7 use test metrics as specifically assigned, not to select
    # the final model. Final hyperparameters come from training CV only.
    c_rows = []
    for c in (0.1, 1, 10, 100):
        model = SVC(kernel='linear', C=c, random_state=SEED)
        model.fit(xtr, y_train)
        test_pred = model.predict(xte)
        c_rows.append({
            'C': c,
            'Training_Accuracy': accuracy_score(y_train, model.predict(xtr)),
            'Testing_Accuracy': accuracy_score(y_test, test_pred),
            'Testing_F1_Score': f1_score(y_test, test_pred, zero_division=0),
            'Total_Support_Vectors': int(model.n_support_.sum()),
        })
    c_df = pd.DataFrame(c_rows)
    save_csv(c_df, 'svm_C_comparison.csv')
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(c_df['C'], c_df['Testing_F1_Score'], marker='o', linewidth=2)
    ax.set_xscale('log')
    ax.set_xlabel('C (logarithmic scale)')
    ax.set_ylabel('Test F1 score')
    ax.set_title('Linear SVM: Test F1 by Penalty C')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / 'svm_C_comparison.png', dpi=180)
    plt.close(fig)
    print('\nPART 5 - C COMPARISON\n', c_df.to_string(index=False))

    # Part 6: Comparison of linear and RBF kernels on standardized data.
    rbf = SVC(kernel='rbf', C=1, gamma='scale', probability=True, random_state=SEED)
    rbf.fit(xtr, y_train)
    kernel_rows = []
    for label, model in [('Linear', linear), ('RBF', rbf)]:
        kernel_rows.append({
            'Kernel': label, **model_test_metrics(model, xte, y_test),
            'Total_Support_Vectors': int(model.n_support_.sum()),
        })
    kernel_df = pd.DataFrame(kernel_rows)
    save_csv(kernel_df, 'svm_kernel_comparison.csv')
    print('\nPART 6 - KERNEL COMPARISON\n', kernel_df.to_string(index=False))
    winner = 'RBF' if kernel_rows[1]['F1_Score'] > kernel_rows[0]['F1_Score'] else (
        'Linear' if kernel_rows[0]['F1_Score'] > kernel_rows[1]['F1_Score'] else 'Tie'
    )
    print('Test F1 comparison:', winner)
    if winner == 'RBF':
        print('Interpretation: RBF performs better on test F1, suggesting that a nonlinear boundary may help.')
    elif winner == 'Linear':
        print('Interpretation: Linear performs better on test F1; a more complex nonlinear boundary is not needed here.')
    else:
        print('Interpretation: Both kernels tie on test F1; a nonlinear boundary provides no test F1 advantage.')

    # Part 7: The effect of gamma on an RBF SVM with C fixed at 1.
    gamma_rows = []
    for gamma in (0.01, 0.1, 1, 10):
        model = SVC(kernel='rbf', C=1, gamma=gamma, random_state=SEED)
        model.fit(xtr, y_train)
        pred = model.predict(xte)
        gamma_rows.append({
            'Gamma': gamma,
            'Training_Accuracy': accuracy_score(y_train, model.predict(xtr)),
            'Testing_Accuracy': accuracy_score(y_test, pred),
            'Testing_F1_Score': f1_score(y_test, pred, zero_division=0),
            'Total_Support_Vectors': int(model.n_support_.sum()),
        })
    gamma_df = pd.DataFrame(gamma_rows)
    save_csv(gamma_df, 'svm_gamma_comparison.csv')
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(gamma_df['Gamma'], gamma_df['Testing_F1_Score'], marker='o', linewidth=2)
    ax.set_xscale('log')
    ax.set_xlabel('Gamma (logarithmic scale)')
    ax.set_ylabel('Test F1 score')
    ax.set_title('RBF SVM: Test F1 by Gamma')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / 'svm_gamma_comparison.png', dpi=180)
    plt.close(fig)
    print('\nPART 7 - GAMMA COMPARISON\n', gamma_df.to_string(index=False))

    # Part 8: Cross-validated scaling within a Pipeline avoids leakage from
    # validation folds into their training folds. Test data is not used here.
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svc', SVC(kernel='rbf', probability=True, random_state=SEED)),
    ])
    param_grid = {
        'svc__kernel': ['rbf'],
        'svc__C': [0.1, 1, 10, 100],
        'svc__gamma': [0.01, 0.1, 1, 'scale'],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    grid_search = GridSearchCV(
        pipeline, param_grid, scoring='f1', cv=cv,
        refit=True, n_jobs=-1, return_train_score=True,
    )
    grid_search.fit(X_train, y_train)
    cv_df = pd.DataFrame(grid_search.cv_results_).sort_values('rank_test_score')
    save_csv(cv_df, 'svm_grid_search_results.csv')
    tuned = grid_search.best_estimator_
    print('\nPART 8 - BEST CV PARAMETERS:', grid_search.best_params_)
    print('BEST CV MEAN F1:', grid_search.best_score_)

    # Part 9: Final tuned estimator evaluated once on held-out test rows.
    final_pred = tuned.predict(X_test)
    final_proba = tuned.predict_proba(X_test)[:, list(tuned.classes_).index(1)]
    final_metrics = calculate_metrics(y_test, final_pred, final_proba)
    final_metrics['Best_C'] = grid_search.best_params_['svc__C']
    final_metrics['Best_Gamma'] = grid_search.best_params_['svc__gamma']
    final_metrics['CV_Mean_F1'] = grid_search.best_score_
    save_csv(pd.DataFrame([final_metrics]), 'final_svm_metrics.csv')
    predictions = pd.DataFrame({
        'Customer_ID': df.iloc[test_idx]['Customer_ID'].to_numpy(),
        'Actual_Class': y_test.to_numpy(),
        'Predicted_Class': final_pred,
        'Probability_Adopt': final_proba,
    })
    save_csv(predictions, 'final_svm_predictions.csv')
    confusion = confusion_matrix(y_test, final_pred, labels=[0, 1])
    cm_df = pd.DataFrame(confusion, index=['Actual_0', 'Actual_1'],
                         columns=['Predicted_0', 'Predicted_1'])
    cm_df.index.name = 'Actual_Class'
    save_csv(cm_df.reset_index(), 'final_svm_confusion_matrix.csv')
    plot = ConfusionMatrixDisplay(confusion_matrix=confusion, display_labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    plot.plot(ax=ax, cmap='Blues', colorbar=False, values_format='d')
    ax.set_title('Final Tuned RBF SVM: Test Confusion Matrix')
    fig.tight_layout()
    fig.savefig(ROOT / 'final_svm_confusion_matrix.png', dpi=180)
    plt.close(fig)
    print('\nPART 9 - FINAL TEST METRICS\n', final_metrics)
    print('\nCONFUSION MATRIX\n', cm_df.to_string())

    # Part 10: Support vectors are the training observations closest to, or
    # violating, the SVM margin. They have nonzero influence on the solution.
    # They determine the position and shape of the final decision boundary.
    final_svc = tuned.named_steps['svc']
    sv_counts = final_svc.n_support_
    sv_summary = pd.DataFrame([{
        'Class_0_Support_Vectors': int(sv_counts[0]),
        'Class_1_Support_Vectors': int(sv_counts[1]),
        'Total_Support_Vectors': int(sv_counts.sum()),
    }])
    save_csv(sv_summary, 'final_support_vector_summary.csv')
    print('\nPART 10 - SUPPORT VECTORS\n', sv_summary.to_string(index=False))
    print('Support vectors are the training observations with nonzero influence on the SVM margin.')
    print('They most directly determine the separating decision boundary.')

    # Part 11: New customer inputs are passed to the complete fitted pipeline.
    scenarios = pd.DataFrame([
        [29, 48, 650, 82, 310, 2.0, 2],
        [44, 102, 735, 74, 690, 8.5, 5],
        [57, 79, 705, 28, 350, 14.0, 3],
    ], columns=FEATURES)
    new_classes = tuned.predict(scenarios)
    new_prob = tuned.predict_proba(scenarios)[:, list(tuned.classes_).index(1)]
    def action(p):
        if p >= 0.70:
            return 'High-priority targeting: offer personalized premium outreach.'
        if p >= 0.40:
            return 'Regular targeting: share benefits and assess customer interest.'
        return 'Low-priority targeting: use low-cost educational communication.'
    new_results = scenarios.copy()
    new_results.insert(0, 'Scenario', ['A', 'B', 'C'])
    new_results['Predicted_Class'] = new_classes
    new_results['Probability_Adopt'] = new_prob
    new_results['Business_Recommendation'] = [action(p) for p in new_prob]
    save_csv(new_results, 'svm_new_customer_predictions.csv')
    print('\nPART 11 - NEW CUSTOMER PREDICTIONS\n', new_results.to_string(index=False))
    print('\nAll requested numerical and chart outputs saved to:', ROOT)


if __name__ == '__main__':
    main()
