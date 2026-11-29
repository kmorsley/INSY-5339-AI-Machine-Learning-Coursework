Homework 11: Support Vector Machines
INSY 5339: Introduction to AI for Business

Submission package

The Python program implements Parts 1 through 11 using the supplied Customer_Data worksheet and generates the requested CSV reports and PNG figures. The code review notes for Part 12 are included in a separate document.

How to run in VS Code

1. Extract the ZIP and open its Homework11 folder in VS Code.
2. Select the insy5339 environment with Python 3.11.
3. Install required packages if necessary using: pip install -r requirements.txt
4. Run: python Homework11_Keishana_Morsley_UTAID.py
5. Review the generated CSV files and PNG charts in the same folder.

Dataset and features

The source workbook contains 720 customer records. Customer_ID is retained only as a record identifier, and Region and Preferred_Channel are not included among the predictors. All seven required numerical predictors are used. The data is stratified into 576 training records and 144 testing records using random_state 42.

Data scaling and validation

The baseline StandardScaler is fitted on the training partition only. For five-fold cross-validation, the scaler is inside a Pipeline, so each fold learns its scaling parameters without using the validation fold. The held-out test set is never used to choose the final hyperparameters.

The assignment itself requests test-set comparisons in Parts 4 through 7 but also states that the test set should be untouched until final evaluation. To address both requirements, the program reports the requested diagnostic test comparisons while selecting the final RBF configuration solely through training-data cross-validation. The final tuned model is evaluated once after selection.

Final tuned model

Kernel: RBF
C: 100
Gamma: 0.01
Cross-validation mean F1: 0.775436
Held-out accuracy: 0.756944
Held-out precision: 0.773333
Held-out recall: 0.763158
Held-out F1: 0.768212
Held-out ROC AUC: 0.856231
Support vectors: 332

Business interpretation

The RBF SVM performed better than the linear baseline on held-out F1, consistent with a potentially nonlinear relationship between the financial and engagement predictors and premium-service adoption. This comparison does not establish causality. Scenario A and Scenario B both receive high-priority targeting recommendations, while Scenario C receives regular targeting, according to the modeled adoption probabilities.

Submission items needing your own account access

The files use UTAID in the names because a verified student UTA ID was not provided. Replace this token with your actual UTA student ID in the Python filename, code review filename, and ZIP filename before Canvas submission. The Python program itself runs without this filename change.

The instructor also requires a GitHub Copilot review, three meaningful Git commits, repository synchronization, a GitHub push, and a Canvas upload. These account-level tasks have not been performed. The code changes document describes three substantive implementation decisions and includes instructions for completing and accurately documenting the Copilot review yourself. Please review those points in Copilot and record your own findings before submitting them as completed Copilot work.
