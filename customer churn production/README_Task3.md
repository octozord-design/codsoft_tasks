# Task 3: Customer Churn Prediction

Part of the CodSoft Machine Learning internship (`codsoft_tasks`).

## Objective
Predict whether a bank customer will leave (churn) from their profile and account data, and compare three classifiers.

## Dataset
`Churn_Modelling.csv`: 10,000 bank customers in France, Spain and Germany, with no missing values or duplicate rows.

- Target: `Exited` (1 = churned). 2,037 customers (20.4%) churned, so the classes are imbalanced.
- Features (10): CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary.
- RowNumber, CustomerId and Surname were dropped because they only identify a customer.

## Approach
1. **Split:** 80% training (8,000 customers) and 20% test (2,000 customers), stratified so the churn rate is about 20% in both.
2. **Preparation:** numeric columns standardised and Geography and Gender one-hot encoded, inside a scikit-learn pipeline so the same steps run during cross-validation and testing.
3. **Models:** Logistic Regression (balanced class weights), Random Forest (300 trees, balanced class weights) and Gradient Boosting.
4. **Model selection:** 5-fold stratified cross-validation on the training data, choosing by ROC AUC.
5. **Threshold tuning:** the decision threshold was chosen to maximise F1 on cross-validated predictions from the training data only, then applied to the test set.
6. **Final evaluation:** the test set was used once, after the model and threshold were chosen.

## Results

Cross-validation (training data):

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| **Gradient Boosting** | 0.8630 | 0.7718 | 0.4644 | 0.5797 | **0.8640** |
| Random Forest | 0.8505 | 0.6492 | 0.5785 | 0.6116 | 0.8552 |
| Logistic Regression | 0.7078 | 0.3798 | 0.6859 | 0.4887 | 0.7662 |

Test set (precision, recall and F1 are for the churn class):

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| **Gradient Boosting** | 0.8690 | 0.7821 | 0.4939 | 0.6054 | **0.8702** |
| Random Forest | 0.8525 | 0.6556 | 0.5799 | 0.6154 | 0.8584 |
| Logistic Regression | 0.7135 | 0.3872 | 0.7002 | 0.4987 | 0.7772 |

Effect of the decision threshold on Gradient Boosting (test set):

| Threshold | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|
| Default (0.50) | 0.7821 | 0.4939 | 0.6054 | 0.8690 |
| Tuned (0.29) | 0.6177 | 0.6511 | 0.6340 | 0.8470 |

Most important features (drop in ROC AUC when shuffled): Age 0.124, NumOfProducts 0.115, IsActiveMember 0.034, Balance 0.027, Geography 0.017.

## Observations
- Gradient Boosting separated churners from stayers best (ROC AUC 0.870). Logistic Regression was clearly weaker (0.777).
- At the default threshold Gradient Boosting is precise but misses about half of the churners. Lowering the threshold to 0.29 raises recall from 0.49 to 0.65 and F1 from 0.605 to 0.634, in exchange for lower precision and accuracy. Whether that is worthwhile depends on the cost of losing a customer compared with the cost of contacting one who would have stayed.
- Age and the number of products held are by far the most important inputs.

## Limitations and next steps
- Hyperparameters were not tuned. Tuning, extra features such as balance relative to salary, and gradient boosting libraries such as XGBoost or LightGBM could improve the results.
- The threshold was chosen to maximise F1. A real deployment would choose it from the actual costs of each type of error.
- The data comes from one dataset and one time period, so the results may not carry over to other banks or markets.

## How to run
Open `CODSOFT_Task3_Customer_Churn_Prediction.ipynb` in Google Colab, run the cells in order and upload `Churn_Modelling.csv` when prompted.

## Tools
Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn.
