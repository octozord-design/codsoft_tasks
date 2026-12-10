# Task 4: Spam SMS Detection

Part of the CodSoft Machine Learning internship (`codsoft_tasks`).

## Objective
Classify SMS messages as spam or legitimate (ham) using TF-IDF features and compare three classical classifiers.

## Dataset
The SMS spam dataset provided by CodSoft. After removing duplicates it has 5,169 messages. Spam is the minority class (about 13% of messages), so the split is stratified.

- Train: 4,135 messages
- Test: 1,034 messages (903 ham, 131 spam)

## Approach
1. **Cleaning:** lower-casing, replacing URLs and numbers with placeholder tokens, removing punctuation.
2. **Features:** TF-IDF with unigrams and bigrams, English stop words removed, `min_df=2`, sublinear term frequency.
3. **Models:** Multinomial Naive Bayes, Logistic Regression (balanced class weights) and Linear SVM (balanced class weights).
4. **Evaluation:** accuracy, and precision, recall and F1 for the spam class. Accuracy alone is misleading here because ham dominates the data.

## Results (test set)

| Model | Accuracy | Precision (spam) | Recall (spam) | F1 (spam) |
|---|---|---|---|---|
| **Linear SVM** | 0.9826 | 0.9449 | 0.9160 | **0.9302** |
| Logistic Regression | 0.9739 | 0.8562 | 0.9542 | 0.9025 |
| Naive Bayes | 0.9758 | 1.0000 | 0.8092 | 0.8945 |

Linear SVM gave the best balance between precision and recall.

## Observations
- Naive Bayes produced no false positives (no legitimate message was flagged as spam) but missed about 19% of spam.
- Logistic Regression caught the most spam but flagged more legitimate messages as spam, which lowers its precision.
- The choice of model depends on the cost of each error: if wrongly blocking a genuine message is worse, Naive Bayes is the safer choice; if missing spam is worse, Logistic Regression is.

## Limitations and next steps
- Results come from a single stratified train/test split. Cross-validation would give a more reliable estimate, since the test set contains only 131 spam messages.
- Possible improvements: tuning the TF-IDF and model hyperparameters, character n-grams, and word embeddings.

## How to run
Open `CODSOFT_Task4_Spam_SMS_Detection.ipynb` in Google Colab, run the cells in order and upload the dataset file when prompted.

## Tools
Python, pandas, scikit-learn, Matplotlib, Seaborn.
