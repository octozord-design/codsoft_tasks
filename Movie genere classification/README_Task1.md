# Task 1: Movie Genre Classification

Part of the CodSoft Machine Learning internship (`codsoft_tasks`).

## Objective
Predict the genre of a movie from its plot description using TF-IDF features and compare three classical classifiers.

## Dataset
Genre Classification Dataset (IMDb) from Kaggle.

- Training set: 54,214 movies, 27 genres
- Test set: 54,200 movies (true genres taken from `test_data_solution.txt`)
- The classes are heavily imbalanced: drama is 25.1% of the data, followed by documentary and comedy, while genres such as war, news and game-show have only a few hundred examples.
- The median plot description is 79 words long.

## Approach
1. **Cleaning:** lower-casing and removing non-letter characters.
2. **Features:** TF-IDF with unigrams and bigrams, English stop words removed, `min_df=3`, `max_df=0.8`, at most 60,000 features, sublinear term frequency.
3. **Models:** Multinomial Naive Bayes (alpha 0.1), Logistic Regression (balanced class weights) and Linear SVM (balanced class weights, C=0.5).
4. **Validation:** 10% of the training data (5,422 movies) was held out, stratified by genre, to compare the models.
5. **Final test:** the best model was evaluated once on the official test set. The test set was not used for training or model selection.
6. **Metrics:** accuracy, macro F1 (the main metric, because it gives every genre equal weight) and weighted F1.

## Results

Validation set:

| Model | Accuracy | Macro F1 | Weighted F1 | Train time (s) |
|---|---|---|---|---|
| **Linear SVM** | 0.5620 | **0.3752** | 0.5650 | 26.8 |
| Logistic Regression | 0.5065 | 0.3720 | 0.5239 | 65.0 |
| Naive Bayes | 0.5505 | 0.2127 | 0.4866 | 18.3 |

Official test set, Linear SVM: **accuracy 0.5636, macro F1 0.3822, weighted F1 0.5684**.

Always predicting the most common genre (drama) would give about 25% accuracy, so the model is more than twice as accurate as that baseline.

## Observations
- **Best-predicted genres (test F1):** western 0.80, documentary 0.76, game-show 0.69, horror 0.61, drama 0.61. These have distinctive vocabulary. The model's top words for horror include "vampire", "zombies" and "terror", and for western "sheriff", "outlaw" and "cowboy".
- **Hardest genres (test F1):** biography 0.05, history 0.06, mystery 0.10, fantasy 0.16. Their plot descriptions overlap strongly with drama and documentaries, so they are easily confused with them.
- Naive Bayes reached similar accuracy to the SVM but a much lower macro F1, because it favours the large genres and rarely predicts the small ones. This is why macro F1 was used to choose the model.

## Limitations and next steps
- Each movie has a single genre label, although real movies often belong to several genres, which limits the achievable accuracy.
- Possible improvements: hyperparameter tuning, character n-grams, word embeddings and fine-tuning a pretrained transformer model.

## How to run
Open `CODSOFT_Task1_Movie_Genre_Classification.ipynb` in Google Colab, run the cells in order and upload `train_data.txt` and `test_data_solution.txt` (from the Kaggle dataset) when prompted.

## Tools
Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn.
