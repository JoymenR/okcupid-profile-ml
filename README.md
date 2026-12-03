# What can a dating profile predict?

My final project for the Applied Machine Learning module of my B.Tech in Software Engineering (UCAM, BDSE programme), April 2024. I used about **60,000 OkCupid profiles** to test four models on four prediction tasks: zodiac sign, body type, income band and sex.

![Model accuracies for zodiac sign prediction](images/zodiac_model_comparison.png)

## Data

These are the OkCupid profiles published by Albert Kim and Adriana Escobedo-Land for teaching ("OkCupid Data for Introductory Statistics and Data Science Courses", *Journal of Statistics Education*, 2015):
- 59,946 users in the San Francisco area
- age, height, body type, diet, drinks, drugs, smokes, education, job, ethnicity, religion, location, pets and income

The data is available from the [JSE OkCupid repository](https://github.com/rudeboybert/JSE_OkCupid). `profiles.csv` is 131 MB, so it isn't included here. Put it next to the notebook to run it.

## What I did

1. **Exploration.** I plotted the distributions of age, height, income, gender, body type, diet, drinks, drugs and education, then summarised the first observations.
2. **Cleaning.** I filled missing numbers with the median and missing categories with the mode. Then I label-encoded and one-hot encoded the categorical fields.
3. **Four tasks, four models each.** For each task I trained an artificial neural network (scikit-learn MLP), a Decision Tree, a Support Vector Classifier and a Random Forest. I used GridSearchCV where it helped.
4. **Evaluation.** I looked at accuracy, precision, recall, F1, confusion matrices, learning curves and Random Forest feature importances for every task.

## Results (accuracy)

| Task | Neural network | Decision Tree | SVC | Random Forest |
|---|---|---|---|---|
| Zodiac sign (12 classes) | 21.3% | 8.0% | 21.3% | 17.4% |
| Body type | 33.7% | 23.7% | 34.4% | 30.9% |
| Income band | 79.7% | 79.8% | 79.8% | 79.8% |
| Sex | 59.7% | 59.7% | 59.9% | 59.8% |

| Feature importance | Learning curves, income |
|---|---|
| ![Random Forest feature importances](images/feature_importance.png) | ![Learning curves for income prediction](images/learning_curves_income.png) |

## The honest reading, and the main lesson

The income and sex models look decent at 80% and 60%, but every model lands on almost the same number. That number is the share of the most common class:
- most users never stated an income
- about 60% of users are men

The income confusion matrix below shows it: nearly every prediction falls in one class.

![Income confusion matrix](images/income_confusion_matrix.png)

So, on these features, a profile can't really predict income, sex or star sign. The models mostly learned the majority class. Body type is the one task where the models clearly beat that baseline, and the SVC did best.

## What I learned

- **Compare against a majority-class baseline before celebrating a score.** Equal scores across very different models are a warning sign.
- **Class imbalance hides behind accuracy.** Confusion matrices and per-class F1 show what the model really does.
- **Feature importance and learning curves explain a model.** Age, job, height and education carried the most signal. Flat learning curves meant more data wouldn't help these features.
- **Encoding choices matter.** One-hot encoding fields with many categories (education, job, location) creates a wide, sparse table. The SVC and the neural network handled it better than a single Decision Tree.

## Run it

```bash
pip install -r requirements.txt
# put profiles.csv next to the notebook
jupyter notebook okcupid_profile_ml.ipynb
```

The notebook is saved with all its outputs and 27 charts, so you can read it on GitHub as is.

## Tools

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn (MLPClassifier, DecisionTree, SVC, RandomForest, GridSearchCV, learning curves), Jupyter.
