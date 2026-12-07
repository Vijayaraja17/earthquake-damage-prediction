# earthquake-damage-prediction
This capstone estimates building damage grades from construction and location features for 260,601 buildings surveyed after Nepal’s 2015 Gorkha earthquake. It compares a majority-class baseline, logistic regression, multiclass gradient boosting, and ordinal gradient boosting.

Ordinal gradient boosting scored 75.05% micro-F1 on a random holdout. On seven unseen regions, it scored 41.43% micro-F1 and identified 9.86% of the most severely damaged buildings. This is a capstone demo, not a tool for field decisions or earthquake forecasting.

1. Download `train_values.csv` and `train_labels.csv` from [DrivenData](https://www.drivendata.org/competitions/57/nepal-earthquake/) and put them beside the notebook.
2. Install pandas, NumPy, Matplotlib, and scikit-learn. The report used Python 3.13, pandas 2.2.3, and scikit-learn 1.8.0.
3. Open the notebook in Jupyter and run all cells.
