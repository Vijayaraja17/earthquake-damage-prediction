## 🚀 Live Application

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://earthquake-damage-prediction-vijay.streamlit.app/)

Explore the interactive Earthquake Damage Prediction
application powered by Ordinal Gradient Boosting.

[Launch Prediction Website](https://earthquake-damage-prediction-vijay.streamlit.app/)

# Earthquake Damage Prediction Using Machine Learning

## Project Overview

This Data Science capstone project aims to predict building damage severity using machine learning techniques based on structural and geographical characteristics of buildings affected by the 2015 Gorkha earthquake in Nepal.

## Business Objective

- Predict building damage severity.
- Identify factors associated with structural damage.
- Compare multiple machine learning models.
- Evaluate model generalization across geographical regions.

## Dataset

- Source: DrivenData – Richter's Predictor
- Total records: 260,601 buildings
- Target variable: damage_grade
- Damage Grade 1: Low damage
- Damage Grade 2: Medium damage
- Damage Grade 3: Severe damage

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Jupyter Notebook

## Project Methodology

1. Data understanding
2. Data preprocessing
3. Exploratory data analysis
4. Feature engineering
5. Model development
6. Model evaluation and comparison
7. Geographic validation
8. Conclusion and recommendations

## Machine Learning Models

- Majority-class baseline
- Logistic Regression
- Multiclass Gradient Boosting
- Ordinal Gradient Boosting

## Model Performance

| Evaluation | Result |
|---|---:|
| Selected model | Ordinal Gradient Boosting |
| Random holdout micro-F1 | 75.05% |
| Unseen regions micro-F1 | 41.43% |
| Severe damage recall in unseen regions | 9.86% |

## Conclusion

Ordinal Gradient Boosting demonstrated promising performance on the random holdout dataset. However, performance declined significantly in unseen geographical regions.

Further validation and model improvement are required before real-world deployment. This project is an educational demonstration of building damage classification, not earthquake forecasting.

## How to Run

1. Clone or download this repository.
2. Install the required Python libraries.
3. Place the training datasets alongside the notebook.
4. Open the Jupyter Notebook.
5. Execute all cells.

## Dataset Source

[DrivenData – Richter's Predictor](https://www.drivendata.org/competitions/57/nepal-earthquake/)

## Author

**Vijayaraja S**

Aspiring Data Scientist | Machine Learning | Data Analytics

Data Science course completed at DataMites.

[LinkedIn](https://www.linkedin.com/in/vijayaraja-s-571221130) | [GitHub](https://github.com/Vijayaraja17)


## Streamlit Web Application

An interactive machine learning application for predicting
building damage severity using Ordinal Gradient Boosting.

### Application Features

- Interactive building characteristics input
- Damage severity classification
- Prediction probability visualization
- Batch CSV prediction
- Model performance dashboard
- Downloadable prediction results

### Run the Application Locally

```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

### Deployment Status

Streamlit Community Cloud deployment pending.

### Disclaimer

This application is intended for educational and
demonstration purposes only.

