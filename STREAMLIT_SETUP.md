# Earthquake Damage Prediction — Streamlit demo
Copy app.py, model.py, train_model.py and requirements.txt into the repository root. Keep both CSV files in data/. Use Python 3.11–3.13.

```bash
python -m pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```
Training recreates the selected notebook pipeline on its original 80% development split, not the exact previously fitted object. It may take several minutes. The original model object was not supplied. Only load model artifacts you created or trust.

For Streamlit Community Cloud, commit the four source files and the generated damage_model.joblib (if within hosting limits and permitted by dataset terms). Select the repository, main branch, app.py and Python 3.12. The app does not need training CSVs at inference time. If the artifact exceeds hosting limits, use a supported artifact hosting method or run locally. Do not publish dataset-derived examples or artifacts unless permitted by dataset terms.

The model expects original anonymized Nepal dataset features and geographic IDs. It is not appropriate for real-world safety decisions. Dashboard metrics are copied from the supplied notebook, not independently reproduced.
