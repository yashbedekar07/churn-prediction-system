# Customer Churn Prediction System

Predicts whether a telecom customer will leave, shows the risk level, and explains the top 5 reasons in plain language. It includes a trained XGBoost model, a REST API, and a Streamlit page with CSV scoring.

**[Open the live app](https://yashbedekar07-churn-prediction-system-frontendapp-cb4pmu.streamlit.app/)** (demo only: do not enter real customer data)

## Screenshots

**One customer:** enter the details to get the churn probability, the risk level, and the top 5 reasons.

![Form for one customer with a 69.8% churn probability, a High risk label, and a bar chart of the top 5 reasons](docs/screenshots/single-customer.png)

**Many customers:** upload a CSV to score everyone at once, highest risk first. This example uses 200 rows from the included dataset.

![CSV upload with 200 customers scored: 46 high, 39 medium, and 115 low risk, above a table sorted by churn probability](docs/screenshots/csv-scoring.png)

## Results

Measured once on a test set of 1,409 customers that was not used for training, tuning, or choosing the cutoff. Full numbers are in [models/metrics.json](models/metrics.json).

| Test metric | At the chosen cutoff (0.2477) | At the usual 0.5 cutoff |
|---|---|---|
| ROC-AUC | **0.842** | 0.842 |
| Recall (churners caught) | **81.6%** | 53.2% |
| Precision (flagged customers who really leave) | 49.5% | 64.2% |
| F1 | 0.616 | 0.582 |
| Accuracy | 73.0% | 79.7% |

Confusion matrix at the chosen cutoff:

| | Predicted to stay | Predicted to leave |
|---|---|---|
| **Stayed** | 724 | 311 |
| **Left** | 69 | 305 |

### The cutoff trade-off

The cutoff is the highest value that still catches at least 80% of churners on the validation set. A lower cutoff catches more churners but flags more customers who would have stayed. At the chosen cutoff, about half of the flagged customers would have stayed. That suits a cheap retention offer; for an expensive one, use a higher cutoff.

Accuracy falls at this cutoff, and that is expected: always predicting "stays" would score 73.5% while catching nobody.

| Validation cutoff | Recall | Precision |
|---|---|---|
| 0.2 | 85.3% | 46.7% |
| **0.2477 (chosen)** | **80.2%** | **49.8%** |
| 0.3 | 76.2% | 52.6% |
| 0.4 | 66.6% | 59.7% |
| 0.5 | 52.9% | 67.6% |

### Model comparison

Mean ROC-AUC from 5-fold cross-validation on the training set:

| Model | ROC-AUC | Standard deviation |
|---|---|---|
| XGBoost (tuned) | 0.849 | 0.013 |
| Logistic Regression | 0.848 | 0.013 |
| Random Forest | 0.843 | 0.011 |
| XGBoost (default) | 0.821 | 0.008 |

Tuned XGBoost and Logistic Regression are effectively tied. Logistic Regression would be a reasonable, simpler choice for this dataset.

## Architecture

```
data/telco_churn.csv
        |
   ml/train.py  ------->  models/churn_model.joblib, metrics.json
        |                              |
 ml/preprocess.py  <---- shared ----> ml/predict.py + ml/explain.py
                                       |             |
                              api/main.py       frontend/app.py
                                       |             |
                                 api/database.py (SQLite)
```

| Path | Purpose |
|---|---|
| `ml/preprocess.py` | Cleaning and features, shared by training and prediction |
| `ml/train.py` | Model comparison, tuning, calibration, cutoff, evaluation |
| `ml/predict.py` | Loads the model and scores customers |
| `ml/explain.py` | Top 5 reasons from SHAP |
| `ml/schema.py` | Input rules shared by the API, form, and CSV upload |
| `ml/batch.py` | CSV validation and scoring |
| `api/` | FastAPI service and prediction history |
| `frontend/app.py` | Streamlit page; loads the model directly and does not need the API |
| `tests/` | pytest suite |

### How training works

1. Split the data 60/20/20 into train, validation, and test sets, keeping the churn rate equal.
2. Build 5 cross-validation folds. Preprocessing and SMOTE are fitted only on each fold's training part.
3. Compare the models, then tune XGBoost with 50 Optuna trials to maximise ROC-AUC.
4. Calibrate probabilities on out-of-fold predictions. SMOTE inflates raw probabilities, and calibration corrects that (test Brier score 0.147 before, 0.138 after; lower is better).
5. Choose the cutoff on the validation set, then evaluate once on the test set.

**Risk levels:** Low is below the cutoff, Medium is from the cutoff to 50%, and High is 50% or more. Medium and High customers are flagged as likely to leave.

## Setup

Requires Python 3.12. The trained model is included, so you can skip training.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

| Task | Command |
|---|---|
| Open the web page (http://localhost:8501) | `streamlit run frontend/app.py` |
| Start the API (http://localhost:8000/docs) | `uvicorn api.main:app --reload` |
| Run the tests | `pytest` |
| Retrain the model | `python -m ml.train` |

Predictions are saved to `churn_predictions.db` in the project folder. Set the `DATABASE_URL` environment variable to use another SQLite file, for example `sqlite:///D:/data/churn.db`.

## API examples

`POST /predict`

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
  "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
  "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
  "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
  "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check", "MonthlyCharges": 85.0, "TotalCharges": 170.0
}'
```

Response (4 more reasons omitted here):

```json
{
  "id": 1,
  "churn_probability": 0.6942021081567675,
  "risk_level": "High",
  "will_churn": true,
  "reasons": [
    {
      "feature": "Contract",
      "description": "Month-to-month contract",
      "effect": "raises",
      "impact": 0.5021,
      "text": "Month-to-month contract raises the churn risk."
    }
  ]
}
```

Contradictory input returns status 422:

```json
{
  "detail": "Invalid request",
  "errors": ["MultipleLines must be 'No phone service' when PhoneService is 'No'"]
}
```

| Endpoint | Returns |
|---|---|
| `GET /predictions/history?limit=20` | Past predictions, newest first (limit 1 to 500) |
| `GET /health` | 200 when the model and database work, otherwise 503 |

## Deploy on Streamlit Community Cloud

> **Do not enter real customer data.** On the free hosting, the history is temporary and shared: every visitor can see it, and it is erased when the app restarts.

1. Push this project to GitHub, including `models/churn_model.joblib`.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and select **Create app**.
3. Choose to deploy from GitHub, then select the repository and branch.
4. Set **Main file path** to `frontend/app.py`.
5. Open **Advanced settings** and choose **Python 3.12**. The saved model needs the pinned package versions.
6. Select **Deploy**. The first build takes a few minutes. No secrets are needed.
7. Make one prediction and check that the reasons and history appear.

The API is not deployed by these steps, and the page does not need it.

## Limitations

- **No access control.** The API and page have no login. Do not expose the API publicly as it is.
- **One historical dataset.** The data covers one telecom company at one point in time. Check performance on your own customers before relying on it.
- **Reasons are not causes.** SHAP shows what moved the model's prediction, not what would change a customer's mind.
- **Personal attributes are used.** Gender and senior citizen status are model inputs. Review fairness and legal requirements before real use.
- **No monitoring.** Nothing detects falling accuracy, and retraining is manual.
- **CSV scoring** covers up to 10,000 customers, does not include reasons, and is not saved to the history.
