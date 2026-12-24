# Stroke-Risk-Prediction

A FastAPI service that estimates stroke risk from ten health and demographic inputs. It reorders the incoming fields to the scaler's stored feature order, scales them, and runs a logistic regression classifier. The response carries a status label, a confidence percentage and a numeric code.

This is a portfolio project. It returns a statistical estimate from a trained model, not medical advice.

## Input fields

| Field | Type | Meaning |
| --- | --- | --- |
| `age` | float | Age in years |
| `hypertension` | int | Hypertension, integer-coded |
| `heart_disease` | int | Heart disease, integer-coded |
| `avg_glucose_level` | float | Average glucose level |
| `bmi` | float | Body mass index, supplied by the caller |
| `gender` | int | Gender, integer-coded |
| `ever_married` | int | Ever married, integer-coded |
| `work_type` | int | Work type, integer-coded |
| `Residence_type` | int | Residence type, integer-coded |
| `smoking_status` | int | Smoking status, integer-coded |

The coding of the categorical fields comes from the data the model was trained on. That data is not part of this repository, so the exact code values are not documented here. Send the same values the training data used.

## How a request is processed

1. The request body becomes a one-row pandas DataFrame.
2. The columns are reordered to the scaler's stored feature order. With the bundled scaler that order is `gender, age, hypertension, heart_disease, ever_married, work_type, Residence_type, avg_glucose_level, bmi, smoking_status`, so the order you send the fields in does not matter. If a scaler does not record a feature order, the code falls back to a hard-coded list instead.
3. The row is scaled and passed to the model.
4. `prediction` is the model's class (0 or 1) and `prob` is its probability for both classes.

The response is:

- `status`: `"Stroke Risk Detected"` when the predicted class is 1, otherwise `"No Stroke Risk"`
- `confidence`: `prob[prediction] * 100`, formatted to two decimals. This is the probability of the class the model picked, not the probability of a stroke. A confident `"No Stroke Risk"` and a confident `"Stroke Risk Detected"` both show a high number.
- `code`: the predicted class as an integer, `0` or `1`

## Model and scaler

- `stroke_model.pkl`: a scikit-learn `LogisticRegression`, loaded with `joblib`.
- `scaler.pkl`: a scikit-learn `StandardScaler` fitted on the ten features, loaded with `joblib`.

Both files are opened by relative path, so start the app from the repository root.

## Error handling

The endpoint wraps its work in a `try`/`except` and returns `{"error": "Detailed Error: <exception text>"}` when anything fails. That is a demo-level handler: it sends the raw exception text back to the caller, and it reports a failure as a normal HTTP 200 response. Replace it before running this anywhere real, by logging the exception and returning a proper error status.

## API

### `POST /predict`

Request body:

```json
{
  "age": 55.0,
  "hypertension": 1,
  "heart_disease": 0,
  "avg_glucose_level": 110.5,
  "bmi": 29.1,
  "gender": 1,
  "ever_married": 1,
  "work_type": 2,
  "Residence_type": 1,
  "smoking_status": 1
}
```

Response for that body, produced by this code with the bundled model files:

```json
{
  "status": "Stroke Risk Detected",
  "confidence": "54.97%",
  "code": 1
}
```

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Then open http://127.0.0.1:8000/docs for the interactive docs. The app uses `data.dict()`, which is the pydantic v1 style call; it still works under pydantic v2 but logs a deprecation warning.

The bundled pickles loaded without errors with scikit-learn 1.7 when this was published.

## What is not in this repository

The training code, the dataset and the evaluation are not included. No accuracy figure or other metric is reported here, because none belongs to this repository.
