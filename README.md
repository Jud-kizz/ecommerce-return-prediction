# E-Commerce Return Prediction

A machine learning application that estimates the likelihood of an e-commerce order being returned. The project takes an existing transaction-analysis workflow into predictive modelling and deployment: data preparation, model comparison, an interactive Streamlit app, and persistent prediction storage in Neon PostgreSQL.

<p align="center">
  <a href="https://judkizz-ecommerce-return-prediction.streamlit.app/"><strong>▶ Launch the live application</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/Jud-kizz/ecommerce-return-prediction">View source code</a>
</p>

## Project at a glance

| Item | Details |
|---|---|
| Problem | Estimate the likelihood that an order will be returned |
| Data | 1,983,943 cleaned transaction records |
| Target | `Returned` (1) or `Completed` (0) |
| Models compared | Logistic Regression and Random Forest |
| Selected model | Random Forest |
| Evaluation approach | Chronological train-test split |
| Application | Streamlit |
| Prediction storage | Neon PostgreSQL |
| Status | Deployed; prediction submission and persistent history tested |

## Application screenshots

The screenshots below show the deployed Streamlit interface and its main features. The prediction history and analytics shown are example records created while testing the application; they are not model test-set results or confirmed customer return outcomes.

### Order prediction interface

![E-Commerce Return Prediction dashboard and order input form](screenshots/Screenshot%202026-12-17%20124304.png)

### Prediction analytics

![Prediction analytics showing outcome counts, probability distribution and payment-method breakdown](screenshots/Screenshot%202026-12-17%20124444.png)

### Saved prediction history

![Recorded prediction history with order inputs, estimated return probabilities and CSV export](screenshots/Screenshot%202026-12-17%20124512.png)

## Model evaluation and system architecture

These visuals summarise the Random Forest's performance on the chronological test set and show the main components of the deployed application.

### Confusion matrix

![Random Forest confusion matrix](screenshots/confusion_matrix.png)

The confusion matrix shows how the Random Forest classified completed and returned orders on the test set. It highlights both correctly identified returns and the substantial number of false positives.

### ROC curve

![Random Forest ROC curve](screenshots/roc_curve.png)

The ROC curve evaluates the model's ability to distinguish returned from completed orders across classification thresholds. The test-set ROC-AUC was approximately 0.6519.

### System architecture

![E-commerce return prediction architecture](screenshots/project_architecture.png)

The architecture diagram illustrates the model-development workflow and how the deployed Streamlit application uses the saved model and Neon PostgreSQL for prediction-history storage.

## Why this project?

Product returns can create additional logistics work, affect inventory planning, reduce margins and increase customer-support workload. This project investigates whether information available about an order can help identify orders with a higher likelihood of being returned.

The goal is to provide an exploratory decision-support signal—not to automatically reject orders or make decisions about customers.

## What the application does

The deployed application allows a user to:

- Enter order and product characteristics through an interactive form.
- Generate a return probability and predicted outcome using the saved Random Forest model.
- View previously submitted predictions.
- Review prediction summaries and distributions.
- Export prediction records as a CSV file.
- Save prediction inputs and results to a hosted PostgreSQL database.

Prediction history is stored in Neon PostgreSQL, so saved records remain available after the application is refreshed.

**Live demo:** [judkizz-ecommerce-return-prediction.streamlit.app](https://judkizz-ecommerce-return-prediction.streamlit.app/)

## Data and preparation

The modelling data was extracted from a PostgreSQL e-commerce database. After excluding invalid-quantity records and duplicate order IDs, the prepared dataset contained **1,983,943 records**.

The target was derived from `order_status`:

- `Returned` — positive class (1)
- `Completed` — negative class (0)

The modelling fields included:

- Quantity, discount percentage, unit price and product weight
- Payment method and currency
- Product category and supplier tier
- Customer region and acquisition channel

Preparation work included filtering the relevant order statuses, removing invalid quantities, removing duplicate order IDs, handling missing categorical values, and reviewing candidate features for potential data leakage. Records were kept in chronological order for model evaluation.

The transaction-level dataset is not included in this public repository.

## Exploratory findings

The exploratory analysis found differences in historical return rates across several order characteristics. For example, Pay on Delivery had a higher observed return rate than the other payment methods; Fashion and Electronics had higher rates than several other product categories; and orders with discounts above 20% showed a higher observed rate.

These findings are **associations in this dataset, not evidence of causation**. Feature investigation also considered whether a field would have been available at the time an order was placed. Variables with uncertain timing or potential future information were excluded from the modelling features.

## Model development and evaluation

Two classifiers were trained and compared:

- **Logistic Regression:** baseline model using numerical feature scaling, categorical encoding and class weighting.
- **Random Forest:** tree-based model using categorical encoding, class weighting, controlled tree depth and minimum leaf size.

A chronological train-test split was used so that later transactions formed the test set. This is more representative of predicting future orders than randomly mixing earlier and later records.

### Test-set results

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 63.66% | **65.21%** |
| Precision — Returned | 25% | **26%** |
| Recall — Returned | **55%** | 54% |
| F1-score — Returned | 0.35 | 0.35 |
| ROC-AUC | 0.6511 | **0.6519** |

The Random Forest was selected for the application because it achieved slightly higher accuracy and ROC-AUC on the chronological test set.

**Interpreting the result:** performance is moderate. Returned-order precision of approximately 26% means that many orders flagged by the model would not actually be returned. Recall of approximately 54% means the model identifies just over half of the returned orders in the test set. The probability should therefore be treated as a signal for further review, not a definitive decision.

### Feature importance

The Random Forest's feature-importance analysis ranked payment method and product category as the strongest contributors, followed by supplier tier and discount percentage. Feature importance describes how the fitted model uses the input variables; it does not show that a variable causes returns.

## Architecture

The application follows this flow:

1. A user enters order characteristics in the Streamlit interface.
2. The saved Random Forest pipeline transforms the inputs and generates a prediction.
3. The application displays the predicted outcome and return probability.
4. The input values and prediction are written to the `prediction_history_detailed` table in Neon PostgreSQL.
5. The application reads saved records to display prediction history and summary information.

The database connection is managed through SQLAlchemy and Psycopg 3. The hosted database URL is supplied through Streamlit secrets rather than being hard-coded in the source code.

## Technology stack

| Tool | Use |
|---|---|
| Python | Data preparation and model development |
| Pandas, NumPy | Data manipulation |
| Scikit-learn | Pipelines, classification and evaluation |
| Matplotlib, Seaborn | Exploratory analysis and visualisation |
| PostgreSQL / Neon | Relational data and hosted prediction history |
| SQLAlchemy / Psycopg 3 | Database connectivity |
| Streamlit | Interactive web application |
| Git / GitHub | Version control and source code |
| PyCharm | Development environment |

## Repository structure

```text
ecommerce-return-prediction/
├── models/
│   ├── logistic_regression_model.pkl
│   └── random_forest_model.pkl
├── screenshots/
│   ├── confusion_matrix.png
│   ├── project_architecture.png
│   ├── roc_curve.png
│   └── application screenshots
├── app.py
├── backup_prediction_storage.py
├── database.py
├── db_connection.py
├── prediction_storage.py
├── predict_new_order.py
├── prepare_dataset.py
├── prepare_model_data.py
├── split_model_data.py
├── train_logistic_regression.py
├── train_random_forest.py
├── analyze_feature_importance.py
├── compare_model_thresholds.py
├── test_feature_ablation.py
└── requirements.txt
```

Local data files, generated outputs, virtual environments and Streamlit secrets are excluded from version control.

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/Jud-kizz/ecommerce-return-prediction.git
cd ecommerce-return-prediction
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\\Scripts\\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure the database connection

Create a local `.streamlit/secrets.toml` file and add your PostgreSQL connection URL:

```toml
DATABASE_URL = "your-postgresql-connection-url"
```

The connection URL should point to a PostgreSQL database with the `public.prediction_history_detailed` table expected by `prediction_storage.py`. For a hosted Neon database, use its pooled connection string and keep it private.

**Do not commit `.streamlit/secrets.toml`, database passwords, or other credentials.** The repository's `.gitignore` excludes the local secrets file.

### 5. Start the app

```bash
python -m streamlit run app.py
```

## Limitations and next steps

- The model's predictive performance is moderate and would need improvement before operational use.
- Some customer and product attributes came from current database dimensions; their historical availability at the exact order time could not be fully established.
- The model has not been validated in a live production traffic experiment.
- The evaluation reflects the available historical dataset and split; performance may change as customer behaviour and operations change.

Potential next steps include validation on a later holdout period, probability calibration, threshold selection based on business costs, and monitoring predictions against actual return outcomes as those outcomes become available.

## What I learned

This project gave me practical experience in preparing a large transaction dataset, checking data quality and potential leakage, using a time-based evaluation split, comparing classification models, interpreting imbalanced-class metrics, and deploying a machine learning application connected to a hosted PostgreSQL database.

---

**Author:** Judah Anuulopo  
**GitHub:** [Jud-kizz](https://github.com/Jud-kizz)
