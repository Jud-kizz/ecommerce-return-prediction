# E-Commerce Return Prediction

A machine learning project that analyzes historical e-commerce transactions, predicts the likelihood of an order being returned, and stores prediction results for monitoring through an interactive Streamlit application.

**Repository:** [GitHub – E-Commerce Return Prediction](https://github.com/Jud-kizz/ecommerce-return-prediction)

## 1. Project Overview

When a product is returned, it creates operational challenges for e-commerce businesses and can end up increasing logistics costs, affecting inventory planning, reducing profit margins, and creating additional work for customer support teams.

This project explores how historical order data can be used to identify patterns associated with product returns and build a classification model that estimates the probability of an order being returned.

The project also extends an existing SQL and Power BI e-commerce analysis into predictive analytics, connecting data preparation, machine learning, and an interactive prediction application.

## 2. Project Objectives

- Analyze historical order and product information to understand return patterns.
- Prepare and validate data for machine learning.
- Identify features associated with returned orders.
- Train and compare Logistic Regression and Random Forest classification models.
- Evaluate model performance using classification metrics.
- Build an interactive application for entering new order information and generating predictions.
- Store prediction results in PostgreSQL for subsequent monitoring and analysis.

## 3. Technology Stack

| Technology           | Application                            |
| -------------------- | -------------------------------------- |
| Python               | Data preparation and machine learning  |
| Pandas & NumPy       | Data manipulation                      |
| Scikit-learn         | Model development and evaluation       |
| Matplotlib & Seaborn | Data visualisation                     |
| PostgreSQL           | Historical data and prediction storage |
| SQLAlchemy           | Database connectivity                  |
| Streamlit            | Interactive prediction application     |
| Git & GitHub         | Version control and project management |
| PyCharm              | Development environment                |

## 4. Dataset and Data Preparation

The modelling dataset was extracted from a PostgreSQL e-commerce database containing approximately two million order records.

The modelling dataset contains 1,983,943 records after excluding invalid-quantity records and duplicate order IDs.

The target variable is `order_status`:

- `Returned` — positive class (1)
- `Completed` — negative class (0)

The dataset includes information such as:

- Order quantity and discount percentage
- Payment method and currency
- Customer region
- Product category
- Supplier tier
- Acquisition channel
- Product unit price and weight

Data preparation involved:

- Filtering the relevant order statuses.
- Removing invalid quantity records.
- Removing duplicate order IDs.
- Handling missing categorical values.
- Reviewing feature relationships and potential data leakage.
- Preparing numerical and categorical features for modelling.

The dataset was sorted chronologically to preserve the time sequence during model evaluation.

**Data privacy:** The underlying transaction-level datasets are not included in this public repository.

## 5. Exploratory Analysis and Feature Investigation

The exploratory analysis examined differences in return rates across payment methods, product categories, supplier tiers, customer regions, and discount levels.

Some observed patterns included:

- Pay on Delivery had a higher historical return rate than the other payment methods.
- Fashion and Electronics recorded higher return rates than several other product categories.
- Orders with discounts above 20% showed higher return rates in the historical data.
- Cross-border suppliers recorded a higher return rate than the other supplier tiers.

These are observed associations, not proof that any individual factor causes an order to be returned.

Feature investigation also considered whether information would genuinely be available when a new order is placed. Variables with uncertain historical timing or potential future information were excluded from the modelling features.

## 6. Model Development

Two classification algorithms were trained and evaluated.

**Logistic Regression**

Used as a baseline classification model, with numerical feature scaling, categorical encoding, and class weighting.

**Random Forest**

Used to capture potentially non-linear relationships between order characteristics and return outcomes. The model used categorical encoding, class weighting, and controlled tree depth and minimum leaf size.

A chronological train-test split was used rather than a random split. This helps evaluate performance on later transactions.

## 7. Model Evaluation

The Random Forest model achieved slightly better overall results than Logistic Regression on the chronological test set.

| Evaluation metric    | Logistic Regression | Random Forest |
| -------------------- | ------------------: | ------------: |
| Accuracy             |              63.66% |        65.21% |
| Precision (Returned) |                 25% |           26% |
| Recall (Returned)    |                 55% |           54% |
| F1-score (Returned)  |                0.35 |          0.35 |
| ROC-AUC              |              0.6511 |        0.6519 |

The Random Forest was selected for the interactive application.

The results show that the model identifies some useful patterns, but its predictive performance remains moderate. In particular, the relatively low precision means that many orders flagged as likely returns may not actually be returned.

The model should therefore be treated as an exploratory decision-support tool rather than an automated basis for rejecting orders or taking action against customers.

## 8. Feature Importance

Feature importance analysis highlighted payment method and product category as major contributors to the Random Forest model's predictions.

Other features included:

- Supplier tier
- Discount percentage
- Currency
- Customer region
- Unit price
- Product weight
- Acquisition channel
- Quantity

Feature importance describes how the trained model uses variables. It does not establish causation or prove that changing a feature will change return behavior.

## 9. Interactive Prediction Application

The project includes a Streamlit application that allows users to enter new order characteristics and obtain a return prediction.

Application capabilities include:

- Entering order details through an interactive form.
- Estimating the probability of an order being returned.
- Displaying the predicted outcome.
- Viewing prediction history.
- Reviewing prediction distributions and summary statistics.
- Exporting prediction records as CSV.
- Storing prediction results in PostgreSQL.

The application uses the saved Random Forest model to score new inputs without retraining the model for every prediction.

**Current implementation:** The application runs locally and connects to a local PostgreSQL database. A publicly hosted version requires deployment configuration and an accessible hosted database.

## 10. Project Structure

```text
Ecommerce_Prediction/
│
├── models/
│   ├── logistic_regression_model.pkl
│   └── random_forest_model.pkl
│
├── .streamlit/
│   └── secrets.toml        # Local credentials; not committed
│
├── app.py
├── database.py
├── db_connection.py
├── prediction_storage.py
├── predict_new_order.py
│
├── prepare_dataset.py
├── prepare_model_data.py
├── split_model_data.py
│
├── train_logistic_regression.py
├── train_random_forest.py
├── analyze_feature_importance.py
├── compare_model_thresholds.py
├── test_feature_ablation.py
│
├── requirements.txt
└── README.md
```

## 11. Running the Application Locally

### Prerequisites

- Python 3.10 or a compatible version.
- PostgreSQL.
- Git.

### Clone the repository

```bash
git clone https://github.com/Jud-kizz/ecommerce-return-prediction.git
cd ecommerce-return-prediction
```

### Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Configure PostgreSQL credentials

Create a `.streamlit/secrets.toml` file locally:

```toml
[postgres]
host = "localhost"
port = 5433
database = "YOUR_DATABASE_NAME"
username = "YOUR_POSTGRES_USERNAME"
password = "YOUR_POSTGRES_PASSWORD"
```

Do not upload this file or share database credentials publicly.

Create the `prediction_history` table in your PostgreSQL database using the SQL schema provided in the project setup.

### Start the application

```bash
python -m streamlit run app.py
```

Streamlit will provide a local address where the application can be opened in a browser.

## 12. Limitations and Future Improvements

The project has some important limitations:

- The model's predictive performance is moderate and requires further improvement.
- Some customer and product attributes were obtained from current database dimensions; their historical availability at order time could not be fully established.
- The model has not yet been validated through a live production traffic experiment.
- The current Streamlit and PostgreSQL implementation runs locally.

Potential improvements include:

- Further feature engineering and model optimization.
- Validation on a separate later time period.
- Probability calibration and business-focused threshold selection.
- Monitoring prediction quality as new actual outcomes become available.
- Deploying the Streamlit application with a hosted PostgreSQL database.
- Integrating a live order-scoring API into an e-commerce checkout workflow.

## 13. Key Learning Outcomes

This project provided practical experience in:

- Extracting and preparing large datasets using SQL and Python.
- Investigating data quality and feature leakage.
- Applying chronological train-test splitting.
- Building and comparing classification models.
- Interpreting precision, recall, F1-score, and ROC-AUC.
- Investigating feature importance and model behavior.
- Connecting a machine learning application to PostgreSQL.
- Building an interactive application with Streamlit.
- Managing and publishing a Python project with Git and GitHub.

---

**Author:** Judah Anuulopo
**GitHub:** [Jud-kizz](https://github.com/Jud-kizz)
