# Customer Churn Prediction & Retention Intelligence System

**[Open the Streamlit app](https://pratik-churn-ai-2026.streamlit.app) · [Try an example](#try-an-example) · [Model performance](#model-performance) · [Run locally](#run-locally)**

Which customers should a retention team contact first? This app estimates churn risk from a telecom customer's account, services and billing details. It flags accounts for review and suggests specific follow-up actions.

**Python 3.11** · **Streamlit** · **scikit-learn 1.6.1** · **pandas** · **Joblib** · **Docker**

## Try an example

Open the app and choose **Predict Churn** with the default values. Then try the two additional scenarios below, starting from the defaults each time.

| Scenario | Changes from the default form | Churn probability | Risk |
| --- | --- | ---: | --- |
| Default account | None | 35.78% | Low |
| Long-standing account | Two-year contract, 60 months, $4,200 total charges | 2.38% | Low |
| New fiber account | Fiber optic, 2 months, $95 monthly, $190 total, no tech support or online security | 77.62% | High |

These illustrative predictions came from a local Streamlit test using the saved model and a 0.40 decision threshold. Several inputs change together. The examples cannot tell us whether changing a contract would prevent churn.

## How a prediction becomes a recommendation

1. **Prepare the account.** The form collects 19 fields. The saved preprocessing pipeline transforms them into the features used during training.
2. **Score the account.** Logistic regression estimates churn probability. A score of **40% or higher** receives the high-risk label.
3. **Suggest actions.** Separate business rules use four customer attributes. They can suggest several actions for one account, including a low-risk account.
4. **Record the prediction.** The app appends the timestamp, probability, label and threshold to local history.

<details>
<summary><strong>See the retention rules</strong></summary>

| Customer detail | Suggested follow-up |
| --- | --- |
| Month-to-month contract | Discuss an appropriate long-term contract incentive. |
| Tenure of 12 months or less | Offer onboarding support. |
| No technical support | Offer a support review. |
| No online security | Explain available online security options. |
| No matching rule | Schedule a routine satisfaction check-in. |

The new fiber account triggers all four rules. These suggestions describe possible actions. The project has no measured evidence that a particular offer reduces churn.

[Review the rules](retention.py) · [See the rule tests](test_app.py)

</details>

## Model performance

The project reports the following results on a held-out test set. The first four metrics use the 0.40 classification threshold. ROC-AUC measures ranking performance across thresholds.

| Metric | Reported result | Interpretation |
| --- | ---: | --- |
| Accuracy | 78.21% | Share of all customers classified correctly |
| Precision | 57.70% | Share of flagged customers who churned |
| Recall | 67.11% | Share of actual churners the model flagged |
| F1-score | 62.10% | Harmonic mean of precision and recall |
| ROC-AUC | 0.8427 | Ability to rank churners above non-churners |

**What this means for outreach.** At the reported precision, roughly 58 out of every 100 flagged accounts in a similar sample would be expected to churn. At the reported recall, about 33 out of 100 actual churners would be missed. These percentages use different groups. A team choosing a threshold should weigh contact capacity against the cost of missed churn.

<details>
<summary><strong>Evidence and reproducibility</strong></summary>

The repository includes the [fitted model and preprocessing bundle](customer_churn_model.pkl). The training data, split, training notebook and held-out evaluation script are absent from this version. The table preserves the project's reported results. The example predictions above exercise inference only.

The recommendations follow explicit rules. The current Streamlit implementation does not display SHAP attributions. Feature-level explanations would require separate evidence of how each feature influenced the model score.

</details>

## Prediction monitoring

[Monitoring code](monitoring.py) · [Monitoring tests](test_monitoring.py)

| View | Scope |
| --- | --- |
| Current prediction | Risk label and probability for the submitted account |
| Prediction history | Total submissions, high- and low-risk counts, and mean probability across saved rows |
| Numeric feature deviation | Distance from a reference mean for tenure, monthly charges and total charges |

The numeric check divides the absolute difference from the reference mean by the reference standard deviation. It flags values **above 0.20 standard deviations**. For example, a tenure of 12 months differs from the reference mean of 32.37 months by about 0.83 standard deviations. That triggers an input alert even though the default account has a low churn score.

The **0.20 input alert** and the **0.40 churn cutoff** serve different purposes. A single unusual input cannot establish population drift. Measuring model performance over time also requires actual churn outcomes.

History lives in `prediction_history.csv`. Repeated submissions count as separate predictions. A cloud restart or redeployment can reset local files. Removing the Docker container also removes its local history unless you persist it separately. Use sample data in the shared demo.

## Run locally

Clone the project and enter the repository directory.

```bash
git clone https://github.com/Pratik327654/customer-churn-intelligence.git
cd customer-churn-intelligence
```

### Docker

```bash
docker build -t customer-churn-app .
docker run --rm -p 8501:8501 customer-churn-app
```

Open [localhost:8501](http://localhost:8501). The image needs the Streamlit entry point, both helper modules and the saved model.

<details>
<summary><strong>Run directly with Python or execute the tests</strong></summary>

From the project directory in a Python virtual environment, install the dependencies and start Streamlit.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Run the two test files in the same environment.

```bash
python -m pip install pytest
python -m pytest test_app.py test_monitoring.py -q
```

The [GitHub Actions workflow](.github/workflows/tests.yml) runs the retention tests on pushes and pull requests. Run both files locally to include monitoring checks. The tests cover business rules, risk summaries, invalid probabilities, CSV history and numeric alerts. They do not remeasure model accuracy.

</details>

## Repository guide

| File | Purpose |
| --- | --- |
| [app.py](app.py) | Streamlit form, inference, results and history |
| [customer_churn_model.pkl](customer_churn_model.pkl) | Preprocessor, logistic regression model and classification threshold |
| [retention.py](retention.py) | Rule-based follow-up actions |
| [monitoring.py](monitoring.py) | Input checks, prediction summaries and CSV history |
| [Dockerfile](Dockerfile) · [requirements.txt](requirements.txt) | Container setup and Python dependencies |

## Next steps

- Compare recent batches against a reference distribution to detect population-level shifts.
- Link predictions to observed churn outcomes and track precision and recall over time.
- Evaluate retraining triggers against a held-out baseline before replacing the deployed model.

**Pratik Nichal** · [GitHub](https://github.com/Pratik327654) · [LinkedIn](https://www.linkedin.com/in/pratik-nichal/)
