from mlflow import MlflowClient

from churn.data import generate
from churn.train import CHAMPION, MODEL_NAME, run

CUSTOMER = {
    "tenure_months": 2, "monthly_charges": 199, "support_tickets_90d": 6, "logins_30d": 3,
    "seats": 4, "price_increase_pct": 15, "nps_score": -40, "contract_type": "month_to_month",
    "plan_tier": "pro", "region": "na", "payment_method": "card",
}
LOYAL = {**CUSTOMER, "tenure_months": 90, "support_tickets_90d": 0, "logins_30d": 80,
         "price_increase_pct": 0, "nps_score": 70, "contract_type": "two_year"}


def test_first_model_becomes_champion(trained):
    assert trained.promoted and trained.metrics["roc_auc"] > 0.7
    assert 0.1 <= trained.threshold <= 0.9
    mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, CHAMPION)
    assert str(mv.version) == trained.version
    assert mv.tags["decision_threshold"] == f"{trained.threshold:.2f}"


def test_every_candidate_is_tracked(trained):
    client = MlflowClient()
    exp = client.get_experiment_by_name("churn-prediction")
    runs = client.search_runs([exp.experiment_id])
    names = {r.data.params["model_type"] for r in runs}
    assert {"logistic_regression", "random_forest", "hist_gradient_boosting"} <= names
    assert all("roc_auc" in r.data.metrics for r in runs)


def test_challenger_without_improvement_is_not_promoted(trained):
    again = run(n_rows=4000, seed=7)  # identical data -> identical AUC, can't beat by margin
    assert not again.promoted
    champion = MlflowClient().get_model_version_by_alias(MODEL_NAME, CHAMPION)
    assert str(champion.version) == trained.version
    assert "does not beat" in again.reason


def test_bad_data_blocks_training(tracking_uri):
    df = generate(500, seed=9)
    df["contract_type"] = "free_forever"
    try:
        run(data=df)
    except ValueError as exc:
        assert "validation failed" in str(exc)
    else:
        raise AssertionError("training should refuse invalid data")


def test_serving_api(trained):
    from fastapi.testclient import TestClient

    from churn.serve import app

    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        info = client.get("/model-info").json()
        assert info["version"] == trained.version

        risky = client.post("/predict", json=CUSTOMER).json()
        safe = client.post("/predict", json=LOYAL).json()
        assert risky["churn_probability"] > safe["churn_probability"]
        assert risky["risk_band"] == "high" and safe["risk_band"] == "low"

        batch = client.post("/predict/batch", json={"customers": [CUSTOMER, LOYAL]}).json()
        assert len(batch) == 2

        assert client.post("/predict", json={**CUSTOMER, "seats": 0}).status_code == 422
        assert client.post("/predict", json={**CUSTOMER, "plan_tier": "gold"}).status_code == 422

        assert client.post("/admin/reload").json()["reloaded"]
        metrics = client.get("/metrics").text
        assert "churn_predictions_total" in metrics and "churn_predict_latency_seconds" in metrics
