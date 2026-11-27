from churn.data import FEATURES, TARGET, generate, validate


def test_generator_is_deterministic_and_valid():
    a, b = generate(500, seed=1), generate(500, seed=1)
    assert a.equals(b)
    report = validate(a)
    assert report.passed, report.errors
    assert 0.05 < a[TARGET].mean() < 0.6


def test_drift_shifts_distribution():
    base, drifted = generate(3000, seed=3), generate(3000, seed=3, drift=1.0)
    assert drifted["support_tickets_90d"].mean() > base["support_tickets_90d"].mean() + 1
    assert drifted["logins_30d"].mean() < base["logins_30d"].mean() - 10


def test_validation_catches_bad_data():
    df = generate(200, seed=2)
    df.loc[0, "tenure_months"] = -5
    df.loc[1, "contract_type"] = "lifetime"
    df.loc[2:20, "nps_score"] = None
    errors = validate(df).errors
    assert any("tenure_months" in e for e in errors)
    assert any("unexpected categories" in e for e in errors)
    assert any("nulls" in e for e in errors)


def test_validation_reports_missing_columns():
    report = validate(generate(50)[FEATURES[:3]])
    assert not report.passed and "missing columns" in report.errors[0]
