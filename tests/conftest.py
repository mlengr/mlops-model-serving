import os

import mlflow
import pytest

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


@pytest.fixture(scope="session")
def tracking_uri(tmp_path_factory):
    """Isolated MLflow tracking server (SQLite backend + local artifacts) per test session."""
    root = tmp_path_factory.mktemp("mlflow")
    uri = f"sqlite:///{root}/mlflow.db"
    os.environ["MLFLOW_TRACKING_URI"] = uri
    mlflow.set_tracking_uri(uri)
    cwd = os.getcwd()
    os.chdir(root)  # default artifact location is relative to the working directory
    yield uri
    os.chdir(cwd)


@pytest.fixture(scope="session")
def trained(tracking_uri):
    from churn.train import run

    return run(n_rows=4000, seed=7)
