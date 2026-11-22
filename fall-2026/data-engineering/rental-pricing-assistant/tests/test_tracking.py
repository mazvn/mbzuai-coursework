"""Run records in MLflow, and replaying a disputed answer exactly."""
from rental.step0_setup import io
from rental.step7_tracking import tracking
from rental.step6_serving.predictor import load_server
from rental.step7_tracking.replay import replay
from tests.fixtures_model import trained  # noqa: F401  (a pytest fixture)


def test_training_run_is_recorded(trained):  # noqa: F811
    cfg, summary = trained
    mlflow = tracking._mlflow(cfg)
    run = mlflow.MlflowClient().get_run(summary["mlflow_run_id"])
    assert run.data.params["train.seed"] == str(cfg.train["seed"])
    assert "val.model.log_loss" in run.data.metrics and "val_log_loss" in run.data.metrics
    assert "git_commit" in run.data.tags and "data_sha256.snapshots" in run.data.tags
    artifacts = [a.path for a in mlflow.MlflowClient().list_artifacts(summary["mlflow_run_id"], "model")]
    assert "model/model.safetensors" in artifacts


def test_a_disputed_answer_replays_identically(trained):  # noqa: F811
    cfg, summary = trained
    server = load_server(cfg, cfg.models_dir / summary["version"])
    snap = io.read_partition(cfg, "snapshots", cfg.last_day)
    r = snap[(snap["available"] == True) & snap["rate"].notna() & (snap["lead"] == 5)].iloc[0]  # noqa: E712
    ans = server.estimate(r["listing_id"], r["night"].date(), cfg.last_day, float(r["rate"]), r["currency"])
    report = replay(cfg, ans["prediction_id"])
    assert report["same_data"] and report["same_inputs"] and report["same_answer"]
    assert report["model_lineage"]["mlflow_run_id"] == summary["mlflow_run_id"]
