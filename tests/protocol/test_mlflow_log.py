"""Suivi MLflow : un run par méthode et par graine, plus une synthèse, sans rien recalculer."""
import json

import pandas as pd
import pytest

mlflow = pytest.importorskip("mlflow")

from src.protocol import mlflow_log  # noqa: E402


def test_runs_per_method_and_seed(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    prot = tmp_path / "protocol"
    (prot / "summary").mkdir(parents=True)
    (prot / "run_info.json").write_text(json.dumps({"config": {"patchcore": {"coreset_ratio": 0.1, "layers": ["layer2", "layer3"]},
                                                               "decision": {"alpha": 0.1}},
                                                    "git_commit": "abc123", "gpu": "Tesla T4", "duration_minutes": 10}))
    rows = []
    for m, v in [("Vanilla", "vanilla"), ("B3", "vanilla"), ("Oracle (diagnostic)", "vanilla")]:
        for seed in (42, 123):
            for cond in ("clean", "gamma_s3"):
                for role in ("test", "validation"):
                    rows.append({"method": m, "variant": v, "threshold_type": "source", "seed": seed, "category": "screw",
                                 "condition": cond, "role": role, "recall": 0.9, "fpr": 0.2 if m == "B3" else 0.5,
                                 "f1": 0.8, "auroc": 0.95, "ap": 0.97, "precision": 0.8})
    pd.DataFrame(rows).to_csv(prot / "summary" / "metrics_by_block.csv", index=False)
    (prot / "summary" / "study_summary.json").write_text(json.dumps({"selected_method": "B3", "seeds": [42, 123],
        "test_overall": [{"method": "B3", "recall": 0.9, "fpr": 0.2, "f1": 0.8, "f1_ci_low": 0.7, "f1_ci_high": 0.85}]}))
    out = tmp_path / "mlruns"
    mlflow_log.main(["--protocol", str(prot), "--ad2", str(tmp_path / "absent"), "--mlruns", str(out)])
    mlflow.set_tracking_uri(f"sqlite:///{(out / 'mlflow.db').as_posix()}")
    r = mlflow.search_runs(experiment_names=[mlflow_log.EXPERIMENT])
    assert len(r) == 2 * 2 + 1                                         # Oracle exclu, + la synthèse
    b3 = r[r["tags.mlflow.runName"] == "B3, graine 42"].iloc[0]
    assert b3["metrics.test_fpr"] == pytest.approx(0.2) and b3["tags.methode_retenue"] == "True"
    assert b3["params.patchcore.coreset_ratio"] == "0.1" and b3["tags.git_commit"] == "abc123"
    syn = r[r["tags.mlflow.runName"].str.startswith("Synthèse")].iloc[0]
    assert syn["metrics.B3.f1_ci_low"] == pytest.approx(0.7)
