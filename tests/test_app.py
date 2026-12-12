from app import load_artifacts


def test_load_artifacts_returns_none_for_missing_files(tmp_path):
    assert load_artifacts(tmp_path / "missing.joblib", tmp_path / "metrics.json") == (None, None)
