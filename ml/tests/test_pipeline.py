import json
from pathlib import Path
import numpy as np
import pandas as pd

from ml.export_model import main as export_main
from ml.features import build_features, feature_columns


def test_features_and_export_roundtrip(tmp_path: Path, monkeypatch) -> None:
    rows = []
    for unit in range(1, 7):
        eid = f"ENG-{unit:03d}"
        for step in range(1, 31):
            fault = int(unit in (5, 6) and step >= 25)
            rows.append({
                "entity_id": eid,
                "cycle_or_step": step,
                "sensor_1": 50.0 + step * 0.1 + fault * 5.0,
                "sensor_2": 20.0 + step * 0.05 + fault * 2.0,
                "sensor_3": 100.0 - step * 0.1 - fault * 4.0,
                "target_fault": fault,
            })

    processed = tmp_path / "features.csv"
    pd.DataFrame(rows).to_csv(processed, index=False)

    feat = build_features(pd.read_csv(processed), window=5)
    assert set(feature_columns(5)).issubset(feat.columns)
    assert not np.isinf(feat[feature_columns(5)].to_numpy()).any()

    out_json = tmp_path / "model.json"
    monkeypatch.setattr("sys.argv", ["export_model.py", "--input", str(processed), "--output", str(out_json)])
    export_main()

    artifact = json.loads(out_json.read_text(encoding="utf-8"))
    assert artifact["feature_order"] == feature_columns(5)
    assert len(artifact["weights"]) == len(artifact["feature_order"])
