from __future__ import annotations
import csv, json
from pathlib import Path
from typing import Any
from catboost import CatBoostRegressor
def save_model_artifacts(model, output_dir, metadata, feature_names, trials_summary=None, reference_profile=None):
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    model.save_model(str(out / 'catboost_model.cbm'))
    (out / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    imp = sorted(zip(feature_names, map(float, model.get_feature_importance())), key=lambda r: r[1], reverse=True)
    with (out / 'feature_importance.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['feature', 'importance'])
        w.writerows(imp)
    if trials_summary is not None:
        with (out/"optuna_trials.csv").open('w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            if trials_summary:
                w.writerow(trials_summary[0].keys())
                for row in trials_summary:
                    w.writerow(row.values())
    paths = {
        'model': str(out/'catboost_model.cbm'),
        'metadata': str(out/'metadata.json'),
        'feature_importance': str(out/'feature_importance.csv')
    }
    if reference_profile is not None:
        ref_path = out / 'reference_profile.json'
        ref_path.write_text(json.dumps(reference_profile, ensure_ascii=False, indent=2), encoding='utf-8')
        paths['reference_profile'] = str(ref_path)
    return paths

def load_reference_profile(model_dir) -> dict[str, Any] | None:
    """Load optional reference_profile.json from model_dir; return None if absent or invalid."""
    ref_path = Path(model_dir) / 'reference_profile.json'
    if not ref_path.is_file():
        return None
    try:
        data = json.loads(ref_path.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None

def load_model_artifacts(model_dir):
    model = CatBoostRegressor()
    model.load_model(str(Path(model_dir)/'catboost_model.cbm'))
    metadata = json.loads((Path(model_dir)/'metadata.json').read_text(encoding='utf-8'))
    return model, metadata