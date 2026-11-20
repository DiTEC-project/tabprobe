import json
import os


def load_tuned_params(params_json_path, dataset_name):
    """Look up per-dataset tuned hyperparameters from an Optuna tuning script's output JSON.

    Returns {} if the file doesn't exist or has no entry for dataset_name, so callers can
    fall back to their own defaults with hyperparams.get(key, default).
    """
    if not dataset_name or not os.path.exists(params_json_path):
        return {}
    with open(params_json_path) as f:
        all_params = json.load(f)
    return all_params.get(dataset_name, {})