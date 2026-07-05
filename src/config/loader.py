"""
config.py
================================================================
Loads config.yaml into a simple, attribute-accessible Python object.
Every script/notebook imports FROM HERE instead of hardcoding paths
or hyperparameters -- this is what makes GENRE_WEIGHT, file paths,
etc. changeable in ONE place instead of a search-and-replace across
14 chapters worth of code.
================================================================
"""

import yaml
from pathlib import Path


class Config:
    def __init__(self, config_path="config.yaml"):
        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(
                f"config.yaml not found at {config_path.resolve()}. "
                "Run scripts from the project root, or pass an explicit path."
            )
        with open(config_path) as f:
            self._raw = yaml.safe_load(f)

    def __getattr__(self, name):
        # Allows config.paths.feature_matrix instead of config['paths']['feature_matrix']
        if name in self._raw:
            value = self._raw[name]
            return _DictWrapper(value) if isinstance(value, dict) else value
        raise AttributeError(f"No config section named '{name}'")


class _DictWrapper:
    """Recursively wraps nested dicts so dot-access works at every level."""
    def __init__(self, d):
        self._d = d

    def __getattr__(self, name):
        if name in self._d:
            value = self._d[name]
            return _DictWrapper(value) if isinstance(value, dict) else value
        raise AttributeError(f"No config key named '{name}'")


# Usage:
#   from config import Config
#   config = Config()
#   print(config.feature_engineering.genre_weight)   # -> 0.3
#   print(config.paths.feature_matrix)                # -> "data/processed/feature_matrix.csv"