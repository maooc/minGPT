"""
Configuration loader for minGPT.
Supports YAML and JSON configs.
"""

import os
import json
from typing import Dict, Any, Optional
from pathlib import Path

import yaml


def load_yaml(path: str) -> Dict[str, Any]:
    """Load YAML configuration file."""
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def load_json(path: str) -> Dict[str, Any]:
    """Load JSON configuration file."""
    with open(path, 'r') as f:
        return json.load(f)


def load_config(path: str) -> Dict[str, Any]:
    """
    Load configuration from file.
    Supports .yaml, .yml, and .json files.
    
    Args:
        path: Path to configuration file
    
    Returns:
        Configuration dictionary
    """
    path = Path(path)
    
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    
    suffix = path.suffix.lower()
    
    if suffix in ['.yaml', '.yml']:
        return load_yaml(str(path))
    elif suffix == '.json':
        return load_json(str(path))
    else:
        raise ValueError(f"Unsupported config file format: {suffix}")


def merge_configs(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively merge two configuration dictionaries.
    
    Args:
        base: Base configuration
        override: Override configuration
    
    Returns:
        Merged configuration
    """
    result = base.copy()
    
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = value
    
    return result


def save_config(config: Dict[str, Any], path: str) -> None:
    """
    Save configuration to file.
    
    Args:
        config: Configuration dictionary
        path: Path to save file
    """
    path = Path(path)
    os.makedirs(path.parent, exist_ok=True)
    
    suffix = path.suffix.lower()
    
    if suffix in ['.yaml', '.yml']:
        with open(path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
    elif suffix == '.json':
        with open(path, 'w') as f:
            json.dump(config, f, indent=2)
    else:
        raise ValueError(f"Unsupported config file format: {suffix}")
