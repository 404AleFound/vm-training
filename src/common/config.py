"""Save experiment settings before data loading and again before training."""

from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.common.json import write_json
from src.common.logger import get_logger
from src.common.types import GlobalConfig, TrainConfig

__all__ = ["save_config"]


def _component_name(component: Any) -> str | None:
    """Keep explicit names and use a model factory to distinguish architecture variants."""
    if component is None or isinstance(component, str):
        return component
    if callable(getattr(component, "get_name", None)):
        return component.get_name()
    return getattr(component, "__name__", type(component).__name__)


def save_config(
    run_dir: Path,
    global_config: GlobalConfig,
    train_config: TrainConfig | None = None,
    **components: Any,
) -> dict[str, dict[str, Any]]:
    """Serialize the active settings and named training components.

    Pass the constructor as model (e.g. resnet18) when several variants share
    one module class. Other metadata must already be JSON serializable.
    """
    config = {
        "global": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in asdict(global_config).items()
        }
    }
    dataset = config["global"]["dataset"]
    for key in ("root", "images", "annotations"):
        dataset[key] = str(dataset[key])
    config["global"]["classes"] = global_config.dataset.class_names
    if train_config is not None:
        settings = asdict(train_config)
        if settings.keys() & components.keys():
            raise ValueError("Component metadata cannot replace training parameters")
        for key in ("model", "criterion", "optimizer", "scheduler", "monitor", "transform"):
            if key in components:
                components[key] = _component_name(components[key])
        if "metrics" in components:
            components["metrics"] = [_component_name(m) for m in components["metrics"]]
        config["train"] = {**settings, **components}
    elif components:
        raise ValueError("Component metadata requires training settings")
    write_json(run_dir / "config.json", config)
    section = "global" if train_config is None else "train"
    get_logger("config").info("%s | %s", section, config[section])
    return config
