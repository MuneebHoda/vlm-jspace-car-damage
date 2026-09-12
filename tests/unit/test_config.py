from pathlib import Path

import pytest

from vlm_jspace.config import ConfigError, load_config

VALID_CONFIG = """
[model]
id = "example/model"
revision = "abc123"
device = "cpu"
dtype = "float32"

[capture]
source_layers = [1, 3]
target_layer = 5
token_policy = "label_free"
position_policy = "final_user"

[paths]
cardd_root = "data/from-toml"
model_cache = ".cache/from-toml"

[run]
seed = 7
artifact_root = "runs/from-toml"
"""


def write_config(tmp_path: Path, text: str = VALID_CONFIG) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(text)
    return path


def test_valid_config_is_typed_and_has_no_filesystem_side_effect(tmp_path: Path) -> None:
    config_path = write_config(tmp_path)
    before = set(tmp_path.iterdir())

    config = load_config(config_path, environ={})

    assert config.capture.source_layers == (1, 3)
    assert config.paths.cardd_root == Path("data/from-toml")
    assert config.run.seed == 7
    assert set(tmp_path.iterdir()) == before


@pytest.mark.parametrize(
    "text, message",
    [
        (VALID_CONFIG + "\nunexpected = true\n", "unknown run key"),
        (VALID_CONFIG.replace("source_layers = [1, 3]", "source_layers = [1, 5]"), "source"),
        (VALID_CONFIG.replace('dtype = "float32"', 'dtype = "float16"'), "requires"),
    ],
)
def test_invalid_config_is_rejected(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_config(write_config(tmp_path, text), environ={})


def test_environment_overrides_runtime_roots(tmp_path: Path) -> None:
    config = load_config(
        write_config(tmp_path),
        environ={
            "CARDD_ROOT": "/runtime/cardd",
            "HF_HOME": "/runtime/models",
            "VLM_JSPACE_ARTIFACT_ROOT": "/runtime/runs",
        },
    )

    assert config.paths.cardd_root == Path("/runtime/cardd")
    assert config.paths.model_cache == Path("/runtime/models")
    assert config.run.artifact_root == Path("/runtime/runs")
