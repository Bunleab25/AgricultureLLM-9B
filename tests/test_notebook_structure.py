"""Structural and config-consistency tests for the Stage 1 Colab Unsloth notebook."""

import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = REPO_ROOT / "configs" / "stage1_unsloth.yaml"
NB_PATH = REPO_ROOT / "notebooks" / "stage1_train_unsloth.ipynb"


def test_unsloth_config_values() -> None:
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    assert cfg["models"]["primary"]["repo_id"] == "aisingapore/Gemma-SEA-LION-v3-9B-IT"
    assert cfg["models"]["fallback"]["repo_id"] == "SeaLLMs/SeaLLMs-v3-7B-Chat"
    assert cfg["quantization"]["load_in_4bit"] is True
    assert cfg["lora"]["r"] == 32
    assert cfg["lora"]["lora_alpha"] == 64
    assert cfg["training"]["packing"] is True
    assert cfg["training"]["max_seq_length"] == 2048
    assert cfg["training"]["num_train_epochs"] == 2
    assert cfg["training"]["save_steps"] == 200
    assert cfg["export"]["save_method"] == "merged_16bit"


def test_notebook_valid_nbformat_and_required_cells() -> None:
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 7

    all_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    required_markers = [
        "aisingapore/Gemma-SEA-LION-v3-9B-IT",
        "SeaLLMs/SeaLLMs-v3-7B-Chat",
        "FastLanguageModel.from_pretrained",
        "load_in_4bit=True",
        "SFTTrainer",
        "resume_from_checkpoint",
        "merged_16bit",
        "save_pretrained_merged",
        "push_to_hub_merged",
        "stage1_unsloth.yaml",
        "prepare_conv_for_template",
        "AGRI_SYSTEM_PROMPT",
    ]
    for marker in required_markers:
        assert marker in all_src, f"Notebook missing required marker: {marker}"

    # Verify smoke inference cell uses AGRI_SYSTEM_PROMPT and prepare_conv_for_template
    smoke_cell = next(c for c in nb["cells"] if c.get("id") == "cell-07-smoke-inference")
    smoke_src = "".join(smoke_cell["source"])
    assert "AGRI_SYSTEM_PROMPT" in smoke_src
    assert "prepare_conv_for_template" in smoke_src

    # Verify every code cell conforms to nbformat v4 and compiles as valid Python
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        assert isinstance(cell.get("outputs"), list), f"Code cell {idx} missing 'outputs' list"
        assert "execution_count" in cell, f"Code cell {idx} missing 'execution_count'"
        code_lines = [
            line for line in cell["source"] if not line.lstrip().startswith("!")
        ]
        compile("".join(code_lines), f"notebook_cell_{idx}", "exec")
