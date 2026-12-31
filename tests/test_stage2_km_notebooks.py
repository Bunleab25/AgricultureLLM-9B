"""Structural and config-consistency tests for Stage 2 Khmer Colab notebooks."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = REPO_ROOT / "configs" / "stage2_km_unsloth.yaml"
TRAIN_NB = REPO_ROOT / "notebooks" / "stage2_km_train_unsloth.ipynb"
EVAL_NB = REPO_ROOT / "notebooks" / "stage2_km_eval_colab.ipynb"
TRANSLATE_NB = REPO_ROOT / "notebooks" / "stage2_km_translate_colab.ipynb"


def test_stage2_km_unsloth_config() -> None:
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    assert cfg["models"]["primary"]["repo_id"] == "BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16"
    assert cfg["training"]["learning_rate"] == 1.0e-4
    assert cfg["training"]["num_train_epochs"] == 1
    assert cfg["training"]["eval_steps"] == 100
    assert cfg["training"]["t4_fallback"]["vram_threshold_gb"] == 18.0
    assert cfg["training"]["t4_fallback"]["per_device_train_batch_size"] == 1
    assert cfg["training"]["t4_fallback"]["gradient_accumulation_steps"] == 16
    assert cfg["export"]["save_method"] == "merged_16bit"
    assert cfg["export"]["hf_merged_repo"] == "BleabAI-Lab/AgriLLM-Stage2-KM-9B-merged16"


def test_stage2_km_notebooks_valid_and_compile() -> None:
    for nb_path, markers in [
        (
            TRAIN_NB,
            [
                "BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16",
                "stage2_km_unsloth.yaml",
                "stage2_km.formatting",
                "prepare_conv_for_template",
                "AGRI_SYSTEM_PROMPT_KM",
                "active_model",
                "t4_fallback",
                "trl>=",
                "merged_16bit",
                "torch.cuda.empty_cache",
                "HF_TOKEN",
                "SFTConfig",
                "report_to",
            ],
        ),
        (
            EVAL_NB,
            [
                "aisingapore/Gemma-SEA-LION-v3-9B-IT",
                "BleabAI-Lab/AgriLLM-Stage1-EN-9B-merged16",
                "BleabAI-Lab/AgriLLM-Stage2-KM-9B-merged16",
                "stage2_km.formatting",
                "prepare_conv_for_template",
                "BAAI/bge-m3",
                "aggregate_dual_order_pairwise",
                "evaluate_khmer_script_purity",
                "torch.cuda.empty_cache",
                "en_regression_predictions",
                "stage1_baseline_predictions",
                "score_rubric_item",
                "pairwise_stage2_km_vs_base",
                "stage2_km_pairwise_checkpoint.jsonl",
            ],
        ),
        (
            TRANSLATE_NB,
            [
                "facebook/nllb-200",
                "khm_Khmr",
                "is_clean_khmer",
                "BAAI/bge-m3",
                "torch.cuda.empty_cache",
                "build_stage2_km",
            ],
        ),
    ]:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        cell_ids = [c.get("id") for c in nb["cells"]]
        assert all(isinstance(cid, str) and cid for cid in cell_ids), f"{nb_path.name} has missing cell IDs"
        assert len(cell_ids) == len(set(cell_ids)), f"{nb_path.name} has duplicate cell IDs"
        all_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        assert "export_per_item_rubric_jsonl([]," not in all_src
        assert "--no-deps unsloth" not in all_src
        assert "role': 'model'" not in all_src
        for m in markers:
            assert m in all_src, f"{nb_path.name} missing {m}"
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                code = "".join(
                    line
                    for line in cell["source"]
                    if not line.lstrip().startswith(("!", "%"))
                )
                compile(code, f"{nb_path.name}_cell_{idx}", "exec")


def test_train_notebook_export_respects_push_to_hub_flag(monkeypatch) -> None:
    nb = json.loads(TRAIN_NB.read_text(encoding="utf-8"))
    cell = next(c for c in nb["cells"] if c.get("id") == "cell-08-export-merged16")
    src = "".join(cell["source"])
    assert "elif push_requested and hf_token:" in src
    assert "\nelif hf_token:" not in src

    # Execute the cell with push_to_hub=False and HF_TOKEN set -> must NOT push to Hub
    calls: list[str] = []

    class DummyModel:
        def save_pretrained_merged(self, *args, **kwargs):
            calls.append("save_local")

        def push_to_hub_merged(self, *args, **kwargs):
            calls.append("push_hub")

    class DummyCuda:
        @staticmethod
        def empty_cache():
            return None

    class DummyTorch:
        cuda = DummyCuda()

    import os

    monkeypatch.setenv("HF_TOKEN", "hf_dummy_token")
    ns = {
        "os": os,
        "Path": Path,
        "torch": DummyTorch(),
        "model": DummyModel(),
        "tokenizer": object(),
        "export_cfg": {
            "save_method": "merged_16bit",
            "local_merged_dir": "/tmp/dummy_merged",
            "hf_merged_repo": "BleabAI-Lab/AgriLLM-Stage2-KM-9B-merged16",
            "push_to_hub": False,
        },
    }
    exec(compile(src, "cell-08-export-merged16", "exec"), ns)
    assert calls == ["save_local"]

