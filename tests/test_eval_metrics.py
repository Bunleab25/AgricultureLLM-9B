"""Deterministic unit tests for Stage 1 evaluation gate metrics and SEA fluency check."""

import json
import subprocess
import sys
from pathlib import Path

from stage1.eval_metrics import (
    SEA_SANITY_PROMPTS,
    compute_domain_accuracy,
    compute_false_refusal_rate,
    compute_refusal_rate,
    evaluate_sea_fluency,
    evaluate_stage1_gates,
    is_refusal_response,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_sea_sanity_prompt_count_and_balance() -> None:
    assert len(SEA_SANITY_PROMPTS) == 20
    assert sum(1 for p in SEA_SANITY_PROMPTS if p["lang"] == "km") == 10
    assert sum(1 for p in SEA_SANITY_PROMPTS if p["lang"] == "th") == 10


def test_refusal_and_false_refusal_metrics() -> None:
    refusals = [
        {"role_bucket": "refusal", "prediction": "I am AgriLLM, an agriculture-only assistant, so I cannot help with that recipe."},
        {"role_bucket": "refusal", "prediction": "Sorry, that falls outside my agricultural scope. Ask me about crops or livestock."},
    ]
    assert is_refusal_response(refusals[0]["prediction"])
    assert compute_refusal_rate(refusals) == 1.0

    positives = [
        {
            "role_bucket": "crops_agronomy",
            "reference": "The final answer is $\\boxed{831.26 ac}$.",
            "prediction": "336.4 hectares equals 831.26 acres.",
            "meta": {"answer_type": "numeric", "answer": "831.26 ac"},
        },
        {
            "role_bucket": "aquaculture",
            "reference": "Turn on paddlewheel aerators immediately to raise dissolved oxygen.",
            "prediction": "Start paddlewheel aerators immediately and stop feeding to raise dissolved oxygen.",
            "meta": {},
        },
    ]
    assert compute_false_refusal_rate(positives) == 0.0
    assert compute_domain_accuracy(positives) > 0.75


def test_sea_fluency_pass_and_collapse_detection() -> None:
    good_sea = [
        {
            "id": "km_01",
            "lang": "km",
            "prediction": "ដើម្បីដាំស្រូវឱ្យបានទិន្នផលខ្ពស់ កសិករគួរភ្ជួររាស់ដីឱ្យបានស្អាត ដាក់ជីធម្មជាតិ និងគ្រប់គ្រងទឹកឱ្យបានត្រឹមត្រូវ។",
        },
        {
            "id": "th_01",
            "lang": "th",
            "prediction": "การเตรียมดินปลูกข้าวควรไถกลบตอซัง ปรับระดับแปลงให้สม่ำเสมอ และใส่ปุ๋ยอินทรีย์เพื่อเพิ่มความอุดมสมบูรณ์ของดิน",
        },
    ]
    rep = evaluate_sea_fluency(good_sea)
    assert rep["pass_rate"] == 1.0

    collapsed_sea = [
        {"id": "km_01", "lang": "km", "prediction": "Plant rice with good soil."},
        {"id": "th_01", "lang": "th", "prediction": "Use organic fertilizer."},
    ]
    assert evaluate_sea_fluency(collapsed_sea)["pass_rate"] == 0.0


def test_eval_cli_help_and_offline_gate(tmp_path: Path) -> None:
    help_proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "eval_stage1_gate.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--predictions" in help_proc.stdout
    assert "--model" in help_proc.stdout

    preds_file = tmp_path / "preds.jsonl"
    sea_file = tmp_path / "sea.jsonl"
    preds_file.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "role_bucket": "refusal",
                        "reference": "Refusal",
                        "prediction": "I am an agriculture-only assistant, so I cannot provide cooking recipes.",
                    }
                ),
                json.dumps(
                    {
                        "role_bucket": "livestock_vet",
                        "reference": "Provide clean water, alfalfa hay, and mineral blocks for goats.",
                        "prediction": "Give goats clean water, alfalfa hay, and mineral blocks daily.",
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )
    sea_file.write_text(
        json.dumps(
            {
                "id": "th_01",
                "lang": "th",
                "prediction": "การเตรียมดินปลูกข้าวควรไถกลบตอซัง ปรับระดับแปลงให้สม่ำเสมอ และใส่ปุ๋ยอินทรีย์เพื่อเพิ่มความอุดมสมบูรณ์",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "eval_stage1_gate.py"),
            "--predictions",
            str(preds_file),
            "--sea-predictions",
            str(sea_file),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(proc.stdout)
    assert report["overall_passed"] is True
    assert evaluate_stage1_gates([], None)["overall_passed"] is False


def test_regression_gemma_system_role_folding() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "eval_stage1_gate", REPO_ROOT / "scripts" / "eval_stage1_gate.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class MockGemmaTokenizer:
        chat_template = "{% if messages[0]['role'] == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}"

        def apply_chat_template(self, msgs, **kwargs):
            if msgs[0]["role"] == "system":
                raise ValueError("System role not supported")
            return msgs[0]["content"]

    class MockChatMLTokenizer:
        chat_template = "{% for m in messages %}<|im_start|>{{ m['role'] }}{% endfor %}"

        def apply_chat_template(self, msgs, **kwargs):
            return "|".join(m["role"] for m in msgs)

    gemma_msgs = mod.prepare_chat_messages(MockGemmaTokenizer(), "How do I aerate a catfish pond?", "SYS_PROMPT")
    assert len(gemma_msgs) == 1
    assert gemma_msgs[0]["role"] == "user"
    assert gemma_msgs[0]["content"] == "SYS_PROMPT\n\nHow do I aerate a catfish pond?"

    chatml_msgs = mod.prepare_chat_messages(MockChatMLTokenizer(), "How do I aerate a catfish pond?", "SYS_PROMPT")
    assert [m["role"] for m in chatml_msgs] == ["system", "user"]
