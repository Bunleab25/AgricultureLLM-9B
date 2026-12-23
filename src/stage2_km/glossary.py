"""Cambodia agricultural glossary and ARDB commodity extractor for Stage 2 Khmer."""

from __future__ import annotations

import json
import re
from pathlib import Path

from stage2_km.cleaners import normalize_khmer_text

_TR_RE = re.compile(r"<tr>(.*?)</tr>", flags=re.IGNORECASE | re.DOTALL)
_TD_RE = re.compile(r"<td[^>]*>(.*?)</td>", flags=re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")

CAMBODIA_AGRI_GLOSSARY: dict[str, str] = {
    "rice": "ស្រូវ",
    "paddy": "ស្រូវ",
    "jasmine rice": "ស្រូវផ្ការំដួល",
    "cassava": "ដំឡូងមី",
    "cashew": "ស្វាយចន្ទី",
    "black pepper": "ម្រេច",
    "rubber": "កៅស៊ូ",
    "maize": "ពោត",
    "corn": "ពោត",
    "mango": "ស្វាយ",
    "banana": "ចេក",
    "durian": "ទុរេន",
    "soybean": "សណ្តែកសៀង",
    "mung bean": "សណ្តែកបាយ",
    "peanut": "សណ្តែកដី",
    "chili": "ម្ទេស",
    "tomato": "ប៉េងប៉ោះ",
    "cucumber": "ត្រសក់",
    "morning glory": "ត្រកួន",
    "cabbage": "ស្ពៃក្តោប",
    "lettuce": "សាឡាដ",
    "onion": "ខ្ទឹមបារាំង",
    "garlic": "ខ្ទឹមស",
    "compost": "ជីកំប៉ុស",
    "organic fertilizer": "ជីធម្មជាតិ",
    "urea": "ជីអ៊ុយរ៉េ",
    "fertilizer": "ជី",
    "soil": "ដី",
    "soil ph": "កម្រិត pH ដី",
    "irrigation": "ការស្រោចស្រព",
    "drip irrigation": "ការស្រោចស្រពបែបដំណក់ទឹក",
    "pest": "សត្វល្អិតចង្រៃ",
    "aphid": "ចៃ",
    "disease": "ជំងឺដំណាំ",
    "mosaic disease": "ជំងឺម៉ូសាអ៊ីក",
    "pesticide": "ថ្នាំពុលកសិកម្ម",
    "herbicide": "ថ្នាំកម្ចាត់ស្មៅ",
    "fungicide": "ថ្នាំកម្ចាត់ផ្សិត",
    "crop rotation": "ការដាំដំណាំឆ្លាស់វេន",
    "post-harvest": "ក្រោយប្រមូលផល",
    "harvest": "ការប្រមូលផល",
    "chicken": "មាន់ស្រែ",
    "poultry": "បសុបក្សី",
    "cattle": "គោ",
    "pig": "ជ្រូក",
    "duck": "ទា",
    "aquaculture": "វារីវប្បកម្ម",
    "tilapia": "ត្រីទីឡាព្យា",
    "catfish": "ត្រីអណ្ដែង",
    "snakehead": "ត្រីរ៉ស់",
    "pangasius": "ត្រីប្រា",
    "dissolved oxygen": "អុកស៊ីសែនរលាយក្នុងទឹក",
    "hectare": "ហិកតា",
    "yield": "ទិន្នផល",
}


def extract_ardb_commodities(preview_path: Path) -> list[str]:
    """Extract unique Khmer agricultural commodity names from Soxavin/ardb-sft-v5 preview."""
    data = json.loads(preview_path.read_text(encoding="utf-8"))
    seen: set[str] = set()
    commodities: list[str] = []

    for row in data.get("sample_rows", []):
        raw_text = row.get("text", "")
        if not isinstance(raw_text, str) or not raw_text.strip():
            continue
        try:
            regions = json.loads(raw_text)
        except json.JSONDecodeError:
            continue
        for region in regions:
            if region.get("label") != "Table":
                continue
            html = region.get("text", "")
            for tr in _TR_RE.findall(html):
                tds = [_TAG_RE.sub("", td).strip() for td in _TD_RE.findall(tr)]
                if len(tds) >= 3:
                    name = normalize_khmer_text(tds[1])
                    if name and any("\u1780" <= ch <= "\u17ff" for ch in name) and name not in seen:
                        seen.add(name)
                        commodities.append(name)
    return commodities


def format_glossary_hint(en_text: str) -> str:
    """Return matched EN->KM glossary terms for prompt-conditioned translation."""
    lower = (en_text or "").lower()
    matched = [
        f"{en} = {km}"
        for en, km in CAMBODIA_AGRI_GLOSSARY.items()
        if re.search(rf"\b{re.escape(en)}\b", lower)
    ]
    if not matched:
        return ""
    return "Preferred Cambodian agricultural terms: " + "; ".join(matched)
