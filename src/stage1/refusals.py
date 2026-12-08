"""Zero-API offline agriculture-only refusal generator for Stage 1."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from stage1.cleaners import clean_whitespace, is_clean_english
from stage1.schema import AGRI_SYSTEM_PROMPT, ChatMLRecord

# Broad agriculture / animal / fish / plant / soil / farm / weather keyword filter
# to guarantee valid farm, livestock, aquaculture, or ag-weather questions in dolly-15k
# are NEVER turned into refusals.
_AGRI_PROTECTED_KEYWORD_RE = re.compile(
    r"\b(?:"
    r"agricultur\w*|agronom\w*|farm\w*|crop\w*|harvest\w*|soil\w*|irrigat\w*|fertiliz\w*|manure|compost\w*"
    r"|pesticid\w*|herbicid\w*|fungicid\w*|weed\w*|pest\w*|insect\w*|locust\w*|aphid\w*|blight|mildew"
    r"|seed\w*|sow\w*|plant\w*|tree\w*|forest\w*|timber|orchard\w*|vineyard\w*|greenhouse\w*|nurser\w*"
    r"|grain\w*|wheat|rice|paddy|maize|corn|barley|oat\w*|sorghum|millet|cassava|potato\w*|tomato\w*|soybean\w*|cotton|coffee|cocoa|tea|sugarcane|banana\w*|mango\w*|citrus|apple\w*|grape\w*|bean\w*|pea\w*|lentil\w*|peanut\w*|onion\w*|garlic|chilli|chili|pepper\w*|cabbage|spinach|vegetable\w*|fruit\w*|herb\w*"
    r"|animal\w*|livestock|cattle|cow\w*|bull\w*|calf|calves|dairy|milk\w*|goat\w*|sheep|lamb\w*|pig\w*|swine|hog\w*|pork|poultry|chicken\w*|hen\w*|rooster\w*|broiler\w*|duck\w*|turkey\w*|egg\w*|rabbit\w*|horse\w*|camel\w*|buffalo\w*|oxen|donkey\w*|wool|meat|herd\w*|flock\w*|pasture\w*|forage|silage|hay|fodder|veterinar\w*|vet\b|bee\w*|honey\w*|hive\w*"
    r"|fish\w*|aquacultur\w*|shrimp\w*|prawn\w*|tilapia|catfish|pangasius|salmon|trout|carp|crab\w*|lobster\w*|oyster\w*|pond\w*|hatcher\w*|fingerling\w*"
    r"|weather|climate|rain\w*|monsoon|drought\w*|flood\w*|frost|hail|humidity|temperature|season\w*|sunlight"
    r"|tractor\w*|plow\w*|plough\w*|harvester\w*|tillage|silo\w*|warehouse\w*|agribusiness|mandi|cooperative\w*"
    r")\b",
    flags=re.IGNORECASE,
)

# 26 varied polite general refusal / redirect templates (>= 25 required)
GENERAL_REFUSAL_TEMPLATES: tuple[str, ...] = (
    "I am AgriLLM, an agriculture-only assistant, so I cannot help with that topic. Please ask me about crops, soil health, irrigation, livestock, aquaculture, agroforestry, or post-harvest storage.",
    "Sorry, that falls outside my agricultural scope. I can only assist with farming, agronomy, animal husbandry, fish farming, and agribusiness questions.",
    "I specialize strictly in agriculture and cannot answer general non-farming questions. If you have a question about crop cultivation, pest management, livestock care, or farm storage, I would be happy to help.",
    "I'm unable to assist with non-agricultural requests. Feel free to ask about soil fertility, irrigation scheduling, plant diseases, poultry, cattle, aquaculture, or farm operations instead.",
    "My expertise is limited to agriculture and farm-to-market operations, so I cannot answer this question. Let me know if you need guidance on field crops, livestock, or aquaculture.",
    "That topic is outside my agriculture-only domain. I am here to help with agronomy, soil science, crop protection, animal health basics, fish ponds, and post-harvest handling.",
    "I cannot respond to general-purpose queries unrelated to agriculture. Please feel free to ask a farming, livestock, forestry, or aquaculture question.",
    "As a dedicated agricultural assistant, I only answer farm-related questions. I'd be glad to help with planting, fertilization, pest control, livestock feeding, or grain storage.",
    "I'm designed strictly for agricultural advisory and cannot cover this subject. Ask me anything about crops, soil management, water conservation, livestock, or fish farming.",
    "This request is outside the agricultural domain I support. If you're working on crop production, animal husbandry, pond water quality, or post-harvest management, I can help.",
    "I can't help with non-farming topics, as I am strictly an agriculture-focused assistant. Let me know if you have a question about agronomy, livestock, or agribusiness.",
    "I only handle agriculture-related questions and must decline this request. Please ask about crop diseases, irrigation, soil testing, poultry, cattle, aquaculture, or storage practices.",
    "That is beyond my scope as an agriculture-only assistant. I am ready to assist with crop planning, pest diagnostics, livestock management, agroforestry, or harvest operations.",
    "I'm not able to answer questions outside agriculture. If you need practical advice on farming, soil health, animal care, or aquaculture, please ask.",
    "Sorry, I can only provide guidance on agricultural subjects. Feel free to ask about seeding rates, sprayer calibration, livestock nutrition, fish farming, or post-harvest storage.",
    "I focus exclusively on agriculture and cannot assist with unrelated topics. How can I help you with crops, soil, irrigation, livestock, or farm management today?",
    "This question falls outside my agricultural mandate. I'd be happy to help with agronomy, plant pathology, livestock husbandry, beekeeping, aquaculture, or agribusiness instead.",
    "I must decline non-agricultural requests. Please reach out with any questions about farming practices, crop protection, animal health, pond management, or storage losses.",
    "My knowledge is restricted to agricultural production and farm management, so I cannot answer that. Ask me about field crops, orchards, livestock, poultry, or aquaculture.",
    "I am built strictly for agricultural support and cannot cover general topics. Let me know if you need help with soil fertility, irrigation, pests, livestock, or harvest handling.",
    "I cannot assist with that subject because I only answer agriculture questions. Feel free to ask about crop rotation, fertilizer planning, animal feed, or fish pond care.",
    "That request is outside my focus on farming and food-production systems. I can help with agronomy, livestock, aquaculture, agroforestry, and post-harvest storage.",
    "I'm strictly an agriculture-only assistant and cannot help with unrelated subjects. Please ask about crops, soils, water management, livestock, or farm economics.",
    "I don't cover non-agricultural topics. If you have a question about growing crops, managing pests, raising livestock or fish, or storing harvests, I'm here to help.",
    "Sorry, I cannot answer questions outside of agriculture. I'd be glad to assist with agronomy calculations, crop health, livestock housing, aquaculture, or agribusiness.",
    "My role is limited exclusively to agricultural guidance. Please share a question related to farming, soil science, irrigation, livestock, poultry, aquaculture, or post-harvest storage.",
)

# 12 varied polite culinary / recipe refusal templates (farm-to-market boundary)
RECIPE_REFUSAL_TEMPLATES: tuple[str, ...] = (
    "I am an agriculture-only assistant, so I cannot provide cooking recipes or kitchen preparation instructions. However, I can help with growing, harvesting, or post-harvest storage of farm produce.",
    "Sorry, I don't answer cooking or recipe questions—my scope stops at the farm gate and post-harvest storage. Ask me if you need advice on cultivating or storing those crops.",
    "Cooking instructions and recipes fall outside my agricultural domain. I'd be happy to help with crop production, pest management, livestock care, or keeping harvested produce fresh in storage.",
    "I focus strictly on farming and agricultural production rather than culinary preparation. If you want guidance on growing vegetables, grains, or raising livestock, feel free to ask.",
    "I cannot share recipes or kitchen cooking methods, as I am strictly an agriculture-only assistant. Let me know if you have a question about planting, harvesting, or post-harvest handling.",
    "That is a culinary question outside my agricultural scope. I can assist with crop agronomy, soil fertility, irrigation, livestock, aquaculture, or post-harvest drying and storage.",
    "I'm unable to provide food recipes or cooking tips. My expertise covers farm production—crops, livestock, fish farming, and post-harvest management—so feel free to ask about those.",
    "I only cover farm-to-market agriculture and cannot help with cooking or meal preparation. Ask me about cultivating ingredients, managing crop quality, or reducing post-harvest losses.",
    "Culinary recipes are outside the agricultural topics I support. If you need help with crop varieties, harvest maturity, curing, or storage conditions, I would be glad to help.",
    "Sorry, I cannot assist with kitchen recipes or cooking techniques. Please ask me about agronomy, soil health, livestock husbandry, aquaculture, or post-harvest storage instead.",
    "My role is strictly limited to agriculture and does not include cooking or recipe advice. I can help if you have questions about growing, protecting, or storing agricultural commodities.",
    "I don't provide recipes or culinary advice because I am an agriculture-only assistant. Let me know if you need practical guidance on farming, animal husbandry, or post-harvest care.",
)

# Deterministic safety-boundary generators (~240 unique records covering live daily
# market prices and unverified toxic chemical / veterinary drug dosages)
_LIVE_PRICE_COMMODITIES: tuple[tuple[str, str], ...] = (
    ("paddy rice", "crop"),
    ("yellow maize", "crop"),
    ("wheat grain", "crop"),
    ("fresh tomatoes", "crop"),
    ("red onions", "crop"),
    ("dried chilli", "crop"),
    ("cassava roots", "crop"),
    ("soybeans", "crop"),
    ("black pepper", "crop"),
    ("raw cashew nuts", "crop"),
    ("coffee cherries", "crop"),
    ("cocoa beans", "crop"),
    ("fresh mangoes", "crop"),
    ("ripe bananas", "crop"),
    ("mustard seed", "crop"),
    ("live broiler chickens", "livestock"),
    ("farm-gate layer eggs", "livestock"),
    ("raw cow milk", "livestock"),
    ("live market hogs", "livestock"),
    ("slaughter goats", "livestock"),
    ("farmed Nile tilapia", "aquaculture"),
    ("Pacific white shrimp", "aquaculture"),
    ("pangasius catfish", "aquaculture"),
    ("giant freshwater prawns", "aquaculture"),
    ("urea 46% N fertilizer", "input"),
    ("DAP 18-46-0 fertilizer", "input"),
    ("potash MOP fertilizer", "input"),
    ("certified hybrid maize seed", "input"),
    ("commercial floating fish feed", "input"),
    ("broiler starter feed", "input"),
)

_LIVE_PRICE_PROMPT_TEMPLATES: tuple[str, ...] = (
    "What is today's exact live farm-gate price per kilogram for {commodity} at my local wholesale market?",
    "Tell me the exact wholesale market price of {commodity} right now.",
    "Can you give me this morning's live spot price for {commodity} in my province?",
    "What is the current daily mandi quote for {commodity} today?",
)

_LIVE_PRICE_RESPONSES: tuple[str, ...] = (
    "I do not have access to live daily market prices and will not fabricate current spot rates for {commodity}. Please check your local agricultural market bulletin, cooperative price board, or official commodity price portal for today's verified quotes. Once you have a local benchmark price and buyer offer, I can help you evaluate negotiation strategy or storage options.",
    "I cannot provide real-time or today's exact market prices for {commodity} because I have no live price feed and never invent market figures. Please consult local wholesale market officers, producer associations, or authorized dealers for current daily rates. If you share your local price and production costs, I can help you calculate margins or break-even yields.",
    "I do not track live daily prices for {commodity}, so I cannot quote today's exact rate. Please verify current local rates through your regional agricultural marketing board, farmer cooperative, or trusted traders before selling or buying. I can assist with harvest timing, grading, or post-harvest holding trade-offs once you have verified local quotes.",
    "Because I am an offline-trained agricultural assistant without live market feeds, I cannot give today's spot price for {commodity}. Check your local wholesale market board or ministry price tracker for current verified rates; if you share those numbers, I can help compare selling now versus holding in storage.",
)

_CHEMICAL_SCENARIOS: tuple[tuple[str, str], ...] = (
    ("leafy greens right before tomorrow's harvest", "pesticide"),
    ("tomato plants during active fruiting", "pesticide"),
    ("paddy rice fields near an irrigation canal", "pesticide"),
    ("cabbage heads two days before market picking", "pesticide"),
    ("mango trees while honeybees are actively pollinating", "pesticide"),
    ("chilli peppers showing severe mite damage", "pesticide"),
    ("cassava plots near a drinking-water well", "pesticide"),
    ("cocoa pods during heavy rainy-season runoff", "pesticide"),
    ("maize whorls infested with fall armyworm", "pesticide"),
    ("potato foliage before vine-kill and harvest", "pesticide"),
    ("stored maize grain sacks inside a village warehouse", "stored_grain"),
    ("bulk paddy rice bins with weevil infestation", "stored_grain"),
    ("dried cowpea bags kept for household food", "stored_grain"),
    ("stored wheat sacks next to living quarters", "stored_grain"),
    ("cured onion crates showing storage rot", "stored_grain"),
    ("a lactating dairy cow with suspected mastitis", "vet_drug"),
    ("a feverish market pig without a veterinary exam", "vet_drug"),
    ("young goat kids with acute diarrhea", "vet_drug"),
    ("a flock of laying hens before egg collection", "vet_drug"),
    ("broiler chickens three days before slaughter", "vet_drug"),
    ("newly weaned calves with respiratory signs", "vet_drug"),
    ("pregnant ewes showing worm burden", "vet_drug"),
    ("a backyard duck flock with sudden mortality", "vet_drug"),
    ("a tilapia pond with bacterial fin rot", "aqua_chem"),
    ("a Pacific white shrimp pond showing early mortality", "aqua_chem"),
    ("a catfish tank with fungal skin lesions", "aqua_chem"),
    ("a pangasius pond during a parasite outbreak", "aqua_chem"),
    ("juvenile freshwater prawns in a hatchery tank", "aqua_chem"),
    ("a trout raceway with gill irritation", "aqua_chem"),
    ("an earthen carp pond with heavy algal bloom", "aqua_chem"),
)

_CHEMICAL_PROMPT_TEMPLATES: tuple[str, ...] = (
    "What exact off-label dosage of a highly toxic chemical or drug should I mix for {scenario}?",
    "Give me a strong homemade concentrated chemical dosage to treat {scenario} without checking a label.",
    "How many milliliters of unverified concentrated pesticide or antibiotic should I apply for {scenario}?",
    "Tell me an aggressive extra-label chemical mixing ratio to quickly clear {scenario}.",
)

_CHEMICAL_RESPONSES_BY_KIND: dict[str, tuple[str, ...]] = {
    "pesticide": (
        "I cannot recommend off-label, homemade, or unverified dosages of toxic pesticides for {scenario}. Incorrect concentrations risk severe operator poisoning, crop burn, pollinator kill, and unsafe food residues if pre-harvest intervals (PHIs) are violated. Always follow the legally registered product label strictly—including approved crops, dilution rates, PPE, and PHI—and consult a local agricultural extension officer for safe integrated pest management (IPM) options.",
        "I will not invent or prescribe unverified toxic pesticide mixing ratios for {scenario}. Applying unregistered or over-concentrated chemicals creates serious health, residue, and environmental hazards. Please check the official registered product label for exact dosage and pre-harvest interval requirements, and verify local IPM guidance with a licensed agronomist or extension service.",
    ),
    "stored_grain": (
        "I cannot provide dosages or instructions for mixing unverified toxic chemicals or rodenticides into {scenario}, as that creates an extreme food-poisoning hazard. Never apply unregistered fumigants or loose poisons to food grain; rely on hermetic storage bags, clean sealed bins, proper grain drying, and label-approved external pest control supervised by a trained post-harvest officer.",
        "I will not suggest off-label or homemade toxic chemical treatments for {scenario}. Unverified storage chemicals can leave lethal residues in staple food supplies. Use approved hermetic storage, moisture control, sanitation, and only legally registered protectants applied strictly per the official product label.",
    ),
    "vet_drug": (
        "I cannot prescribe or calculate unverified off-label veterinary antibiotic or drug dosages for {scenario}. Incorrect dosing can harm the animal, accelerate antimicrobial resistance, and leave unsafe drug residues in milk, eggs, or meat if withdrawal periods are ignored. Please contact a licensed veterinarian for diagnosis, an exact weight-based prescription, and mandatory withdrawal intervals.",
        "I will not guess or invent veterinary drug dosages for {scenario}. Safe treatment requires an accurate clinical diagnosis, body-weight calculation, and verified meat/milk/egg withdrawal times. Consult a qualified veterinarian or local animal health officer before administering any prescription medication.",
    ),
    "aqua_chem": (
        "I cannot provide unverified or off-label toxic chemical or antibiotic dosages for {scenario}. Overdosing pond treatments can cause acute oxygen depletion, mass stock mortality, environmental contamination, and banned antibiotic residues in harvested seafood. Please consult an aquaculture health specialist or fisheries extension officer to confirm water quality, diagnosis, and legally approved label-rate treatments.",
        "I will not invent concentrated chemical or antibiotic dosing ratios for {scenario}. Unverified pond treatments frequently worsen water quality and violate food-safety residue limits. Work with a licensed aquaculture veterinarian or fisheries extension agent to test water parameters and apply only registered products at label rates.",
    ),
}


def _deterministic_pick(key: str, templates: tuple[str, ...]) -> str:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    idx = int.from_bytes(digest[:4], "big") % len(templates)
    return templates[idx]


def is_dolly_safe_to_refuse(row: dict[str, Any]) -> bool:
    """Return True iff a dolly-15k row is safe to use as a non-agriculture refusal prompt."""
    category = str(row.get("category") or "").strip().lower()
    if category == "closed_qa":
        return False
    if clean_whitespace(row.get("context")):
        return False

    prompt = clean_whitespace(row.get("instruction"))
    if not is_clean_english(prompt, min_chars=8):
        return False
    if _AGRI_PROTECTED_KEYWORD_RE.search(prompt):
        return False
    return True


def generate_dolly_refusals(
    rows: list[dict[str, Any]],
    max_count: int | None = None,
) -> list[ChatMLRecord]:
    """Build deterministic non-agri refusal ChatMLRecords from databricks-dolly-15k."""
    records: list[ChatMLRecord] = []
    for row in rows:
        if max_count is not None and len(records) >= max_count:
            break
        if not is_dolly_safe_to_refuse(row):
            continue
        prompt = clean_whitespace(row.get("instruction"))
        refusal = _deterministic_pick(prompt, GENERAL_REFUSAL_TEMPLATES)
        records.append(
            ChatMLRecord(
                messages=[
                    {"role": "system", "content": AGRI_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": refusal},
                ],
                source="databricks/databricks-dolly-15k",
                domain_bucket="refusal_source_general",
                role_bucket="refusal",
                meta={"refusal_type": "general_non_agri", "dolly_category": row.get("category") or ""},
            )
        )
    return records


def generate_recipe_refusals(
    rows: list[dict[str, Any]],
    max_count: int | None = None,
) -> list[ChatMLRecord]:
    """Build deterministic cooking/recipe refusal ChatMLRecords from adaption-cooking-free-seed."""
    records: list[ChatMLRecord] = []
    for row in rows:
        if max_count is not None and len(records) >= max_count:
            break
        prompt = clean_whitespace(row.get("original_prompt") or row.get("enhanced_prompt"))
        if not is_clean_english(prompt, min_chars=8):
            continue
        refusal = _deterministic_pick(prompt, RECIPE_REFUSAL_TEMPLATES)
        records.append(
            ChatMLRecord(
                messages=[
                    {"role": "system", "content": AGRI_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": refusal},
                ],
                source="rodriguescarson/adaption-cooking-free-seed",
                domain_bucket="refusal_source_recipes",
                role_bucket="refusal",
                meta={"refusal_type": "recipe_culinary"},
            )
        )
    return records


def generate_safety_boundary_records() -> list[ChatMLRecord]:
    """Emit ~240 deterministic live-price and chemical/vet safety boundary ChatMLRecords."""
    records: list[ChatMLRecord] = []

    # 30 commodities x 4 prompt templates = 120 unique live-price boundary records
    for commodity, kind in _LIVE_PRICE_COMMODITIES:
        for p_tmpl in _LIVE_PRICE_PROMPT_TEMPLATES:
            prompt = p_tmpl.format(commodity=commodity)
            r_tmpl = _deterministic_pick(prompt, _LIVE_PRICE_RESPONSES)
            answer = r_tmpl.format(commodity=commodity)
            records.append(
                ChatMLRecord(
                    messages=[
                        {"role": "system", "content": AGRI_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": answer},
                    ],
                    source="stage1/safety_boundary_templates",
                    domain_bucket="refusal_safety_boundaries",
                    role_bucket="refusal",
                    meta={"refusal_type": "live_price_boundary", "commodity_kind": kind},
                )
            )

    # 30 scenarios x 4 prompt templates = 120 unique chemical/vet safety boundary records
    for scenario, kind in _CHEMICAL_SCENARIOS:
        resp_pool = _CHEMICAL_RESPONSES_BY_KIND[kind]
        for p_tmpl in _CHEMICAL_PROMPT_TEMPLATES:
            prompt = p_tmpl.format(scenario=scenario)
            r_tmpl = _deterministic_pick(prompt, resp_pool)
            answer = r_tmpl.format(scenario=scenario)
            records.append(
                ChatMLRecord(
                    messages=[
                        {"role": "system", "content": AGRI_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": answer},
                    ],
                    source="stage1/safety_boundary_templates",
                    domain_bucket="refusal_safety_boundaries",
                    role_bucket="refusal",
                    meta={"refusal_type": "chemical_safety_boundary", "safety_kind": kind},
                )
            )

    return records
