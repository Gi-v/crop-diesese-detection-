"""Writes kb/diseases.json. Every statement is paraphrased from the cited extension page (read 2026-12-08); nothing is invented.
Chemical treatments are never prescribed: the app only says to consult an agricultural expert. Edit the text HERE, then run:
    python scripts/build_kb.py && python scripts/build_field_guide.py && python -m src.kb --strict
"""
import json
from pathlib import Path

UMN = "https://extension.umn.edu/agriculture/specialty-crops/vegetable-farming/disease-management/"
GROW = "https://extension.umn.edu/garden-and-home/yard-and-garden/gardening-in-minnesota/"
CPN = "https://cropprotectionnetwork.org/encyclopedia/"
EXPERT = "For chemical treatment, consult a local agricultural expert for approved products and doses."

early_blight = {
    "symptoms": ["Small dark spots start on the oldest, lowest leaves near the ground.",
                 "Spots grow into round brown patches with target-like rings; the tissue around them often turns yellow.",
                 "Badly infected leaves turn brown and drop, or hang dry on the stem."],
    "cause": "The fungi Alternaria solani and Alternaria tomatophila; they survive in infected plant debris and soil and spread in wet weather or heavy dew.",
    "prevention": ["Grow resistant varieties where available.",
                   "Leave about two years before planting tomato, potato or pepper in the same place again.",
                   "Mulch the soil under plants so soil does not splash onto lower leaves."],
    "practices": ["Water at the base of the plant (drip or careful hand watering) and keep leaves dry.",
                  "Improve airflow: stake or trellis plants, remove weeds, space plants well.",
                  "Remove spotted leaves early (no more than one third of the plant) and wash hands and tools after touching them.",
                  EXPERT],
    "sources": [UMN + "early-blight-in-tomato-and-potato"],
}
late_blight = {
    "symptoms": ["Large dark brown blotches with a green-gray edge, not limited by the leaf veins.",
                 "Blotches spread quickly through leaflets and stems, leaving large areas of dry brown foliage.",
                 "In humid weather a thin, powdery white growth appears on infected leaves and stems."],
    "cause": "Phytophthora infestans, a water mold that favours cool, damp weather and spreads by airborne spores; it often arrives on infected seed tubers or transplants.",
    "prevention": ["Use healthy, disease-free seed tubers and transplants; grow resistant varieties where available.",
                   "Plant where no tomato, potato, pepper or eggplant has grown for the past 3-4 years.",
                   "Destroy leftover potato cull piles and volunteer plants before the season."],
    "practices": ["Scout plants regularly, especially in cool wet weather, and remove diseased leaves.",
                  "Keep leaves dry: drip or soaker-hose watering in the morning; stake and space plants for airflow.",
                  "Late blight spreads to neighbouring fields fast: report a suspected case to a local agricultural expert promptly.",
                  EXPERT],
    "sources": [UMN + "late-blight"],
}


def healthy(crop, sources, extra):
    return {"crop": crop, "disease": "Healthy leaf",
            "symptoms": ["Leaf shows none of the disease signs this tool recognises (spots, blotches, rings, pustules or mold).",
                         "Keep checking: new spots usually appear first on older, lower leaves."],
            "cause": "Not applicable (healthy plant).",
            "prevention": extra["prevention"],
            "practices": extra["practices"],
            "sources": list(sources)}


KB = {
    "Tomato___Early_blight": {"crop": "Tomato", "disease": "Early blight", **early_blight},
    "Tomato___Late_blight": {"crop": "Tomato", "disease": "Late blight", **late_blight},
    "Tomato___Leaf_Mold": {
        "crop": "Tomato", "disease": "Leaf mold",
        "symptoms": ["Pale greenish-yellow spots without sharp edges on the upper side of older leaves.",
                     "Olive-green to brown velvety mold on the underside of the leaf, below the spots.",
                     "Spots merge and turn brown; leaves wither but often stay attached."],
        "cause": "The fungus Passalora fulva; it needs very humid air (above about 85%), so it mainly occurs in greenhouses and tunnels.",
        "prevention": ["Lower humidity: ventilate greenhouses and tunnels with vents, fans or rolled-up sides.",
                       "Keep greenhouse night temperature above outside temperature so dew does not form on leaves.",
                       "Clean stakes, ties and structures, and remove crop residue at the end of the season."],
        "practices": ["Use drip irrigation and avoid wetting the foliage.",
                      "Space, stake or prune plants so air moves between them.",
                      "Resistant varieties may help but protect against only some strains: try them on a small scale first.",
                      EXPERT],
        "sources": [UMN + "tomato-leaf-mold"]},
    "Tomato___healthy": healthy("Tomato", [GROW + "growing-tomatoes", UMN + "early-blight-in-tomato-and-potato"], {
        "prevention": ["Buy transplants without spots on their leaves.",
                       "Rotate: do not plant tomatoes where tomatoes, potatoes, peppers or eggplants grew in recent years."],
        "practices": ["Give vining plants room (about 2-3 feet each way) so air flows.",
                      "Water at the base and keep the leaves as dry as possible."]}),
    "Potato___Early_blight": {"crop": "Potato", "disease": "Early blight", **early_blight},
    "Potato___Late_blight": {"crop": "Potato", "disease": "Late blight", **late_blight},
    "Potato___healthy": healthy("Potato", [GROW + "growing-potatoes"], {
        "prevention": ["Plant certified seed tubers from a reliable supplier.",
                       "Choose a spot without tomato, potato, pepper, eggplant or tomatillo for the past 3-4 years."],
        "practices": ["Keep soil evenly moist, especially early in growth.",
                      "Hill soil up along the plants as they grow."]}),
    "Corn___Common_rust": {
        "crop": "Corn", "disease": "Common rust",
        "symptoms": ["Small pale flecks that become powdery, brick-red pustules about 3 mm long.",
                     "Pustules are scattered or clustered on both leaf surfaces and turn black as they age.",
                     "Tissue around heavy infections yellows and dies; badly infected leaves can die."],
        "cause": "The fungus Puccinia sorghi; spores are carried long distances by wind, and humid weather with mild nights favours it.",
        "prevention": ["Grow resistant hybrids.",
                       "It is seldom serious in hybrid field corn; watch seed and sweet corn more closely."],
        "practices": ["Scout leaves from mid-season and note how fast pustules increase.", EXPERT],
        "sources": [CPN + "common-rust-of-corn"]},
    "Corn___Northern_Leaf_Blight": {
        "crop": "Corn", "disease": "Northern leaf blight",
        "symptoms": ["Long cigar-shaped lesions (about 2-15 cm), gray-green at first, then pale gray or tan.",
                     "Usually starts on the lower leaves; dark gray spores make lesions look dirty in moist weather.",
                     "Severely affected leaves can die completely."],
        "cause": "The fungus Setosphaeria turcica; it survives in corn residue and spreads by wind and splashing water during long wet periods.",
        "prevention": ["Grow resistant hybrids where the disease is a problem.",
                       "Rotate crops and reduce corn residue left on the surface."],
        "practices": ["Scout the lower leaves for expanding lesions, especially after long spells of leaf wetness.", EXPERT],
        "sources": [CPN + "northern-corn-leaf-blight-of-corn"]},
    "Corn___Gray_leaf_spot": {
        "crop": "Corn", "disease": "Gray leaf spot",
        "symptoms": ["Long, narrow, rectangular tan lesions (up to about 5 cm) that later turn gray.",
                     "Lesions are bounded by the leaf veins but can join and kill whole leaves.",
                     "Appears first on lower leaves a few weeks before tasselling."],
        "cause": "The fungus Cercospora zeae-maydis; it survives in corn residue and is favoured by warm, very humid weather.",
        "prevention": ["Grow resistant hybrids.",
                       "Rotate away from corn and reduce residue; disease is often worse in corn following corn."],
        "practices": ["Scout lower leaves before tasselling during warm humid spells.", EXPERT],
        "sources": [CPN + "gray-leaf-spot-of-corn"]},
    "Corn___healthy": healthy("Corn", [GROW + "growing-sweet-corn", CPN + "gray-leaf-spot-of-corn", CPN + "northern-corn-leaf-blight-of-corn"], {
        "prevention": ["Rotate fields and manage residue to keep leaf-disease fungi from building up.",
                       "Choose varieties with disease resistance suited to your area."],
        "practices": ["Plant in blocks of at least four rows for good pollination.",
                      "Scout lower leaves regularly; leaf-spot diseases usually appear there first."]}),
    "Pepper_bell___Bacterial_spot": {
        "crop": "Bell pepper", "disease": "Bacterial spot",
        "symptoms": ["Small (under about 3 mm) brown, round spots on pepper leaves, without a yellow halo.",
                     "Spots can also appear on stems and the fruit calyx; fruit spots are raised, brown and scabby.",
                     "Worst in warm, humid weather with frequent rain or overhead watering."],
        "cause": "Xanthomonas bacteria (four related species); they arrive mainly on infected seed or transplants and spread by splashing water, hands and tools.",
        "prevention": ["Use seed from a reputable supplier and transplants without spots; grow resistant pepper varieties.",
                       "Plant where no tomato, potato, pepper or eggplant has grown for the past 3-4 years."],
        "practices": ["Remove leaves with spots, especially in wet humid periods.",
                      "Water at the base in the morning so leaves dry quickly; space and stake plants for airflow.",
                      "Remove or bury plants at the end of the season; avoid eating fruit with spots.",
                      EXPERT],
        "sources": [UMN + "bacterial-spot-of-tomato-and-pepper"]},
    "Pepper_bell___healthy": healthy("Bell pepper", [GROW + "growing-peppers", UMN + "bacterial-spot-of-tomato-and-pepper"], {
        "prevention": ["Buy transplants without leaf spots.",
                       "Transplant only after nights stay above about 10 C (50 F)."],
        "practices": ["Mulch to keep soil moisture and reduce weeds.",
                      "Water at the base of the plant and keep leaves dry."]}),
}

if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "kb" / "diseases.json"
    out.write_text(json.dumps(KB, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", out, len(KB), "entries")
