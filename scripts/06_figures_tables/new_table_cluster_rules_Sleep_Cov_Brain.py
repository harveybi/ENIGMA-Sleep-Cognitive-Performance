from enigma_sleep_cognition.paths import PROJECT_ROOT
import re
import json
from pathlib import Path

import pandas as pd

# %%
"""
Supp Table 5 (Stroop) and 6 (memory): SkopeRules of the SHAP-derived subgroups in Greifswald (Sleep_Cov_Brain model).
Rules are learned on the 844 original input features (rules_raw/ of finalize_SHAP_cluster_Sleep_Cov_Brain_spectral.py);
precision and recall are the out-of-bag values of the primary rule (rules_[0]), as in the Sleep_Cov tables.
"""
# -------------------------------
# Config
# -------------------------------
MODEL_DIR = Path(PROJECT_ROOT + "/Code/Out-of-sample_validation/models")
MODEL = "AutoGluon_no_DK"
FEATURE_COMB = "Sleep_Cov_Brain"
RUN_ID = "spectral_umap_844_20260924"
TABLES = {"Stroop": "Supp_Table_5", "Memory": "Supp_Table_6"}

OUT_DIR = MODEL_DIR / MODEL / "SHAP_cluster_rules_publication"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OPERATORS = {'<=': '≤', '>=': '≥', '<': '<', '>': '>'}
NONIMAGING = {'Age_at_Scan': 'Age', 'SEX': 'Sex', 'BMI': 'BMI', 'Depression_score': 'Depressive score',
              'PSG_Sleep_Dur': 'PSG sleep duration', 'PSG_Sleep_Eff': 'PSG sleep efficiency',
              'Self_Sleep_Dur': 'Self-reported sleep duration', 'Self_Sleep_Eff': 'Self-reported sleep efficiency'}


# %%
# -------------------------------
# Rule text
# -------------------------------
def feature_label(feature):
    """Readable name: Schaefer parcel + (CT/SA), ASEG structure + (vol)."""
    if feature in NONIMAGING:
        return NONIMAGING[feature]
    parcel = re.fullmatch(r'(LH|RH)_(.+)_(thickness|area)', feature)
    if parcel:
        return f"{parcel.group(1)} {parcel.group(2).replace('_', ' ')} ({'CT' if parcel.group(3) == 'thickness' else 'SA'})"
    side = re.fullmatch(r'(Left|Right)-(.+)', feature)
    name = f"{side.group(1)} {side.group(2)}" if side else feature
    return f"{name.replace('-', ' ').replace('Inf Lat Vent', 'inferior lateral ventricle')} (vol)"

def format_threshold(feature, value):
    # age in years; brain features are fractions of the summed parcels (CT/SA) or of eTIV (volumes)
    return f"{value:.1f}" if feature in NONIMAGING else f"{value:#.3g}"   # '#' keeps trailing zeros (0.00140)

def rule_text(conditions):
    """Age first; a lower and an upper bound on the same feature become one range."""
    by_feature = {}
    for part in conditions:
        by_feature.setdefault(part['feature'], []).append(part)
    order = sorted(by_feature, key=lambda f: f != 'Age_at_Scan')
    terms = []
    for feature in order:
        parts = by_feature[feature]
        label = feature_label(feature)
        lower = [p for p in parts if p['operator'] in ('>', '>=')]
        upper = [p for p in parts if p['operator'] in ('<', '<=')]
        if len(lower) == 1 and len(upper) == 1:
            low_op = '<' if lower[0]['operator'] == '>' else '≤'
            terms.append(f"{format_threshold(feature, lower[0]['threshold'])} {low_op} {label} "
                         f"{OPERATORS[upper[0]['operator']]} {format_threshold(feature, upper[0]['threshold'])}")
        else:
            terms += [f"{label} {OPERATORS[p['operator']]} {format_threshold(feature, p['threshold'])}" for p in parts]
    return ", ".join(terms)


# %%
# -------------------------------
# Tables
# -------------------------------
for target, table_name in TABLES.items():
    rules_dir = (MODEL_DIR / MODEL / target / FEATURE_COMB / "SHAP_clustering/all_features_SHIP" / RUN_ID / "rules_raw")
    primary = pd.read_csv(rules_dir / "primary_rules.csv")
    with open(rules_dir / "exact_rule_conditions.json") as f:
        conditions = {rule['rule_id']: rule['conditions'] for rule in json.load(f)}

    table = pd.DataFrame({
        'Cluster': primary['cluster'],
        'Rules': [rule_text(conditions[rule_id]) for rule_id in primary['rule_id']],
        'Precision': primary['oob_precision'].map('{:.2f}'.format),
        'Recall (coverage)': primary['oob_recall'].map('{:.2f}'.format),
        'Participants number': primary['tp'] + primary['fn'],   # cluster size in Greifswald
    })
    out = OUT_DIR / f"{MODEL}_{FEATURE_COMB}_{table_name}_{target}_cluster_rules.csv"
    table.to_csv(out, index=False, encoding='utf-8-sig')   # BOM so that Excel shows ≤ correctly
    print(f"\n{table_name} ({target}):")
    print(table.to_string(index=False))
    print(f"saved {out}")
