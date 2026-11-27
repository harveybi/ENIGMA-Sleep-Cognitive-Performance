from enigma_sleep_cognition.paths import PROJECT_ROOT
import os
import sys
import argparse
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

import matplotlib as mpl
if '--show' not in sys.argv:
    mpl.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import shapiq
from shapiq.interaction_values import aggregate_interaction_values

import warnings
# Ignore FutureWarning in the whole script
warnings.filterwarnings("ignore", category=FutureWarning)

# same plot settings as Results_making/new_plot_SHAP_IQ_Sleep_Cov.py (style of the current Fig 6/7)
sns.set_context("paper")
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans']
sns.set_theme(style="ticks", rc={"axes.spines.right": False, "axes.spines.top": False})

FS_TITLE = 14
DEFAULT_FIGSIZE_SQ = (3.6, 3.0)

LABEL_REPLACEMENTS = {
    "Age_at_Scan": "Age",
    "Self_Sleep_Dur": "Self Sleep Duration",
    "Self_Sleep_Eff": "Self Sleep Efficiency",
    "PSG_Sleep_Dur": "PSG Sleep Duration",
    "PSG_Sleep_Eff": "PSG Sleep Efficiency",
    "Depression_score": "Depressive Score",
}

# %%
# Argument parsing
parser = argparse.ArgumentParser(description='Sleep_Cov SHAP-IQ networks in the style of the current Fig 6/7 (shapiq si_graph_plot), '
                                             'with the external subgroups assigned with the correct sex coding.')
parser.add_argument('--show', action='store_true', help='Display figures as well as saving them.')
args = parser.parse_args()
targets = ['Stroop', 'Memory']
feature_comb = 'Sleep_Cov'
print("\nStarting Sleep_Cov SHAP-IQ networks (old style).\n")

# %%
code_path = Path(PROJECT_ROOT + '/Code/Out-of-sample_validation')
model_paths = {t: code_path / f'models/AutoGluon/{t}/{feature_comb}' for t in targets}
# subgroup members written by plot_SHAP-IQ_networks_publication_Sleep_Cov.py (Greifswald clusters checked against
# Supplementary Tables 5/6; external cohorts: exactly one rule, sex kept as 1 = male / 2 = female)
members_path = code_path / 'models/AutoGluon/SHAP-IQ_publication_Sleep_Cov'

SITES = {'Stroop': ['Liege', 'VETSA'], 'Memory': ['KI']}
SITE_LABEL = {'Liege': 'Liège', 'VETSA': 'San Diego', 'KI': 'Stockholm'}
IVS_FILE = {'SHIP': 'ivs_SHIP_SHIP.pkl', 'Liege': 'ivs_SHIP_Liege.pkl', 'VETSA': 'ivs_SHIP_VETSA.pkl', 'KI': 'ivs_SHIP_KI.pkl'}

with open(code_path / 'feature_lists.pkl', 'rb') as f:
    feature_lists = pickle.load(f)
feature_names = feature_lists[0] + feature_lists[1]     # Sleep + Cov, order of the SHAP-IQ players

# %%
def plot_si_graph(iv_obj, feature_names: list[str], title: str,
                  fig_size=DEFAULT_FIGSIZE_SQ, out=None, show=False,
                  size_factor: float = 1.0, min_max_interactions: tuple | None = (-1, 1)):
    """SHAP-IQ network plot with controllable figure size and pretty labels (as in new_plot_SHAP_IQ_Sleep_Cov.py)."""
    pretty = [LABEL_REPLACEMENTS.get(n, n) for n in feature_names]
    fig, ax = shapiq.si_graph_plot(
        interaction_values=iv_obj,
        feature_names=pretty,
        show=False,
        min_max_order=(1, 2),
        size_factor=size_factor,
        min_max_interactions=min_max_interactions,
    )
    if fig_size is not None:
        fig.set_size_inches(fig_size[0], fig_size[1], forward=True)

    for txt in ax.texts:
        txt.set_fontsize(10)

    ax.set_title(title, fontsize=FS_TITLE-2, pad=20)
    fig.tight_layout()
    if out:
        p = Path(out)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=300, bbox_inches="tight")
        fig.savefig(p.with_suffix(".svg"), bbox_inches="tight")
        print(f"saved {p} (+ .svg)")
    if show:
        plt.show()
    plt.close(fig)

# %%
for t in targets:
    output_path = members_path / t / 'old_style'
    output_path.mkdir(parents=True, exist_ok=True)

    # Greifswald: cluster-mean networks, fixed interaction scale (-1, 1) as in the current Fig 6a/7a
    with open(model_paths[t] / 'shapiq' / IVS_FILE['SHIP'], 'rb') as f:
        ivs = pickle.load(f)
    members = pd.read_csv(members_path / t / 'members_SHIP.csv')
    if len(members) != len(ivs):
        raise ValueError(f'{t} Greifswald: members and SHAP-IQ values differ in length.')
    for cl in sorted(members['cluster'].unique()):
        idx = np.where(members['cluster'] == cl)[0]
        iv_avg = aggregate_interaction_values([ivs[i] for i in idx], aggregation="mean")
        plot_si_graph(iv_avg, feature_names, title=f"Cluster {cl} – mean interaction network (n={len(idx)})",
                      out=output_path / f"network_cluster_{cl}.png", show=args.show)

    # external cohorts: networks per assigned subgroup, interaction scale per figure as in the current Fig 6b-c/7b
    for site in SITES[t]:
        with open(model_paths[t] / 'shapiq' / IVS_FILE[site], 'rb') as f:
            ivs = pickle.load(f)
        members = pd.read_csv(members_path / t / f'members_{site}.csv')
        if len(members) != len(ivs):
            raise ValueError(f'{t} {site}: members and SHAP-IQ values differ in length.')
        for cl in sorted(members.loc[members['assignment_status'] == 'unique', 'assigned_cluster'].unique()):
            idx = np.where(members['assigned_cluster'] == cl)[0]
            iv_avg = aggregate_interaction_values([ivs[i] for i in idx], aggregation="mean")
            plot_si_graph(iv_avg, feature_names, title=f"{SITE_LABEL[site]} – Cluster {cl} (n={len(idx)})",
                          out=output_path / f"network_{SITE_LABEL[site].replace('è', 'e').replace(' ', '')}_cluster_{cl}.png",
                          show=args.show, min_max_interactions=None)

print("\nDone! Sleep_Cov SHAP-IQ networks (old style).")
print("Current date and time: ", datetime.now().strftime("%d-%m-%Y %H:%M:%S"))
