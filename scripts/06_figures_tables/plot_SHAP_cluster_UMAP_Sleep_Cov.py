from enigma_sleep_cognition.paths import PROJECT_ROOT
import os
import sys
import argparse
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

import umap.umap_ as umap
import matplotlib as mpl
if '--show' not in sys.argv:
    mpl.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import warnings
# Ignore FutureWarning in the whole script
warnings.filterwarnings("ignore", category=FutureWarning)

sns.set_context("paper")
# Tell Matplotlib: “Whenever I ask for sans-serif, try Arial first”
mpl.rcParams['font.family']      = 'sans-serif'
mpl.rcParams['font.sans-serif']  = ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans']
mpl.rcParams['svg.fonttype']     = 'none'   # keep text editable in the svg files

# %%
# Argument parsing
parser = argparse.ArgumentParser(description='UMAP of the Sleep_Cov SHAP values coloured by the Greifswald subgroups, '
                                             'drawn like the UMAP panel of selected_PCA_UMAP (Sleep_Cov_Brain).')
parser.add_argument('--show', action='store_true', help='Display figures as well as saving them.')
args = parser.parse_args()
targets = ['Stroop', 'Memory']
feature_comb = 'Sleep_Cov'
print("\nStarting UMAP of the Sleep_Cov subgroups.\n")

# %%
code_path = Path(PROJECT_ROOT + '/Code/Out-of-sample_validation')
model_paths = {t: code_path / f'models/AutoGluon/{t}/{feature_comb}' for t in targets}
# Greifswald subgroups (numbered from 1) written by plot_SHAP-IQ_networks_publication_Sleep_Cov.py
output_path = code_path / 'models/AutoGluon/SHAP-IQ_publication_Sleep_Cov'

# same embedding as the earlier Sleep_Cov UMAP (new_plot_SHAP_IQ_Sleep_Cov.py)
UMAP_PARAMS = dict(n_components=2, n_neighbors=40, min_dist=0.1, metric="euclidean", random_state=42)

# %%
for t in targets:
    with open(model_paths[t] / 'SHAP/explanation_train_set_train.pkl', 'rb') as f:
        explanation = pickle.load(f)
    members = pd.read_csv(output_path / t / 'members_SHIP.csv')
    if len(members) != len(explanation.values):
        raise ValueError(f'{t}: members and SHAP values differ in length.')
    labels = members['cluster'].to_numpy()
    xy = umap.UMAP(**UMAP_PARAMS).fit_transform(explanation.values)

    fig, ax = plt.subplots(figsize=(7, 6))
    for c in sorted(np.unique(labels)):
        mask = labels == c
        ax.scatter(xy[mask, 0], xy[mask, 1], s=12, color=plt.get_cmap('tab20')(c - 1),
                   alpha=0.75, label=f'C{c} (n={mask.sum()})')
    ax.set(title='UMAP (visualization only)', xlabel='UMAP 1', ylabel='UMAP 2')
    ax.legend(frameon=False)
    fig.suptitle(f'{t} | spectral, k={len(np.unique(labels))} | Clustering fitted in {explanation.values.shape[1]} signed SHAP dimensions')
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out = output_path / t / 'selected_UMAP.png'
    fig.savefig(out, dpi=300, bbox_inches='tight')
    fig.savefig(out.with_suffix('.svg'), bbox_inches='tight')
    plt.show() if args.show else None
    plt.close(fig)
    print(f"saved {out} (+ .svg)")

print("\nDone! UMAP of the Sleep_Cov subgroups.")
print("Current date and time: ", datetime.now().strftime("%d-%m-%Y %H:%M:%S"))
