import os
import sys

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
import seaborn as sns
import shap
import shapiq
import pickle
from datetime import datetime

from sklearn.cluster import SpectralClustering

import umap.umap_ as umap

import warnings
# Ignore FutureWarning in the whole script
warnings.filterwarnings("ignore", category=FutureWarning)

import seaborn as sns
sns.set_context("paper")

import matplotlib as mpl
# Tell Matplotlib: “Whenever I ask for sans-serif, try Arial first”
mpl.rcParams['font.family']      = 'sans-serif'
mpl.rcParams['font.sans-serif']  = ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans']

# %%
# Argument parsing
parser = argparse.ArgumentParser(description='SHAP-IQ for AutoGluon, SHIP_Trend dataset.')
parser.add_argument('feature_comb', type=str, help='''Name of the feature combination to be used.
    Available combinations are:
    - Sleep: Uses sleep features only.
    - Cov: Uses covariates only.
    - Sleep_Cov: Uses sleep features combined with covariates.
    - Sleep_Shuffle_Cov: Uses sleep features (shuffled) and covariates.
    - Brain: Uses brain features only.
    - Sleep_Cov_Brain: Uses sleep features, covariates, and brain features.
    - Sleep_Cov_Brain_Shuffle: Uses sleep features, covariates, and brain features (shuffled).
    - Sleep_APOE: Uses sleep features and APOE4.
    - Sleep_APOE_Shuffle: Uses sleep features (shuffled) and APOE4.
    - Sleep_Cov_APOE: Uses sleep features, covariates, and APOE4.
    - Sleep_Cov_APOE_Shuffle: Uses sleep features, covariates (shuffled), and APOE4.
    - Sleep_Cov_Brain_APOE: Uses sleep features, covariates, brain features, and APOE4.
    - Sleep_Cov_Brain_APOE_Shuffle: Uses sleep features, covariates, brain features (shuffled), and APOE4.
''')

parser.add_argument('target', type=str, help='''Name of the target to be predicted.
    Available targets are:
    - Stroop: Stroop_Test
    - Memory: Memory_Test
    - Stroop_rgo_age: Stroop_rgo_age
    - Memory_rgo_age: Memory_rgo_age
''')

args = parser.parse_args()
feature_comb = args.feature_comb
target = args.target

print(f"\nStarting SHAP-IQ for AutoGluon pipeline for {target} prediction with feature combination {feature_comb}.\n")

# %%
data_save_path = '/data/project/sleep_ENIGMA_Cognition/Codes/ENIGMA_Sleep_Cognitive/Data/'
results_path = f'/data/project/sleep_ENIGMA_Cognition/Codes/ENIGMA_Sleep_Cognitive/Results/AutoGluon/{target}/SHIP_Trend/'

df_SHIP = pd.read_csv(data_save_path + 'SHIP_Trend_dataset_renamed.csv')
df_SHIP = df_SHIP.dropna(subset=['Stroop_Test', 'Memory_Test'])

"""
Define feature lists
"""
Sleep = ['PSG_Sleep_Dur', 'PSG_Sleep_Eff', 'Self_Sleep_Dur', 'Self_Sleep_Eff', 'Depression_score']
Cov = ['Age_at_Scan', 'SEX', 'BMI']
APOE4 = ['APOE4']
TIV = 'EstimatedTotalIntraCranialVol'

columns = df_SHIP.columns.tolist()
Thickness_DK = columns[columns.index('lh_bankssts_thickness'):columns.index('rh_insula_thickness') + 1]
Thickness_Schaefer = columns[columns.index('LH_Vis_1_thickness'):columns.index('RH_Default_pCunPCC_9_thickness') + 1]
Area_DK = columns[columns.index('lh_bankssts_area'):columns.index('rh_insula_area') + 1]
Area_Schaefer = columns[columns.index('LH_Vis_1_area'):columns.index('RH_Default_pCunPCC_9_area') + 1]
Subcortical = columns[columns.index('Left-Lateral-Ventricle'):columns.index('CC_Anterior') + 1]

targets = ['Stroop_Test', 'Memory_Test']

X_dict = {
    'Sleep': Sleep,
    'Cov': Cov,
    'Sleep_Cov': Sleep + Cov,
    'Sleep_Shuffle_Cov': Sleep + Cov,
    'Brain': Thickness_DK + Thickness_Schaefer + Area_DK + Area_Schaefer + Subcortical,
    'Sleep_Cov_Brain': Sleep + Cov + Thickness_DK + Thickness_Schaefer + Area_DK + Area_Schaefer + Subcortical,
    'Sleep_Cov_Brain_Shuffle': Sleep + Cov + Thickness_DK + Thickness_Schaefer + Area_DK + Area_Schaefer + Subcortical,
    'Sleep_APOE': Sleep + APOE4,
    'Sleep_APOE_Shuffle': Sleep + APOE4,
    'Sleep_Cov_APOE': Sleep + Cov + APOE4,
    'Sleep_Cov_APOE_Shuffle': Sleep + Cov + APOE4,
    'Sleep_Cov_Brain_APOE': Sleep + Cov + Thickness_DK + Thickness_Schaefer + Area_DK + Area_Schaefer + Subcortical + APOE4,
    'Sleep_Cov_Brain_APOE_Shuffle': Sleep + Cov + Thickness_DK + Thickness_Schaefer + Area_DK + Area_Schaefer + Subcortical + APOE4
}

y_dict = {
    'Stroop': 'Stroop_Test',
    'Memory': 'Memory_Test',
    'Stroop_rgo_age': 'Stroop_rgo_age',
    'Memory_rgo_age': 'Memory_rgo_age'
}

X = X_dict[feature_comb]
y = y_dict[target]

# %%
case_results_path = results_path + f"{feature_comb}/"
SHAP_path = case_results_path + 'SHAP/'
shapiq_path = case_results_path + 'shapiq/'

SHAP_clustering_path = case_results_path + 'SHAP_clustering_new/'
os.makedirs(SHAP_clustering_path, exist_ok=True)
net_dir = SHAP_clustering_path + "cluster_networks/"
os.makedirs(net_dir, exist_ok=True)

# load saved shap value by pickle
print(f"\nLoading SHAP-IQ values for {feature_comb}, {target}.\n")
ivs_saved_path = shapiq_path + 'ivs_SHIP_SHIP.pkl'
with open(ivs_saved_path, 'rb') as f:
    ivs = pickle.load(f)

# load saved shap value by pickle
print(f"\nLoading SHAP values for {feature_comb}, {target}.\n")
shap_values_saved_path = SHAP_path + 'explanation_train_set_train.pkl'
with open(shap_values_saved_path, 'rb') as f:
    explanation_train_set_train = pickle.load(f)

explanation = explanation_train_set_train

# %%
"""
Start of the SHAP value clustering
"""
print("\nExtracting SHAP values array and creating DataFrame...")

# Check if 'explanation' is the expected SHAP Explanation object
if hasattr(explanation, 'values') and hasattr(explanation, 'feature_names'):
    # Extract the SHAP values array
    shap_values_array = explanation.values
    # Extract the feature names from the explanation object (safer)
    feature_names_from_exp = explanation.feature_names

    # Optional: Sanity check shapes and feature name consistency
    print(f"Extracted SHAP values shape: {shap_values_array.shape}")
    print(f"Number of feature names in explanation object: {len(feature_names_from_exp)}")
    if shap_values_array.shape[1] != len(feature_names_from_exp):
        print(f"Warning: Mismatch between SHAP values columns ({shap_values_array.shape[1]}) and feature names count ({len(feature_names_from_exp)}). Using names from explanation object.")
        # Potentially add more robust error handling here if needed

    # Create the DataFrame using the extracted values and feature names
    try:
        shap_df = pd.DataFrame(shap_values_array, columns=feature_names_from_exp)
        print("\nSuccessfully created shap_df DataFrame:")
        print(shap_df.head())
    except Exception as e:
        print(f"\nError creating DataFrame even after extracting values: {e}")
        # Add fallback or further debugging if needed
        # Maybe try casting names to list: columns=list(feature_names_from_exp)

# Handle edge case where 'explanation' might be a list (e.g., multi-output)
elif isinstance(explanation, list) and len(explanation) > 0:
    print("Warning: Explanation object is a list. Assuming multi-output and using index 0.")
    # You might need to adjust the index [0] depending on your specific multi-output case
    first_output_exp = explanation[0]
    if hasattr(first_output_exp, 'values') and hasattr(first_output_exp, 'feature_names'):
        shap_values_array = first_output_exp.values
        feature_names_from_exp = first_output_exp.feature_names
        print(f"Extracted SHAP values shape (output 0): {shap_values_array.shape}")
        print(f"Number of feature names in explanation object (output 0): {len(feature_names_from_exp)}")
        try:
            shap_df = pd.DataFrame(shap_values_array, columns=feature_names_from_exp)
            print("\nSuccessfully created shap_df DataFrame (from output 0):")
            print(shap_df.head())
        except Exception as e:
            print(f"\nError creating DataFrame from list item: {e}")
    else:
        print("Error: Item in explanation list doesn't appear to be a valid SHAP Explanation object.")

# Handle case where 'explanation' might already be just a numpy array (less likely with modern SHAP)
elif isinstance(explanation, np.ndarray):
     print("Warning: 'explanation' appears to be a raw NumPy array. Using list X for columns.")
     shap_values_array = explanation
     if shap_values_array.shape[1] == len(X):
         feature_names_for_df = X
         try:
             shap_df = pd.DataFrame(shap_values_array, columns=feature_names_for_df)
             print("\nSuccessfully created shap_df DataFrame from NumPy array:")
             print(shap_df.head())
         except Exception as e:
             print(f"\nError creating DataFrame from numpy array: {e}")
     else:
         print(f"Error: NumPy array columns ({shap_values_array.shape[1]}) don't match length of X ({len(X)}).")

else:
    print("Error: Loaded 'explanation' object is not a recognized SHAP Explanation object or NumPy array.")

# %%
# if 'Brain' in feature_comb, reduce the dimensions of the brain features' SHAP values
if 'Brain' in feature_comb:
    # Select the brain features from the DataFrame
    brain_features = shap_df[Thickness_DK + Thickness_Schaefer + Area_DK + Area_Schaefer + Subcortical]

    # Apply UMAP to reduce dimensions to 10 components
    reducer = umap.UMAP(n_components=10, random_state=42)
    reduced_brain_features = reducer.fit_transform(brain_features)
    # Create a DataFrame with the reduced features
    reduced_brain_df = pd.DataFrame(reduced_brain_features, columns=[f'UMAP_{i+1}' for i in range(10)])
    # Concatenate the reduced features with the original DataFrame
    shap_df = pd.concat([shap_df, reduced_brain_df], axis=1)
    # Drop the original brain features
    shap_df = shap_df.drop(columns=Thickness_DK + Thickness_Schaefer + Area_DK + Area_Schaefer + Subcortical)
    # Print the new shape of the DataFrame
    print(f"New shape of shap_df after UMAP reduction: {shap_df.shape}")


# %%
"""
Final clustering: Spectral clustering (same settings as the original script), k chosen per target
"""
# Using all SHAP features for clustering
X_embed = shap_df.values

k_final_dict = {
    'Stroop': 4,
    'Memory': 5
}
k_final = k_final_dict.get(target, 5)
spec = SpectralClustering(
    n_clusters=k_final,
    affinity="nearest_neighbors",
    n_neighbors=15,
    assign_labels="kmeans",
    random_state=42
)
labels_final = spec.fit(X_embed).labels_.astype(str)

print(f"\nSpectral clustering (k={k_final}) cluster sizes:")
for cl in np.unique(labels_final):
    print(f"  – Cluster {cl}: N={(labels_final == cl).sum():3d}")

# save the labels so the grouping can be checked against the original outputs
labels_csv = SHAP_clustering_path + f"cluster_labels_spectral_k{k_final}.csv"
pd.DataFrame({"row_index": np.arange(len(labels_final)),
              "Cluster": labels_final}).to_csv(labels_csv, index=False)
print(f"saved {labels_csv}")

# ivs rows must match the rows that were clustered
assert len(ivs) == len(labels_final), \
    f"ivs ({len(ivs)}) and cluster labels ({len(labels_final)}) differ in length"
assert ivs[0].n_players == len(X), \
    f"ivs n_players ({ivs[0].n_players}) does not match len(X) ({len(X)})"

# %%
"""
Strength and direction consistency of the 1st- and 2nd-order SHAP-IQ values.
    strength    = mean(|φ|)                  → node size / edge width
    consistency = mean(φ) / mean(|φ|) ∈ [-1, 1] → colour (hue = direction, depth = consistency)
"""
# -------------------------------------------------------------
# 1st- and 2nd-order arrays for every subject
# -------------------------------------------------------------
first_all  = np.stack([iv.get_n_order_values(1) for iv in ivs])   # (n, F)
second_all = np.stack([iv.get_n_order_values(2) for iv in ivs])   # (n, F, F)

def strength_consistency(values):
    """
    Parameters
    ----------
    values : ndarray (n_subjects, ...)
        Per-subject SHAP-IQ values of one order.
    Returns
    -------
    strength    : mean(|φ|) over subjects
    signed      : mean(φ)   over subjects
    consistency : signed / strength, 0 where strength == 0
    """
    strength = np.abs(values).mean(axis=0)
    signed   = values.mean(axis=0)
    consistency = np.divide(signed, strength,
                            out=np.zeros_like(signed), where=strength > 0)
    return strength, signed, consistency

# -------------------------------------------------------------
# summaries for all subjects and for every cluster
# -------------------------------------------------------------
label_set = [cl for cl in np.unique(labels_final) if cl != "-1"]
groups = {"all": np.arange(len(ivs))}
for cl in label_set:
    groups[cl] = np.where(labels_final == cl)[0]

summary = {}      # {group: dict(s1, m1, r1, s2, m2, r2, n)}
for grp, idx in groups.items():
    s1, m1, r1 = strength_consistency(first_all[idx])
    s2, m2, r2 = strength_consistency(second_all[idx])
    summary[grp] = dict(s1=s1, m1=m1, r1=r1, s2=s2, m2=m2, r2=r2, n=len(idx))

# shared scale → node / edge sizes are comparable across all figures
iu = np.triu_indices(len(X), k=1)
node_max = max(np.max(v["s1"]) for v in summary.values())
edge_max = max(np.max(v["s2"][iu]) for v in summary.values())
print(f"\nShared scale: node_max = {node_max:.4g} | edge_max = {edge_max:.4g}")

# %%
"""
Save the values behind the network plots
"""
rows_1, rows_2 = [], []
for grp, v in summary.items():
    for i, feat in enumerate(X):
        rows_1.append(dict(group=grp, n=v["n"], feature=feat,
                           strength=v["s1"][i], signed_mean=v["m1"][i],
                           consistency=v["r1"][i]))
    for i, j in zip(*iu):
        rows_2.append(dict(group=grp, n=v["n"], feature_i=X[i], feature_j=X[j],
                           strength=v["s2"][i, j], signed_mean=v["m2"][i, j],
                           consistency=v["r2"][i, j]))

first_csv  = SHAP_clustering_path + "network_values_first_order.csv"
second_csv = SHAP_clustering_path + "network_values_second_order.csv"
pd.DataFrame(rows_1).to_csv(first_csv, index=False)
pd.DataFrame(rows_2).to_csv(second_csv, index=False)
print(f"saved {first_csv}")
print(f"saved {second_csv}")

# %%
"""
Network plot: size = strength, hue = direction, colour depth = direction consistency
"""
CMAP = mpl.colormaps["RdBu_r"]                    # blue → white → red
NORM = mpl.colors.Normalize(vmin=-1, vmax=1)      # consistency is always in [-1, 1]

R0             = 0.035     # node radius for strength = 0
R_SCALE        = 0.09      # extra radius for strength = node_max
EDGE_MAX_WIDTH = 12        # line width for strength = edge_max
TOP_N_EDGES    = None if len(X) <= 30 else 20   # keep large feature sets readable

def plot_consistency_network(s1, r1, s2, r2, feature_names, node_max, edge_max,
                             title, out, top_n_edges=None):
    """
    Circular interaction network.
    Nodes : radius ∝ mean(|1st order|), colour = consistency of 1st order.
    Edges : width  ∝ mean(|2nd order|), colour = consistency of 2nd order.
    """
    n_feat = len(feature_names)
    angles = np.pi / 2 - 2 * np.pi * np.arange(n_feat) / n_feat
    xy = np.column_stack([np.cos(angles), np.sin(angles)])

    fig, ax = plt.subplots(figsize=(7, 7))

    # ── edges (weakest first, so strong edges are on top) ─────────────
    iu_ = np.triu_indices(n_feat, k=1)
    pairs = [(i, j) for i, j in zip(*iu_) if s2[i, j] > 0]
    pairs.sort(key=lambda p: s2[p])
    if top_n_edges is not None:
        pairs = pairs[-top_n_edges:]
    for i, j in pairs:
        ax.plot(xy[[i, j], 0], xy[[i, j], 1],
                color=CMAP(NORM(r2[i, j])),
                linewidth=EDGE_MAX_WIDTH * s2[i, j] / edge_max,
                solid_capstyle="round", zorder=1)

    # ── nodes ─────────────────────────────────────────────────────────
    for k in range(n_feat):
        radius = R0 + R_SCALE * s1[k] / node_max
        ax.add_patch(Circle(xy[k], radius=radius,
                            facecolor=CMAP(NORM(r1[k])),
                            edgecolor="#666666", linewidth=0.6, zorder=2))

    # ── labels just outside the circle ────────────────────────────────
    for k, name in enumerate(feature_names):
        lx, ly = 1.22 * xy[k]
        ha = "center" if abs(xy[k, 0]) < 0.1 else ("left" if xy[k, 0] > 0 else "right")
        ax.text(lx, ly, name, ha=ha, va="center", fontsize=9)

    ax.set_xlim(-1.7, 1.7); ax.set_ylim(-1.45, 1.45)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=13, pad=10)

    # ── colour bar: direction consistency ─────────────────────────────
    sm = mpl.cm.ScalarMappable(cmap=CMAP, norm=NORM)
    cbar = fig.colorbar(sm, ax=ax, orientation="horizontal",
                        fraction=0.035, pad=0.02, shrink=0.6)
    cbar.set_ticks([-1, 0, 1])
    cbar.set_ticklabels(["−1\nconsistently negative", "0\nmixed", "+1\nconsistently positive"])
    cbar.set_label("Direction consistency  mean(φ) / mean(|φ|)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    # ── size legends: node strength & edge strength ───────────────────
    # marker size is in points: convert node radius (data units) → points
    fig.canvas.draw()
    pts_per_unit = (ax.transData.transform((1, 0))[0]
                    - ax.transData.transform((0, 0))[0]) * 72 / fig.dpi
    node_handles = [
        Line2D([], [], marker="o", linestyle="None", color="#bbbbbb",
               markeredgecolor="#666666",
               markersize=2 * (R0 + R_SCALE * f) * pts_per_unit,
               label=f"{node_max * f:.3g}")
        for f in [0.25, 0.5, 1.0]
    ]
    edge_handles = [
        Line2D([], [], color="#bbbbbb", linewidth=EDGE_MAX_WIDTH * f,
               label=f"{edge_max * f:.3g}")
        for f in [0.25, 0.5, 1.0]
    ]
    leg1 = ax.legend(handles=node_handles, title="Node: mean |1st order|",
                     loc="upper left", bbox_to_anchor=(-0.02, 1.0),
                     frameon=False, fontsize=8, title_fontsize=8,
                     labelspacing=2.2, borderpad=1.2, handletextpad=1.8)
    ax.add_artist(leg1)
    ax.legend(handles=edge_handles, title="Edge: mean |2nd order|",
              loc="upper right", bbox_to_anchor=(1.02, 1.0),
              frameon=False, fontsize=8, title_fontsize=8, handlelength=3)

    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.show(); plt.close()
    print(f"saved {out}")

# %%
"""
Network plot for every cluster
"""
for cl in label_set:
    v = summary[cl]
    out = f"{net_dir}cluster_{cl}_network.png"
    plot_consistency_network(
        v["s1"], v["r1"], v["s2"], v["r2"],
        feature_names = X,
        node_max      = node_max,
        edge_max      = edge_max,
        title         = f"Cluster {cl} – strength & consistency (n={v['n']})",
        out           = out,
        top_n_edges   = TOP_N_EDGES,
    )

# %%
"""
Network plot based on all subjects
"""
v = summary["all"]
out_all = SHAP_clustering_path + "network_all_subjects.png"
plot_consistency_network(
    v["s1"], v["r1"], v["s2"], v["r2"],
    feature_names = X,
    node_max      = node_max,
    edge_max      = edge_max,
    title         = f"All subjects – strength & consistency (n={v['n']})",
    out           = out_all,
    top_n_edges   = TOP_N_EDGES,
)
