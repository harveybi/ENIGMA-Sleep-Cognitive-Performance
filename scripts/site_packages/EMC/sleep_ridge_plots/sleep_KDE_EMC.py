import os
import sys

import argparse
import json
import time
import numpy as np
import pandas as pd
import statsmodels
import statsmodels.api as sm
from pathlib import Path
from datetime import datetime

import matplotlib as mpl
if '--show' not in sys.argv:
    mpl.use('Agg')
import matplotlib.pyplot as plt
from ridgeplot import ridgeplot

import warnings
# Ignore FutureWarning in the whole script
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings('ignore', category=pd.errors.SettingWithCopyWarning)

# Tell Matplotlib: “Whenever I ask for sans-serif, try Arial first”
mpl.rcParams['font.family']      = 'sans-serif'
mpl.rcParams['font.sans-serif']  = ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans']
mpl.rcParams['svg.fonttype']     = 'none'   # keep text editable in the svg files

# %%
"""
Sleep distributions of the EMC cohort for the ridge plots of the sleep features

What this script does (no participant-level data leaves EMC):
  1. checks that the KDE reproduces the reference values of this package (same KDE as the ridgeplot library we use
     for the other cohorts);
  2. loads the EMC data with the same filtering and unit conversion as the EMC validation (participants with a Stroop
     score);
  3. estimates the density (KDE) of each sleep feature on a fixed grid, with the same settings as for the other cohorts;
  4. writes the density curves, a summary table and a check figure;
  5. draws the complete sleep ridge plots: the EMC curves together with the curves of the other cohorts (in this
     package, density curves only).

Results to send back are written to <output_dir>/share_back/ (density curves, aggregate tables and figures only).
"""
parser = argparse.ArgumentParser(description='Sleep feature densities of EMC for the sleep ridge plots.')
parser.add_argument('--project_root', type=str, default='/home/hnguyen/ENIGMA-Sleep',
                    help='Folder that contains lib/ and the EMC data file.')
parser.add_argument('--data_file', type=str, default=None,
                    help='EMC data csv (default: <project_root>/EMC_dataset_renamed_2910.csv).')
parser.add_argument('--package_dir', type=str, default=None,
                    help='Folder with the KDE settings of this package (default: ship_files next to this script).')
parser.add_argument('--output_dir', type=str, default=None,
                    help='Output folder (default: <project_root>/results/sleep_KDE_EMC).')
parser.add_argument('--show', action='store_true', help='Display figures as well as saving them.')
args = parser.parse_args()

site = 'EMC'
site_name = 'Rotterdam'   # name of EMC in the ridge plots
project_root = Path(args.project_root)
data_file = Path(args.data_file) if args.data_file else project_root / 'EMC_dataset_renamed_2910.csv'
package_dir = Path(args.package_dir) if args.package_dir else Path(__file__).resolve().parent / 'ship_files'
output_dir = Path(args.output_dir) if args.output_dir else project_root / 'results/sleep_KDE_EMC'
share_dir = output_dir / 'share_back'
ridge_dir = share_dir / 'ridge_plots'
ridge_dir.mkdir(parents=True, exist_ok=True)

print(f"\nStarting sleep KDE for {site} ({datetime.now().strftime('%d-%m-%Y %H:%M:%S')}).")
for name, path in [('data', data_file), ('package', package_dir), ('output', output_dir)]:
    print(f"  {name:8s}: {path}")
started = time.time()

# %%
"""
1. KDE settings of the package; check that the KDE gives the reference values
"""
with open(package_dir / 'kde_settings.json') as f:
    kde_settings = json.load(f)


def estimate_density(values, setting):
    """
    Gaussian KDE on the fixed grid of a feature (same call as in the ridgeplot library: statsmodels, FFT).
    """
    points = np.linspace(setting['x_min'], setting['x_max'], kde_settings['n_points'])
    dens = sm.nonparametric.KDEUnivariate(np.asarray(values, dtype=float))
    dens.fit(kernel=kde_settings['kernel'], fft=kde_settings['fft'], bw=setting['bandwidth'])
    return points, dens.evaluate(points)


probe = kde_settings['probe_check']
_, probe_density = estimate_density(probe['samples'], kde_settings['features'][probe['feature']])
probe_diff = np.abs(probe_density - np.asarray(probe['expected_density'])).max()
if not np.isfinite(probe_diff) or probe_diff > probe['tolerance']:
    raise ValueError(f'The KDE does not reproduce the reference values (statsmodels {statsmodels.__version__}); '
                     'please report this together with your statsmodels version.')
print(f"KDE check passed: statsmodels {statsmodels.__version__}, max difference {probe_diff:.1e}.")

# %%
"""
2. EMC data: same filtering and unit conversion as the EMC validation
"""
sys.path.append(str(project_root / 'lib'))
import utils

sleep_dur_cols = ['PSG_Sleep_Dur', 'Self_Sleep_Dur']
sleep_eff_cols = ['PSG_Sleep_Eff', 'Self_Sleep_Eff']
sleep_cols = sleep_dur_cols + sleep_eff_cols

df_EMC = pd.read_csv(data_file)
missing_cols = [c for c in ['Stroop_Test'] + sleep_cols if c not in df_EMC.columns]
if missing_cols:
    raise ValueError(f'Columns missing in the EMC data file: {", ".join(missing_cols)}.')
df_EMC = df_EMC.dropna(subset=['Stroop_Test']).reset_index(drop=True)
df_EMC[sleep_cols] = df_EMC[sleep_cols].astype('float64')
df_EMC = utils.convert_units(df_EMC, sleep_dur_cols, sleep_eff_cols)
n = len(df_EMC)
print(f"EMC participants with a Stroop score: {n}.")

# units after conversion: sleep duration in hours, sleep efficiency as a fraction
for col in sleep_dur_cols:
    if df_EMC[col].notna().any() and not 2 <= df_EMC[col].median() <= 14:
        raise ValueError(f'{col}: median {df_EMC[col].median():.2f} after conversion, expected hours. Please check the unit.')
for col in sleep_eff_cols:
    if df_EMC[col].notna().any() and not 0.2 <= df_EMC[col].median() <= 1.2:
        raise ValueError(f'{col}: median {df_EMC[col].median():.2f} after conversion, expected a fraction (0-1). Please check the unit.')

# %%
"""
3. Density of each sleep feature on the fixed grid, and a summary table
"""
min_n = kde_settings['min_n']
df_KDE_list = []
summary_rows = []
for col in sleep_cols:
    setting = kde_settings['features'][col]
    values = df_EMC[col].dropna() * setting['scale']
    summary = {'feature': col, 'unit': setting['unit'], 'n': len(values), 'n_missing': n - len(values)}

    # skip features with too few values
    if len(values) < min_n:
        print(f"  {col:15s}: {len(values)} values (fewer than {min_n}), skipped.")
        summary_rows.append(summary)
        continue

    summary.update({
        'mean': values.mean(),
        'std': values.std(),
        'q25': values.quantile(0.25),
        'median': values.median(),
        'q75': values.quantile(0.75),
        'n_outside_grid': int(((values < setting['x_min']) | (values > setting['x_max'])).sum()),
    })
    summary_rows.append(summary)

    points, density = estimate_density(values, setting)
    df_KDE_list.append(pd.DataFrame({'Dataset': site_name, 'feature': col, 'n': len(values),
                                     'x': points, 'density': density}))
    print(f"  {col:15s}: n={len(values)}, mean={summary['mean']:.2f} {setting['unit']}, "
          f"SD={summary['std']:.2f}, outside the grid: {summary['n_outside_grid']}.")

if not df_KDE_list:
    raise ValueError(f'No sleep feature has at least {min_n} values.')
df_KDE = pd.concat(df_KDE_list, ignore_index=True)
df_summary = pd.DataFrame(summary_rows)

df_KDE.to_csv(share_dir / f'sleep_KDE_{site}.csv', index=False)
df_summary.to_csv(share_dir / f'sleep_summary_{site}.csv', index=False)

# %%
"""
4. Check figure: density of each sleep feature (EMC color of the ridge plots)
"""
fig, axes = plt.subplots(2, 2, figsize=(8, 6))
for ax, col in zip(axes.flat, sleep_cols):
    setting = kde_settings['features'][col]
    df_col = df_KDE[df_KDE['feature'] == col]
    if df_col.empty:
        ax.set_axis_off()
        continue
    ax.fill_between(df_col['x'], df_col['density'], color='#F3A3A7', alpha=0.6)
    ax.plot(df_col['x'], df_col['density'], color='black', linewidth=1)
    ax.set_xlim(setting['x_min'], setting['x_max'])
    ax.set_xlabel(setting['label'], fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title(f"n={int(df_summary.loc[df_summary['feature'] == col, 'n'].iloc[0])}", fontsize=12)
    ax.tick_params(labelsize=10)
    ax.spines[['top', 'right']].set_visible(False)
plt.suptitle(f'Sleep features of {site}', fontsize=14)
plt.tight_layout()
plt.savefig(share_dir / f'sleep_KDE_{site}.png', format='png', dpi=300)
plt.savefig(share_dir / f'sleep_KDE_{site}.svg', format='svg')
if args.show:
    plt.show()
plt.close()

# %%
"""
5. Complete sleep ridge plots: EMC and the other cohorts (same layout as our age ridge plot)
"""
df_KDE_other_sites = pd.read_csv(package_dir / 'sleep_KDE_other_sites.csv')
df_KDE_all = pd.concat([df_KDE_other_sites, df_KDE], ignore_index=True)
site_colors = kde_settings['sites']   # site order and colors of the ridge plots


def ridge_plot_densities(save_path, df_KDE_all, feature, setting):
    """
    Ridge plot of a sleep feature from the density curves of all sites (layout of ridge_plot_new in our scripts).
    """
    # -----------------------------
    # Local font-size constants
    # -----------------------------
    FS_TICK = 10
    FS_LABEL = 12

    # sites with this feature, in the order of the ridge plots
    df_feature = df_KDE_all[df_KDE_all['feature'] == feature]
    category_order = [s for s in site_colors if s in df_feature['Dataset'].unique()]
    densities = [[list(zip(df_feature.loc[df_feature['Dataset'] == s, 'x'],
                           df_feature.loc[df_feature['Dataset'] == s, 'density']))] for s in category_order]
    # reversed, as in the age ridge plot (row-index colormode takes the first row from the end of the color list)
    color_palette = [site_colors[s] for s in category_order][::-1]

    # Generate the ridge plot
    fig = ridgeplot(
        densities=densities,
        colorscale=color_palette,
        colormode="row-index",
        opacity=0.6,
        labels=category_order,
        spacing=5 / 9,
    )

    # Customize
    fig.update_layout(
        height=350,
        width=350,
        font=dict(
            family="Arial",
            size=FS_TICK,
            color="black",
        ),
        plot_bgcolor="white",
        xaxis_title=setting['label'],
        xaxis_title_font=dict(size=FS_LABEL),
        yaxis_title_font=dict(size=FS_LABEL),
        xaxis_tickvals=np.arange(setting['x_min'], setting['x_max'] + setting['x_step'], setting['x_step']),
        xaxis_range=[setting['x_min'], setting['x_max']],
        xaxis_gridcolor="rgba(0, 0, 0, 0.1)",
        yaxis_gridcolor="rgba(0, 0, 0, 0.1)",
        showlegend=False,
    )

    # html always works; svg/png need kaleido (and Chrome)
    fig.write_html(save_path / f"{feature}_ridge_plot.html")
    try:
        fig.write_image(save_path / f"{feature}_ridge_plot.svg")
        fig.write_image(save_path / f"{feature}_ridge_plot.png")
        return True
    except Exception as e:
        error_line = str(e).strip().splitlines()[0] if str(e).strip() else ''
        print(f"  {feature}: svg/png not saved ({type(e).__name__}: {error_line}); the html file is saved.")
        return False


image_saved = {}
for col in df_KDE['feature'].unique():
    image_saved[col] = ridge_plot_densities(ridge_dir, df_KDE_all, col, kde_settings['features'][col])
print(f"Ridge plots saved in {ridge_dir} (svg/png: {sum(image_saved.values())} of {len(image_saved)}).")

# %%
# run report
run_report = {
    'site': site,
    'date': datetime.now().strftime('%d-%m-%Y %H:%M:%S'),
    'data_file': data_file.name,
    'n_participants': n,
    'features': {row['feature']: int(row['n']) for row in summary_rows},
    'skipped_features': [row['feature'] for row in summary_rows if row['n'] < min_n],
    'kde_check_max_difference': float(probe_diff),
    'ridge_plot_svg_png_saved': image_saved,
    'versions': {'python': sys.version.split()[0], 'statsmodels': statsmodels.__version__,
                 'numpy': np.__version__, 'pandas': pd.__version__},
    'run_time_seconds': round(time.time() - started, 1),
}
with open(share_dir / f'run_report_{site}.json', 'w') as f:
    json.dump(run_report, f, indent=2)

print(f"\nDone! Please send back the folder {share_dir} (density curves, aggregate tables and figures only).")
