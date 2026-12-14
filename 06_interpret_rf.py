"""Interpret the uncalibrated random forests saved by 05_weighted_rf_holdout.py.

Inputs relative to the repository root:
    WaterAnalysisRawData.csv (header only)
    combined_analysis_output/prepared_daily_data.csv
    combined_analysis_output/weighted_final_rf/rf_model_combined.joblib
    combined_analysis_output/weighted_final_rf/rf_model_observed_only.joblib

Outputs in combined_analysis_output/weighted_final_rf for each arm:
    SHAP ranking, feature pairs, permutation repeats and summary (CSV)
    Beeswarm, block permutation and dependence plots (PNG and SVG)

Rank features by mean absolute positive-class SHAP value across development
days after the initial 28 days. Use up to 20 top features for dependence
panels and permutation. The original dependence filenames retain "top12".

Shuffle complete 14-day blocks 200 times per feature, leaving trailing days
in place. Score Brier increases on recorded development days only. Results
include training days and are descriptive. The 5th and 95th percentiles
summarize permutation variability and do not estimate population uncertainty.

Dependencies: numpy, pandas, joblib, scikit-learn, matplotlib, shap.
"""

from pathlib import Path
import hashlib
import joblib
import numpy as np
import pandas as pd

DATA_FOLDER = Path(__file__).resolve().parent
OUT = DATA_FOLDER / 'combined_analysis_output' / 'weighted_final_rf'
MAX_LAG = 28

INPUT = DATA_FOLDER / 'combined_analysis_output' / 'prepared_daily_data.csv'
input_sha256 = hashlib.sha256(INPUT.read_bytes()).hexdigest()
df = pd.read_csv(INPUT, parse_dates=['Timestamp']).sort_values('Timestamp').reset_index(drop=True)
if df.Timestamp.duplicated().any() or not df.Timestamp.diff().dropna().eq(pd.Timedelta(days=1)).all():
    raise ValueError('Prepared daily data have duplicate or missing dates.')
raw_cols = pd.read_csv(DATA_FOLDER / 'WaterAnalysisRawData.csv', nrows=0).columns.tolist()
cols = [c for c in raw_cols if c not in ['Timestamp', 'turbidity_bottom_FTUeq']]
cols += [f'turbidity_bottom_FTUeq_{p}' for p in ['night', 'morning', 'afternoon', 'evening']]
water = df[cols].apply(pd.to_numeric, errors='coerce')
pieces = []
for k in range(1, MAX_LAG + 1):
    pieces.append(water.shift(k).add_suffix(f'_lag{k}'))
past = water.shift(1)
for k in range(1, MAX_LAG + 1):
    pieces.append(past.rolling(k, min_periods=1).mean().add_suffix(f'_mean{k}'))
    pieces.append(past.rolling(k, min_periods=1).std(ddof=0).add_suffix(f'_std{k}'))
X = pd.concat(pieces, axis=1).replace([np.inf, -np.inf], np.nan)


def interpret(ARM):
    import numpy as np
    import pandas as pd

    saved = joblib.load(OUT / f'rf_model_{ARM}.joblib')
    if saved.get('summary', {}).get('input_sha256') != input_sha256:
        raise ValueError(f'The prepared data changed since fitting {ARM}; rerun the final RF script.')
    if list(X.columns) != list(saved['feature_columns']):
        raise ValueError('Feature columns differ from the fitted model; use the same prepared data.')
    imp = saved['imputer']
    base = saved['forest']
    chosen = saved['selected_indices']
    # SHAP and block permutation importance
    # ============================================================

    import shap
    import matplotlib.pyplot as plt
    from sklearn.metrics import brier_score_loss

    N_FEATURES_TO_PLOT = 20
    N_PERMUTATIONS = 200
    BLOCK_LENGTH = 14
    PERMUTATION_SEED = 123

    # Development dates after the initial 28-day lag period.
    development_indices = np.arange(MAX_LAG, len(df))

    # Apply the imputer fitted during final-model training.
    # Keep the features in exactly the order used to fit the forest.
    X_development = imp.transform(X.iloc[development_indices])[:, chosen]

    feature_names = X.columns[chosen].tolist()

    X_development_df = pd.DataFrame(X_development, columns=feature_names)

    # ============================================================
    # A. SHAP beeswarm
    # ============================================================

    # Explain the fitted Random Forest, before probability calibration.
    explainer = shap.TreeExplainer(base)

    shap_values = explainer.shap_values(X_development_df)

    # SHAP output differs between versions:
    # - older versions may return a list, one array per class;
    # - newer versions may return an array with a class dimension.
    if isinstance(shap_values, list):
        shap_positive = np.asarray(shap_values[1])
    else:
        shap_values = np.asarray(shap_values)

        if shap_values.ndim == 3:
            # Expected shape:
            # observations × features × classes
            if shap_values.shape[2] != 2:
                raise ValueError(f'Unexpected SHAP output shape: {shap_values.shape}')
            shap_positive = shap_values[:, :, 1]

        elif shap_values.ndim == 2:
            shap_positive = shap_values

        else:
            raise ValueError(f'Unexpected SHAP output shape: {shap_values.shape}')

    if shap_positive.shape != X_development_df.shape:
        raise ValueError(
            'SHAP values do not match the development feature matrix: '
            f'{shap_positive.shape} versus {X_development_df.shape}'
        )

    mean_abs_shap = np.abs(shap_positive).mean(axis=0)

    shap_ranking = (
        pd.DataFrame(
            {
                'feature': feature_names,
                'mean_absolute_shap': mean_abs_shap,
            }
        )
        .sort_values('mean_absolute_shap', ascending=False)
        .reset_index(drop=True)
    )

    number_to_plot = min(N_FEATURES_TO_PLOT, len(feature_names))

    shap_ranking.to_csv(OUT / f'rf_shap_ranking_{ARM}.csv', index=False)

    shap.summary_plot(shap_positive, X_development_df, max_display=number_to_plot, show=False)

    plt.tight_layout()

    plt.savefig(OUT / f'rf_shap_beeswarm_{ARM}.png', dpi=300, bbox_inches='tight')

    plt.savefig(OUT / f'rf_shap_beeswarm_{ARM}.svg', bbox_inches='tight')

    plt.show()

    # ============================================================
    # B. Block permutation importance
    # ============================================================

    # Evaluate Brier score only where infection status was recorded.
    # Permutations are applied across the complete daily development
    # matrix so the blocks represent consecutive calendar days.
    observed_outcome = df.loc[development_indices, 'observed_presence'].reset_index(drop=True)

    observed_mask = observed_outcome.notna().to_numpy()

    if not observed_mask.any():
        raise ValueError('No recorded development outcomes are available for permutation importance.')

    y_observed = observed_outcome[observed_mask].astype(int).to_numpy()

    baseline_probabilities = base.predict_proba(X_development)[:, 1]

    baseline_brier = brier_score_loss(y_observed, baseline_probabilities[observed_mask])

    # Select the same features shown in the SHAP plot.
    top_features = shap_ranking['feature'].head(number_to_plot).tolist()

    feature_indices = {name: feature_names.index(name) for name in top_features}

    rng = np.random.default_rng(PERMUTATION_SEED)

    n_days = len(X_development)

    # Only complete 14-day blocks are shuffled. Any remaining days
    # at the end stay in place.
    n_complete_blocks = n_days // BLOCK_LENGTH

    if n_complete_blocks < 2:
        raise ValueError('There are fewer than two complete 14-day blocks.')

    complete_length = n_complete_blocks * BLOCK_LENGTH

    permutation_rows = []

    for feature in top_features:
        column_index = feature_indices[feature]

        print('Permuting:', feature, flush=True)

        original_values = X_development[:, column_index]

        full_blocks = original_values[:complete_length].reshape(n_complete_blocks, BLOCK_LENGTH)

        for repeat in range(N_PERMUTATIONS):
            block_order = rng.permutation(n_complete_blocks)

            permuted_values = original_values.copy()

            permuted_values[:complete_length] = full_blocks[block_order].reshape(-1)

            X_permuted = X_development.copy()

            X_permuted[:, column_index] = permuted_values

            permuted_probabilities = base.predict_proba(X_permuted)[:, 1]

            permuted_brier = brier_score_loss(y_observed, permuted_probabilities[observed_mask])

            permutation_rows.append(
                {
                    'feature': feature,
                    'permutation': repeat + 1,
                    'brier_increase': (permuted_brier - baseline_brier),
                }
            )

    permutation_results = pd.DataFrame(permutation_rows)

    permutation_results.to_csv(OUT / f'rf_block_permutation_repeats_{ARM}.csv', index=False)

    importance_summary = (
        permutation_results.groupby('feature')['brier_increase']
        .agg(
            mean='mean',
            lower=lambda x: x.quantile(0.05),
            upper=lambda x: x.quantile(0.95),
        )
        .reset_index()
    )

    # Keep the same ranking order as the SHAP beeswarm.
    importance_summary['feature'] = pd.Categorical(
        importance_summary['feature'], categories=top_features, ordered=True
    )

    importance_summary = importance_summary.sort_values('feature').reset_index(drop=True)

    importance_summary.to_csv(OUT / f'rf_block_permutation_summary_{ARM}.csv', index=False)

    # Plot permutation importance
    fig, ax = plt.subplots(figsize=(9, max(5, number_to_plot * 0.35)))

    plot_data = importance_summary.iloc[::-1]

    positions = np.arange(len(plot_data))

    ax.barh(positions, plot_data['mean'], color='steelblue', alpha=0.8)

    # Show the 5th–95th percentiles of the permutation results.
    # Draw the intervals explicitly: the mean need not lie inside
    # this percentile range in a skewed distribution.
    for position, row in enumerate(plot_data.itertuples(index=False)):
        ax.plot([row.lower, row.upper], [position, position], color='black', linewidth=1.2)

    ax.set_yticks(positions)
    ax.set_yticklabels(plot_data['feature'])

    ax.axvline(0, color='black', linewidth=0.8)

    ax.set_xlabel('Increase in Brier score after block permutation')

    ax.set_ylabel('Feature')

    ax.set_title('14-day block permutation importance')

    plt.tight_layout()

    fig.savefig(OUT / f'rf_block_permutation_{ARM}.png', dpi=300, bbox_inches='tight')

    fig.savefig(OUT / f'rf_block_permutation_{ARM}.svg', bbox_inches='tight')

    plt.show()

    print('\nBaseline Brier score:', baseline_brier)

    print('Recorded days used for permutation scoring:', int(observed_mask.sum()))

    print('SHAP and permutation results saved in:', OUT)
    # ============================================================
    # Figure 5: SHAP dependence plots
    # Raw-value labels shown at quantile-bin positions
    # ============================================================

    from matplotlib.colors import LinearSegmentedColormap, Normalize

    N_FEATURES = min(20, len(shap_ranking))
    N_QUANTILE_BINS = 20

    features_to_plot = shap_ranking['feature'].head(N_FEATURES).tolist()
    feature_names = X_development_df.columns.tolist()

    n_columns = 4
    n_rows = int(np.ceil(N_FEATURES / n_columns))

    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(20, 4 * n_rows),
        squeeze=False,
        constrained_layout=True,
    )

    cmap = LinearSegmentedColormap.from_list(
        'blue_violet_red',
        ['#0088ff', '#6a29a6', '#ff084a'],
        N=256,
    )

    selected_pairs = []

    for panel, feature in enumerate(features_to_plot):
        ax = axes.flat[panel]
        feature_index = feature_names.index(feature)

        x_raw = X_development_df[feature].to_numpy(dtype=float)
        y_shap = shap_positive[:, feature_index]

        # Select a secondary feature for the colour scale.
        interaction_order = shap.utils.approximate_interactions(
            feature_index,
            shap_positive,
            X_development_df.to_numpy(),
        )

        interaction_candidates = [int(index) for index in interaction_order if int(index) != feature_index]

        if interaction_candidates:
            interaction_index = interaction_candidates[0]
            interaction_name = feature_names[interaction_index]
            colour_values = X_development_df.iloc[:, interaction_index].to_numpy(dtype=float)

            colour_low, colour_high = np.nanpercentile(colour_values, [5, 95])

            norm = (
                Normalize(vmin=colour_low, vmax=colour_high, clip=True)
                if colour_low < colour_high
                else None
            )
        else:
            interaction_name = None
            colour_values = None
            norm = None

        selected_pairs.append(
            {
                'feature': feature,
                'colour_feature': interaction_name,
            }
        )

        # Assign observations to quantile bins.
        finite = np.isfinite(x_raw) & np.isfinite(y_shap)

        if not finite.any():
            ax.text(
                0.5,
                0.5,
                'No finite values',
                ha='center',
                va='center',
                transform=ax.transAxes,
            )
            ax.set_title(feature, fontsize=12)
            continue

        edges = np.unique(
            np.quantile(
                x_raw[finite],
                np.linspace(0, 1, N_QUANTILE_BINS + 1),
            )
        )

        if len(edges) < 2:
            ax.text(
                0.5,
                0.5,
                'Feature is constant',
                ha='center',
                va='center',
                transform=ax.transAxes,
            )
            ax.set_title(feature, fontsize=12)
            continue

        n_bins = len(edges) - 1
        bin_index = np.searchsorted(edges, x_raw, side='right') - 1
        bin_index = np.clip(bin_index, 0, n_bins - 1)
        quantile_x = bin_index + 0.5

        # Plot all individual observations.
        if colour_values is not None:
            points = ax.scatter(
                quantile_x[finite],
                y_shap[finite],
                c=colour_values[finite],
                cmap=cmap,
                norm=norm,
                s=40,
                alpha=0.75,
                linewidths=0,
            )

            colour_bar = fig.colorbar(points, ax=ax, pad=0.02)
            colour_bar.set_label(interaction_name, fontsize=12)
        else:
            ax.scatter(
                quantile_x[finite],
                y_shap[finite],
                color='steelblue',
                s=12,
                alpha=0.75,
                linewidths=0,
            )

        # Mean SHAP value in each bin.
        bin_means = np.full(n_bins, np.nan)

        for bin_id in range(n_bins):
            in_bin = finite & (bin_index == bin_id)
            if in_bin.any():
                bin_means[bin_id] = np.mean(y_shap[in_bin])

        ax.plot(
            np.arange(n_bins) + 0.5,
            bin_means,
            color='black',
            linewidth=1.8,
        )

        ax.axhline(
            0,
            color='black',
            linestyle='--',
            linewidth=0.8,
            alpha=0.6,
        )

        # Show approximate raw values instead of bin numbers.
        tick_bins = np.unique(np.linspace(0, n_bins - 1, num=min(6, n_bins)).round().astype(int))

        bin_midpoints = (edges[:-1] + edges[1:]) / 2

        ax.set_xticks(tick_bins + 0.5)
        ax.set_xticklabels(
            [f'{bin_midpoints[index]:.3g}' for index in tick_bins],
            fontsize=12,
        )

        ax.set_xlim(0, n_bins)
        ax.set_xlabel('Approximate feature value')
        ax.set_ylabel('SHAP value')
        ax.set_title(feature, fontsize=12)

    # Hide unused panels.
    for panel in range(N_FEATURES, n_rows * n_columns):
        axes.flat[panel].set_visible(False)

    # Save the feature pairs and figure.
    pairs = pd.DataFrame(selected_pairs)

    pairs.to_csv(
        OUT / f'rf_shap_feature_pairs_{ARM}.csv',
        index=False,
    )

    fig.savefig(
        OUT / f'rf_shap_dependence_top12_{ARM}.png',
        dpi=300,
        bbox_inches='tight',
    )

    fig.savefig(
        OUT / f'rf_shap_dependence_top12_{ARM}.svg',
        bbox_inches='tight',
    )

    plt.show()

    print('Feature pairs used in the figure:')
    print(pairs.to_string(index=False))


for arm in ['combined', 'observed_only']:
    print(f'Interpreting {arm}...', flush=True)
    interpret(arm)
