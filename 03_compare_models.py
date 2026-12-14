"""Compare time-ordered models and make supplementary figures S1–S4.

Input: combined_analysis_output/prepared_daily_data.csv produced by
02_prepare_daily_data.py, plus WaterAnalysisRawData.csv in the repository root.
Output: combined_analysis_output/model_comparison_weighted/ (existing files replaced).

Observed-only and combined hard-label arms are analysed separately. In the
combined arm, unrecorded labels are thresholded forward-GAM probabilities.
The combined arm uses training-fold inverse-variance weights; the observed-only
arm assigns equal weight to all recorded training days. Soft-label modelling is
not implemented. All recorded validation and test days are scored equally.
The forward GAM's settings were chosen using development-period records, so
the combined arm may retain model-selection leakage. Zero logbook records are
assumed to indicate no visibly affected fish was recorded.

Each outer training period has its own inner chronological model/K selection;
imputation and three-model feature ranking are refitted in every inner training
split. The later outer test is evaluated only on observed days. No calibration
is used. The seasonal baseline uses sine/cosine of day of year, trained on
observed records only, and is compared on the same test dates. S4 shows INNER
selection scores, not independent outer-test performance. More negative days
or seasons cannot be created by adjusting folds; skipped splits are reported.
The t-1 baseline uses the previous calendar day's recorded status only when it
is available at prediction time. Its scores and all comparator scores on those
same days are saved separately. With a gap, this assumes daily outcome updates
remain available in the gap/test periods; it is not a fixed-origin forecast.
Dependencies: numpy, pandas, matplotlib, scipy, scikit-learn, lightgbm, xgboost.
"""

import re
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import kendalltau
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier

DATA_FOLDER = Path(__file__).resolve().parent
INPUT = DATA_FOLDER / 'combined_analysis_output' / 'prepared_daily_data.csv'
OUT = DATA_FOLDER / 'combined_analysis_output' / 'model_comparison_weighted'
MAX_LAG = 28
N_OUTER, N_INNER = 3, 2
GAP_DAYS = 0  # calendar days; use 28 for a separate sensitivity run
K_OPTIONS = [10, 20, 30, 40, 50]
SPACING = 14  # exclude another lag/window within +/-14 days in same family
SEED = 42
CLASSIFICATION_THRESHOLD = 0.5
MIN_VARIANCE = 1e-6
MODELS = ['RF', 'LGBM', 'XGB']
ARMS = {'observed_only': 'observed_presence', 'combined': 'combined_presence'}


def get_model(name, variant=0):
    if name == 'RF':
        # Variant 2 reproduces the original final forest configuration.
        if variant == 2:
            return RandomForestClassifier(
                n_estimators=1000,
                max_depth=3,
                min_samples_leaf=4,
                min_samples_split=2,
                max_features=0.5,
                bootstrap=True,
                criterion='gini',
                random_state=SEED,
                n_jobs=-1,
            )
        depth = [3, 5][variant]
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=depth,
            min_samples_leaf=4,
            max_features=0.5,
            random_state=SEED,
            n_jobs=-1,
        )
    depth = [3, 5][variant]
    if name == 'LGBM':
        return LGBMClassifier(
            n_estimators=150,
            max_depth=depth,
            num_leaves=[7, 15][variant],
            min_child_samples=4,
            verbosity=-1,
            random_state=SEED,
            n_jobs=1,
        )
    return XGBClassifier(
        n_estimators=150,
        max_depth=depth,
        learning_rate=0.05,
        min_child_weight=1,
        subsample=1,
        colsample_bytree=0.5,
        eval_metric='logloss',
        random_state=SEED,
        n_jobs=1,
    )


def variants(name):
    return [0, 1, 2] if name == 'RF' else [0, 1]


def spaced_order(names, scores):
    chosen, used = [], {}
    for i in np.argsort(-scores, kind='stable'):
        m = re.match(r'^(.*)_(lag|mean|std)(\d+)$', names[i])
        if m is None:
            continue
        key, day = (m.group(1), m.group(2)), int(m.group(3))
        if any(abs(day - old) <= SPACING for old in used.get(key, [])):
            continue
        chosen.append(int(i))
        used.setdefault(key, []).append(day)
    return chosen


def training_weights(frame, indices, arm):
    """Use recorded weight 1; downweight more uncertain estimated days.

    The variance reference is calculated only in this training split.
    """
    source = frame.loc[indices, 'outcome_source']
    if not source.isin(['observed', 'forward_gam']).all():
        raise ValueError('A training row has no valid outcome source.')
    weights = np.ones(len(indices), dtype=float)
    estimated = source.eq('forward_gam').to_numpy()
    if arm == 'observed_only' and estimated.any():
        raise ValueError('Observed-only training includes estimated days.')
    if not estimated.any():
        return weights, None
    variances = pd.to_numeric(frame.loc[indices, 'gam_probability_variance'], errors='coerce').to_numpy(
        dtype=float
    )
    v = variances[estimated]
    if not np.isfinite(v).all() or (v < 0).any():
        raise ValueError('Estimated training days have invalid GAM variance.')
    reference = max(float(np.median(v)), MIN_VARIANCE)
    weights[estimated] = np.minimum(1.0, reference / np.maximum(v, MIN_VARIANCE))
    return weights, reference


def fit_select(X, train, y, later, weights):
    """Median imputation and selector importances fitted only on train rows."""
    imputer = SimpleImputer(strategy='median', keep_empty_features=True)
    a = imputer.fit_transform(X.iloc[train])
    b = imputer.transform(X.iloc[later])
    all_importance = []
    for name in MODELS:
        m = get_model(name)
        m.fit(a, y, sample_weight=weights)
        v = np.asarray(m.feature_importances_, dtype=float)
        span = v.max() - v.min()
        all_importance.append((v - v.min()) / span if span > 0 else np.zeros_like(v))
    importance = np.asarray(all_importance)
    return a, b, importance, spaced_order(X.columns, importance.mean(axis=0))


def probability_metrics(y, p):
    return brier_score_loss(y, p), log_loss(y, np.clip(p, 1e-12, 1 - 1e-12), labels=[0, 1])


def fold_metrics(y, p):
    """Report observed-class denominators; undefined metrics remain blank."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    brier, loss = probability_metrics(y, p)
    tn, fp, fn, tp = confusion_matrix(y, p >= CLASSIFICATION_THRESHOLD, labels=[0, 1]).ravel()
    both = np.unique(y).size == 2
    return {
        'brier': brier,
        'log_loss': loss,
        'roc_auc': roc_auc_score(y, p) if both else np.nan,
        'average_precision': average_precision_score(y, p) if both else np.nan,
        'sensitivity': tp / (tp + fn) if tp + fn else np.nan,
        'specificity': tn / (tn + fp) if tn + fp else np.nan,
        'true_positive': int(tp),
        'false_negative': int(fn),
        'true_negative': int(tn),
        'false_positive': int(fp),
        'classification_threshold': CLASSIFICATION_THRESHOLD,
    }


def save_fig(fig, name):
    fig.savefig(OUT / (name + '.png'), dpi=300, bbox_inches='tight')
    fig.savefig(OUT / (name + '.svg'), bbox_inches='tight')
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT, parse_dates=['Timestamp']).sort_values('Timestamp').reset_index(drop=True)
    if 'outcome_source' not in df or 'gam_probability_variance' not in df:
        raise ValueError('Prepared data must include outcome_source and gam_probability_variance.')
    if df.empty or df.Timestamp.isna().any():
        raise ValueError('Prepared daily data are empty or contain missing dates.')
    if df.Timestamp.duplicated().any() or not df.Timestamp.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError('Prepared data must have one row per calendar day with no gaps.')
    for col in ARMS.values():
        if col not in df:
            raise ValueError(f'Missing outcome column: {col}')
        bad = df[col].notna() & ~df[col].isin([0, 1])
        if bad.any():
            raise ValueError(f'{col} must contain only 0, 1 or missing.')

    observed = df.observed_presence.notna()
    estimated = ~observed & df.combined_presence.notna()
    expected = np.select([observed, estimated], ['observed', 'forward_gam'], default='unavailable')
    if not df.outcome_source.eq(expected).all() or not df.loc[observed, 'observed_presence'].equals(
        df.loc[observed, 'combined_presence'].astype(df.observed_presence.dtype)
    ):
        raise ValueError('Inconsistent label sources or recorded outcomes.')

    # Explicit allowlist: predictor names come from water measurements, never from
    # outcome columns. The preparation script created four bottom-turbidity bins.
    raw = pd.read_csv(DATA_FOLDER / 'WaterAnalysisRawData.csv', dtype={'Timestamp': str})
    water_cols = raw.select_dtypes(include='number').columns.drop('turbidity_bottom_FTUeq').tolist()
    del raw
    if set(water_cols).intersection(df.loc[:, 'gam_density':].columns):
        raise ValueError('Water names overlap with outcome or GAM columns.')
    water_cols += [f'turbidity_bottom_FTUeq_{p}' for p in ['night', 'morning', 'afternoon', 'evening']]
    missing = [c for c in water_cols if c not in df.columns]
    if missing:
        raise ValueError(f'Prepared data lack water columns: {missing}')
    water = df[water_cols].apply(pd.to_numeric, errors='coerce')
    pieces = []
    for k in range(1, MAX_LAG + 1):
        pieces.append(water.shift(k).add_suffix(f'_lag{k}'))
    past = water.shift(1)
    for k in range(1, MAX_LAG + 1):
        pieces.append(past.rolling(k, min_periods=1).mean().add_suffix(f'_mean{k}'))
        pieces.append(past.rolling(k, min_periods=1).std(ddof=0).add_suffix(f'_std{k}'))
    X = pd.concat(pieces, axis=1).replace([np.inf, -np.inf], np.nan)
    angle = 2 * np.pi * (df.Timestamp.dt.dayofyear.to_numpy() - 1) / 365.25
    season = np.column_stack([np.sin(angle), np.cos(angle)])
    positions = np.arange(MAX_LAG, len(df))
    outer = TimeSeriesSplit(n_splits=N_OUTER, gap=GAP_DAYS)
    inner_rows, outer_rows, pred_rows, importance_rows, selected_rows, skipped = [], [], [], [], [], []
    matched_rows, final_selected_rows, weight_rows = [], [], []

    for fold, (it, iv) in enumerate(outer.split(positions), 1):
        outer_train, outer_test = positions[it], positions[iv]
        test = outer_test[df.loc[outer_test, 'observed_presence'].notna().to_numpy()]
        if len(test) == 0:
            skipped.append({'fold': fold, 'arm': 'both', 'reason': 'No observed outer test days'})
            continue
        y_test = df.loc[test, 'observed_presence'].astype(int).to_numpy()
        observed_train = outer_train[df.loc[outer_train, 'observed_presence'].notna().to_numpy()]
        y_obs_train = df.loc[observed_train, 'observed_presence'].astype(int).to_numpy()
        for arm, label in ARMS.items():
            candidates = {(m, k, v): [] for m in MODELS for k in K_OPTIONS for v in variants(m)}
            temp_rows = []
            failed = None
            inner = TimeSeriesSplit(n_splits=N_INNER, gap=GAP_DAYS)
            try:
                inner_splits = list(inner.split(outer_train))
            except ValueError as exc:
                skipped.append({'fold': fold, 'arm': arm, 'reason': str(exc)})
                continue
            for inner_fold, (ii, jj) in enumerate(inner_splits, 1):
                train_days, val_days = outer_train[ii], outer_train[jj]
                tr = train_days[df.loc[train_days, label].notna().to_numpy()]
                va = val_days[df.loc[val_days, 'observed_presence'].notna().to_numpy()]
                obs_tr = train_days[df.loc[train_days, 'observed_presence'].notna().to_numpy()]
                ytr = df.loc[tr, label].astype(int).to_numpy()
                yval = df.loc[va, 'observed_presence'].astype(int).to_numpy()
                yo = df.loc[obs_tr, 'observed_presence'].astype(int).to_numpy()
                if len(va) == 0 or len(tr) == 0 or np.unique(ytr).size < 2 or np.unique(yo).size < 2:
                    failed = f'Inner fold {inner_fold}: no observed validation or missing training class'
                    break
                weights, reference = training_weights(df, tr, arm)
                weight_rows.append(
                    {
                        'fold': fold,
                        'arm': arm,
                        'phase': f'inner_{inner_fold}',
                        'training_n': len(tr),
                        'estimated_n': int(df.loc[tr, 'outcome_source'].eq('forward_gam').sum()),
                        'variance_reference': reference,
                        'weight_min': float(weights.min()),
                        'weight_median': float(np.median(weights)),
                    }
                )
                a, b, _, ranking = fit_select(X, tr, ytr, va, weights)
                if len(ranking) < max(K_OPTIONS):
                    failed = f'Fewer than {max(K_OPTIONS)} spaced features'
                    break
                # Baselines are trained on the same observed records in both arms.
                ps = (
                    LogisticRegression(C=1, random_state=SEED)
                    .fit(season[obs_tr], yo)
                    .predict_proba(season[va])[:, 1]
                )
                for name, p in [('seasonal', ps), ('constant', np.full(len(va), yo.mean()))]:
                    br, ll = probability_metrics(yval, p)
                    temp_rows.append(
                        {
                            'fold': fold,
                            'arm': arm,
                            'inner_fold': inner_fold,
                            'model': name,
                            'k': 0,
                            'variant': 0,
                            'validation_n': len(va),
                            'validation_positive': int(yval.sum()),
                            'brier': br,
                            'log_loss': ll,
                        }
                    )
                for k in K_OPTIONS:
                    for name in MODELS:
                        for variant in variants(name):
                            m = get_model(name, variant)
                            m.fit(a[:, ranking[:k]], ytr, sample_weight=weights)
                            br, ll = probability_metrics(yval, m.predict_proba(b[:, ranking[:k]])[:, 1])
                            candidates[(name, k, variant)].append(br)
                            temp_rows.append(
                                {
                                    'fold': fold,
                                    'arm': arm,
                                    'inner_fold': inner_fold,
                                    'model': name,
                                    'k': k,
                                    'variant': variant,
                                    'validation_n': len(va),
                                    'validation_positive': int(yval.sum()),
                                    'brier': br,
                                    'log_loss': ll,
                                }
                            )
            if failed:
                skipped.append({'fold': fold, 'arm': arm, 'reason': failed})
                print(f'Skipped {fold} {arm}: {failed}', flush=True)
                continue
            best = min(candidates, key=lambda x: (np.mean(candidates[x]), x[1], x[0], x[2]))
            train = outer_train[df.loc[outer_train, label].notna().to_numpy()]
            y_train = df.loc[train, label].astype(int).to_numpy()
            weights, reference = training_weights(df, train, arm)
            weight_rows.append(
                {
                    'fold': fold,
                    'arm': arm,
                    'phase': 'outer_train',
                    'training_n': len(train),
                    'estimated_n': int(df.loc[train, 'outcome_source'].eq('forward_gam').sum()),
                    'variance_reference': reference,
                    'weight_min': float(weights.min()),
                    'weight_median': float(np.median(weights)),
                }
            )
            a, b, importance, ranking = fit_select(X, train, y_train, test, weights)
            if len(ranking) < best[1]:
                skipped.append(
                    {'fold': fold, 'arm': arm, 'reason': 'Too few spaced features for selected K'}
                )
                continue
            inner_rows.extend(temp_rows)
            model = get_model(best[0], best[2])
            model.fit(a[:, ranking[: best[1]]], y_train, sample_weight=weights)
            probabilities = {'selected_model': model.predict_proba(b[:, ranking[: best[1]]])[:, 1]}
            if len(observed_train) > 0 and np.unique(y_obs_train).size == 2:
                probabilities['seasonal'] = (
                    LogisticRegression(C=1, random_state=SEED)
                    .fit(season[observed_train], y_obs_train)
                    .predict_proba(season[test])[:, 1]
                )
                probabilities['constant'] = np.full(len(test), y_obs_train.mean())
            for name, p in probabilities.items():
                outer_rows.append(
                    {
                        'fold': fold,
                        'arm': arm,
                        'model': name,
                        'selected_algorithm': best[0],
                        'selected_k': best[1],
                        'selected_variant': best[2],
                        'train_end': df.Timestamp.iloc[outer_train[-1]],
                        'test_start': df.Timestamp.iloc[outer_test[0]],
                        'test_end': df.Timestamp.iloc[outer_test[-1]],
                        'train_n': len(train) if name == 'selected_model' else len(observed_train),
                        'train_positive': int(
                            y_train.sum() if name == 'selected_model' else y_obs_train.sum()
                        ),
                        'test_n': len(test),
                        'test_positive': int(y_test.sum()),
                        'test_negative': int(len(test) - y_test.sum()),
                        **fold_metrics(y_test, p),
                    }
                )
                for i, yv, pv in zip(test, y_test, p):
                    pred_rows.append(
                        {
                            'Timestamp': df.Timestamp.iloc[i],
                            'fold': fold,
                            'arm': arm,
                            'model': name,
                            'observed_presence': yv,
                            'probability': pv,
                        }
                    )
            # Persistence is only available when the previous calendar day has a
            # recorded outcome. Compare every model on precisely this same subset.
            previous = df['observed_presence'].shift(1).iloc[test].to_numpy(dtype=float)
            available = np.isfinite(previous)
            if available.any():
                matched_y = y_test[available]
                matched_models = {name: p[available] for name, p in probabilities.items()}
                matched_models['t_minus_1_recorded'] = previous[available]
                for name, p in matched_models.items():
                    matched_rows.append(
                        {
                            'fold': fold,
                            'arm': arm,
                            'model': name,
                            'matched_n': int(available.sum()),
                            'matched_positive': int(matched_y.sum()),
                            'matched_negative': int(len(matched_y) - matched_y.sum()),
                            'total_observed_test_days': len(test),
                            **fold_metrics(matched_y, p),
                        }
                    )
                for i, yv, pv in zip(test[available], matched_y, previous[available]):
                    pred_rows.append(
                        {
                            'Timestamp': df.Timestamp.iloc[i],
                            'fold': fold,
                            'arm': arm,
                            'model': 't_minus_1_recorded',
                            'observed_presence': yv,
                            'probability': pv,
                        }
                    )
            else:
                skipped.append(
                    {
                        'fold': fold,
                        'arm': arm,
                        'reason': 'No test days with recorded previous-day status for t-1 comparison',
                    }
                )
            # Save the features actually used by the winning model in this fold.
            for rank, i in enumerate(ranking[: best[1]], 1):
                final_selected_rows.append(
                    {
                        'fold': fold,
                        'arm': arm,
                        'selected_algorithm': best[0],
                        'selected_k': best[1],
                        'selected_variant': best[2],
                        'rank': rank,
                        'feature': X.columns[i],
                    }
                )
            for j, name in enumerate(MODELS):
                for i, feature in enumerate(X.columns):
                    importance_rows.append(
                        {
                            'fold': fold,
                            'arm': arm,
                            'model': name,
                            'feature': feature,
                            'importance': importance[j, i],
                        }
                    )
            for rank, i in enumerate(ranking, 1):
                selected_rows.append(
                    {
                        'fold': fold,
                        'arm': arm,
                        'rank': rank,
                        'feature': X.columns[i],
                        'mean_importance': float(importance[:, i].mean()),
                    }
                )
            print(f'Fold {fold} {arm}: {best[0]}, K={best[1]}, variant={best[2]}', flush=True)

    files = {
        'inner_model_comparison.csv': inner_rows,
        'outer_metrics.csv': outer_rows,
        'observed_test_predictions.csv': pred_rows,
        'feature_importance_by_model.csv': importance_rows,
        'spaced_feature_rankings.csv': selected_rows,
        'skipped_folds.csv': skipped,
        'selected_features_by_fold.csv': final_selected_rows,
        'persistence_matched_metrics.csv': matched_rows,
        'weight_diagnostics.csv': weight_rows,
    }
    for filename, rows in files.items():
        columns = ['fold', 'arm', 'reason'] if filename == 'skipped_folds.csv' else None
        pd.DataFrame(rows, columns=columns).to_csv(OUT / filename, index=False)
    pd.DataFrame(outer_rows).to_csv(OUT / 'fold_results_table.csv', index=False)
    if not outer_rows:
        raise SystemExit('No completed outer folds. See skipped_folds.csv.')

    plot_results(importance_rows, selected_rows, inner_rows)
    report(outer_rows, matched_rows)


def plot_results(importance_rows, selected_rows, inner_rows):
    imp = pd.DataFrame(importance_rows)
    rank = pd.DataFrame(selected_rows)
    inner = pd.DataFrame(inner_rows)
    for arm in ARMS:
        sub = imp[imp.arm.eq(arm)]
        if sub.empty:
            continue
        # S1: top 50 overall predictors, retaining separate model columns.
        matrix = (
            sub.groupby(['feature', 'model'])
            .importance.mean()
            .unstack()
            .reindex(columns=MODELS, fill_value=0)
        )
        top = matrix.mean(axis=1).sort_values(ascending=False).head(50).index
        # S3: display consensus ranking after spacing. This is a retrospective
        # summary for visualization only; it is not reused as a validation feature list.
        consensus = matrix.mean(axis=1)
        indices = spaced_order(consensus.index, consensus.to_numpy())
        spaced = consensus.index[indices[:50]]
        for name, index in [('S1_model_importance', top), ('S3_spaced_importance', spaced)]:
            z = matrix.loc[index]
            fig, ax = plt.subplots(figsize=(6, max(7, len(z) * 0.22)), constrained_layout=True)
            im = ax.imshow(z.to_numpy(), aspect='auto', cmap='viridis', vmin=0, vmax=1)
            ax.set_xticks(range(len(z.columns)), labels=z.columns)
            ax.set_yticks(range(len(z)), labels=z.index, fontsize=12)
            ax.set_title(f'{name} — {arm.replace("_", " ")}')
            fig.colorbar(im, ax=ax, label='Mean normalised importance')
            save_fig(fig, f'{name}_{arm}')
        # S2: Jaccard overlap and Kendall's tau for each Top-K
        rs = rank[rank.arm.eq(arm)]
        fold_ids = sorted(rs.fold.unique())
        stability = []
        for f1, f2 in combinations(fold_ids, 2):
            r1 = rs[rs.fold.eq(f1)].sort_values('rank').feature.tolist()
            r2 = rs[rs.fold.eq(f2)].sort_values('rank').feature.tolist()
            p1 = sub[sub.fold.eq(f1)].groupby('feature').importance.mean()
            p2 = sub[sub.fold.eq(f2)].groupby('feature').importance.mean()
            for k in K_OPTIONS:
                top1, top2 = set(r1[:k]), set(r2[:k])
                union = top1 | top2
                jaccard = len(top1 & top2) / len(union) if union else np.nan
                joined = pd.concat(
                    [p1.reindex(sorted(union)), p2.reindex(sorted(union))],
                    axis=1,
                ).dropna()
                tau = (
                    kendalltau(joined.iloc[:, 0], joined.iloc[:, 1]).statistic
                    if len(joined) >= 2
                    else np.nan
                )
                stability.append(
                    {
                        'fold_1': f1,
                        'fold_2': f2,
                        'k': k,
                        'jaccard': jaccard,
                        'kendall_tau': tau,
                        'union_features': len(union),
                    }
                )
        stab = pd.DataFrame(stability)
        stab.to_csv(OUT / f'S2_stability_{arm}.csv', index=False)
        if not stab.empty:
            fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
            jaccard_values = [stab.loc[stab.k.eq(k), 'jaccard'].dropna().to_numpy() for k in K_OPTIONS]
            kendall_values = [stab.loc[stab.k.eq(k), 'kendall_tau'].dropna().to_numpy() for k in K_OPTIONS]
            axes[0].boxplot(jaccard_values)
            for ax in axes:
                ax.set_xticks(range(1, len(K_OPTIONS) + 1), labels=K_OPTIONS)
            axes[0].set(xlabel='Top K', ylabel='Jaccard overlap', ylim=(0, 1))
            axes[1].boxplot(kendall_values)
            axes[1].set(xlabel='Top K', ylabel="Kendall's tau", ylim=(-1, 1))
            save_fig(fig, f'S2_selection_stability_{arm}')
        # S4: choose variant by mean inner Brier for each outer fold/model/K,
        # then show mean and SD across available outer training periods.
        ins = inner[inner.arm.eq(arm)]
        cand = ins[ins.model.isin(MODELS)]
        means = cand.groupby(['fold', 'model', 'k', 'variant'], as_index=False)[
            ['brier', 'log_loss']
        ].mean()
        chosen = means.sort_values(['fold', 'model', 'k', 'brier', 'variant']).drop_duplicates(
            ['fold', 'model', 'k']
        )
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        for ax, metric in zip(axes, ['brier', 'log_loss']):
            for name in MODELS:
                c = (
                    chosen[chosen.model.eq(name)]
                    .groupby('k')[metric]
                    .agg(['mean', 'std', 'count'])
                    .reindex(K_OPTIONS)
                )
                ax.plot(K_OPTIONS, c['mean'], marker='o', label=name)
                if (c['count'] >= 2).any():
                    sd = c['std'].fillna(0)
                    ax.fill_between(K_OPTIONS, c['mean'] - sd, c['mean'] + sd, alpha=0.12)
            baseline_styles = {
                'constant': {'color': 'black', 'linestyle': '--'},
                'seasonal': {'color': 'red', 'linestyle': ':'},
            }
            for baseline, style in baseline_styles.items():
                vals = ins[ins.model.eq(baseline)].groupby('fold')[metric].mean()
                if len(vals):
                    ax.axhline(vals.mean(), label=baseline, **style)
                    ax.set(xlabel='Number of selected features', ylabel=metric.replace('_', ' ').title())
            ax.set_xticks(K_OPTIONS)
            ax.legend(fontsize=12)
            ax.grid(alpha=0.2)
        save_fig(fig, f'S4_top_k_inner_scores_{arm}')


def report(outer_rows, matched_rows):
    print('\nOuter-test metrics (observed days only):')
    print(pd.DataFrame(outer_rows).round(4).to_string(index=False))
    print('\nt-1 and other models on the same days with a recorded previous-day status:')
    print(pd.DataFrame(matched_rows).round(4).to_string(index=False))
    print('t-1 uses 0/1 probabilities; log loss clips them to avoid log(0).')
    print('The feature list by fold is in selected_features_by_fold.csv.')
    print('Fold-specific metrics are in fold_results_table.csv; undefined metrics are blank.')
    print('Average precision is reported as PR summary; it is not trapezoidal PR-AUC.')
    print('Fold table has point estimates only; no confidence intervals or lead-time estimates.')
    print('\nS4 uses overlapping inner validation periods; error bands are SD, not confidence intervals.')
    print('S1–S3 are descriptive; folds overlap and may yield few pairwise comparisons.')
    print('Combined training uses uncertainty weights; observed-only training is equally weighted.')
    print('No calibration, soft-label fitting or holdout assessment is included.')
    print('Weighting is a heuristic and does not fully propagate GAM uncertainty.')
    print('RF variant 2 uses the original final forest settings, including 1,000 trees.')
    print('Saved:', OUT)


if __name__ == '__main__':
    main()
