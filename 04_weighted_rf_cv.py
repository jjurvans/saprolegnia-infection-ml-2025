"""Generate uncalibrated out-of-fold predictions for two random forests.

Run after 02_prepare_daily_data.py. The combined arm weights estimated labels
using training-fold GAM variance. The observed-only arm uses equal weights.
Three chronological outer folds each use two inner splits to select the RF
settings and feature count by mean Brier score. Validation and testing use
recorded days only. Initial training days and skipped folds have no predictions.
Seasonal baselines and full propagation of GAM uncertainty are outside this analysis.

Inputs relative to the repository root:
    WaterAnalysisRawData.csv (header only)
    combined_analysis_output/prepared_daily_data.csv

Outputs in combined_analysis_output/weighted_final_rf:
    weighted_cv_predictions.csv
    weighted_cv_fold_metrics.csv
    weighted_cv_selected_features.csv
    weighted_cv_skipped_folds.csv
    weighted_cv_input.sha256

Dependencies: numpy, pandas, joblib, scipy, scikit-learn, lightgbm, xgboost.
"""

from pathlib import Path
import hashlib
import json
import re
import warnings
import numpy as np
import pandas as pd
import joblib
from scipy.special import logit
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)
from sklearn.model_selection import TimeSeriesSplit
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

DATA_FOLDER = Path(__file__).resolve().parent
INPUT = DATA_FOLDER / 'combined_analysis_output' / 'prepared_daily_data.csv'
OUT = DATA_FOLDER / 'combined_analysis_output' / 'weighted_final_rf'
MAX_LAG, SPACING, SEED = 28, 14, 42
K_OPTIONS = [10, 20, 30, 40, 50]
CALIBRATION_FRACTION = 0.20
MIN_VARIANCE = 1e-6
OUT.mkdir(parents=True, exist_ok=True)


def rf(variant):
    if variant == 2:  # original manuscript RF settings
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
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=[3, 5][variant],
        min_samples_leaf=4,
        max_features=0.5,
        random_state=SEED,
        n_jobs=-1,
    )


def selectors():
    return [
        rf(0),
        LGBMClassifier(
            n_estimators=150,
            max_depth=3,
            num_leaves=7,
            min_child_samples=4,
            verbosity=-1,
            random_state=SEED,
            n_jobs=1,
        ),
        XGBClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            min_child_weight=1,
            colsample_bytree=0.5,
            eval_metric='logloss',
            random_state=SEED,
            n_jobs=1,
        ),
    ]


def training_weights(frame, indices, arm):
    source = frame.loc[indices, 'outcome_source']
    if not source.isin(['observed', 'forward_gam']).all():
        raise ValueError('A training row has no valid outcome source.')
    weights = np.ones(len(indices), dtype=float)
    estimated = source.eq('forward_gam').to_numpy()
    if arm == 'observed_only' and estimated.any():
        raise ValueError('Observed-only training unexpectedly includes estimated days.')
    if not estimated.any():
        return weights, None
    variances = pd.to_numeric(frame.loc[indices, 'gam_probability_variance'], errors='coerce').to_numpy(
        dtype=float
    )
    v = variances[estimated]
    if not np.isfinite(v).all() or (v < 0).any():
        raise ValueError('Estimated training days have missing, non-finite or negative GAM variance.')
    reference = max(float(np.median(v)), MIN_VARIANCE)
    weights[estimated] = np.minimum(1.0, reference / np.maximum(v, MIN_VARIANCE))
    return weights, reference


def spaced_order(names, importance):
    chosen, used = [], {}
    for i in np.argsort(-importance, kind='stable'):
        match = re.match(r'^(.*)_(lag|mean|std)(\d+)$', names[i])
        if match is None:
            continue
        key, day = (match.group(1), match.group(2)), int(match.group(3))
        if any(abs(day - old) <= SPACING for old in used.get(key, [])):
            continue
        chosen.append(int(i))
        used.setdefault(key, []).append(day)
    return chosen


def fit_selection(X, indices, labels, weights, later):
    imp = SimpleImputer(strategy='median', keep_empty_features=True)
    a = imp.fit_transform(X.iloc[indices])
    b = imp.transform(X.iloc[later])
    importance = []
    for model in selectors():
        model.fit(a, labels, sample_weight=weights)
        v = np.asarray(model.feature_importances_, dtype=float)
        span = v.max() - v.min()
        importance.append((v - v.min()) / span if span > 0 else np.zeros_like(v))
    return imp, a, b, spaced_order(X.columns, np.mean(importance, axis=0))


def scores(y, p):
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=int)
    tn, fp, fn, tp = confusion_matrix(y, p >= 0.5, labels=[0, 1]).ravel()
    both = np.unique(y).size == 2
    return {
        'n': len(y),
        'positive': int(y.sum()),
        'negative': int(len(y) - y.sum()),
        'brier': float(brier_score_loss(y, p)),
        'log_loss': float(log_loss(y, np.clip(p, 1e-12, 1 - 1e-12), labels=[0, 1])),
        'roc_auc': float(roc_auc_score(y, p)) if both else None,
        'average_precision': float(average_precision_score(y, p)) if both else None,
        'sensitivity': float(tp / (tp + fn)) if tp + fn else None,
        'specificity': float(tn / (tn + fp)) if tn + fp else None,
    }


# Build predictors from daily water measurements only.
df = pd.read_csv(INPUT, parse_dates=['Timestamp']).sort_values('Timestamp').reset_index(drop=True)
input_sha256 = hashlib.sha256(INPUT.read_bytes()).hexdigest()
required = [
    'Timestamp',
    'observed_presence',
    'combined_presence',
    'outcome_source',
    'gam_probability_variance',
]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f'Prepared data lack required columns: {missing}')
if df.Timestamp.duplicated().any() or not df.Timestamp.diff().dropna().eq(pd.Timedelta(days=1)).all():
    raise ValueError('Prepared data must have one row per consecutive calendar day.')
for col in ['observed_presence', 'combined_presence']:
    df[col] = pd.to_numeric(df[col], errors='coerce')
    if (df[col].notna() & ~df[col].isin([0, 1])).any():
        raise ValueError(f'Invalid binary labels: {col}')
raw_cols = pd.read_csv(DATA_FOLDER / 'WaterAnalysisRawData.csv', nrows=0).columns.tolist()
cols = [c for c in raw_cols if c not in ['Timestamp', 'turbidity_bottom_FTUeq']]
cols += [f'turbidity_bottom_FTUeq_{p}' for p in ['night', 'morning', 'afternoon', 'evening']]
missing = [c for c in cols if c not in df.columns]
if missing:
    raise ValueError(f'Prepared data lack water features: {missing}')
water = df[cols].apply(pd.to_numeric, errors='coerce')
pieces = []
for k in range(1, MAX_LAG + 1):
    pieces.append(water.shift(k).add_suffix(f'_lag{k}'))
past = water.shift(1)
for k in range(1, MAX_LAG + 1):
    pieces.append(past.rolling(k, min_periods=1).mean().add_suffix(f'_mean{k}'))
    pieces.append(past.rolling(k, min_periods=1).std(ddof=0).add_suffix(f'_std{k}'))
X = pd.concat(pieces, axis=1).replace([np.inf, -np.inf], np.nan)
positions = np.arange(MAX_LAG, len(df))
results = []
metrics = []
selections = []
skipped = []
for outer, (itr, ite) in enumerate(TimeSeriesSplit(n_splits=3, gap=0).split(positions), 1):
    outer_train, outer_test = positions[itr], positions[ite]
    test = outer_test[df.loc[outer_test, 'observed_presence'].notna().to_numpy()]
    if not len(test):
        skipped.append({'fold': outer, 'arm': 'both', 'reason': 'No recorded test days'})
        continue
    ytest = df.loc[test, 'observed_presence'].astype(int).to_numpy()
    for arm, label in [('combined', 'combined_presence'), ('observed_only', 'observed_presence')]:
        candidates = {(k, variant): [] for k in K_OPTIONS for variant in [0, 1, 2]}
        failed = None
        for inner, (a, b) in enumerate(TimeSeriesSplit(n_splits=2, gap=0).split(outer_train), 1):
            train_days, val_days = outer_train[a], outer_train[b]
            train = train_days[df.loc[train_days, label].notna().to_numpy()]
            val = val_days[df.loc[val_days, 'observed_presence'].notna().to_numpy()]
            y = df.loc[train, label].astype(int).to_numpy()
            yy = df.loc[val, 'observed_presence'].astype(int).to_numpy()
            if not len(train) or not len(val) or np.unique(y).size < 2:
                failed = f'Inner fold {inner} lacks recorded validation days or two training classes'
                break
            weights, _ = training_weights(df, train, arm)
            _, a, b, ranking = fit_selection(X, train, y, weights, val)
            if len(ranking) < max(K_OPTIONS):
                failed = 'Insufficient spaced features'
                break
            for k, variant in candidates:
                model = rf(variant)
                model.fit(a[:, ranking[:k]], y, sample_weight=weights)
                candidates[(k, variant)].append(
                    brier_score_loss(yy, model.predict_proba(b[:, ranking[:k]])[:, 1])
                )
        if failed:
            skipped.append({'fold': outer, 'arm': arm, 'reason': failed})
            print(f'Skipped {outer} {arm}: {failed}', flush=True)
            continue
        best = min(candidates, key=lambda x: (np.mean(candidates[x]), x[0], x[1]))
        train = outer_train[df.loc[outer_train, label].notna().to_numpy()]
        y = df.loc[train, label].astype(int).to_numpy()
        weights, ref = training_weights(df, train, arm)
        _, a, b, ranking = fit_selection(X, train, y, weights, test)
        chosen = ranking[: best[0]]
        model = rf(best[1])
        model.fit(a[:, chosen], y, sample_weight=weights)
        p = model.predict_proba(b[:, chosen])[:, 1]
        for idx, outcome, probability in zip(test, ytest, p):
            results.append(
                {
                    'Timestamp': df.Timestamp.iloc[idx],
                    'fold': outer,
                    'arm': arm,
                    'observed_presence': int(outcome),
                    'probability': float(probability),
                }
            )
        metrics.append(
            {
                'fold': outer,
                'arm': arm,
                'selected_k': best[0],
                'selected_variant': best[1],
                'train_end': str(df.Timestamp.iloc[outer_train[-1]].date()),
                'test_start': str(df.Timestamp.iloc[outer_test[0]].date()),
                'test_end': str(df.Timestamp.iloc[outer_test[-1]].date()),
                'training_n': len(train),
                'variance_reference': ref,
                **scores(ytest, p),
            }
        )
        for rank, i in enumerate(chosen, 1):
            selections.append({'fold': outer, 'arm': arm, 'rank': rank, 'feature': X.columns[i]})
        print(f'Completed fold {outer}, {arm}: K={best[0]}, variant={best[1]}', flush=True)

if not results:
    raise ValueError(f'No completed folds: {skipped}')
pd.DataFrame(results).to_csv(OUT / 'weighted_cv_predictions.csv', index=False)
pd.DataFrame(metrics).to_csv(OUT / 'weighted_cv_fold_metrics.csv', index=False)
pd.DataFrame(selections).to_csv(OUT / 'weighted_cv_selected_features.csv', index=False)
pd.DataFrame(skipped, columns=['fold', 'arm', 'reason']).to_csv(
    OUT / 'weighted_cv_skipped_folds.csv', index=False
)
(OUT / 'weighted_cv_input.sha256').write_text(input_sha256, encoding='utf-8')
print('\nWeighted RF cross-validation metrics (uncalibrated):')
print(pd.DataFrame(metrics).round(4).to_string(index=False))
print('\nSkipped folds:', skipped if skipped else 'none')
print('Saved:', OUT)
