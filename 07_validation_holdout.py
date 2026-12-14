"""Summarize RF validation and plot Figure 3 for both training arms.

Run 04_weighted_rf_cv.py and 05_weighted_rf_holdout.py first.
Panels A and B use uncalibrated outer-fold predictions on recorded days.
Threshold curves are descriptive. Panel C shows calibrated holdout RF
probabilities, seasonal probabilities and density scaled by its maximum.
Save validation tables and PNG, SVG and PDF figures alongside the model
outputs in combined_analysis_output/weighted_final_rf.

Dependencies: numpy, pandas, matplotlib, scikit-learn.
"""

from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    average_precision_score,
)
from sklearn.linear_model import LogisticRegression

DATA_FOLDER = Path(__file__).resolve().parent
OUT = DATA_FOLDER / 'combined_analysis_output' / 'weighted_final_rf'
THRESHOLD = 0.5
MAX_LAG = 28

INPUT = OUT.parent / 'prepared_daily_data.csv'
input_sha256 = hashlib.sha256(INPUT.read_bytes()).hexdigest()
validation_hash = OUT / 'weighted_cv_input.sha256'
if not validation_hash.exists() or validation_hash.read_text(encoding='utf-8').strip() != input_sha256:
    raise ValueError('Validation results do not match the prepared data; rerun 04_weighted_rf_validation.py.')
daily = pd.read_csv(INPUT, parse_dates=['Timestamp']).sort_values('Timestamp').reset_index(drop=True)
if (
    daily.Timestamp.isna().any()
    or daily.Timestamp.duplicated().any()
    or not daily.Timestamp.diff().dropna().eq(pd.Timedelta(days=1)).all()
):
    raise ValueError('Prepared daily data must have one row per calendar day.')
fold_info = pd.read_csv(OUT / 'weighted_cv_fold_metrics.csv', parse_dates=['train_end'])

for arm in ['combined', 'observed_only']:
    summary_file = OUT / f'rf_summary_{arm}.json'
    if (
        not summary_file.exists()
        or json.loads(summary_file.read_text(encoding='utf-8')).get('input_sha256') != input_sha256
    ):
        raise ValueError(
            f'Final RF results for {arm} do not match the prepared data; rerun 05_final_weighted_rf_holdout.py.'
        )
    filename = OUT / f'rf_predictions_{arm}.csv'
    df = pd.read_csv(filename, parse_dates=['Timestamp']).sort_values('Timestamp').reset_index(drop=True)
    required = ['Timestamp', 'calibrated_probability', 'seasonal_probability', 'density', 'observed_presence']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f'{filename.name} missing columns: {missing}')
    if df.Timestamp.isna().any() or df.Timestamp.duplicated().any():
        raise ValueError('Missing or duplicated prediction dates.')
    for c in required[1:]:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    # A and B use observed development days predicted by outer folds.
    cv = pd.read_csv(OUT / 'weighted_cv_predictions.csv', parse_dates=['Timestamp'])
    cv = cv[cv.arm.eq(arm)].sort_values('Timestamp').reset_index(drop=True)
    if cv.empty or cv.Timestamp.duplicated().any():
        raise ValueError(f'No valid unique weighted validation predictions for {arm}; run weighted_rf_validation.py.')
    y = cv.observed_presence.to_numpy(dtype=int)
    p = cv.probability.to_numpy(dtype=float)
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Invalid validation outcomes or RF probabilities.')
    # Refit the seasonal baseline in each fold on the same earlier recorded
    # training period and predict exactly the recorded RF validation dates.
    seasonal = np.full(len(cv), np.nan)
    constant = np.full(len(cv), np.nan)
    for fold in sorted(cv['fold'].unique()):
        info = fold_info[(fold_info.arm == arm) & (fold_info.fold == fold)]
        if len(info) != 1:
            raise ValueError(f'Expected one training end date for {arm} fold {fold}.')
        train = daily.iloc[MAX_LAG:]
        train = train[(train.Timestamp <= info.train_end.iloc[0]) & train.observed_presence.notna()]
        ytrain = train.observed_presence.astype(int).to_numpy()
        if not len(ytrain) or np.unique(ytrain).size < 2:
            raise ValueError(f'Seasonal training lacks both classes in fold {fold}.')
        a = 2 * np.pi * (train.Timestamp.dt.dayofyear.to_numpy() - 1) / 365.25
        model = LogisticRegression(C=1, random_state=42).fit(np.column_stack([np.sin(a), np.cos(a)]), ytrain)
        mask = cv['fold'].eq(fold).to_numpy()
        constant[mask] = ytrain.mean()
        a = 2 * np.pi * (cv.loc[mask, 'Timestamp'].dt.dayofyear.to_numpy() - 1) / 365.25
        seasonal[mask] = model.predict_proba(np.column_stack([np.sin(a), np.cos(a)]))[:, 1]
    if not np.isfinite(seasonal).all():
        raise ValueError('Missing seasonal validation predictions.')
    cv['seasonal_probability'] = seasonal
    cv['constant_probability'] = constant

    # Performance on observed validation days: pooled and by fold
    def calculate_metrics(data, model, probability_column, fold):
        actual = data['observed_presence'].to_numpy(dtype=int)
        probability = data[probability_column].to_numpy(dtype=float)
        predicted = (probability >= THRESHOLD).astype(int)

        tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()

        has_both_classes = np.unique(actual).size == 2

        return {
            'arm': arm,
            'fold': fold,
            'model': model,
            'n': len(actual),
            'positive': int(actual.sum()),
            'negative': int(len(actual) - actual.sum()),
            'threshold': THRESHOLD,
            'brier': brier_score_loss(actual, probability),
            'log_loss': log_loss(actual, probability, labels=[0, 1]),
            'roc_auc': roc_auc_score(actual, probability) if has_both_classes else np.nan,
            'average_precision': average_precision_score(actual, probability) if has_both_classes else np.nan,
            'precision': precision_score(actual, predicted, zero_division=0),
            'recall_sensitivity': recall_score(actual, predicted, zero_division=0),
            'specificity': tn / (tn + fp) if (tn + fp) > 0 else np.nan,
            'f1': f1_score(actual, predicted, zero_division=0),
            'true_positive': tp,
            'false_negative': fn,
            'true_negative': tn,
            'false_positive': fp,
        }

    metric_rows = []
    for model, column in [
        ('RF', 'probability'),
        ('seasonal', 'seasonal_probability'),
        ('constant', 'constant_probability'),
    ]:
        metric_rows.append(calculate_metrics(cv, model, column, 'pooled'))

        for fold, fold_data in cv.groupby('fold'):
            metric_rows.append(calculate_metrics(fold_data, model, column, fold))

            metrics = pd.DataFrame(metric_rows)
            metrics_file = OUT / f'validation_performance_{arm}.csv'
            metrics.to_csv(metrics_file, index=False)

            print(f'\nValidation performance: {arm}')
            print(metrics.round(4).to_string(index=False))
            print('Saved:', metrics_file)

    cv.to_csv(OUT / f'validation_rf_seasonal_predictions_{arm}.csv', index=False)
    # C retains the calibrated final-model holdout predictions.
    obs = df.dropna(subset=['observed_presence', 'calibrated_probability']).copy()
    if obs.empty:
        raise ValueError(f'No recorded holdout outcomes for {arm}.')
    rows = []
    for t in np.linspace(0, 1, 101):
        pred = p >= t
        season_pred = seasonal >= t
        rows.append(
            {
                'threshold': t,
                'precision': precision_score(y, pred, zero_division=0),
                'recall': recall_score(y, pred, zero_division=0),
                'f1': f1_score(y, pred, zero_division=0),
                'seasonal_precision': precision_score(y, season_pred, zero_division=0),
                'seasonal_recall': recall_score(y, season_pred, zero_division=0),
                'seasonal_f1': f1_score(y, season_pred, zero_division=0),
            }
        )
    table = pd.DataFrame(rows)
    baseline = f1_score(y, np.ones_like(y), zero_division=0)
    cm = confusion_matrix(y, p >= THRESHOLD, labels=[0, 1])
    table.to_csv(OUT / f'validation_threshold_metrics_{arm}.csv', index=False)
    pd.DataFrame(
        cm, index=['Observed negative', 'Observed positive'], columns=['Predicted negative', 'Predicted positive']
    ).to_csv(OUT / f'validation_confusion_matrix_{arm}.csv')
    fig = plt.figure(figsize=(14, 10), constrained_layout=True)
    grid = fig.add_gridspec(2, 2)
    ax1 = fig.add_subplot(grid[0, 0])
    ax2 = fig.add_subplot(grid[0, 1])
    ax3 = fig.add_subplot(grid[1, :])
    colours = {'precision': 'tab:blue', 'recall': 'tab:orange', 'f1': 'tab:green'}
    for name in ['precision', 'recall', 'f1']:
        ax1.plot(table.threshold, table[name], color=colours[name], label=f'RF {name}')
        ax1.plot(
            table.threshold, table[f'seasonal_{name}'], color=colours[name], linestyle='--', label=f'Seasonal {name}'
        )
    ax1.axhline(baseline, color='black', linestyle='--', label='Always-positive F1')
    ax1.axvline(THRESHOLD, color='grey', linestyle=':', label=f'Threshold = {THRESHOLD:g}')
    ax1.set(
        xlabel='Probability threshold',
        ylabel='Score',
        ylim=(0, 1.05),
        title=f'A. Validation threshold curves (n={len(y)})',
    )
    ax1.legend(fontsize=12)
    image = ax2.imshow(cm, cmap='Blues')
    for (i, j), value in np.ndenumerate(cm):
        ax2.text(
            j, i, str(value), ha='center', va='center', fontsize=12, color='white' if value > cm.max() / 2 else 'black'
        )
    ax2.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=['Negative', 'Positive'],
        yticklabels=['Negative', 'Positive'],
        xlabel='Predicted',
        ylabel='Recorded',
        title=f'B. Validation confusion matrix (threshold {THRESHOLD:g})',
    )
    fig.colorbar(image, ax=ax2, fraction=0.046, pad=0.04, label='Recorded days')
    ax3.plot(df.Timestamp, df.calibrated_probability, color='tab:blue', label='Calibrated RF probability')
    ax3.plot(df.Timestamp, df.seasonal_probability, color='tab:green', linestyle=':', label='Seasonal probability')
    ax3.axhline(THRESHOLD, color='black', linestyle='--', linewidth=1, label=f'Threshold = {THRESHOLD:g}')
    maximum = obs.density.max()
    if pd.notna(maximum) and maximum > 0:
        ax3.bar(
            obs.Timestamp,
            obs.density / maximum,
            width=0.8,
            color='tab:orange',
            alpha=0.6,
            label='Recorded density / maximum density',
        )
    zero = obs[obs.observed_presence.eq(0)]
    ax3.scatter(
        zero.Timestamp, np.zeros(len(zero)), facecolors='none', edgecolors='red', s=35, label='Recorded zero', zorder=5
    )
    ax3.set(xlabel='Date', ylabel='Probability / scaled density', ylim=(-0.05, 1.05), title='C. Later temporal holdout')
    locator = mdates.AutoDateLocator()
    ax3.xaxis.set_major_locator(locator)
    ax3.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax3.legend(fontsize=12, loc='best', ncol=1)
    for ext in ['png', 'svg', 'pdf']:
        fig.savefig(OUT / f'validation_and_holdout_figure3_{arm}.{ext}', dpi=1000, bbox_inches='tight')
    plt.show()
    print(f'{arm}: {len(y)} recorded validation days; positives={int(y.sum())}; negatives={int(len(y) - y.sum())}')
    print('Confusion matrix [rows observed, columns predicted]:\n', cm)
    print('Saved threshold table, confusion matrix and figure in:', OUT)
