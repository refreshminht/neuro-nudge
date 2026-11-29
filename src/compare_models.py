"""Compare the CNN, LSTM and CSP + LDA on the same execution validation run (R07).

Uses each model's existing trial-level validation predictions for S001-S020.
Nothing is retrained and no test or imagery data are read.

Inputs (validation_predictions.csv in each folder):
  results/cnn_20/       copied from Drive: Results/CNN_20_Run_Heldout
  results/lstm_20/      from src/export_lstm_validation.py
  results/csp_lda_20/   from src/run_csp_lda_validation.py

Run:  python -m src.compare_models
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.train_lstm import compute_metrics

COLORS = {'Temporal CNN': '#0072B2', 'LSTM': '#E69F00', 'CSP + LDA': '#009E73'}
# Selected epochs: CNN from the team's CNN_20_Run_Heldout run, LSTM from best_model.pt
INFO = {
    'Temporal CNN': {'folder': 'cnn_20', 'parameters': 66146, 'selected_epoch': 5,
                     'complexity': '66,146 trainable parameters'},
    'LSTM': {'folder': 'lstm_20', 'parameters': 12610, 'selected_epoch': 34,
             'complexity': '12,610 trainable parameters'},
    'CSP + LDA': {'folder': 'csp_lda_20', 'parameters': None, 'selected_epoch': None,
                  'complexity': '4 CSP filters x 64 channels + 5 LDA coefficients (261 fitted values); '
                                'closed-form fit, not directly comparable'},
}


def by_subject(preds):
    rows = []
    for subject, g in preds.groupby('subject', sort=True):
        m = compute_metrics(g['true_label'].to_numpy(), g['predicted_label'].to_numpy())
        rows.append({'subject': subject, 'balanced_accuracy': m['balanced_accuracy']})
    return pd.DataFrame(rows).set_index('subject')['balanced_accuracy'] * 100


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results-dir', default='results')
    args = p.parse_args()
    results = Path(args.results_dir)
    out = results / 'model_comparison_20'
    out.mkdir(parents=True, exist_ok=True)

    preds = {name: pd.read_csv(results / info['folder'] / 'validation_predictions.csv')
             for name, info in INFO.items()}

    # All three models must have predicted the same R07 trials, in the same order.
    ref = preds['LSTM']
    for name, df in preds.items():
        assert len(df) == 300 and (df['run'] == 7).all(), name
        assert df['subject'].nunique() == 20, name
        assert (df['subject'].to_numpy() == ref['subject'].to_numpy()).all(), f'{name}: subject order differs'
        assert (df['true_label'].to_numpy() == ref['true_label'].to_numpy()).all(), f'{name}: labels differ'

    # ---- Overall table ---------------------------------------------------
    rows, subject_ba = [], {}
    for name, df in preds.items():
        m = compute_metrics(df['true_label'].to_numpy(), df['predicted_label'].to_numpy())
        subject_ba[name] = by_subject(df)
        rows.append({
            'model': name,
            'trainable_parameters': INFO[name]['parameters'],
            'model_complexity': INFO[name]['complexity'],
            'selected_epoch': INFO[name]['selected_epoch'],
            'n_validation_trials': m['n_trials'],
            'accuracy_pct': round(m['accuracy'] * 100, 2),
            'balanced_accuracy_pct': round(m['balanced_accuracy'] * 100, 2),
            'left_recall_pct': round(m['left_recall'] * 100, 2),
            'right_recall_pct': round(m['right_recall'] * 100, 2),
            'predicted_left': m['predicted_counts']['left'],
            'predicted_right': m['predicted_counts']['right'],
            'participant_mean_balanced_accuracy_pct': round(subject_ba[name].mean(), 2),
            'participant_sd_balanced_accuracy_pct': round(subject_ba[name].std(ddof=1), 2),
            'participants_above_50': int((subject_ba[name] > 50).sum()),
        })
    table = pd.DataFrame(rows).astype({'trainable_parameters': 'Int64', 'selected_epoch': 'Int64'})
    table.to_csv(out / 'cnn_lstm_csp_validation_comparison.csv', index=False)
    table[table['model'] != 'CSP + LDA'].to_csv(out / 'cnn_lstm_validation_comparison.csv', index=False)

    subjects = pd.DataFrame(subject_ba)
    subjects['lstm_minus_cnn'] = subjects['LSTM'] - subjects['Temporal CNN']
    subjects.round(2).to_csv(out / 'balanced_accuracy_by_subject.csv')

    # ---- Figure 1: three-model bar chart ---------------------------------
    fig, ax = plt.subplots(figsize=(6, 4.4))
    values = table['balanced_accuracy_pct'].to_numpy()
    ax.bar(table['model'], values, color=[COLORS[m] for m in table['model']], width=0.55)
    for i, v in enumerate(values):
        ax.text(i, v + 1.2, f'{v:.2f}%', ha='center', fontsize=11)
    ax.axhline(50, color='black', linestyle='--', linewidth=1, label='Chance (50%)')
    ax.legend(frameon=False, loc='upper right')
    ax.set_ylim(0, 100)
    ax.set_ylabel('Balanced accuracy (%)')
    ax.set_title('Execution validation (R07), left vs. right fist\n'
                 'S001–S020, trained on R03, 300 validation trials', fontsize=11)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / 'cnn_lstm_csp_validation_comparison.png', dpi=200)
    plt.close(fig)

    # ---- Figure 2: paired CNN vs. LSTM by participant ---------------------
    d = subjects['lstm_minus_cnn']
    n_lstm, n_cnn, n_tie = int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum())
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(subjects))
    for i, (cnn, lstm) in enumerate(zip(subjects['Temporal CNN'], subjects['LSTM'])):
        winner = '#bbbbbb' if cnn == lstm else COLORS['LSTM' if lstm > cnn else 'Temporal CNN']
        ax.plot([i - 0.13, i + 0.13], [cnn, lstm], color=winner, linewidth=3, alpha=0.55, zorder=1)
    ax.scatter(x - 0.13, subjects['Temporal CNN'], s=55, color=COLORS['Temporal CNN'], edgecolor='white',
               linewidth=1, zorder=3,
               label=f'Temporal CNN (mean {subjects["Temporal CNN"].mean():.1f}%, SD {subjects["Temporal CNN"].std(ddof=1):.1f})')
    ax.scatter(x + 0.13, subjects['LSTM'], s=55, color=COLORS['LSTM'], edgecolor='white', linewidth=1, zorder=2,
               label=f'LSTM (mean {subjects["LSTM"].mean():.1f}%, SD {subjects["LSTM"].std(ddof=1):.1f})')
    ax.axhline(50, color='black', linestyle='--', linewidth=1, zorder=0)
    ax.set_xticks(x, subjects.index, rotation=60)
    ax.set_ylim(20, 100)
    ax.set_xlabel('Participant')
    ax.set_ylabel('Balanced accuracy (%)')
    ax.set_title('CNN vs. LSTM by participant, execution validation (R07), 15 trials each\n'
                 f'Connector takes the colour of the better model: LSTM higher in {n_lstm}, '
                 f'CNN higher in {n_cnn}, tied in {n_tie}', fontsize=11)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, loc='upper right')
    fig.tight_layout()
    fig.savefig(out / 'cnn_lstm_accuracy_by_subject.png', dpi=200)
    plt.close(fig)

    # ---- LSTM seeds (validation only) -------------------------------------
    seeds = []
    for folder in ['lstm_20', 'lstm_20_seed123', 'lstm_20_seed2026']:
        f = results / folder / 'validation_metrics.json'
        if f.exists():
            j = json.loads(f.read_text())
            v = j['validation']
            seeds.append({'seed': j.get('seed', 42), 'selected_epoch': j['checkpoint_epoch'],
                          'epochs_run': j['epochs_run'], 'val_loss': round(j['val_loss'], 4),
                          'balanced_accuracy_pct': round(v['balanced_accuracy'] * 100, 2),
                          'left_recall_pct': round(v['left_recall'] * 100, 2),
                          'right_recall_pct': round(v['right_recall'] * 100, 2),
                          'predicted_left': v['predicted_counts']['left'],
                          'predicted_right': v['predicted_counts']['right']})
    seeds = pd.DataFrame(seeds)
    seeds.to_csv(out / 'lstm_seed_comparison.csv', index=False)

    # ---- Numbers for the interpretation -----------------------------------
    w = wilcoxon(subjects['LSTM'], subjects['Temporal CNN'])
    one_class = {name: int((df.groupby('subject')['predicted_label'].nunique() == 1).sum())
                 for name, df in preds.items()}
    stats = {'lstm_minus_cnn_mean': round(d.mean(), 2), 'lstm_minus_cnn_sd': round(d.std(ddof=1), 2),
             'lstm_higher': n_lstm, 'cnn_higher': n_cnn, 'tied': n_tie,
             'wilcoxon_p': round(float(w.pvalue), 4),
             'participants_with_single_predicted_class': one_class,
             'lstm_seed_mean': round(seeds['balanced_accuracy_pct'].mean(), 2),
             'lstm_seed_sd': round(seeds['balanced_accuracy_pct'].std(ddof=1), 2)}
    (out / 'comparison_stats.json').write_text(json.dumps(stats, indent=2))
    print(table.drop(columns='model_complexity').to_string(index=False))
    print(subjects.round(1).to_string())
    print(seeds.to_string(index=False))
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
