"""Stage 14B: descriptive, participant-aware QC sensitivity; no retraining.

Run from repository root:
 python -m src.analyze_qc_sensitivity --data-dir outputs_condition_subject_50 --predictions-dir results/condition_spectral_subject_50 --out-dir results/condition_qc_50

No test data read. Class/run/QC are potentially confounded. This is NOT a causal artifact test.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

FILES={
    'cnn_ordinary':'cnn_ordinary_validation_predictions.csv',
    'cnn_power_normalized':'cnn_power_normalized_validation_predictions.csv',
    'absolute_log_power':'absolute_log_power_validation_predictions.csv',
    'relative_mu_beta':'relative_mu_beta_validation_predictions.csv',
    'relative_spectral_shape':'relative_spectral_shape_validation_predictions.csv'
}

def summarize(y,p,minimum=1):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=int)
    n=len(y);count=np.bincount(y,minlength=2)
    cm=confusion_matrix(y,p,labels=[0,1]) if n else np.zeros((2,2),dtype=int)
    e=cm[0,0]/count[0] if count[0]>=minimum else np.nan
    i=cm[1,1]/count[1] if count[1]>=minimum else np.nan
    return dict(n_trials=n,n_execution=int(count[0]),n_imagery=int(count[1]),
      accuracy=float(np.mean(y==p)) if n else np.nan,
      balanced_accuracy=float((e+i)/2) if np.isfinite(e) and np.isfinite(i) else np.nan,
      execution_recall=float(e),imagery_recall=float(i),
      predicted_execution=int((p==0).sum()),predicted_imagery=int((p==1).sum()))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('outputs_condition_subject_50'))
    parser.add_argument('--predictions-dir',type=Path,default=Path('results/condition_spectral_subject_50'))
    parser.add_argument('--out-dir',type=Path,default=Path('results/condition_qc_50'))
    args=parser.parse_args()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError('QC output directory exists and is not empty; choose fresh --out-dir.')
    manifest=json.loads((args.data_dir/'manifest.json').read_text(encoding='utf-8'))
    meta=pd.read_csv(args.data_dir/'val_metadata.csv')
    with np.load(args.data_dir/'val.npz',allow_pickle=False) as z:
        y=z['y'].astype(int)
    if len(meta)!=630 or not np.array_equal(y,meta.condition_label.to_numpy(dtype=int)):
        raise ValueError('Bad validation metadata alignment')
    if set(meta.subject)!=set(manifest['validation_subjects']):
        raise ValueError('Unintended validation participant IDs')
    if set(meta.subject)&set(manifest['RESERVED_test_subjects_not_read']):
        raise ValueError('Reserved participant seen!')
    if 'qc_flag' not in meta or 'run' not in meta:
        raise ValueError('QC/run information missing')
    # Parse robustly: pandas boolean or string forms only.
    qc=meta.qc_flag.astype(str).str.lower().map({'true':True,'false':False})
    if qc.isna().any():
        raise ValueError('Unexpected QC flag values')
    meta=meta.copy();meta['qc_flag']=qc.astype(bool)
    model_predictions={}
    for model,fname in FILES.items():
        df=pd.read_csv(args.predictions_dir/fname)
        needed=['subject','run','condition_label','predicted_condition','qc_flag']
        if len(df)!=len(meta) or not set(needed).issubset(df):
            raise ValueError(f'{fname}: missing columns or trial mismatch')
        for col in ['subject','run','condition_label']:
            if not np.array_equal(df[col].astype(str).to_numpy(),meta[col].astype(str).to_numpy()):
                raise ValueError(f'{fname}: mismatch in {col}, do not compare unaligned trials')
        q=df.qc_flag.astype(str).str.lower().map({'true':True,'false':False})
        if q.isna().any() or not np.array_equal(q.to_numpy(dtype=bool),meta.qc_flag.to_numpy()):
            raise ValueError(f'{fname}: QC mismatch')
        prediction=df.predicted_condition.to_numpy(dtype=int)
        if not np.isin(prediction,[0,1]).all():
            raise ValueError(f'{fname}: invalid class')
        model_predictions[model]=prediction
    args.out_dir.mkdir(parents=True,exist_ok=True)
    global_rows=[];subject_rows=[];run_rows=[];prev=[]; paired=[]
    for (subject,condition),g in meta.groupby(['subject','condition_label'],sort=True):
        prev.append(dict(subject=subject,condition='execution' if condition==0 else 'imagery',n_trials=len(g),n_flagged=int(g.qc_flag.sum()),qc_fraction=float(g.qc_flag.mean())))
    for model,pred in model_predictions.items():
        for status in [False,True]:
            mask=meta.qc_flag.to_numpy()==status
            global_rows.append(dict(model=model,qc_group='flagged' if status else 'unflagged',**summarize(y[mask],pred[mask])))
        for subject in manifest['validation_subjects']:
            for status in [False,True]:
                mask=(meta.subject.to_numpy()==subject)&(meta.qc_flag.to_numpy()==status)
                subject_rows.append(dict(model=model,subject=subject,qc_group='flagged' if status else 'unflagged',**summarize(y[mask],pred[mask])))
            # Prevalence-adjusted description: mean accuracy within each condition, separately by flag.
            for cls in [0,1]:
                for status in [False,True]:
                    mask=(meta.subject.to_numpy()==subject)&(y==cls)&(meta.qc_flag.to_numpy()==status)
                    run_rows.append(dict(model=model,subject=subject,condition='execution' if cls==0 else 'imagery',
                           qc_group='flagged' if status else 'unflagged',n_trials=int(mask.sum()),
                           recall=float((pred[mask]==cls).mean()) if mask.any() else np.nan))
        for run,g in meta.groupby('run',sort=True):
            idx=g.index.to_numpy()
            # One class per run; report class recall, not balanced accuracy.
            cls=int(g.condition_label.iloc[0]);
            run_rows.append(dict(model=model,subject='ALL',condition='execution' if cls==0 else 'imagery',
              qc_group=f'run_{run}',n_trials=len(g),recall=float(np.mean(pred[idx]==y[idx]))))
    pd.DataFrame(global_rows).to_csv(args.out_dir/'global_qc_performance.csv',index=False)
    pd.DataFrame(subject_rows).to_csv(args.out_dir/'subject_qc_performance.csv',index=False)
    pd.DataFrame(run_rows).to_csv(args.out_dir/'condition_and_run_sensitivity.csv',index=False)
    pd.DataFrame(prev).to_csv(args.out_dir/'qc_prevalence_by_subject_condition.csv',index=False)
    for subject in manifest['validation_subjects']:
        mask=meta.subject.to_numpy()==subject
        for cls in [0,1]:
            m=mask&(y==cls)
            for status in [False,True]:
                mm=m&(meta.qc_flag.to_numpy()==status)
                if not mm.any(): continue
                rec={'subject':subject,'condition':'execution' if cls==0 else 'imagery',
                     'qc_group':'flagged' if status else 'unflagged','n_trials':int(mm.sum())}
                for model,pred in model_predictions.items():
                    rec[f'{model}_correct_fraction']=float((pred[mm]==y[mm]).mean())
                paired.append(rec)
    pd.DataFrame(paired).to_csv(args.out_dir/'matched_condition_subject_qc_cells.csv',index=False)

    grouped=pd.DataFrame(prev)
    fig,ax=plt.subplots(figsize=(8,4.3))
    pivot=grouped.pivot(index='subject',columns='condition',values='qc_fraction').loc[manifest['validation_subjects']]
    loc=np.arange(len(pivot))
    ax.bar(loc-.18,100*pivot['execution'],width=.36,label='Execution')
    ax.bar(loc+.18,100*pivot['imagery'],width=.36,label='Imagery')
    ax.set_xticks(loc,pivot.index);ax.set_ylabel('QC-flagged trials (%)');ax.set_ylim(0,100)
    ax.set_title('Amplitude-QC flag prevalence by participant and condition');ax.legend()
    fig.tight_layout();fig.savefig(args.out_dir/'qc_prevalence_by_subject_condition.png',dpi=200);plt.close(fig)

    fig,ax=plt.subplots(figsize=(8,4.4))
    g=pd.DataFrame(global_rows)
    targets=['cnn_ordinary','cnn_power_normalized','absolute_log_power']
    x=np.arange(len(targets))
    for j,status in enumerate(['unflagged','flagged']):
        vals=[100*g.loc[(g.model==model)&(g.qc_group==status),'balanced_accuracy'].iloc[0] for model in targets]
        ax.bar(x+(j-.5)*.34,vals,width=.34,label=status)
    ax.axhline(50,color='gray',linestyle='--',label='50% reference')
    ax.set_xticks(x,['CNN ordinary','CNN RMS-normalized','Absolute mu/beta'])
    ax.set_ylabel('Conditional balanced accuracy (%)');ax.set_ylim(0,100)
    ax.set_title('Descriptive QC-stratified validation performance (confounded)');ax.legend()
    fig.tight_layout();fig.savefig(args.out_dir/'qc_stratified_performance.png',dpi=200);plt.close(fig)
    (args.out_dir/'interpretation_guardrails.md').write_text(
      '# Stage 14 QC sensitivity — interpretation limits\n\n'
      '- QC flags indicate amplitude-screening thresholds, not confirmed artifact labels.\n'
      '- The flagged/unflagged sets vary by participant, recording run, and condition.\n'
      '- Both-class balanced accuracy is undefined within one-class strata; inspect counts.\n'
      '- QC-stratified performance is descriptive and not a causal artifact-removal experiment.\n'
      '- Never select model hyperparameters or exclude trials based on validation-QC performance.\n'
      '- Execution/imagery labels are confounded with run families, regardless of participant holdout.\n'
      '- Do not read reserved S043-S050 recordings until the full protocol is frozen.\n',encoding='utf-8')
    print('QC flagged total:',int(meta.qc_flag.sum()),'/',len(meta))
    print(pd.DataFrame(global_rows).loc[lambda d:d.model.isin(['cnn_ordinary','cnn_power_normalized','absolute_log_power']),
        ['model','qc_group','n_trials','balanced_accuracy','execution_recall','imagery_recall']].to_string(index=False))
    print('Saved',args.out_dir,'; no training, no S043-S050 participants read.')

if __name__=='__main__': main()
