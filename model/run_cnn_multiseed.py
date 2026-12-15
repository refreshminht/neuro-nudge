"""Stage 14A: Fixed-protocol CNN random-seed robustness (no test-set access).

From repository root:
 python -m model.run_cnn_multiseed --data-dir outputs_condition_subject_50 --existing-seed42-dir results/condition_cnn_subject_50 --out-dir results/condition_cnn_multiseed_50

Runs seeds 123 and 2026; reads saved seed-42 predictions without retraining.
Does NOT select a best seed or inspect S043-S050.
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
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from model.train_condition_cnn import run_one

MODES = ('ordinary','power_normalized')
SEEDS = (42,123,2026)

def check_data(folder: Path):
    manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('protocol') != 'cross-participant development validation; all three runs per condition':
        raise ValueError('Wrong protocol; expected cross-participant Stage 12 dataset')
    tr=set(manifest['train_subjects']);va=set(manifest['validation_subjects']);test=set(manifest['RESERVED_test_subjects_not_read'])
    if tr & va or tr & test or va & test or len(tr)!=35 or len(va)!=7:
        raise ValueError('Overlapping/incorrect participant partitions')
    output=[]
    for split,expect_n in [('train',3150),('val',630)]:
        with np.load(folder/f'{split}.npz',allow_pickle=False) as z:
            x=z['X']; y=z['y'].astype(int)
        meta=pd.read_csv(folder/f'{split}_metadata.csv')
        if x.shape != (expect_n,15,480) or len(meta)!=expect_n or not np.isfinite(x).all():
            raise ValueError(f'{split}: bad shape / missing data / nonfinite')
        if not np.array_equal(y,meta['condition_label'].to_numpy(dtype=int)):
            raise ValueError(f'{split}: labels do not match metadata')
        if sorted(meta.subject.unique().tolist()) != sorted(manifest[f'{"train" if split=="train" else "validation"}_subjects']):
            raise ValueError(f'{split}: participant IDs mismatch manifest')
        if np.bincount(y,minlength=2).tolist()!=[expect_n//2,expect_n//2]:
            raise ValueError(f'{split}: class balance mismatch')
        output.append((x,y,meta))
    return output,manifest

def check_predictions(saved: Path, y:np.ndarray, metadata:pd.DataFrame):
    pred=pd.read_csv(saved)
    expected_cols=['subject','run','hand','condition','condition_label','predicted_condition']
    if not set(expected_cols).issubset(pred.columns) or len(pred)!=len(y):
        raise ValueError(f'{saved}: prediction file missing columns or row count mismatch')
    for c in ['subject','run','hand','condition','condition_label']:
        a=pred[c].astype(str).to_numpy();b=metadata[c].astype(str).to_numpy()
        if not np.array_equal(a,b):
            raise ValueError(f'{saved}: mismatch in {c} row alignment')
    out=pred['predicted_condition'].to_numpy(dtype=int)
    if not np.isin(out,[0,1]).all() or not np.array_equal(pred['condition_label'].to_numpy(dtype=int),y):
        raise ValueError(f'{saved}: invalid predictions/labels')
    return out

def metrics(pred,y):
    cm=confusion_matrix(y,pred,labels=[0,1]); return {
        'val_accuracy':float((pred==y).mean()),
        'val_balanced_accuracy':float(balanced_accuracy_score(y,pred)),
        'execution_recall':float(cm[0,0]/cm[0].sum()),
        'imagery_recall':float(cm[1,1]/cm[1].sum()),
        'pred_execution':int((pred==0).sum()),
        'pred_imagery':int((pred==1).sum()),
    }

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=Path('outputs_condition_subject_50'))
    p.add_argument('--existing-seed42-dir',type=Path,default=Path('results/condition_cnn_subject_50'))
    p.add_argument('--out-dir',type=Path,default=Path('results/condition_cnn_multiseed_50'))
    p.add_argument('--epochs',type=int,default=35)
    p.add_argument('--patience',type=int,default=8)
    args=p.parse_args()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError('Output directory already populated. Choose a new --out-dir; never overwrite results.')
    (tr,va),manifest=check_data(args.data_dir)
    Xtr,ytr,_=tr; Xva,yva,meta=va
    rows=[];subjects=[]
    print('Stage14 multiseed: fixed training/validation participants; S043-S050 not loaded.')
    for seed in SEEDS:
        for mode in MODES:
            if seed==42:
                source=args.existing_seed42_dir/mode
                data=json.loads((source/'validation_metrics.json').read_text(encoding='utf-8'))
                if int(data.get('seed',-1))!=42 or int(data.get('n_val',-1))!=len(yva):
                    raise ValueError(f'{source}: unexpected seed42 metrics')
                prediction=check_predictions(source/'validation_predictions_with_subject.csv',yva,meta)
                epoch=int(data['best_epoch'])
                m=metrics(prediction,yva)
                if abs(m['val_balanced_accuracy']-float(data['validation_balanced_accuracy']))>1e-9:
                    raise ValueError('Seed42 metrics/predictions disagree')
                origin='existing_saved_checkpoint'
            else:
                source=args.out_dir/f'seed_{seed}'
                source.mkdir(parents=True,exist_ok=True)
                result,_=run_one(mode,Xtr,ytr,Xva,yva,source,seed,args.epochs,args.patience)
                epoch=int(result['best_epoch'])
                pred_file=source/mode/'validation_predictions.csv'
                raw=pd.read_csv(pred_file)
                if not np.array_equal(raw['true_condition'].to_numpy(dtype=int),yva):
                    raise ValueError(f'{pred_file}: order mismatch')
                prediction=raw['predicted_condition'].to_numpy(dtype=int)
                joined=meta[['subject','run','hand','condition','condition_label','qc_flag']].copy()
                joined['predicted_condition']=prediction
                joined['correct']=(prediction==yva)
                joined.to_csv(source/mode/'validation_predictions_with_subject.csv',index=False)
                m=metrics(prediction,yva)
                if abs(m['val_balanced_accuracy']-float(result['validation_balanced_accuracy']))>1e-9:
                    raise ValueError('New training result metrics/predictions disagree')
                origin='new_fixed_seed_training'
            print(f'{mode:17s} seed={seed} val BA={m["val_balanced_accuracy"]:.4f} epoch={epoch} ({origin})')
            rows.append(dict(seed=seed,mode=mode,checkpoint_epoch=epoch,origin=origin,**m))
            for subject in manifest['validation_subjects']:
                mask=meta.subject.to_numpy()==subject
                sm=metrics(prediction[mask],yva[mask])
                subjects.append(dict(seed=seed,mode=mode,subject=subject,n_trials=int(mask.sum()),**sm))
    args.out_dir.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(rows); df.to_csv(args.out_dir/'all_seeds_validation.csv',index=False)
    pd.DataFrame(subjects).to_csv(args.out_dir/'participant_by_seed_validation.csv',index=False)
    wide=df.pivot(index='seed',columns='mode',values='val_balanced_accuracy')
    wide['normalized_minus_ordinary_pp']=100*(wide['power_normalized']-wide['ordinary'])
    wide.to_csv(args.out_dir/'paired_seed_differences.csv')
    summary=df.groupby('mode',sort=False)['val_balanced_accuracy'].agg(['mean','std','min','max']).reset_index()
    summary.to_csv(args.out_dir/'seed_robustness_summary.csv',index=False)
    fig,ax=plt.subplots(figsize=(7.5,4.6))
    x=np.arange(len(SEEDS))
    width=.35
    for j,mode in enumerate(MODES):
        values=df.loc[df['mode']==mode].set_index('seed').loc[list(SEEDS),'val_balanced_accuracy'].to_numpy()*100
        ax.bar(x+(-.5+j)*width,values,width,label=mode)
    ax.axhline(50,color='gray',linestyle='--',label='50% reference')
    ax.set_xticks(x,[str(s) for s in SEEDS]);ax.set_xlabel('Random seed');ax.set_ylabel('Validation balanced accuracy (%)')
    ax.set_ylim(0,100);ax.legend();ax.set_title('Cross-participant validation — fixed CNN protocol')
    fig.tight_layout();fig.savefig(args.out_dir/'seed_robustness.png',dpi=200);plt.close(fig)
    (args.out_dir/'manifest.json').write_text(json.dumps({
        'task':'execution vs imagery; 15 EEG channels; participant-held-out validation',
        'seeds':list(SEEDS),'modes':list(MODES),'training_subjects':manifest['train_subjects'],
        'validation_subjects':manifest['validation_subjects'],'reserved_subjects_not_read':manifest['RESERVED_test_subjects_not_read'],
        'max_epochs':args.epochs,'early_stop_patience':args.patience,
        'checkpoint_selection':'minimum validation loss; no seed selected based on test performance',
        'warning':'3 seeds measure initialization/training sensitivity only. Same 7 validation subjects; condition confounded with run.'
    },indent=2),encoding='utf-8')
    print('Saved:',args.out_dir)
    print('No test participants were loaded. Do not select the best seed based on the held-out test.')

if __name__=='__main__':
    main()
