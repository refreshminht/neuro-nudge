"""Train ordinary/power-normalized CNNs with participant-held-out validation.

Usage (from neuro-nudge root):
 python -m model.train_condition_subject_holdout --data-dir outputs_condition_subject_50 --results-dir results/condition_cnn_subject_50

Reuses CompactCNN, normalization and training logic from
model.train_condition_cnn; never loads reserved S043-S050 participants.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from model.train_condition_cnn import run_one, pd_read_history


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=Path('outputs_condition_subject_50'))
    p.add_argument('--results-dir',type=Path,default=Path('results/condition_cnn_subject_50'))
    p.add_argument('--epochs',type=int,default=35)
    p.add_argument('--patience',type=int,default=8)
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    if args.results_dir.exists() and any(args.results_dir.iterdir()):
        raise FileExistsError('Results folder is not empty; choose a fresh --results-dir to protect earlier experiments.')
    manifest=json.loads((args.data_dir/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('protocol') != 'cross-participant development validation; all three runs per condition':
        raise ValueError('Incorrect manifest: this runner needs the participant-held-out dataset.')
    with np.load(args.data_dir/'train.npz',allow_pickle=False) as d:
        Xtr,ytr=d['X'],d['y']
    with np.load(args.data_dir/'val.npz',allow_pickle=False) as d:
        Xva,yva=d['X'],d['y']
    train_meta=pd.read_csv(args.data_dir/'train_metadata.csv')
    val_meta=pd.read_csv(args.data_dir/'val_metadata.csv')
    for name,X,y,meta in [('train',Xtr,ytr,train_meta),('val',Xva,yva,val_meta)]:
        if X.ndim!=3 or X.shape[1:]!=(15,480) or len(y)!=len(meta) or not np.isfinite(X).all():
            raise ValueError(f'{name}: unexpected shape/content')
        if not np.array_equal(y,meta['condition_label'].to_numpy(dtype=int)):
            raise ValueError(f'{name}: label/metadata mismatch')
        if not np.array_equal(np.unique(y),[0,1]):
            raise ValueError(f'{name}: both classes required')
        print(f'{name}: {X.shape}, execution/imagery={np.bincount(y,minlength=2)}, participants={meta.subject.nunique()}')
    if set(train_meta.subject) & set(val_meta.subject):
        raise ValueError('Participant overlap detected!')
    if set(val_meta.subject) & set(manifest['RESERVED_test_subjects_not_read']):
        raise ValueError('Reserved subjects accidentally used for development!')

    args.results_dir.mkdir(parents=True, exist_ok=False)
    summary=[]
    for mode in ['ordinary','power_normalized']:
        metrics,_=run_one(mode,Xtr,ytr,Xva,yva,args.results_dir,args.seed,args.epochs,args.patience)
        summary.append(metrics)
        sub=args.results_dir/mode
        preds=pd.read_csv(sub/'validation_predictions.csv')
        if len(preds)!=len(val_meta):
            raise ValueError('Prediction/metadata count mismatch')
        joined=val_meta[['subject','run','hand','condition','condition_label']].copy()
        joined['predicted_condition']=preds['predicted_condition'].astype(int).to_numpy()
        joined['correct']=(joined['condition_label']==joined['predicted_condition'])
        joined.to_csv(sub/'validation_predictions_with_subject.csv',index=False)
        cm=confusion_matrix(yva,joined.predicted_condition,labels=[0,1])
        fig,ax=plt.subplots(figsize=(5.8,5.0))
        im=ax.imshow(cm,cmap='Blues',vmin=0)
        for i in range(2):
            for j in range(2):
                ax.text(j,i,str(int(cm[i,j])),ha='center',va='center',fontsize=15,
                        color='white' if cm[i,j]>cm.max()/2 else 'black')
        ax.set_xticks([0,1],['Execution','Imagery'])
        ax.set_yticks([0,1],['Execution','Imagery'])
        ax.set_xlabel('Predicted condition');ax.set_ylabel('Actual condition')
        ax.set_title(f'{mode}: unseen-participant validation\nS036–S042; all six movement runs')
        fig.colorbar(im,ax=ax,label='Trials',shrink=.8)
        fig.tight_layout();fig.savefig(sub/'validation_confusion_matrix.png',dpi=190);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4.5))
    for r in summary:
        a=pd_read_history(args.results_dir/r['mode']/'training_history.csv')
        axs[0].plot(a[:,0],a[:,1],label=r['mode'])
        axs[1].plot(a[:,0],100*a[:,2],label=r['mode'])
    axs[0].set_title('Validation cross-entropy')
    axs[1].set_title('Unseen-participant validation accuracy')
    axs[0].set_xlabel('Epoch');axs[1].set_xlabel('Epoch')
    axs[1].set_ylabel('Accuracy (%)')
    axs[1].axhline(50,ls='--',color='gray',label='50% reference')
    for ax in axs:ax.legend();ax.grid(alpha=.2)
    fig.suptitle('Execution vs imagery: S001–S035 train, S036–S042 validate')
    fig.tight_layout();fig.savefig(args.results_dir/'validation_learning_curves.png',dpi=190);plt.close(fig)
    with (args.results_dir/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]))
        writer.writeheader();writer.writerows(summary)
    (args.results_dir/'experiment_manifest.json').write_text(json.dumps({
        'data_dir':str(args.data_dir),'seed':args.seed,
        'training_subjects':manifest['train_subjects'],
        'validation_subjects':manifest['validation_subjects'],
        'reserved_subjects':manifest['RESERVED_test_subjects_not_read'],
        'confound':'run and condition remain intrinsically confounded',
        'result_status':'exploratory validation; NOT final test'},indent=2),encoding='utf-8')
    print('\nFINAL RESULTS')
    for row in summary:
        print(f"{row['mode']}: epoch {row['best_epoch']}; validation BA {row['validation_balanced_accuracy']:.3f}; predictions {row['validation_prediction_counts']}")
    print('Saved results:',args.results_dir)
    print('No S043–S050 test participants used.')


if __name__=='__main__':
    main()
