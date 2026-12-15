"""Stage 15: participant AND run-pair generalization control.

TRAIN: S001-S028, execution 03/07, imagery 04/08.
MODEL SELECTION VALIDATION: S029-S035, same run pairs, disjoint people.
EVALUATION (not checkpoint selection): S036-S042, execution 11, imagery 12.
S043-S050 RESERVED: never opened.

Run from repo root:
python -m model.run_run_pair_control --data-dir outputs_condition_runpair_50 --results-dir results/condition_runpair_50

IMPORTANT: This is exploratory because the team previously explored S036-S042;
condition remains confounded with run family even on unseen run pairs.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model.train_condition_cnn import run_one, prepare_data, CompactCNN, evaluate
from src.run_matched_spectral_baselines import get_band_powers, build_features


def summarize(y, pred):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    return {
        'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
        'accuracy': float(np.mean(y == pred)),
        'execution_recall': float(cm[0, 0] / cm[0].sum()),
        'imagery_recall': float(cm[1, 1] / cm[1].sum()),
        'predicted_execution': int((pred == 0).sum()),
        'predicted_imagery': int((pred == 1).sum()),
        'confusion_matrix': cm.tolist(),
    }


def read_split(folder, split, people, runs):
    with np.load(folder/f'{split}.npz', allow_pickle=False) as z:
        X = z['X'].astype(np.float32)
        y = z['y'].astype(int)
        ch = z['channels'].astype(str)
        sfreq = float(z['sfreq'])
    meta = pd.read_csv(folder/f'{split}_metadata.csv')
    if X.ndim != 3 or X.shape[1:] != (15,480) or len(meta) != len(y) or len(y) != len(X):
        raise ValueError(f'{split}: invalid shapes')
    if not np.isfinite(X).all() or not np.array_equal(y, meta.condition_label.to_numpy(dtype=int)):
        raise ValueError(f'{split}: invalid content or labels')
    if sfreq != 160. or not np.array_equal(np.unique(y),[0,1]):
        raise ValueError(f'{split}: wrong sampling rate or class balance')
    if sorted(set(meta.subject)) != people or sorted(set(meta.run.astype(int))) != runs:
        raise ValueError(f'{split}: incorrect people or runs')
    return X,y,meta,ch


def predict_checkpoint(path, mode, Xtr, Xev):
    # prepare_data derives global channel normalization exclusively from Xtr.
    _, Xnorm = prepare_data(Xtr, Xev, mode)
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    if ckpt['mode'] != mode or int(ckpt['n_channels']) != 15:
        raise ValueError(f'Checkpoint and EEG mismatch: {mode}')
    network = CompactCNN(15)
    network.load_state_dict(ckpt['model_state_dict'])
    network.eval()
    with torch.no_grad():
        logits = torch.cat([network(chunk) for chunk in torch.from_numpy(Xnorm).split(64)])
    return logits.argmax(dim=1).cpu().numpy()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=Path('outputs_condition_runpair_50'))
    p.add_argument('--results-dir',type=Path,default=Path('results/condition_runpair_50'))
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--epochs',type=int,default=35)
    p.add_argument('--patience',type=int,default=8)
    args=p.parse_args()
    if args.results_dir.exists():
        raise FileExistsError(f'No overwrite permitted: {args.results_dir}')
    manifest=json.loads((args.data_dir/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('protocol') != 'train/validation separated by participant; exploratory run-pair evaluation on additional people':
        raise ValueError('Incorrect run-pair dataset manifest')
    expected={'train':(list(f'S{i:03d}' for i in range(1,29)),[3,4,7,8]),
              'val':(list(f'S{i:03d}' for i in range(29,36)),[3,4,7,8]),
              'eval':(list(f'S{i:03d}' for i in range(36,43)),[11,12])}
    if manifest['reserved_subjects_not_read'] != [f'S{i:03d}' for i in range(43,51)]:
        raise ValueError('Reserved participant IDs differ')
    all_data={}
    for split,(people,runs) in expected.items():
        if manifest[f'{"evaluation" if split == "eval" else "validation" if split == "val" else "train"}_subjects'] != people:
            raise ValueError(f'{split}: participant manifest mismatch')
        if manifest[f'{"evaluation" if split == "eval" else "validation" if split == "val" else "train"}_runs'] != runs:
            raise ValueError(f'{split}: run manifest mismatch')
        all_data[split]=read_split(args.data_dir, split, people, runs)
        X,y,meta,ch=all_data[split]
        print(f'{split}: X={X.shape}, classes={np.bincount(y,minlength=2).tolist()}, people={len(people)}, runs={runs}',flush=True)
    if not (np.array_equal(all_data['train'][3],all_data['val'][3]) and
            np.array_equal(all_data['train'][3],all_data['eval'][3])):
        raise ValueError('Channel mismatch')
    if (set(all_data['train'][2].subject)&set(all_data['val'][2].subject) or
        set(all_data['train'][2].subject)&set(all_data['eval'][2].subject) or
        set(all_data['val'][2].subject)&set(all_data['eval'][2].subject)):
        raise ValueError('Participant leakage')
    Xtr,ytr,_,_=all_data['train']
    Xva,yva,_,_=all_data['val']
    Xev,yev,mev,_=all_data['eval']
    args.results_dir.mkdir(parents=True,exist_ok=False)
    results=[]
    for mode in ('ordinary','power_normalized'):
        val_metrics,_=run_one(mode,Xtr,ytr,Xva,yva,args.results_dir,args.seed,args.epochs,args.patience)
        # Evaluation is called AFTER the checkpoint has been selected and saved.
        predictions=predict_checkpoint(args.results_dir/mode/'best_model.pt',mode,Xtr,Xev)
        metric=summarize(yev,predictions)
        results.append({'model':f'CNN {mode}','seed':args.seed,'checkpoint_epoch':val_metrics['best_epoch'],
                        'selection_val_balanced_accuracy':val_metrics['validation_balanced_accuracy'],
                        **metric})
        df=mev[['subject','run','condition_label','qc_flag']].copy()
        df['predicted_condition']=predictions
        df.to_csv(args.results_dir/mode/'evaluation_predictions_with_subject.csv',index=False)
        print(f'CNN {mode}: selection BA={val_metrics["validation_balanced_accuracy"]:.4f}, '
              f'evaluation BA={metric["balanced_accuracy"]:.4f}',flush=True)

    # Classical baselines use training-only standardization and fitting, no tuning.
    print('Evaluating fixed conventional spectral baselines...',flush=True)
    pt=get_band_powers(Xtr,160.,batch_size=64)
    pv=get_band_powers(Xva,160.,batch_size=64)
    pe=get_band_powers(Xev,160.,batch_size=64)
    for feat in ('absolute_log_power','relative_mu_beta','relative_spectral_shape'):
        a=build_features(pt,feat)
        b=build_features(pv,feat)
        c=build_features(pe,feat)
        if any(not np.isfinite(xx).all() for xx in (a,b,c)):
            raise ValueError(f'{feat}: nonfinite features')
        clf=make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000,random_state=args.seed))
        clf.fit(a,ytr)
        v=clf.predict(b)
        pred=clf.predict(c)
        metric=summarize(yev,pred)
        results.append({'model':f'Spectral {feat}','seed':args.seed,'checkpoint_epoch':None,
                        'selection_val_balanced_accuracy':float(balanced_accuracy_score(yva,v)),
                        **metric})
        df=mev[['subject','run','condition_label','qc_flag']].copy()
        df['predicted_condition']=pred
        df.to_csv(args.results_dir/f'{feat}_evaluation_predictions.csv',index=False)
        print(f'Spectral {feat}: selection BA={balanced_accuracy_score(yva,v):.4f}, '
              f'evaluation BA={metric["balanced_accuracy"]:.4f}',flush=True)
    d=pd.DataFrame(results)
    d.to_csv(args.results_dir/'runpair_evaluation_summary.csv',index=False)
    (args.results_dir/'runpair_experiment_manifest.json').write_text(json.dumps({
        **manifest,'seed':args.seed,'checkpoint_selection_rule':'minimum validation cross-entropy for CNN',
        'evaluation_used_for_checkpoint_selection':False,
        'evaluation_status':'EXPLORATORY post-development run-pair control, not independent final test',
        'warning':'Intrinsic condition/run-family confound remains. New runs and participants are not definitive proof of neural origin. Previously analyzed S036-S042 are not pristine final test subjects.'
    },indent=2),encoding='utf-8')
    print('\nEXPLORATORY NEW RUN-PAIR EVALUATION')
    print(d[['model','selection_val_balanced_accuracy','balanced_accuracy','execution_recall','imagery_recall']].to_string(index=False))
    print('No S043-S050 files opened. Do NOT cherry-pick or tune on evaluation results.')

if __name__=='__main__':
    main()
