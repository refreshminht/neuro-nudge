"""Train identical compact CNNs on raw vs per-epoch power-normalized EEG.

Exploratory execution-vs-imagery comparison, whole-run validation.
Does not touch R11 or R12. Run from repo root:
python -m model.train_condition_cnn --data-dir outputs_condition_20
"""
import argparse
import copy
import csv
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix

class CompactCNN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, 16, kernel_size=15, padding=7, bias=False),
            nn.BatchNorm1d(16), nn.ELU(), nn.AvgPool1d(4),
            nn.Conv1d(16, 32, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(32), nn.ELU(), nn.AvgPool1d(4),
            nn.Conv1d(32, 32, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(32), nn.ELU(), nn.AdaptiveAvgPool1d(1),
            nn.Flatten(), nn.Dropout(0.4), nn.Linear(32, 2))
    def forward(self, x):
        return self.net(x)


def prepare_data(Xtr, Xva, mode):
    # Original input in volts. Training-only global channel scaling in 'ordinary'.
    if mode == 'ordinary':
        mu = Xtr.mean(axis=(0, 2), keepdims=True, dtype=np.float64)
        sd = Xtr.std(axis=(0, 2), keepdims=True, dtype=np.float64)
        sd = np.maximum(sd, 1e-12)
        a, b = (Xtr-mu)/sd, (Xva-mu)/sd
    else:
        # Per-epoch, per-channel RMS normalization removes total band-limited
        # amplitude per channel; it does NOT remove spectral shape, spatial
        # covariance, artifacts, or condition/run confounds.
        def norm(x):
            x = x.astype(np.float64)
            x = x - x.mean(axis=2, keepdims=True)
            rms = np.sqrt(np.mean(x*x, axis=2, keepdims=True))
            return x/np.maximum(rms, 1e-12)
        a, b = norm(Xtr), norm(Xva)
    return a.astype('float32'), b.astype('float32')


def evaluate(model, X, y):
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(X)
        logits = torch.cat([model(z) for z in x.split(64)])
        loss = nn.functional.cross_entropy(logits, torch.from_numpy(y)).item()
        pred = logits.argmax(1).numpy()
    return loss, accuracy_score(y, pred), balanced_accuracy_score(y, pred), pred


def run_one(mode, Xtr, ytr, Xva, yva, out, seed, epochs, patience):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    a, b = prepare_data(Xtr, Xva, mode)
    model = CompactCNN(a.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(a), torch.from_numpy(ytr)),
        batch_size=32, shuffle=True, generator=gen)
    best_loss, best_state, best_epoch, stale = float('inf'), None, 0, 0
    history = []
    for ep in range(1, epochs+1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()
        tr_loss, tr_acc, _, _ = evaluate(model, a, ytr)
        val_loss, val_acc, val_bal, _ = evaluate(model, b, yva)
        history.append({'epoch':ep,'train_loss':tr_loss,'train_accuracy':tr_acc,
                        'val_loss':val_loss,'val_accuracy':val_acc,'val_balanced_accuracy':val_bal})
        print(f'{mode:16s} epoch {ep:02d}: train {tr_acc:.3f} val {val_acc:.3f} val_loss {val_loss:.4f}',flush=True)
        if val_loss < best_loss - 1e-6:
            best_loss, best_state, best_epoch, stale = val_loss, copy.deepcopy(model.state_dict()), ep, 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    _, train_acc, train_bal, _ = evaluate(model, a, ytr)
    _, val_acc, val_bal, preds = evaluate(model, b, yva)
    sub = out / mode
    sub.mkdir(parents=True, exist_ok=True)
    torch.save({'model_state_dict':best_state,'n_channels':a.shape[1],
                'mode':mode, 'seed':seed}, sub/'best_model.pt')
    with (sub/'training_history.csv').open('w', newline='') as f:
        wr=csv.DictWriter(f,fieldnames=history[0]);wr.writeheader();wr.writerows(history)
    cm = confusion_matrix(yva, preds,labels=[0,1])
    metrics={'mode':mode,'best_epoch':best_epoch,'train_accuracy':train_acc,
             'train_balanced_accuracy':train_bal,'validation_accuracy':val_acc,
             'validation_balanced_accuracy':val_bal,'validation_confusion_matrix':cm.tolist(),
             'validation_prediction_counts':np.bincount(preds,minlength=2).tolist(),
             'n_train':len(ytr),'n_val':len(yva),'seed':seed}
    (sub/'validation_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    with (sub/'validation_predictions.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['true_condition','predicted_condition'])
        wr.writerows(zip(yva,preds))
    fig, ax=plt.subplots(figsize=(5.5,4.8))
    im=ax.imshow(cm,cmap='Blues')
    for i in range(2):
        for j in range(2): ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=15)
    ax.set_xticks([0,1],['Execution','Imagery']);ax.set_yticks([0,1],['Execution','Imagery'])
    ax.set_xlabel('Predicted');ax.set_ylabel('True')
    ax.set_title(f'{mode}: validation R07 / R08')
    fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(sub/'validation_confusion_matrix.png',dpi=180);plt.close(fig)
    return metrics, history


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-dir',type=Path,default=Path('outputs_condition_20'))
    ap.add_argument('--results-dir',type=Path,default=Path('results/condition_cnn_20'))
    ap.add_argument('--epochs',type=int,default=35)
    ap.add_argument('--patience',type=int,default=8)
    ap.add_argument('--seed',type=int,default=42)
    args=ap.parse_args()
    with np.load(args.data_dir/'train.npz') as z:
        Xtr,ytr=z['X'],z['y']
    with np.load(args.data_dir/'val.npz') as z:
        Xva,yva=z['X'],z['y']
    for xx,yy,name in [(Xtr,ytr,'train'),(Xva,yva,'val')]:
        if xx.ndim!=3 or xx.shape[1:]!=(15,480) or not np.isfinite(xx).all():
            raise ValueError(f'{name}: bad EEG shape/content')
        print(f'{name}: {xx.shape}; execution/imagery={np.bincount(yy,minlength=2).tolist()}')
    args.results_dir.mkdir(parents=True,exist_ok=True)
    results=[]
    for mode in ['ordinary','power_normalized']:
        result,history=run_one(mode,Xtr,ytr,Xva,yva,args.results_dir,args.seed,args.epochs,args.patience)
        results.append(result)
    fig,axs=plt.subplots(1,2,figsize=(11,4.5))
    for r in results:
        h=pd_read_history(args.results_dir/r['mode']/'training_history.csv')
        axs[0].plot(h[:,0],h[:,1],label=r['mode'])
        axs[1].plot(h[:,0],h[:,2]*100,label=r['mode'])
    axs[0].set_title('Validation loss');axs[1].set_title('Validation accuracy')
    axs[0].set_xlabel('Epoch');axs[1].set_xlabel('Epoch');axs[1].set_ylabel('Accuracy (%)')
    axs[1].axhline(50,color='gray',ls='--',label='50% reference')
    for a in axs: a.grid(alpha=.2);a.legend()
    fig.tight_layout();fig.savefig(args.results_dir/'validation_learning_curves.png',dpi=180);plt.close(fig)
    with (args.results_dir/'comparison.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(results[0]));wr.writeheader();wr.writerows(results)
    print('\nSELECTED VALIDATION CHECKPOINTS')
    for r in results:
        print(f"{r['mode']}: epoch={r['best_epoch']}, balanced accuracy={r['validation_balanced_accuracy']:.3f}, predictions={r['validation_prediction_counts']}")
    print(f'Results: {args.results_dir}')
    print('CAUTION: condition and run identity remain confounded. These are exploratory validation results, NOT final test or proof of neural condition signatures.')


def pd_read_history(p):
    from csv import DictReader
    with open(p,newline='') as f:
        rows=list(DictReader(f))
    return np.asarray([[float(r['epoch']),float(r['val_loss']),float(r['val_accuracy'])] for r in rows])

if __name__=='__main__':
    main()
