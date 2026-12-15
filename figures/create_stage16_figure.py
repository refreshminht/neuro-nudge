"""Reproducible Stage 16 supplementary figure from saved input-sensitivity CSV.

Usage:
 python figures/create_stage16_figure.py --csv results/cnn_sensitivity_50/development_validation_input_sensitivity.csv --out-dir figures

The figure is DESCRIPTIVE: fixed-checkpoint out-of-distribution perturbations.
This script neither retrains models nor changes saved results.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

MODS = ('ordinary','power_normalized')
STYLES = {'ordinary': dict(color='#a7a7a7', marker='o', label='Ordinary CNN'),
          'power_normalized': dict(color='#292929', marker='s', label='RMS-normalized CNN')}
GROUPS = ['FC row','C row','CP row','C3+C4','left lateral','right lateral']
CHANS = ['FC3','FC1','FCz','FC2','FC4','C3','C1','Cz','C2','C4','CP3','CP1','CPz','CP2','CP4']
BANDS = ['remove mu 8-13 Hz','remove beta 13-30 Hz']
REQUIRED = {'model','analysis_type','perturbation','delta_balanced_accuracy_pp','baseline_balanced_accuracy','perturbed_balanced_accuracy','execution_recall','imagery_recall','predicted_execution','predicted_imagery'}

def load(path):
    df=pd.read_csv(path)
    missing=REQUIRED-set(df.columns)
    if missing: raise ValueError('Missing CSV columns: '+', '.join(sorted(missing)))
    if set(df.model)!=set(MODS): raise ValueError('Expected exactly ordinary and power_normalized models')
    for kind, labels in [('retain',GROUPS),('drop_channel',CHANS),('bandstop',BANDS)]:
        for model in MODS:
            subset=df[(df.model==model)&(df.analysis_type==kind)]
            if len(subset)!=len(labels) or set(subset.perturbation)!=set(labels) or subset.perturbation.duplicated().any():
                raise ValueError(f'Unexpected or missing {model} {kind} perturbations')
    for _,r in df.iterrows():
        computed=100*(r.perturbed_balanced_accuracy-r.baseline_balanced_accuracy)
        if not np.isclose(computed,r.delta_balanced_accuracy_pp,atol=1e-4):
            raise ValueError(f'Inconsistent balanced accuracy delta: {r.model}/{r.perturbation}')
    return df

def plot(df,out_dir):
    out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.linewidth':0.8,
                         'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
                         'xtick.major.size':3,'ytick.major.size':3})
    fig=plt.figure(figsize=(12.2,7.6))
    gs=fig.add_gridspec(2,2, width_ratios=[1.17,1.0],height_ratios=[1.22,0.84],
                        left=.15,right=.985,bottom=.10,top=.94,wspace=.45,hspace=.45)
    ax_a=fig.add_subplot(gs[0,0]); ax_b=fig.add_subplot(gs[:,1]); ax_c=fig.add_subplot(gs[1,0])

    def panel(ax,kind,labels):
        y=np.arange(len(labels)); delta=.14
        for model,offset in [('ordinary',-delta),('power_normalized',delta)]:
            rows=df[(df.model==model)&(df.analysis_type==kind)].set_index('perturbation').loc[labels]
            x=rows.delta_balanced_accuracy_pp.to_numpy(dtype=float)
            sty=STYLES[model]
            ax.scatter(x,y+offset,marker=sty['marker'],s=30,color=sty['color'],
                       edgecolor='#333333' if model=='ordinary' else 'black',linewidth=.45,zorder=3)
        ax.set_yticks(y,labels)
        ax.invert_yaxis()
        ax.axvline(0,color='#666666',lw=.8,ls=(0,(3,3)),zorder=1)
        ax.grid(axis='x',color='#ededed',lw=.6,zorder=0)
        ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
        ax.set_xlabel('Change in balanced accuracy (percentage points)',labelpad=6)
        ax.tick_params(axis='y',length=0,pad=8)
        ax.tick_params(axis='x',pad=4)
        ax.margins(y=.09)
        return ax

    panel(ax_a,'retain',GROUPS)
    panel(ax_b,'drop_channel',CHANS)
    panel(ax_c,'bandstop',BANDS)
    for ax in (ax_a,ax_b,ax_c):
        xx=df[(df.analysis_type==('retain' if ax is ax_a else 'drop_channel' if ax is ax_b else 'bandstop'))].delta_balanced_accuracy_pp
        mi=min(-10.,np.floor(xx.min()-1));ma=max(3.,np.ceil(xx.max()+1))
        ax.set_xlim(mi,ma)
        ax.text(0.0,1.045, '(A)' if ax is ax_a else '(B)' if ax is ax_b else '(C)',
                transform=ax.transAxes,ha='right',va='bottom',fontsize=11,clip_on=False)
    ax_a.set_xticks([-10,-8,-6,-4,-2,0,2])
    ax_b.set_xticks([-10,-8,-6,-4,-2,0,2,4])
    ax_c.set_xticks([-10,-8,-6,-4,-2,0,2])
    handles=[Line2D([0],[0],ls='',marker=STYLES[m]['marker'],markersize=6,color=STYLES[m]['color'],
                    markeredgecolor='#333',label=STYLES[m]['label']) for m in MODS]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.40,.998),ncol=2,
               frameon=False,handletextpad=.5,columnspacing=2.2,fontsize=9)

    base=out_dir/'Figure_S1_CNN_Input_Sensitivity_Revised'
    fig.savefig(str(base)+'.png',dpi=400,facecolor='white')
    fig.savefig(str(base)+'.pdf',facecolor='white')
    fig.savefig(str(base)+'.svg',facecolor='white')
    plt.close(fig)
    print('Saved:',base.with_suffix('.png'),base.with_suffix('.pdf'),base.with_suffix('.svg'))
    for model in MODS:
        d=df[df.model==model]
        print(model,'baseline BA:', round(100*d.baseline_balanced_accuracy.iloc[0],2),'%',
              'retention all-class collapse:',int(((d.analysis_type=='retain') & ((d.predicted_execution==0)|(d.predicted_imagery==0))).sum()))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv',default='results/cnn_sensitivity_50/development_validation_input_sensitivity.csv')
    p.add_argument('--out-dir',default='figures')
    args=p.parse_args()
    plot(load(args.csv),args.out_dir)
