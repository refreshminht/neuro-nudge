"""Create journal-style Figure 5 from the original 20-participant EEG spectra.

Panels:
(A) Mu-band (8-13 Hz) scalp map, imagery minus execution
(B) Beta-band (13-30 Hz) scalp map, imagery minus execution
(C) Paired participant-level central-minus-peripheral contrasts (both bands)

No data-driven model selection, statistical significance markers or ERD claims.
Requires: numpy, pandas, matplotlib, mne.

From repository root:
 python figures/create_figure5_journal.py \
   --channel-csv results/channel_frequency_20/execution_imagery_power_differences.csv \
   --regional-csv results/channel_frequency_20/regional_power_comparison.csv \
   --out-dir figures
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
import mne

STEM = 'Figure_5_Spectral_Topography_and_Regional_Contrast_Journal'

def read_sources(channel_csv: Path, regional_csv: Path):
    ch = pd.read_csv(channel_csv)
    reg = pd.read_csv(regional_csv)
    required_ch = {'band','channel','mean_imagery_minus_execution_db','q_fdr'}
    required_reg = {'subject','band','central_minus_peripheral_db'}
    for frame, cols, name in [(ch, required_ch, 'channel'), (reg, required_reg, 'regional')]:
        if not cols.issubset(frame.columns):
            raise ValueError(f'{name} file missing columns: {sorted(cols-set(frame.columns))}')
    ch = ch.copy(); reg = reg.copy()
    ch['band'] = ch.band.str.lower()
    reg['band'] = reg.band.str.lower()
    if set(ch.band) != {'mu','beta'} or set(reg.band) != {'mu','beta'}:
        raise ValueError('Expected mu and beta in both files')
    if ch.duplicated(['band','channel']).any() or reg.duplicated(['band','subject']).any():
        raise ValueError('Duplicate channel/band or subject/band rows')
    mu = ch[ch.band.eq('mu')].set_index('channel')
    be = ch[ch.band.eq('beta')].set_index('channel')
    if len(mu)!=64 or set(mu.index)!=set(be.index):
        raise ValueError('Expected matching 64 EEG electrodes for mu and beta')
    if reg.groupby('band').subject.nunique().to_dict() != {'beta':20,'mu':20}:
        raise ValueError('Expected the 20 development participants for each band')
    if reg.subject.nunique()!=20:
        raise ValueError('Expected identical 20 participants')
    if not np.isfinite(ch.mean_imagery_minus_execution_db).all() or not np.isfinite(reg.central_minus_peripheral_db).all():
        raise ValueError('Nonfinite numerical values')
    return ch, reg

def make_figure(channel_csv, regional_csv, out_dir):
    ch, reg = read_sources(Path(channel_csv), Path(regional_csv))
    montage = mne.channels.make_standard_montage('standard_1005')
    channels = ch.loc[ch.band=='mu','channel'].tolist()
    if any(e not in montage.ch_names for e in channels):
        raise ValueError('Unknown electrode name in standard_1005 montage')
    info = mne.create_info(ch_names=channels, sfreq=160, ch_types='eeg')
    info.set_montage(montage)
    # Positions are fixed by the standard montage, independent of measured power.
    data = {band:ch[ch.band.eq(band)].set_index('channel').loc[channels,'mean_imagery_minus_execution_db'].to_numpy(float)
            for band in ('mu','beta')}
    plt.rcParams.update({
        'font.family':'DejaVu Sans', 'font.size':9.0,
        'axes.linewidth':0.75, 'axes.edgecolor':'#333333',
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
        'savefig.facecolor':'white'
    })
    fig = plt.figure(figsize=(10.1,4.00), facecolor='white')
    # Dedicated space below maps for the shared color bar.
    gs = fig.add_gridspec(1,3, left=.035,right=.985,bottom=.235,top=.84,
                          width_ratios=[1.02,1.02,1.18], wspace=.20)
    axes = [fig.add_subplot(gs[0,i]) for i in range(3)]
    for ax in axes:
        ax.set_facecolor('white')
    cmap = plt.get_cmap('RdBu_r')
    lim = .6
    for ax,band,label in zip(axes[:2],('mu','beta'),('(A)','(B)')):
        mne.viz.plot_topomap(data[band],info,axes=ax,show=False, vlim=(-lim,lim),
                             cmap=cmap, sensors=True, contours=0,
                             image_interp='cubic', extrapolate='head',
                             outlines='head', sphere=(0.,0.,0.,0.095))
        ax.text(-.09,1.15,label,transform=ax.transAxes,va='bottom',ha='left',fontsize=10)
        ax.text(.50,1.04,'Mu (8–13 Hz)' if band=='mu' else 'Beta (13–30 Hz)',
                transform=ax.transAxes,ha='center',va='bottom',fontsize=9)
    # Color scale is shared; center it beneath the scalp-map centers,
    # not beneath the full 3-panel canvas.
    centers = [(ax.get_position().x0 + ax.get_position().x1) / 2 for ax in axes[:2]]
    centered_on_maps = float(np.mean(centers))
    cbar_width = 0.395
    cax = fig.add_axes([centered_on_maps - cbar_width/2, .105, cbar_width, .035])
    sm = plt.cm.ScalarMappable(norm=mcolors.Normalize(-lim,lim),cmap=cmap)
    sm.set_array([])
    cb=fig.colorbar(sm,cax=cax,orientation='horizontal',ticks=[-.6,-.3,0,.3,.6])
    cb.ax.tick_params(labelsize=8, length=2, pad=2)
    cb.outline.set_linewidth(.55)
    cb.set_label('Imagery − execution power (dB)',fontsize=8.5,labelpad=4)

    # Panel C: same participants in both frequency bands. Gray segments link participant pairs;
    # diamonds mark cohort means. The paired plot makes the participant, not the epoch, the unit.
    ax=axes[2]
    wide = reg.pivot(index='subject',columns='band',values='central_minus_peripheral_db').sort_index()
    if wide.isna().any().any() or len(wide)!=20:
        raise ValueError('Expected all 20 participants paired across mu/beta')
    a=wide['mu'].to_numpy(); b=wide['beta'].to_numpy()
    for u,v in zip(a,b):
        ax.plot([0,1],[u,v],color='#B7B7B7',linewidth=.65,zorder=1)
        ax.plot(0,u,'o',markersize=3.6,markerfacecolor='#FFFFFF',markeredgecolor='#888888',markeredgewidth=.65,zorder=2)
        ax.plot(1,v,'o',markersize=3.6,markerfacecolor='#FFFFFF',markeredgecolor='#888888',markeredgewidth=.65,zorder=2)
    means=[a.mean(),b.mean()]
    ax.scatter([0,1],means,s=48,marker='D',color='#171717',zorder=4)
    ax.axhline(0,color='#777777',linestyle=(0,(3,3)),linewidth=.85,zorder=0)
    ax.set_xlim(-.28,1.28)
    ylo=min(-.75,float(min(a.min(),b.min()))-.18)
    yhi=max(2.0,float(max(a.max(),b.max()))+.28)
    ax.set_ylim(ylo,yhi)
    ax.set_xticks([0,1],['Mu (8–13 Hz)','Beta (13–30 Hz)'])
    ax.set_ylabel('Central − peripheral contrast (dB)',labelpad=5)
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(direction='out',length=3,width=.75,pad=4)
    ax.text(-.10,1.09,'(C)',transform=ax.transAxes,va='bottom',ha='left',fontsize=10)
    # Explicit marker key: light connected circles are individual participants;
    # filled diamonds are across-participant means.
    handles = [
        Line2D([0], [0], color='#B7B7B7', lw=.8, marker='o', markersize=4,
               markerfacecolor='white', markeredgecolor='#888888', label='Participants (n = 20)'),
        Line2D([0], [0], color='none', marker='D', markersize=6,
               markerfacecolor='#171717', markeredgecolor='#171717', label='Group mean'),
    ]
    ax.legend(handles=handles, loc='upper right', bbox_to_anchor=(1, 1.01),
              frameon=False, fontsize=7.6, handlelength=1.7, labelspacing=.4,
              borderaxespad=.2)
    out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True)
    stem=out_dir/STEM
    for ext in ('png','pdf','svg'):
        fig.savefig(stem.with_suffix('.'+ext),dpi=600,facecolor='white')
    plt.close(fig)
    for band in ('mu','beta'):
        x=reg[reg.band.eq(band)].central_minus_peripheral_db.to_numpy()
        q=ch[ch.band.eq(band)].q_fdr
        print(f'{band}: central-minus-peripheral mean {x.mean():+.4f} dB; '
              f'{sum(q<.05)}/64 channels q<0.05')
    print('Saved:',stem,'[PNG / PDF / SVG]')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--channel-csv',default='results/channel_frequency_20/execution_imagery_power_differences.csv')
    parser.add_argument('--regional-csv',default='results/channel_frequency_20/regional_power_comparison.csv')
    parser.add_argument('--out-dir',default='figures')
    args=parser.parse_args()
    make_figure(args.channel_csv,args.regional_csv,args.out_dir)
