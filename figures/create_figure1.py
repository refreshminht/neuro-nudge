"""NEURO 240 Figure 1: Reproducible experimental-design schematic.

Run from the project root or any directory:
  python create_figure1.py --out-dir figures

No EEG data files are required: this is a diagram of the fixed protocols,
not a data-derived performance graph. Exports PNG, SVG and vector PDF.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

INK = '#142337'
MUTED = '#516173'
GRID = '#DCE4EC'
BG = '#F7F9FC'
BLUE = '#17558B'
BLUE_FADE = '#E8F1F9'
TEAL = '#117C75'
TEAL_FADE = '#E8F6F3'
PURPLE = '#7047A4'
PURPLE_FADE = '#F1EDF8'
ORANGE = '#BA691C'
ORANGE_FADE = '#FFF3E5'


def rect(ax, xy, w, h, face, edge=GRID, rad=0.018, lw=1.05):
    patch = FancyBboxPatch(xy, w, h, boxstyle=f'round,pad=0.008,rounding_size={rad}',
                           linewidth=lw, facecolor=face, edgecolor=edge, mutation_aspect=1)
    ax.add_patch(patch)
    return patch


def txt(ax, x, y, s, size=11, color=INK, weight='normal', ha='left', va='center', linespacing=1.3):
    return ax.text(x,y,s,fontsize=size,color=color,fontweight=weight,ha=ha,va=va,linespacing=linespacing)


def arrow(ax, a, b, color='#8797A8', lw=1.5, scale=13):
    patch = FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=scale,linewidth=lw,
                            color=color,connectionstyle='arc3,rad=0')
    ax.add_patch(patch)


def pill(ax, x, y, w, h, label, color, face):
    rect(ax,(x,y),w,h,face,edge='none',rad=0.016,lw=0)
    txt(ax,x+w/2,y+h/2,label,size=10.2,color=color,weight='bold',ha='center')


def main(out_dir):
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'ps.fonttype':42,
                         'svg.fonttype':'none','savefig.facecolor':'white'})
    fig = plt.figure(figsize=(16.0,9.1),facecolor='white')
    ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
    # Header
    txt(ax,.047,.958,'FIGURE 1  |  EXPERIMENTAL DESIGN',size=12,color=BLUE,weight='bold')
    txt(ax,.047,.916,'Two complementary EEG analyses with distinct evaluation protocols',size=19.4,weight='bold')
    txt(ax,.047,.870,'PhysioNet EEGMMIDB  ·  160 Hz  ·  64-channel recordings  ·  8–30 Hz filtering  ·  0.5–3.5 s task epochs',
        size=11.2,color=MUTED)
    # Vertical divider / two big panels
    rect(ax,(.045,.170),.444,.657,'#FFFFFF',edge=GRID,rad=.018,lw=1.2)
    rect(ax,(.509,.170),.445,.657,'#FFFFFF',edge=GRID,rad=.018,lw=1.2)
    # Panel titles
    pill(ax,.066,.772,.048,.036,'A',BLUE,BLUE_FADE)
    txt(ax,.128,.790,'Motor decoding and zero-shot transfer',size=14.1,weight='bold')
    txt(ax,.068,.749,'Task: left versus right fist  |  20 participants (S001–S020)',size=10.5,color=MUTED)
    pill(ax,.529,.772,.048,.036,'B',TEAL,TEAL_FADE)
    txt(ax,.592,.790,'Execution versus imagery classification',size=13.75,weight='bold')
    txt(ax,.531,.749,'Task: execution (0) versus imagery (1)  |  50-person cohort',size=10.1,color=MUTED)

    # A setup block
    rect(ax,(.067,.646),.400,.071,BLUE_FADE,edge='#C8DBEC',rad=.012)
    txt(ax,.084,.687,'MODEL INPUT',size=9.3,color=BLUE,weight='bold')
    txt(ax,.084,.662,'64 channels × 480 samples  •  R03 execution training',size=11.0)
    arrow(ax,(.269,.644),(.269,.611),BLUE)
    # model
    rect(ax,(.119,.556),.293,.053,'#FFFFFF',edge='#AFC4D7',rad=.012)
    txt(ax,.266,.582,'CNN    |    LSTM    |    CSP + LDA',size=11.3,weight='bold',ha='center')
    arrow(ax,(.269,.556),(.269,.527),BLUE)
    # split arrows to 3 endpoints
    ax.plot([.125,.409],[.520,.520],color='#8FA1B4',lw=1.4)
    ax.plot([.125,.125],[.520,.506],color='#8FA1B4',lw=1.4)
    ax.plot([.269,.269],[.520,.506],color='#8FA1B4',lw=1.4)
    ax.plot([.409,.409],[.520,.506],color='#8FA1B4',lw=1.4)
    # A 3 vertical boxes
    boxes=[(.075,BLUE_FADE,BLUE,'R07','Execution','Validation'),
           (.221,PURPLE_FADE,PURPLE,'R11','Execution','Held-out run'),
           (.367,ORANGE_FADE,ORANGE,'R04 / R08 / R12','Imagery','Zero-shot transfer')]
    for x,face,c,run,kind,role in boxes:
        w=.116 if x!=.367 else .105
        rect(ax,(x,.370),w,.132,face,edge='none',rad=.012)
        txt(ax,x+w/2,.478,run,size=10.0 if x!=.367 else 8.25,color=c,weight='bold',ha='center')
        txt(ax,x+w/2,.443,kind,size=10.0,weight='bold',ha='center')
        txt(ax,x+w/2,.404,role,size=9.5,color=MUTED,ha='center')
    # A outcome block
    rect(ax,(.069,.250),.396,.082,'#F7FAFD',edge='#D7E3EE',rad=.012)
    txt(ax,.267,.307,'OUTPUT',size=9.2,color=BLUE,weight='bold',ha='center')
    txt(ax,.267,.282,'Left/right balanced accuracy and execution → imagery transfer',size=10.0,ha='center')
    txt(ax,.267,.255,'Same people across runs; not subject-held-out',size=9.3,color=MUTED,ha='center')

    # B cards: dataset split
    part=[(.530,.646,.120,TEAL_FADE,TEAL,'TRAIN','S001–S035','35 people'),
          (.672,.646,.120,BLUE_FADE,BLUE,'VALIDATE','S036–S042','7 unseen'),
          (.814,.646,.120,PURPLE_FADE,PURPLE,'RESERVED','S043–S050','8 untouched')]
    for x,y,w,face,c,l1,l2,l3 in part:
        rect(ax,(x,y),w,.082,face,edge='none',rad=.012)
        txt(ax,x+w/2,y+.062,l1,size=9.1,color=c,weight='bold',ha='center')
        txt(ax,x+w/2,y+.038,l2,size=10.1,weight='bold',ha='center')
        txt(ax,x+w/2,y+.014,l3,size=9.0,color=MUTED,ha='center')
    txt(ax,.732,.611,'For train and validation participants, both conditions use:',size=10.2,ha='center',color=MUTED)
    rect(ax,(.530,.533),.404,.059,'#F7FAFD',edge='#D7E3EE',rad=.012)
    txt(ax,.732,.566,'Execution: R03 / R07 / R11',size=10.5,color=BLUE,weight='bold',ha='center')
    txt(ax,.732,.544,'Imagery: R04 / R08 / R12',size=10.5,color=ORANGE,weight='bold',ha='center')
    arrow(ax,(.732,.531),(.732,.506),TEAL)
    rect(ax,(.582,.447),.301,.057,TEAL_FADE,edge='#C8E6DF',rad=.012)
    txt(ax,.732,.477,'15 sensorimotor channels  ×  480 samples',size=10.7,weight='bold',ha='center')
    arrow(ax,(.732,.446),(.732,.420),TEAL)
    rect(ax,(.535,.362),.194,.057,BLUE_FADE,edge='#C7DCEC',rad=.012)
    txt(ax,.632,.392,'CNN comparison',size=10.7,weight='bold',ha='center')
    txt(ax,.632,.373,'Ordinary  /  RMS-normalized',size=9.1,ha='center',color=MUTED)
    rect(ax,(.748,.362),.183,.057,ORANGE_FADE,edge='#F2DECB',rad=.012)
    txt(ax,.839,.392,'Spectral baselines',size=10.5,weight='bold',ha='center')
    txt(ax,.839,.373,'Absolute  /  relative power',size=9.0,ha='center',color=MUTED)
    rect(ax,(.534,.250),.396,.079,'#F2F9F7',edge='#CEE8E1',rad=.012)
    txt(ax,.732,.307,'OUTPUT',size=9.2,color=TEAL,weight='bold',ha='center')
    txt(ax,.732,.283,'Unseen-participant validation  •  multiseed  •  QC sensitivity',size=9.9,ha='center')
    txt(ax,.732,.258,'Final test participants not used in model development',size=9.1,color=MUTED,ha='center')

    # full-width caveat under both panels
    rect(ax,(.048,.077),.904,.067,'#FFF9F0',edge='#F1DCBC',rad=.011)
    circ=Circle((.070,.110),.012,color=ORANGE);ax.add_patch(circ)
    txt(ax,.070,.110,'!',size=11,weight='bold',color='white',ha='center')
    txt(ax,.092,.124,'INTERPRETATION LIMIT',size=9.4,color=ORANGE,weight='bold')
    txt(ax,.092,.100,'Execution and imagery are recorded in separate run families: condition is confounded with recording run.',size=10.7)
    txt(ax,.048,.040,'Protocol schematic only  •  Figure contains no measured performance results',size=9.1,color=MUTED)
    out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True)
    for ext in ('png','svg','pdf'):
        fig.savefig(out_dir/f'Figure_1_Experimental_Design.{ext}',dpi=300,facecolor='white')
    plt.close(fig)
    print('Saved Figure 1: PNG, SVG, PDF ->',out_dir.resolve())

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out-dir',default='figures',help='Output directory')
    a=p.parse_args();main(a.out_dir)
