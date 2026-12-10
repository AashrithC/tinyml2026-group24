"""Plot every workload-block estimate from the two primary policies and their repeats."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
import matplotlib.pyplot as plt


def plot(source, output):
    with source.open(newline='') as table:
        data=[r for r in csv.DictReader(table) if r['stage']=='confirmation']
    by=defaultdict(list)
    for r in data:
        by[r['block']].append(r)
    names=sorted(by);assert len(names)==12 and all(len(x)==2 for x in by.values())
    fig,axes=plt.subplots(1,2,sharey=True,figsize=(7.0,3.35),gridspec_kw={'width_ratios':[1,1.55]})
    left,right=axes
    for ax in axes:
        ax.axvline(0,color='#657078',lw=.9,ls='--',zorder=0)
        ax.grid(axis='y',color='#dfe5e5',lw=.5,zorder=0)
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(labelsize=8,length=2)
    for i,name in enumerate(names):
        delta=[float(r['delta_percentage_points']) for r in by[name]]
        left.plot([min(delta),max(delta)],[i,i],lw=2.8,color='#adbdc4',solid_capstyle='round')
        left.scatter(mean(delta),i,s=22,color='#335570',zorder=3)
        pause=mean(float(r['delta_pause_ms']) for r in by[name]);first=mean(float(r['delta_first_ms']) for r in by[name])
        right.plot([min(pause,first),max(pause,first)],[i,i],lw=1.1,color='#c4cacc')
        right.scatter(pause,i,s=22,color='#157268',label='Cumulative pause' if i==0 else None,zorder=2)
        right.scatter(first,i,s=20,color='#ba591d',marker='D',label='First token' if i==0 else None,zorder=2)
    left.set_yticks(list(range(len(names))),[n.split('-')[-1] for n in names]);left.invert_yaxis();left.set_ylabel('Azure window',fontsize=9)
    left.set_xlabel('Change in qualification (pp)',fontsize=9);right.set_xlabel('Change in mean time per request (ms)',fontsize=9)
    right.legend(loc='lower left',bbox_to_anchor=(0,1.01),ncol=2,frameon=False,fontsize=8,handletextpad=.2,columnspacing=1)
    left.set_title('Joint request deadlines',fontsize=9.5,loc='left',pad=9)
    fig.subplots_adjust(left=.095,right=.98,bottom=.16,top=.88,wspace=.15)
    fig.savefig(output,dpi=210,bbox_inches='tight',pad_inches=.07)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    argv=p.parse_args();plot(argv.source,argv.output)
