"""Plot every measured whole position and the three interleaved repetitions."""
import csv
import sys
from pathlib import Path
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

def plot(source,out):
    with source.open(newline="") as f:rows=list(csv.DictReader(f))
    whole=[r for r in rows if r["phase"]=="placements"]
    split=[r for r in rows if r["phase"]=="pilot" and r["arm"]=="interleaved"]
    assert len(whole)==228 and len(split)==3
    fig,ax=plt.subplots(figsize=(7.2,3.2),layout="constrained")
    ax.add_patch(Rectangle((0,0),1000,100,facecolor="#e6f3ed",edgecolor="none",zorder=0))
    ax.axvline(1000,color="#689c88",lw=1,ls="--");ax.axhline(100,color="#689c88",lw=1,ls="--")
    def dots(rr,color,marker,size,order):
        ax.scatter([float(r["N_first_ms"]) for r in rr],[float(r["I_max_gap_ms"]) for r in rr],
                   s=size,marker=marker,c=color,alpha=.8,linewidths=0,zorder=order)
    dots(whole,"#304f70","o",8,2);dots(split,"#bd4b20","D",36,3)
    ax.text(350,179,"Whole prompt admitted before completion",fontsize=8.7,color="#304f70")
    ax.annotate("Interleaved layers\n3 joint passes",(179,50.7),(350,63),fontsize=8.7,color="#99451e",
                arrowprops=dict(arrowstyle="-",color="#99451e",lw=.8))
    ax.annotate("Wait for completion",(1247,10),(1262,42),ha="right",fontsize=8.2,color="#304f70",
                arrowprops=dict(arrowstyle="-",color="#304f70",lw=.8))
    ax.text(510,14,"Both plotted deadlines met",color="#416959",fontsize=8.7)
    ax.set(xlim=(0,1310),ylim=(0,199),xticks=[0,250,500,750,1000,1250],yticks=[0,50,100,150],
           xlabel="New arrival’s first token (ms)",ylabel="Incumbent’s longest token gap (ms)")
    ax.spines[["top","right"]].set_visible(False)
    ax.tick_params(labelsize=8);ax.xaxis.label.set_size(9);ax.yaxis.label.set_size(9)
    fig.savefig(out,dpi=210);plt.close(fig)

if __name__=="__main__":plot(Path(sys.argv[1]),Path(sys.argv[2]))
