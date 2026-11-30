"""Paired decisions on the held-out GEO 542 cohort; never refit or select models."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker

METHODS = {
    "masked_reconstruction": ("Masked reconstruction", "#426B95"),
    "contrastive_learning": ("SimCLR", "#238879"),
    "vicreg": ("VICReg", "#80649B"),
    "simsiam": ("SimSiam", "#C08348"),
}
STEM = "Figure_05_test_performance_and_prediction_stability"


def effects(src):
    pts = pd.read_csv(src / "Figure_05_test_predictions.csv")
    ref = pd.read_csv(src / "Table_03_selected_model_performance.csv").set_index("model_family")
    assert pts.sample_id.is_unique and len(pts) == 5554 and pts.outer_split.nunique() == 1
    y = pts.label.to_numpy()
    assert np.array_equal(np.bincount(y), [2777, 2777])
    _, blocks = np.unique(np.floor(pts[["x", "y"]].to_numpy()/2000), axis=0, return_inverse=True)
    n = int(blocks.max())+1
    assert n == 1375
    draws = np.random.default_rng(20261025).integers(n, size=(1000, n))
    baseline = pts.scratch_mean.to_numpy() >= .5
    rows = []
    for name in METHODS:
        p = pts[name+"_mean"].to_numpy()
        assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        pred = p >= .5
        for label, metric, col in [(1, "Landslide recall", "landslide_recall"), (0, "Background specificity", "specificity")]:
            keep = y == label
            old = baseline[keep] == label
            new = pred[keep] == label
            fixed, introduced = (~old & new).sum(), (old & ~new).sum()
            delta = new.astype(int)-old.astype(int)
            counts = np.bincount(blocks[keep], minlength=n)
            sums = np.bincount(blocks[keep], weights=delta, minlength=n)
            lo, hi = np.percentile(100*sums[draws].sum(1)/counts[draws].sum(1), [2.5,97.5])
            diff = 100*delta.mean()
            assert np.allclose([old.mean(),new.mean()],[ref.at["scratch",col],ref.at[name,col]])
            bounds = ref.loc[name, [col+"_difference_lower95", col+"_difference_upper95"]].to_numpy(dtype=float)*100
            assert np.allclose([lo,hi],bounds, atol=1e-6), (name,col,lo,hi,bounds)
            rows.append(dict(model=name,metric=metric,n=int(keep.sum()),both_correct=int((old&new).sum()),
                             both_wrong=int((~old&~new).sum()),corrected=int(fixed),new_errors=int(introduced),
                             net_correct=int(fixed-introduced),difference_pp=diff,lower95_pp=lo,upper95_pp=hi))
    return pd.DataFrame(rows)


def plot(src, dest, d):
    assert font_manager.findfont("Arial", fallback_to_default=False)
    mpl.rcParams.update({"font.family":"Arial","font.size":8,"axes.labelcolor":"black","text.color":"black",
                         "pdf.fonttype":42,"axes.linewidth":.55,"xtick.major.width":.55,"figure.facecolor":"white"})
    pairs = pd.read_csv(src / "Figure_05_paired_spatial_block_intervals.csv")
    keys = list(METHODS)
    def panel(ax, index, slides=False):
        metrics = ["auc","stability","Landslide recall","Background specificity"]
        metric=metrics[index]
        axis_titles=["Difference in ROC AUC","Difference in prediction stability","Difference (percentage points)","Difference (percentage points)"]
        # Upper panels and lower panels have different estimands; no shared normalized effect scale.
        ax.axvline(0,color="#656565",lw=1 if slides else .75,ls=(0,(3,2)),zorder=1)
        tick,labels=[],[]
        for row,k in enumerate(keys):
            if index<2:
                s=pairs[(pairs.model_a==k)&(pairs.model_b=="scratch")].iloc[0]
                v,lo,hi=[s[metric+"_"+a] for a in ["difference","lower95","upper95"]]
            else:
                s=d[(d.model==k)&(d.metric==metric)].iloc[0]
                v,lo,hi=s.difference_pp,s.lower95_pp,s.upper95_pp
            yy=3-row
            ax.errorbar(v,yy,xerr=[[v-lo],[hi-v]],fmt="o",color=METHODS[k][1],ms=4.5 if slides else 3.3,
                        capsize=4 if slides else 2.5,capthick=1.3 if slides else .85,elinewidth=1.6 if slides else 1.1)
            tick.append(yy);labels.append(METHODS[k][0])
        ax.set(yticks=tick, yticklabels=labels if index%2==0 else [],ylim=(-.55,3.55))
        ax.tick_params(axis="y",length=0,pad=5,labelsize=14 if slides else 8)
        ax.tick_params(axis="x",labelsize=13 if slides else 8)
        ax.set_xlabel(axis_titles[index],fontsize=14 if slides else 8,labelpad=4)
        ax.set_xlim(*[(-.002,.038),(-.004,.073),(-2.4,7.4),(-2.4,7.4)][index])
        ax.set_xticks([[0,.01,.02,.03],[0,.02,.04,.06],[-2,0,2,4,6],[-2,0,2,4,6]][index])
        if index<2: ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
        for sp in ("left","right","top"): ax.spines[sp].set_visible(False)
        head=["Discrimination","Prediction stability","Landslide recall","Background specificity"][index]
        ax.set_title(head if slides else f"({'abcd'[index]})  {head}",loc="left",fontsize=16 if slides else 9,pad=7)
    f,axes=plt.subplots(2,2,figsize=(183/25.4,4.45),gridspec_kw={"width_ratios":[1,1]})
    f.subplots_adjust(left=.205,right=.976,top=.935,bottom=.11,wspace=.23,hspace=.70)
    for j,ax in enumerate(axes.flat): panel(ax,j)
    for ext,dpi,kw in [("png",300,{}),("pdf",300,{}),("tiff",600,{"pil_kwargs":{"compression":"tiff_lzw"}})]:
        f.savefig(dest/(STEM+"."+ext),dpi=dpi,**kw)
    plt.close(f)
    for start,stem in [(0,"overall_effect_slide"),(2,"class_effect_slide")]:
        f,axes=plt.subplots(1,2,figsize=(10,3.15))
        f.subplots_adjust(left=.243,right=.976,top=.85,bottom=.24,wspace=.22)
        for j,ax in enumerate(axes):panel(ax,j+start,True)
        f.savefig(dest/(stem+".png"),dpi=200)
        plt.close(f)


def regional(package,dest):
    import rasterio
    from rasterio.enums import Resampling
    from matplotlib.lines import Line2D
    keys=["logistic_mean","scratch_mean","vicreg_mean"]
    hist=pd.read_csv(package/"source_data/Figures_06_07_regional_histograms.csv")
    stats=pd.read_csv(package/"source_data/regional_summary.csv").set_index("variable")
    subset=hist[hist.variable.isin(keys)]
    ymax=int(np.ceil(subset.percent.max()/2))*2
    f=plt.figure(figsize=(183/25.4,3.00))
    g=f.add_gridspec(2,4,width_ratios=[1,1,1,.044],height_ratios=[2.65,1],left=.082,right=.929,
                     top=.905,bottom=.215,hspace=.16,wspace=.20)
    cmap=mpl.colormaps["RdYlGn_r"]
    for j,(key,title) in enumerate(zip(keys,["Logistic regression","Supervised baseline","VICReg"])):
        a=f.add_subplot(g[0,j]);h=f.add_subplot(g[1,j])
        with rasterio.open(package/"maps_10m"/(key+".tif")) as ds:
            sf=2400/max(ds.width,ds.height)
            im=ds.read(1,out_shape=(round(ds.height*sf),round(ds.width*sf)),resampling=Resampling.nearest,masked=True)
            ext=[ds.bounds.left,ds.bounds.right,ds.bounds.bottom,ds.bounds.top]
        image=a.imshow(im,extent=ext,vmin=0,vmax=1,cmap=cmap,interpolation="nearest",origin="upper")
        a.contour((~np.ma.getmaskarray(im)).astype("uint8"),levels=[.5],colors="#313131",linewidths=.28,extent=ext,origin="upper")
        a.set_axis_off();a.set_title(f"({'abc'[j]}) {title}",loc="left",fontsize=9,pad=4)
        vals=subset[subset.variable==key].sort_values("lower");mid=(vals.lower+vals.upper)/2
        assert vals["count"].sum()==62292870 and len(vals)==40
        h.bar(mid,vals.percent,width=vals.upper-vals.lower,color=cmap(mid.to_numpy()),linewidth=0)
        h.axvline(stats.loc[key,"mean"],color="black",lw=.85)
        h.set(xlim=(0,1),ylim=(0,ymax),xticks=[0,.5,1],yticks=[0,ymax/2,ymax])
        h.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
        if j==0:h.set_ylabel("Cells (%)",labelpad=2)
        h.tick_params(labelleft=j==0,pad=2,length=2.5)
        h.spines[["right","top"]].set_visible(False)
        h.set_xlabel("Susceptibility",labelpad=2)
    cax=f.add_subplot(g[0,3]);cb=f.colorbar(image,cax=cax,ticks=[0,.5,1],format="%.2f")
    cb.set_label("Susceptibility",labelpad=1)
    f.legend([Line2D([0],[0],color="black",lw=.9)],["Regional mean"],loc="lower center",
             bbox_to_anchor=(.5,.005),frameon=False)
    for ext,dpi,kw in [("png",300,{}),("pdf",300,{}),("tiff",600,{"pil_kwargs":{"compression":"tiff_lzw"}})]:
        f.savefig(dest/("Figure_06_regional_landslide_susceptibility."+ext),dpi=dpi,**kw)
    plt.close(f)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("package",type=Path);parser.add_argument("output",type=Path)
    a=parser.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    src=a.package/"source_data"; data=effects(src)
    data.to_csv(a.output/"Figure_05_paired_class_decisions.csv",index=False)
    plot(src,a.output,data);regional(a.package,a.output);print(data.to_string(index=False))
