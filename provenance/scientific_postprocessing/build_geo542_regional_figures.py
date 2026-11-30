"""Course-model susceptibility and stability maps using the approved map styling."""
from pathlib import Path
import sys
import json
import argparse
import shutil
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from pyproj import CRS

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.kentucky_spatial_v2_figure4 import draw_scale
from src.kentucky_spatial_v2_data import load_spatial_v2_config
from src.kentucky_spatial_v2_stage4 import _tile_windows
OUT=ROOT/'outputs/coursework_geo542_final_20261026'
REV=OUT/'revision_20261026'
MAP=OUT/'regional_mapping'
FIG=REV/'package/figures'
DATA=REV/'package/source_data'
QA=REV/'figure_QA'
for p in [FIG,DATA,QA]:p.mkdir(parents=True,exist_ok=True)
font_manager.findfont('Arial',fallback_to_default=False)
plt.rcParams.update({'font.family':'Arial','font.size':10,'axes.labelsize':10,'axes.titlesize':10,
    'xtick.labelsize':10,'ytick.labelsize':10,'legend.fontsize':10,'pdf.fonttype':42,
    'axes.linewidth':.7,'savefig.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})
KEYS=['logistic_mean','scratch_mean','vicreg_mean','scratch_sd','vicreg_sd','delta_mean','delta_sd']

def read_maps(preview):
    config=load_spatial_v2_config(ROOT/'Conditioning factor preparation/config/kentucky_spatial_v2_random_main_20260929.yaml')
    with rasterio.open(config.paths.valid_mask) as source:
        scale=min(1,2400/max(source.width,source.height))
        shape=(round(source.height*scale),round(source.width*scale))
        extent=(source.bounds.left,source.bounds.right,source.bounds.bottom,source.bounds.top)
        projection=CRS(source.crs)
        valid=source.read(1,out_shape=shape,resampling=Resampling.nearest)==1
        width,height=source.width,source.height
    if not preview:
        complete=json.loads((MAP/'completion.json').read_text());assert complete['qa_passed']
        arrays={}
        for key in KEYS:
            with rasterio.open(MAP/'rasters'/f'{key}.tif') as src:
                arrays[key]=src.read(1,out_shape=shape,resampling=Resampling.nearest,masked=True).filled(np.nan)
                arrays[key][~valid]=np.nan
        hist=pd.read_csv(MAP/'regional_histograms.csv')
        stats=pd.read_csv(MAP/'regional_summary.csv').set_index('variable')
    else:
        # QA-only preview; no partial data are exported as final results.
        step=5
        shape=((height+step-1)//step,(width+step-1)//step)
        arrays={k:np.full(shape,np.nan,'float32') for k in KEYS}
        for i,w in _tile_windows(width,height,256):
            path=MAP/'tiles'/f'tile_{i:05d}.npz'
            if not path.exists():continue
            rows=np.arange(int(w.row_off),int(w.row_off+w.height));cols=np.arange(int(w.col_off),int(w.col_off+w.width))
            rr=rows[rows%step==0];cc=cols[cols%step==0]
            with np.load(path) as tile:
                for k in KEYS:
                    v=tile[k][np.ix_(rr-int(w.row_off),cc-int(w.col_off))];v=np.where(v==-9999,np.nan,v)
                    arrays[k][np.ix_(rr//step,cc//step)]=v
        with rasterio.open(config.paths.valid_mask) as src:valid=src.read(1,out_shape=shape,resampling=Resampling.nearest)==1
        records=[];summaries=[]
        for k in KEYS:
            v=arrays[k][np.isfinite(arrays[k])]
            bins=np.linspace(-1,1,1001) if k.startswith('delta') else np.linspace(0,1,1001)
            counts,edges=np.histogram(v,bins)
            records += [dict(variable=k,lower=edges[j],upper=edges[j+1],count=int(counts[j])) for j in range(1000)]
            summaries.append(dict(variable=k,mean=float(v.mean()),n=len(v)))
        hist=pd.DataFrame(records);stats=pd.DataFrame(summaries).set_index('variable')
    return arrays,valid,extent,projection,hist,stats

def quantile(hist,key,q,absolute=False):
    h=hist[hist.variable.eq(key)]
    x=(h.lower.to_numpy()+h.upper.to_numpy())/2
    count=h['count'].to_numpy()
    if absolute:x=abs(x)
    order=np.argsort(x);x=x[order];count=count[order]
    return float(x[np.searchsorted(np.cumsum(count),q*count.sum())])

def map_panel(fig,ax,cax,hax,key,title,cmap,limits,arrays,valid,extent,projection,hist,stats,label,records):
    lo,hi=limits
    im=ax.imshow(arrays[key],extent=extent,origin='upper',cmap=cmap,vmin=lo,vmax=hi,
                 interpolation='nearest',rasterized=True)
    ax.contour(valid.astype('uint8'),levels=[.5],colors='#333333',linewidths=.3,
               extent=extent,origin='upper')
    ax.set_axis_off();ax.set_title(title,loc='left',pad=5,fontweight='normal')
    ax.set_xlim(extent[:2]);ax.set_ylim(extent[2:])
    ticks=[lo,round((lo+hi)/2,2),hi]
    cb=fig.colorbar(im,cax=cax,orientation='vertical',ticks=ticks,format='%.2f')
    cb.ax.tick_params(pad=2,length=2,width=.6);cb.set_label(label,labelpad=3)
    if not hasattr(fig,'_map_colorbars'):fig._map_colorbars=[]
    fig._map_colorbars.append((ax,cax,hax))
    h=hist[hist.variable.eq(key)]
    mid=(h.lower.to_numpy()+h.upper.to_numpy())/2
    counts,edges=np.histogram(np.clip(mid,lo+1e-8,hi-1e-8),np.linspace(lo,hi,41),weights=h['count'].to_numpy())
    percent=counts/counts.sum()*100
    centers=(edges[:-1]+edges[1:])/2
    hax.bar(centers,percent,width=np.diff(edges),color=plt.get_cmap(cmap)(Normalize(lo,hi)(centers)),lw=0)
    hax.axvline(np.clip(stats.loc[key,'mean'],lo,hi),color='#1A1A1A',lw=.8)
    hax.set_xlim(lo,hi);hax.set_ylim(0,max(percent)*1.18)
    hax.set_xticks(ticks);hax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:.2f}'))
    hax.set_yticks([0,round(max(percent))]);hax.set_ylabel('Cells (%)',labelpad=1)
    hax.set_xlabel(label,labelpad=2);hax.tick_params(length=2,pad=2)
    hax.spines[['top','right']].set_visible(False)
    records += [dict(variable=key,lower=edges[j],upper=edges[j+1],count=int(counts[j]),percent=percent[j]) for j in range(40)]

def export(fig,stem,preview,contract):
    fig.canvas.draw()
    for ax,cax,hax in fig._map_colorbars:
        b=ax.get_position();c=cax.get_position();h=hax.get_position()
        cax.set_position([b.x1+.009,b.y0,c.width,b.height])
        hax.set_position([b.x0,h.y0,b.width,h.height])
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer();bounds=fig.bbox
    clipping=[]
    texts=list(fig.texts)
    for ax in fig.axes:
        texts+=list(ax.texts)+[ax.title,ax._left_title,ax._right_title]
        if ax.axison:
            texts += [ax.xaxis.label,ax.yaxis.label]
            for axis,limits in [(ax.xaxis,ax.get_xlim()),(ax.yaxis,ax.get_ylim())]:
                for tick in axis.get_major_ticks():
                    if min(limits)<=tick.get_loc()<=max(limits):texts.extend([tick.label1,tick.label2])
    for a in texts:
        if a.get_visible() and a.get_text().strip():
            b=a.get_window_extent(renderer)
            if b.x0<bounds.x0-1 or b.y0<bounds.y0-1 or b.x1>bounds.x1+1 or b.y1>bounds.y1+1:
                clipping.append(a.get_text())
    if preview:
        path=QA/f'{stem}_layout_preview.png';fig.savefig(path,dpi=180)
    else:
        for ext in ['png','pdf','tiff']:
            kw={'dpi':600 if ext=='tiff' else 300}
            if ext=='tiff':kw['pil_kwargs']={'compression':'tiff_lzw'}
            fig.savefig(FIG/f'{stem}.{ext}',**kw)
        (QA/f'{stem}_contract.json').write_text(json.dumps(dict(contract,canvas_clipping=clipping),indent=2))
    plt.close(fig)
    print(stem,'clipping:',clipping)

def main(preview=False):
    arrays,valid,extent,projection,hist,stats=read_maps(preview)
    records=[];W=183/25.4
    # Match the manuscript's map-plus-histogram language; keep the benchmark maps separate from SD.
    fig=plt.figure(figsize=(W,3.1))
    grid=fig.add_gridspec(2,8,left=.06,right=.91,bottom=.24,top=.92,
        height_ratios=[3.55,1.05],width_ratios=[1,.035,.36,1,.035,.36,1,.035],hspace=.15,wspace=.08)
    for j,(key,title) in enumerate(zip(KEYS[:3],['(a) Logistic regression','(b) Scratch','(c) VICReg'])):
        ax=fig.add_subplot(grid[0,j*3]);cax=fig.add_subplot(grid[0,j*3+1]);hx=fig.add_subplot(grid[1,j*3])
        map_panel(fig,ax,cax,hx,key,title,'RdYlGn_r',(0,1),arrays,valid,extent,projection,hist,stats,'Susceptibility',records)
    fig.legend([Line2D([],[],color='#1A1A1A',lw=.8)],['Regional mean'],loc='lower center',bbox_to_anchor=(.5,.015),frameon=False)
    export(fig,'Figure_06_regional_landslide_susceptibility',preview,dict(
        conclusion='Matched regional susceptibility maps for the tabular baseline, Scratch and selected VICReg.',
        source='Full-grid single-view inference, not dual-view maps',native_grid_m=10,
        display='Nearest-neighbor resampling to 2400-pixel maximum dimension; all statistics use native cells',
        histogram='All valid native 10 m cells; bin counts in source CSV',font='Arial 10 pt',
        palettes={'susceptibility':'RdYlGn_r'},risks=['Scores are not calibrated regional prevalence probabilities','Red-green palette is user-selected, not colorblind-safe']))
    sd=max(quantile(hist,'scratch_sd',.995),quantile(hist,'vicreg_sd',.995))
    sd=np.ceil(sd*100)/100
    dm=np.ceil(quantile(hist,'delta_mean',.99,True)*100)/100
    ds=np.ceil(quantile(hist,'delta_sd',.99,True)*100)/100
    spec=[('scratch_sd','(a) Scratch prediction SD','magma',(0,sd),'Prediction SD'),
          ('vicreg_sd','(b) VICReg prediction SD','magma',(0,sd),'Prediction SD'),
          ('delta_mean','(c) Mean susceptibility difference','RdBu_r',(-dm,dm),'Susceptibility difference'),
          ('delta_sd','(d) Prediction SD difference','RdBu_r',(-ds,ds),'Prediction SD difference')]
    fig=plt.figure(figsize=(W,6.1))
    outer=fig.add_gridspec(2,1,left=.065,right=.9,top=.945,bottom=.12,hspace=.36)
    for row in range(2):
        grid=outer[row].subgridspec(2,5,height_ratios=[3.55,1.06],width_ratios=[1,.032,.29,1,.032],wspace=.055,hspace=.15)
        for col in range(2):
            key,title,cmap,limit,label=spec[2*row+col]
            map_panel(fig,fig.add_subplot(grid[0,col*3]),fig.add_subplot(grid[0,col*3+1]),fig.add_subplot(grid[1,col*3]),
                key,title,cmap,limit,arrays,valid,extent,projection,hist,stats,label,records)
    fig.legend([Line2D([],[],color='#1A1A1A',lw=.8)],['Regional mean'],loc='lower center',bbox_to_anchor=(.5,.005),frameon=False)
    export(fig,'Figure_07_regional_prediction_stability',preview,dict(
        conclusion='Locate changes in susceptibility scores and prediction SD between matched VICReg and Scratch ensembles.',
        source='Full-grid single-view inference; 15 selected seed-fold models per CNN',
        differences='VICReg minus Scratch',prediction_sd='Population SD, ddof=0',
        display_limits=dict(sd=[0,sd],difference_mean=[-dm,dm],difference_sd=[-ds,ds]),
        display='SD cap from common 99.5th percentile; differences symmetric about zero at absolute 99th percentile, rounded outward. No cells removed; tails accumulated in edge histogram bins.',
        quantiles='Binned 1000-bin approximation used only for display limits',font='Arial 10 pt',
        palettes={'sd':'magma','differences':'RdBu_r'},statistics='Regional means and histograms use all native valid cells'))
    if not preview:
        pd.DataFrame(records).to_csv(DATA/'Figures_06_07_regional_histograms.csv',index=False)
        for name in ['regional_summary.csv','regional_histograms.csv','inference_contract.json','input_reproduction_QA.json','completion.json']:
            shutil.copy2(MAP/name,DATA/name)
        rename={
            'Figure_01_study_area_and_spatial_partition':'Figure_01_study_area_and_spatial_partition',
            'Figure_A1_landslide_conditioning_factors':'Figure_02_landslide_conditioning_factors',
            'Figure_02_model_comparison_framework':'Figure_03_model_comparison_framework',
            'Figure_03_model_selection':'Figure_04_model_selection',
            'Figure_04_test_performance_and_prediction_stability':'Figure_05_test_performance_and_prediction_stability',
            'Figure_05_learning_rate_sensitivity':'Figure_08_learning_rate_sensitivity'}
        for old,new in rename.items():
            for ext in ['png','pdf','tiff']:
                src=OUT/'package/figures'/f'{old}.{ext}'
                if src.exists():shutil.copy2(src,FIG/f'{new}.{ext}')
        (QA/'renumbering.json').write_text(json.dumps(rename,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preview',action='store_true')
    main(p.parse_args().preview)
