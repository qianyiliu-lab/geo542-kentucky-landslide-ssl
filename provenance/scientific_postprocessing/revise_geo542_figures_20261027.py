"""Focused course-figure revision; no model or sampling changes."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from pyproj import CRS
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.kentucky_spatial_v2_figure4 import draw_scale, partition_arguments
from src.kentucky_spatial_v2_data import pythagorean_assignment
OUT = ROOT/'outputs/coursework_geo542_final_20261026'
PKG = OUT/'revision_20261026/package'
FIG = PKG/'figures'
QA = OUT/'revision_20261027'
ASSETS = OUT/'assets'
BASE = ROOT/'outputs/kentucky_six_county_10m/spatial_v2_random_main_20260929'
REF = ROOT/'figures/kentucky_six_county_10m/spatial_v2_random_main_20260929/framework_draft_20261007/Figure_03_editable_logic_revision/assets'
font_manager.findfont('Arial', fallback_to_default=False)
plt.rcParams.update({'font.family':'Arial', 'font.size':10, 'axes.titlesize':10,
    'legend.fontsize':9, 'pdf.fonttype':42, 'ps.fonttype':42, 'savefig.facecolor':'white'})
for d in (FIG, QA, ASSETS): d.mkdir(parents=True, exist_ok=True)
CONTRACT = {
    'backend':'Python/Matplotlib', 'width_mm':183,
    'exports':['PNG 300 dpi','PDF editable TrueType','TIFF 600 dpi LZW'],
    'source_integrity':'Existing fixed data and outputs only; no new sampling, training, or selection',
    'Figure_01':{'conclusion':'The fixed spatial partition represents a clustered multi-source inventory.',
        'archetype':'quantitative grid', 'changes':'Upper-left navigation; two-row source legend; larger font; remove count annotation',
        'statistics':'All 9241 positive centers; negatives omitted from this inventory map'},
    'Figure_03':{'conclusion':'Encoder pretraining is tested within a matched single-view spatial comparison.',
        'archetype':'schematic-led composite', 'adaptation':'Four dashed Step frames from the approved main-paper framework',
        'boundary':'Paired SSL inputs; single-view downstream; center-feature logistic baseline; test labels only enter final evaluation'}
}
(QA/'figure_contracts.json').write_text(json.dumps(CONTRACT, indent=2))


def export(fig, stem):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    clipping = []
    texts=list(fig.texts)
    for axis in fig.axes:
        texts += list(axis.texts)+[axis.title,axis._left_title,axis._right_title]
        legend=axis.get_legend()
        if legend: texts+=legend.get_texts()
    for text in texts:
        if not text.get_visible() or not text.get_text().strip(): continue
        b = text.get_window_extent(renderer)
        if b.x0 < -1 or b.y0 < -1 or b.x1 > fig.bbox.x1+1 or b.y1 > fig.bbox.y1+1:
            clipping.append(text.get_text())
    for ext in ('png','pdf','tiff'):
        kwargs = {'dpi':600 if ext=='tiff' else 300}
        if ext=='tiff': kwargs['pil_kwargs']={'compression':'tiff_lzw'}
        fig.savefig(FIG/f'{stem}.{ext}', **kwargs)
    (QA/f'{stem}_QA.json').write_text(json.dumps({'canvas_clipping':clipping},indent=2))
    print(stem, 'clipping', clipping, flush=True)


def inventory():
    partition = json.loads((BASE/'stage1_spatial_partition/selected_outer_partition.json').read_text())
    positives = pd.read_csv(BASE/'stage1_spatial_partition/outer_positive_split_assignment.csv',low_memory=False)
    with rasterio.open(ROOT/'Conditioning factor preparation/data/processed/modeling_10m/valid_all_factors_mask.tif') as src:
        h=1600; w=round(src.width*h/src.height)
        valid=src.read(1,out_shape=(h,w),resampling=Resampling.nearest)==1
        tr=src.transform*src.transform.scale(src.width/w,src.height/h)
        yy,xx=np.indices(valid.shape)
        x=tr.c+(xx+.5)*tr.a; y=tr.f+(yy+.5)*tr.e
        b=src.bounds; projection=CRS(src.crs)
    assigned=pythagorean_assignment(x.ravel(),y.ravel(),**partition_arguments(partition)).reshape(valid.shape)
    image=np.where(valid,(assigned=='test').astype(float),np.nan)
    extent=(b.left,b.right,b.bottom,b.top); dx=b.right-b.left;dy=b.top-b.bottom
    fig,axes=plt.subplots(1,2,figsize=(183/25.4,3.75))
    fig.subplots_adjust(left=.015,right=.985,top=.90,bottom=.22,wspace=.10)
    for ax in axes:
        ax.set_aspect('equal');ax.set_axis_off()
        ax.set_xlim(b.left-.035*dx,b.right+.005*dx);ax.set_ylim(b.bottom,b.top+.015*dy)
        ax.contour(x,y,valid.astype(int),levels=[.5],colors='#566068',linewidths=.45)
    axes[0].imshow(np.where(valid,1.,np.nan),extent=extent,origin='upper',cmap=ListedColormap(['#EFF1F2']),rasterized=True)
    names={'KGS_landslide_inventory_data':'KGS inventory','Derived_from_LiDAR_Public':'LiDAR mapping',
        'Areas_derived_from_aerial_photography':'Aerial mapping','Geologic_map_landslides':'Geologic maps',
        'July_2022_storm_event_inventory_points':'July 2022 event','February_2025_storm_event_inventory_points':'Feb. 2025 event'}
    colors=['#5B4D91','#309B8B','#CD9642','#AC6C7B','#457DB0','#82944B']
    handles=[]
    for source,col in zip(positives.inventory_source_group.unique(),colors):
        sub=positives[positives.inventory_source_group.eq(source)]
        axes[0].scatter(sub.x,sub.y,s=1,c=col,alpha=.65,lw=0,rasterized=True)
        handles.append(Line2D([],[],ls='',marker='o',ms=4,color=col,label=names.get(source,source)))
    axes[1].imshow(image,extent=extent,origin='upper',cmap=ListedColormap(['#E4E9ED','#F2D5A0']),vmin=0,vmax=1,rasterized=True)
    for split,col,marker in [('train','#6B4C9A','o'),('test','#E58B2A','D')]:
        sub=positives[positives.outer_split.eq(split)]
        axes[1].scatter(sub.x,sub.y,c=col,s=1,marker=marker,alpha=.65,lw=0,rasterized=True)
    nav=[]
    for ax in axes:
        nav.append(draw_scale(ax,projection,(b.left-.01*dx,b.top-.19*dy),10000,compass=True,
            bar_fraction=.010,label_fraction=.016,compass_center_fraction=.10,north_label_fraction=.030,
            labeled_ticks={0,2}))
    axes[0].set_title('(a) Landslide inventory',loc='left',pad=7,fontweight='normal')
    axes[1].set_title('(b) Spatial partition',loc='left',pad=7,fontweight='normal')
    axes[0].legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,-.025),ncol=3,
        fontsize=8.5,columnspacing=.55,handletextpad=.3,handlelength=.7,labelspacing=.7,frameon=False)
    h2=[Rectangle((0,0),1,1,fc=c,ec='none') for c in ['#E4E9ED','#F2D5A0']]
    h2 += [Line2D([],[],ls='',marker=m,ms=4,color=c) for c,m in [('#6B4C9A','o'),('#E58B2A','D')]]
    axes[1].legend(h2,['Development cells','Test cells','Development landslides','Test landslides'],
        loc='upper center',bbox_to_anchor=(.5,-.025),ncol=2,fontsize=8.5,columnspacing=.7,
        handletextpad=.35,handlelength=.9,labelspacing=.7,frameon=False)
    export(fig,'Figure_01_study_area_and_spatial_partition')
    renderer=fig.canvas.get_renderer()
    for key,ax in zip(['inventory','partition'],axes):
        bbox=ax.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted()).expanded(1.02,1.03)
        for other in axes: other.set_visible(other is ax)
        fig.savefig(ASSETS/f'Figure_01_study_area_and_spatial_partition_{key}.png',dpi=300,bbox_inches=bbox)
        for other in axes: other.set_visible(True)
    (QA/'Figure_01_scale_QA.json').write_text(json.dumps(nav,indent=2))
    plt.close(fig)


def framework():
    fig=plt.figure(figsize=(183/25.4,6.15))
    ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    gray='#53616E';teal='#238879';blue='#426B95';gold='#B47932'
    def text(x,y,s,size=8.8,ha='center',color='#202B33',bold=False):
        return ax.text(x,y,s,fontsize=size,ha=ha,va='center',color=color,fontweight='bold' if bold else 'normal',linespacing=1.3)
    def frame(x,y,w,h,s):
        ax.add_patch(Rectangle((x,y),w,h,fill=False,ec='#9DAEBB',lw=.7,ls=(0,(4,3))))
        text(x+.012,y+h-.025,s,10,ha='left',bold=True)
    def box(x,y,w,h,s,edge=gray,fill='#F2F4F5',size=8.8):
        ax.add_patch(Rectangle((x,y),w,h,fc=fill,ec=edge,lw=.75))
        text(x+w/2,y+h/2,s,size)
    def arrow(points,color=gray):
        for a,b in zip(points[:-2],points[1:-1]):
            ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=.9)
        ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',mutation_scale=8,lw=.9,color=color,shrinkA=0,shrinkB=1))
    def image_at(file,rect):
        a=fig.add_axes(rect);a.imshow(plt.imread(file));a.axis('off')

    frame(.012,.763,.976,.225,'Step 1. Data preparation')
    for j,name in enumerate(['factor_bulk_density','factor_slope','factor_elevation']):
        image_at(REF/(name+'.png'),[.025+j*.017,.815+j*.013,.115,.11])
    text(.104,.793,'13 conditioning factors\n10 m model grid',8.5)
    box(.205,.864,.20,.069,'Landslide centers\nValid background centers')
    box(.445,.864,.215,.069,'Pythagorean partition\n2.5 km repeat period')
    box(.703,.864,.263,.069,'Random negative sampling\nwithin each partition')
    arrow([(.405,.898),(.445,.898)])
    arrow([(.66,.898),(.703,.898)])
    box(.703,.779,.127,.052,'Development\nsamples',blue,'#EEF3F8',8.5)
    box(.853,.779,.113,.052,'Test\nsamples',gold,'#FBF3E8',8.5)
    arrow([(.78,.864),(.78,.847),(.7665,.847),(.7665,.831)],blue)
    arrow([(.91,.864),(.91,.831)],gold)

    frame(.012,.226,.397,.518,'Step 2. SSL pretraining')
    box(.032,.624,.357,.060,'50,000 unlabeled training centers\nFull-region environmental coverage',teal,'#EDF6F3')
    arrow([(.104,.763),(.104,.753),(.020,.753),(.020,.696),(.2105,.696),(.2105,.684)],teal)
    text(.2105,.594,'Paired 15 x 15 and 31 x 31 patches',8.7)
    methods=[('Masked\nreconstruction',blue,'#EEF3F8'),('SimCLR',teal,'#EDF6F3'),
        ('VICReg','#80649B','#F2EFF6'),('SimSiam','#C08348','#FBF2E8')]
    for k,(name,col,fill) in enumerate(methods):
        x=.032+(k%2)*.199;y=.487-(k//2)*.081
        box(x,y,.158,.060,name,col,fill)
    ax.plot([.2105,.2105],[.575,.436],color=teal,lw=.9)
    for y in (.517,.436):
        arrow([(.2105,y),(.190,y)],teal)
        arrow([(.2105,y),(.231,y)],teal)
    ax.plot([.021,.021,.2105],[.517,.384,.384],lw=.7,c=gray)
    ax.plot([.399,.399,.2105],[.517,.384,.384],lw=.7,c=gray)
    for y in (.517,.436):
        ax.plot([.021,.032],[y,y],lw=.7,c=gray);ax.plot([.389,.399],[y,y],lw=.7,c=gray)
    arrow([(.2105,.384),(.2105,.361)])
    box(.059,.298,.302,.063,'Pretrained encoders\n3 seeds per SSL objective',teal,'#EDF6F3')
    text(.2105,.264,'Transfer encoder weights only',8.7,color=teal)

    frame(.429,.226,.559,.518,'Step 3. Training and model selection')
    box(.452,.624,.287,.060,'Single-view ResNet-18\n15 x 15 input patch',blue,'#EEF3F8')
    box(.775,.624,.187,.060,'Logistic regression\nCenter-pixel features',gray,'#F2F4F5',8.4)
    arrow([(.7665,.779),(.7665,.755),(.973,.755),(.973,.699),(.5955,.699),(.5955,.684)],blue)
    arrow([(.8685,.699),(.8685,.684)],blue)
    arrow([(.361,.3295),(.419,.3295),(.419,.654),(.452,.654)],teal)
    text(.5955,.598,'SSL or Scratch initialization',8.5)
    text(.5955,.574,'New classification head',8.3)
    arrow([(.5955,.56),(.5955,.537)])
    box(.452,.477,.287,.06,'5 spatial folds x 3 seeds\nEncoder and head LR search',blue,'#EEF3F8')
    box(.775,.477,.187,.06,'5 spatial folds\nL2 strength search',gray,'#F2F4F5',8.4)
    arrow([(.8685,.624),(.8685,.537)])
    arrow([(.5955,.477),(.5955,.451)])
    arrow([(.8685,.477),(.8685,.451)])
    box(.452,.374,.287,.077,'OOF ROC AUC + stability\nPareto front / hypervolume',blue,'#EEF3F8')
    box(.775,.374,.187,.077,'OOF ROC AUC\nselection',gray,'#F2F4F5',8.4)
    arrow([(.5955,.374),(.5955,.346)])
    arrow([(.8685,.374),(.8685,.346)])
    box(.452,.283,.287,.063,'Selected CNN settings\n15 models per ensemble',blue,'#EEF3F8')
    box(.775,.283,.187,.063,'Selected baseline\n5 fold models',gray,'#F2F4F5',8.4)

    frame(.012,.012,.976,.193,'Step 4. Evaluation and regional mapping')
    box(.035,.050,.267,.092,'Spatial test evaluation\nROC AUC / prediction stability\nClass-specific performance',gold,'#FBF3E8',8.7)
    box(.367,.050,.285,.092,'Regional susceptibility\nEnsemble mean predictions\n10 m mapping grid',teal,'#EDF6F3',8.7)
    box(.708,.050,.255,.092,'Regional prediction SD\nVICReg minus Scratch\nSpatial comparison',blue,'#EEF3F8',8.7)
    # Test data enter evaluation only; selected models also feed regional maps.
    arrow([(.966,.805),(.983,.805),(.983,.030),(.1685,.030),(.1685,.050)],gold)
    ax.plot([.5955,.5955,.8685,.8685],[.283,.217,.217,.283],color=blue,lw=.9)
    ax.plot([.674,.674],[.217,.155],color=blue,lw=.9)
    for x in (.1685,.5095,.8355):
        arrow([(.674,.155),(x,.155),(x,.142)],blue)
    export(fig,'Figure_03_model_comparison_framework')
    plt.close(fig)


if __name__=='__main__':
    inventory()
    framework()
