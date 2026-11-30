"""Build the course report evidence from fixed outputs without model execution."""
from pathlib import Path
import json
import hashlib
import shutil
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.colors import ListedColormap
from sklearn.metrics import roc_curve, roc_auc_score, log_loss
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.kentucky_spatial_v2_figure4 import draw_scale, partition_arguments
from src.kentucky_spatial_v2_data import pythagorean_assignment
EXP = Path('E:/Qianyi Liu Documents/2026 Classes/GEO542/coursework/GEO542/single_view_experiment_20261025')
BASE = ROOT/'outputs/kentucky_six_county_10m/spatial_v2_random_main_20260929'
OUT = ROOT/'outputs/coursework_geo542_final_20261026'
FIG = OUT/'package/figures'
DATA = OUT/'package/source_data'
ASSET = OUT/'assets'
QA = OUT/'qa'
for p in [FIG, DATA, ASSET, QA, OUT/'build', OUT/'package']: p.mkdir(parents=True, exist_ok=True)
font_manager.findfont('Arial', fallback_to_default=False)
plt.rcParams.update({'font.family':'Arial','font.size':9,'axes.labelsize':9,
    'axes.titlesize':9,'legend.fontsize':8.5,'xtick.labelsize':8.5,'ytick.labelsize':8.5,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,
    'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})
ORDER = ['logistic_regression','scratch','masked_reconstruction','contrastive_learning','vicreg','simsiam']
CNNS = ORDER[1:]
SSLS = ORDER[2:]
LABEL = dict(zip(ORDER,['Logistic regression','Scratch','Masked reconstruction','SimCLR','VICReg','SimSiam']))
SHORT = dict(LABEL, masked_reconstruction='Masked recon.')
COLOR = dict(zip(ORDER,['#31515B','#686765','#426B95','#238879','#80649B','#C08348']))
MARKERS = {1e-4:'o',3e-4:'s',1e-3:'^'}
W = 183/25.4
CONTRACTS = []
CAPTIONS = {}
HASHES = {}

def read(rel):
    p = EXP/rel
    HASHES[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return pd.read_csv(p)

metrics = read('analysis_20261026/performance_and_class_counts.csv').set_index('model_family').loc[ORDER]
test = read('final_evaluation/test_predictions.csv')
settings = read('selection/cnn_settings.csv')
winners = read('selection/cnn_family_winners.csv').set_index('model_family')
pairs = read('analysis_20261026/paired_spatial_block_intervals.csv')
lr = read('analysis_scratch_lr_test_20261026/scratch_lr_test_performance.csv')
ci = read('final_evaluation/spatial_block_bootstrap_95ci.csv')
assert len(test)==5554 and test.label.value_counts().to_dict()=={0:2777,1:2777}
assert len(settings)==135 and (settings.n_realizations==15).all()
for name in ORDER:
    assert abs(roc_auc_score(test.label,test[name+'_mean'])-metrics.loc[name,'roc_auc'])<1e-7
    assert abs(log_loss(test.label,test[name+'_mean'])-metrics.loc[name,'bce'])<1e-7
    assert abs(1-test[name+'_sd'].mean()-metrics.loc[name,'prediction_stability'])<1e-7
metrics.reset_index().to_csv(DATA/'Table_02_selected_model_performance.csv', index=False)
settings.to_csv(DATA/'Figure_03_all_configurations.csv',index=False)
winners.reset_index().to_csv(DATA/'Selected_CNN_configurations.csv',index=False)
pairs.to_csv(DATA/'Figure_04_paired_spatial_block_intervals.csv',index=False)
lr.to_csv(DATA/'Figure_05_learning_rate_diagnostics.csv',index=False)
test.to_csv(DATA/'Figure_04_test_predictions.csv',index=False)

def title(ax,letter,text):
    ax.set_title(f'({letter}) {text}',loc='left',pad=9,fontweight='normal')

def save(fig,stem,conclusion,caption,panels=None):
    fig.canvas.draw()
    for ext in ['png','pdf','tiff']:
        kwargs={'dpi':600 if ext=='tiff' else 300}
        if ext=='tiff': kwargs['pil_kwargs']={'compression':'tiff_lzw'}
        fig.savefig(FIG/f'{stem}.{ext}',**kwargs)
    if panels:
        renderer=fig.canvas.get_renderer()
        for key,ax in panels.items():
            bbox=ax.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted()).expanded(1.04,1.06)
            for other in fig.axes:other.set_visible(other is ax)
            for extra in list(fig.texts)+list(fig.legends):extra.set_visible(False)
            fig.savefig(ASSET/f'{stem}_{key}.png',dpi=220,bbox_inches=bbox)
            for other in fig.axes:other.set_visible(True)
            for extra in list(fig.texts)+list(fig.legends):extra.set_visible(True)
    CAPTIONS[stem]=caption
    CONTRACTS.append({'figure':stem,'core_conclusion':conclusion,'backend':'Python/Matplotlib',
        'width_mm':183,'statistics':'Defined in the figure caption and source CSVs',
        'source_integrity':'No new training, no test-based reselection, no observations removed',
        'exports':['PNG 300 dpi','PDF TrueType text','TIFF 600 dpi LZW'],
        'risks':['Spatial bootstrap is conditional on fitted models and the fixed sample draw',
                 'CNN and logistic stability have different realization counts']})
    plt.close(fig)

def figure1():
    import rasterio
    from rasterio.enums import Resampling
    from pyproj import CRS
    partition=json.loads((BASE/'stage1_spatial_partition/selected_outer_partition.json').read_text())
    positives=pd.read_csv(BASE/'stage1_spatial_partition/outer_positive_split_assignment.csv',low_memory=False)
    positives['source']=positives['inventory_source_group']
    positives.to_csv(DATA/'Figure_01_positive_centers.csv',index=False)
    mask=ROOT/'Conditioning factor preparation/data/processed/modeling_10m/valid_all_factors_mask.tif'
    with rasterio.open(mask) as src:
        h=1300; w=round(src.width*h/src.height)
        valid=src.read(1,out_shape=(h,w),resampling=Resampling.nearest)==1
        tr=src.transform*src.transform.scale(src.width/w,src.height/h)
        yy,xx=np.indices(valid.shape)
        x=tr.c+(xx+.5)*tr.a; y=tr.f+(yy+.5)*tr.e
        bounds=src.bounds; projection=CRS(src.crs)
    assigned=pythagorean_assignment(x.ravel(),y.ravel(),**partition_arguments(partition)).reshape(valid.shape)
    image=np.where(valid,(assigned=='test').astype(float),np.nan)
    fig,axes=plt.subplots(1,2,figsize=(W,4.0))
    fig.subplots_adjust(left=.02,right=.99,top=.90,bottom=.25,wspace=.07)
    extent=(bounds.left,bounds.right,bounds.bottom,bounds.top)
    for ax in axes:
        ax.set_aspect('equal'); ax.set_axis_off(); ax.set_xlim(extent[:2]); ax.set_ylim(extent[2:])
        ax.contour(x,y,valid.astype(int),levels=[.5],colors='#566068',linewidths=.5)
    axes[0].imshow(np.where(valid,1.,np.nan),extent=extent,origin='upper',cmap=ListedColormap(['#EFF1F2']),rasterized=True)
    sources=positives.source.unique().tolist()
    src_names={'KGS_landslide_inventory_data':'KGS inventory','Derived_from_LiDAR_Public':'LiDAR interpretation',
        'Areas_derived_from_aerial_photography':'Aerial photographs','Geologic_map_landslides':'Geologic maps',
        'July_2022_storm_event_inventory_points':'July 2022 event','February_2025_storm_event_inventory_points':'February 2025 event'}
    colors=['#5B4D91','#309B8B','#CD9642','#AC6C7B','#457DB0','#82944B']
    handles=[]
    for s,col in zip(sources,colors):
        sub=positives[positives.source==s]
        axes[0].scatter(sub.x,sub.y,s=1,c=col,alpha=.65,linewidths=0,rasterized=True)
        label=src_names.get(s,s.replace('_',' '))
        handles.append(Line2D([],[],ls='',marker='o',markersize=4,color=col,label=label))
    axes[1].imshow(image,extent=extent,origin='upper',cmap=ListedColormap(['#E4E9ED','#F2D5A0']),vmin=0,vmax=1,rasterized=True)
    for sp,c,m in [('train','#6B4C9A','o'),('test','#E58B2A','D')]:
        sub=positives[positives.outer_split==sp]
        axes[1].scatter(sub.x,sub.y,c=c,s=1,marker=m,alpha=.65,lw=0,rasterized=True)
    for ax in axes:
        draw_scale(ax,projection,(bounds.left,bounds.bottom),10000,compass=True,bar_fraction=.01,
            label_fraction=.02,compass_center_fraction=.12,north_label_fraction=.032)
    title(axes[0],'a','Landslide inventory'); title(axes[1],'b','Spatial development / test partition')
    axes[0].legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,-.02),ncol=2,fontsize=6.9,columnspacing=.8,handletextpad=.4,frameon=False)
    handles2=[Rectangle((0,0),1,1,facecolor=c,edgecolor='none') for c in ['#E4E9ED','#F2D5A0']]
    handles2 += [Line2D([],[],ls='',marker=m,ms=4,color=c) for c,m in [('#6B4C9A','o'),('#E58B2A','D')]]
    axes[1].legend(handles2,['Development cells','Test cells','Development landslides','Test landslides'],loc='upper center',bbox_to_anchor=(.5,-.02),ncol=2,frameon=False,fontsize=6.9,columnspacing=.6,handletextpad=.3)
    fig.text(.75,.075,'12,928 development samples\n5,554 test samples',ha='center',va='center',fontsize=9)
    save(fig,'Figure_01_study_area_and_spatial_partition','Clustered inventories are represented in both fixed spatial partitions.',
        'Fig. 1. Study area and spatial partition in six eastern Kentucky counties. (a) All 9,241 retained landslide centers, colored by inventory source. (b) Pythagorean development and test cells with landslide centers colored by partition. The 2.5 km value is the repeat period, not either square side length. Random background negatives are not plotted. Each partition contains equal numbers of positive and negative samples. Source: Kentucky Geological Survey inventory and event layers; tiling adapted from Youssef et al. (2023).',{'inventory':axes[0],'partition':axes[1]})

def figure2():
    fig,ax=plt.subplots(figsize=(W,3.7)); ax.set_xlim(0,10);ax.set_ylim(0,5);ax.axis('off')
    fig.subplots_adjust(left=.015,right=.985,bottom=.025,top=.98)
    def box(x,y,w,h,text,color='#E8ECEF'):
        ax.add_patch(Rectangle((x,y),w,h,facecolor=color,edgecolor='#69727A',lw=.7))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=9)
    def arr(a,b,c='#56626B'):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=11,lw=1,color=c))
    ax.text(.05,4.80,'Unlabeled environmental representation learning',fontsize=10,fontweight='bold')
    box(.05,3.72,2.35,.74,'50,000 training centers\n15 x 15 and 31 x 31 patches')
    box(3.00,3.72,3.10,.74,'Masked reconstruction / SimCLR\nVICReg / SimSiam','#EDF2F1')
    box(6.75,3.72,3.18,.74,'Shared ResNet-18 encoder\nSelected using SSL validation loss')
    arr((2.4,4.09),(3.,4.09));arr((6.1,4.09),(6.75,4.09))
    ax.text(.05,3.24,'Single-view supervised model comparison',fontsize=10,fontweight='bold')
    box(.05,1.46,2.35,1.22,'Labeled locations\n13 physical factors\n14 numerical channels')
    box(3.,2.22,3.10,.78,'15 x 15 patch: ResNet-18\n512 features + dropout + linear head','#EDF2F1')
    box(3.,1.15,3.10,.87,'Center features:\nlogistic regression','#EDF0F3')
    arr((2.4,2.28),(3,2.63));arr((2.4,1.85),(3,1.59))
    box(6.75,2.22,3.18,.78,'Scratch or SSL initialization\nEncoder / head LR selection')
    box(6.75,1.15,3.18,.87,'L2 regularization selection')
    arr((6.1,2.63),(6.75,2.63));arr((6.1,1.59),(6.75,1.59))
    arr((8.3,3.72),(8.3,3.00),'#80649B')
    ax.text(8.10,3.35,'Encoder weights only',ha='right',va='center',fontsize=8,color='#80649B')
    box(.05,.06,9.88,.65,'Fixed spatial split    |    Development-only selection    |    Ensemble test evaluation','#F7F2E8')
    save(fig,'Figure_02_model_comparison_framework','A matched single-view comparison isolates the incremental contribution of SSL initialization.',
        'Fig. 2. Model comparison framework. SSL pretraining uses paired 15 x 15 and 31 x 31 environmental patches and a shared encoder. Only encoder weights initialize the downstream single-view CNN, which receives a 15 x 15 patch with 14 numerical channels and one valid-context mask. Scratch uses the same architecture with random initialization. Logistic regression uses the 14 center-pixel features. Model selection uses development data; final comparisons use ensemble predictions on the fixed spatial test set.')

def lrlabel(x):
    if x==0:return '0'
    e=int(np.floor(np.log10(x))); k=int(round(x/10**e))
    return rf'$10^{{{e}}}$' if k==1 else rf'$3\times10^{{{e}}}$'

def figure3():
    profile=settings.sort_values(['model_family','encoder_lr','single_model_hv','mean_spatial_oof_auc','prediction_stability','head_lr'],ascending=[True,True,False,False,False,True]).groupby(['model_family','encoder_lr'],as_index=False).first()
    profile.to_csv(DATA/'Figure_03_profiled_head_LR.csv',index=False)
    fig=plt.figure(figsize=(W,6.2)); gs=fig.add_gridspec(2,2,height_ratios=[1,1.1],hspace=.60,wspace=.30,left=.095,right=.98,top=.94,bottom=.24)
    a=fig.add_subplot(gs[0,0]);b=fig.add_subplot(gs[0,1]);c=fig.add_subplot(gs[1,:])
    for name in CNNS:
        group=profile[profile.model_family==name].sort_values('encoder_lr'); x=np.arange(9)
        for ax,col in [(a,'mean_spatial_oof_auc'),(b,'prediction_stability')]:
            ax.plot(x,group[col],color=COLOR[name],lw=1.1)
            for i,row in enumerate(group.itertuples()):
                ax.plot(i,getattr(row,col),marker=MARKERS[row.head_lr],color=COLOR[name],ms=3.3,ls='')
        err=t.ppf(.975,2)*group.seed_oof_auc_sd.to_numpy()/np.sqrt(3)
        offset=(CNNS.index(name)-2)*.06
        a.errorbar(x+offset,group.mean_spatial_oof_auc,yerr=err,fmt='none',ecolor=COLOR[name],elinewidth=.55,capsize=1.2,alpha=.7)
        group=settings[settings.model_family==name]
        for h,m in MARKERS.items():
            sub=group[group.head_lr==h].sort_values('encoder_lr')
            c.plot(sub.mean_spatial_oof_auc,sub.prediction_stability,color=COLOR[name],lw=.5,alpha=.25)
            c.scatter(sub.mean_spatial_oof_auc,sub.prediction_stability,s=17,c=COLOR[name],marker=m,alpha=.7)
        win=winners.loc[name]
        c.scatter(win.mean_spatial_oof_auc,win.prediction_stability,marker='*',s=85,c='#D3AA45',edgecolors='black',linewidths=.55,zorder=6)
    for ax in [a,b]:
        ax.set_xticks(range(9),[lrlabel(x) for x in sorted(settings.encoder_lr.unique())],rotation=28,ha='right',fontsize=7.5)
        ax.set_xlabel('Encoder learning rate')
    a.set_ylabel('Mean spatial OOF ROC AUC');b.set_ylabel('Prediction stability')
    c.set_xlabel('Mean spatial OOF ROC AUC');c.set_ylabel('Prediction stability')
    title(a,'a','Discrimination');title(b,'b','Stability');title(c,'c','Configuration tradeoffs')
    handles=[Line2D([],[],color=COLOR[n],lw=1.5,label=LABEL[n]) for n in CNNS]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.52,.067),ncol=3,frameon=False,columnspacing=1.4)
    handles=[Line2D([],[],color='#646464',ls='',marker=m,ms=4,label='Head LR '+lrlabel(h)) for h,m in MARKERS.items()]
    handles.append(Line2D([],[],color='#D3AA45',mec='black',mew=.5,ls='',marker='*',ms=7,label='Selected configuration'))
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.52,.008),ncol=4,frameon=False,fontsize=8,columnspacing=1)
    save(fig,'Figure_03_model_selection','SSL configurations improve the development discrimination-stability tradeoff.',
        'Fig. 3. Development-stage model selection. (a) Mean spatial out-of-fold (OOF) ROC AUC and (b) prediction stability versus encoder learning rate after profiling the head learning rate by individual dominated hypervolume. Error bars in (a) are 95% Student-t intervals across three seed-specific OOF AUCs; (b) is a descriptive aggregate over 15 predictions at 34,927 common development-region monitor locations. Encoder rates are categorical in (a,b), including zero. (c) All 135 configurations in the AUC-stability plane. Marker shapes encode head learning rate and stars denote the selected configuration within each family. Frozen-random Scratch configurations are diagnostic only and excluded from formal selection.',{'auc':a,'stability':b,'pareto':c})

def figure4():
    fig,axs=plt.subplots(2,2,figsize=(W,5.8));fig.subplots_adjust(left=.095,right=.98,bottom=.18,top=.93,wspace=.43,hspace=.48)
    a,b,c,d=axs.ravel()
    rocrows=[]
    for n in ORDER:
        fpr,tpr,_=roc_curve(test.label,test[n+'_mean'])
        a.plot(fpr,tpr,color=COLOR[n],lw=1.3,label=f'{SHORT[n]} ({metrics.loc[n,"roc_auc"]:.3f})')
        rocrows.extend([{'model':n,'false_positive_rate':x,'true_positive_rate':y} for x,y in zip(fpr,tpr)])
    a.plot([0,1],[0,1],ls=':',lw=.7,c='#999999');a.set(xlim=(0,1),ylim=(0,1.02),xlabel='False positive rate',ylabel='True positive rate')
    a.legend(loc='lower right',fontsize=6.9,frameon=False,labelspacing=.2,handlelength=1.5)
    for n in CNNS:
        z=np.sort(test[n+'_sd'].to_numpy()); c.plot(z,np.arange(1,len(z)+1)/len(z),color=COLOR[n],lw=1.4)
    c.set(xlabel='Prediction SD',ylabel='Cumulative fraction of test locations',xlim=(0,.5),ylim=(0,1.01))
    for ax,prefix in [(b,'auc'),(d,'stability')]:
        for j,n in enumerate(SSLS):
            r=pairs[(pairs.model_a==n)&(pairs.model_b=='scratch')].iloc[0]
            val=r[prefix+'_difference'];lo=r[prefix+'_lower95'];hi=r[prefix+'_upper95']
            ax.errorbar(val,j,xerr=[[val-lo],[hi-val]],fmt='o',color=COLOR[n],ms=4,capsize=3,elinewidth=1)
        ax.axvline(0,c='#777777',lw=.8,ls=':');ax.set_yticks(range(4),[SHORT[n] for n in SSLS]);ax.invert_yaxis();ax.set_ylim(3.6,-.6)
        ax.set_xlabel('SSL minus Scratch');ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.2f'))
    b.set_xlim(-.003,.040);d.set_xlim(-.005,.072)
    for ax,letter,txt in zip(axs.ravel(),'abcd',['Ensemble ROC curves','ROC AUC difference','Prediction variability','Prediction stability difference']):title(ax,letter,txt)
    fig.legend(handles=[Line2D([],[],color=COLOR[n],lw=1.7,label=LABEL[n]) for n in CNNS],loc='lower center',ncol=3,bbox_to_anchor=(.51,.025),frameon=False)
    pd.DataFrame(rocrows).to_csv(DATA/'Figure_04_ROC_curves.csv',index=False)
    save(fig,'Figure_04_test_performance_and_prediction_stability','All four SSL ensembles improve discrimination and stability over Scratch on the same test locations.',
        'Fig. 4. Performance on 5,554 spatially held-out test locations. (a) Ensemble receiver operating characteristic (ROC) curves; numbers are ROC AUC. (b) Paired SSL-minus-Scratch AUC differences. (c) Empirical cumulative distributions of per-location population prediction standard deviation (SD) across 15 seed-fold CNN models; a leftward shift indicates less prediction variation. (d) Paired differences in prediction stability, defined as one minus mean prediction SD. Error bars in (b,d) are percentile 95% intervals from 1,000 paired bootstrap draws of 1,375 occupied 2 km spatial blocks. Intervals are conditional on the fitted models and fixed sample draw. Logistic regression averages five fold models and is omitted from the matched CNN stability comparison.',{'roc':a,'auc_difference':b,'sd':c,'stability_difference':d})

def figure5():
    sub=lr[lr.encoder_lr>0].copy()
    fig,axs=plt.subplots(2,2,figsize=(W,4.7));fig.subplots_adjust(left=.10,right=.98,bottom=.15,top=.93,wspace=.32,hspace=.54)
    cols=['roc_auc','bce','mean_best_epoch','mean_post_best_auc_decline']
    ylab=['Test ROC AUC','Test BCE','Mean selected epoch','Post-best validation AUC decline']
    for ax,col,label,l in zip(axs.ravel(),cols,ylab,'abcd'):
        ax.semilogx(sub.encoder_lr,sub[col],'-o',color=COLOR['scratch'],ms=3.5,lw=1.3)
        ax.set_xticks(sub.encoder_lr,[lrlabel(x) for x in sub.encoder_lr],rotation=25,ha='right',fontsize=7.5)
        ax.set_xlabel('Encoder learning rate');ax.set_ylabel(label)
        title(ax,l,['Test discrimination','Probability loss','Checkpoint timing','Training trajectory'][ord(l)-97])
        if col=='roc_auc':ax.fill_between(sub.encoder_lr,sub.roc_auc_lower95,sub.roc_auc_upper95,color=COLOR['scratch'],alpha=.14,lw=0)
    save(fig,'Figure_05_learning_rate_sensitivity','Improving retained-checkpoint test performance coexists with stronger late-epoch validation deterioration.',
        'Fig. 5. Post-hoc Scratch learning-rate diagnostic. (a) Ensemble test ROC AUC, (b) test binary cross-entropy (BCE), (c) mean selected epoch, and (d) mean post-best validation AUC decline over 15 seed-fold models. Head learning rate was selected from development results at each encoder rate and was 0.0001 throughout the nonzero range shown. Shading in (a) is a 95% spatial-block bootstrap interval conditional on fitted models. Decline is the nonnegative difference between maximum observed and final validation AUC. The encoder rate axis is logarithmic. The frozen-random diagnostic is recorded in source data but excluded from this log-axis display. These test comparisons did not revise model selection.',{'test_auc':axs[0,0],'test_bce':axs[0,1],'epoch':axs[1,0],'decline':axs[1,1]})

if __name__=='__main__':
    figure1();figure2();figure3();figure4();figure5()
    main=ROOT/'figures/kentucky_six_county_10m/spatial_v2_random_main_20260929/manuscript_main'
    for ext in ['png','pdf','tiff']:
        p=main/f'Figure_02_landslide_conditioning_factors.{ext}'
        if p.exists():shutil.copy2(p,FIG/f'Figure_A1_landslide_conditioning_factors.{ext}')
    table1=[['Logistic regression','14 center features','L2 penalty','Spatial OOF AUC'],
        ['Scratch','15 x 15 patch','Random initialization','OOF AUC + stability'],
        ['Masked reconstruction','15 x 15 patch','Masked reconstruction','OOF AUC + stability'],
        ['SimCLR','15 x 15 patch','Contrastive NT-Xent','OOF AUC + stability'],
        ['VICReg','15 x 15 patch','Invariance / variance / covariance','OOF AUC + stability'],
        ['SimSiam','15 x 15 patch','Predictor + stop-gradient','OOF AUC + stability']]
    pd.DataFrame(table1,columns=['Model','Downstream input','Initialization or regularization','Selection']).to_csv(DATA/'Table_01_model_comparison_design.csv',index=False)
    (OUT/'captions.json').write_text(json.dumps(CAPTIONS,indent=2),encoding='utf-8')
    (QA/'figure_contracts.json').write_text(json.dumps(CONTRACTS,indent=2),encoding='utf-8')
    (QA/'source_hashes.json').write_text(json.dumps(HASHES,indent=2),encoding='utf-8')
    payload={'metrics':metrics.reset_index().to_dict('records'),'winners':winners.reset_index().to_dict('records'),
             'pairs':pairs.to_dict('records'),'lr':lr.to_dict('records'),'model_labels':LABEL,'colors':COLOR,
             'n_test':len(test),'n_development':12928,'model_order':ORDER,'table1':table1}
    (OUT/'report_data.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
    print(json.dumps({'figures':5,'n_test':len(test),'settings':len(settings),'source_metrics_reproduced':True}))
