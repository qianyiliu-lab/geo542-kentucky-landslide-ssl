"""Restyle fixed course results and make the two comparisons explicit."""
from pathlib import Path
import hashlib
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.transforms import Bbox
from scipy.stats import t
from sklearn.metrics import roc_curve, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT/'outputs/coursework_geo542_final_20261026/logic_revision_20261117'
PACKAGE = Path('E:/Qianyi Liu Documents/2026 Classes/GEO542/coursework/GEO542/final_project_20261026/paper_revision_with_LSM')
FIG = WORK/'figures'; ASSETS = WORK/'assets'; DATA = PACKAGE/'source_data'
for p in (FIG, ASSETS):p.mkdir(exist_ok=True)
for p in (PACKAGE/'figures').iterdir():
    if p.suffix in ('.png','.pdf','.tiff'):shutil.copy2(p,FIG/p.name)
font_manager.findfont('Arial',fallback_to_default=False)
plt.rcParams.update({'font.family':'Arial','font.size':10,'axes.labelsize':10,
    'axes.titlesize':10,'legend.fontsize':9,'xtick.labelsize':9,'ytick.labelsize':9,
    'text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black',
    'axes.edgecolor':'black','axes.linewidth':.7,'axes.spines.top':False,'axes.spines.right':False,
    'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white','mathtext.default':'regular'})
ORDER=['logistic_regression','scratch','masked_reconstruction','contrastive_learning','vicreg','simsiam']
CNNS=ORDER[1:];SSLS=ORDER[2:]
LABEL=dict(zip(ORDER,['Logistic regression','Supervised baseline','Masked reconstruction','SimCLR','VICReg','SimSiam']))
SHORT=dict(LABEL,masked_reconstruction='Masked recon.')
COLOR=dict(zip(ORDER,['#31515B','#686765','#426B95','#238879','#80649B','#C08348']))
LINE=dict(zip(ORDER,[':', '--','-','-.','-',(0,(3,1,1,1))]))
MARKERS={1e-4:'o',3e-4:'s',1e-3:'^'}
metrics=pd.read_csv(DATA/'Table_03_selected_model_performance.csv').set_index('model_family')
pairs=pd.read_csv(DATA/'Figure_05_paired_spatial_block_intervals.csv')
test=pd.read_csv(DATA/'Figure_05_test_predictions.csv')
settings=pd.read_csv(DATA/'Figure_04_all_configurations.csv')
profile=pd.read_csv(DATA/'Figure_04_profiled_head_LR.csv')
winners=pd.read_csv(DATA/'Table_02_selected_CNN_configurations.csv').set_index('model_family')
rates=pd.read_csv(DATA/'Figure_08_learning_rate_diagnostics.csv')
assert len(test)==5554 and len(settings)==135 and (settings.n_realizations==15).all()
for n in ORDER:assert abs(roc_auc_score(test.label,test[n+'_mean'])-metrics.loc[n,'roc_auc'])<1e-10
CONTRACT=[]

def title(ax,letter,text):ax.set_title(f'({letter}) {text}',loc='left',pad=10,fontweight='bold')

def export(fig,number,claim,panels=None):
    stem=next(FIG.glob(f'Figure_{number:02d}_*.png')).stem
    fig.canvas.draw()
    bounds=fig.get_tightbbox(fig.canvas.get_renderer())
    width=183/25.4
    assert bounds.width <= width
    mid=(bounds.x0+bounds.x1)/2
    export_bounds=Bbox.from_extents(mid-width/2,bounds.y0-.035,mid+width/2,bounds.y1+.035)
    for ext in ('png','pdf','tiff'):
        kw={'dpi':600 if ext=='tiff' else 300,'bbox_inches':export_bounds,'pad_inches':0}
        if ext=='tiff':kw['pil_kwargs']={'compression':'tiff_lzw'}
        fig.savefig(FIG/f'{stem}.{ext}',**kw)
    if panels:
        renderer=fig.canvas.get_renderer()
        for key,ax in panels.items():
            box=ax.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted()).expanded(1.03,1.05)
            for a in fig.axes:a.set_visible(a is ax)
            for artist in list(fig.legends)+list(fig.texts):artist.set_visible(False)
            fig.savefig(ASSETS/f'{key}.png',dpi=300,bbox_inches=box)
            for a in fig.axes:a.set_visible(True)
            for artist in list(fig.legends)+list(fig.texts):artist.set_visible(True)
    CONTRACT.append({'figure':number,'claim':claim,'source_files':[p.name for p in DATA.glob('*.csv')],
        'source_values_unchanged':True,'no_new_training_or_selection':True,'typeface':'Arial',
        'style':'Approved SSL method colors, solid black axes, bold panel headings, paired contrasts',
        'exports':'300 dpi PNG; selectable-font PDF; 600 dpi LZW TIFF'})
    plt.close(fig)

def lrlabel(x):
    if x==0:return '0'
    e=int(np.floor(np.log10(x)));m=round(x/10**e)
    return rf'$10^{{{e}}}$' if m==1 else rf'$3\times10^{{{e}}}$'

def framework():
    fig,ax=plt.subplots(figsize=(183/25.4,5.7));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    fig.subplots_adjust(left=.01,right=.99,top=.99,bottom=.01)
    def yy(y):
        if .308<=y<=.756:return y-.188
        if .12<=y<=.29:return y+.465
        return y
    def txt(x,y,s,size=10,bold=False):ax.text(x,yy(y),s,ha='center',va='center',fontsize=size,fontweight='bold' if bold else 'normal')
    def box(x,y,w,h,s,c='#31515B',fill='#F6F8F9',size=9.5):
        ax.add_patch(Rectangle((x,yy(y)),w,h,facecolor=fill,edgecolor=c,lw=.8));txt(x+w/2,y+h/2,s,size)
    def arr(x1,y1,x2,y2,c='black'):
        ax.add_patch(FancyArrowPatch((x1,yy(y1)),(x2,yy(y2)),arrowstyle='-|>',mutation_scale=10,lw=.85,color=c))
    def frame(y,h,label):
        ax.add_patch(Rectangle((.005,yy(y)),.99,h,fill=False,ec='#A1ABB0',ls=(0,(4,3)),lw=.65))
        ax.text(.02,yy(y)+h-.018,label,ha='left',va='top',fontsize=10,fontweight='bold')
    frame(.775,.218,'1. Shared data and spatial evaluation')
    box(.025,.84,.285,.09,'13 conditioning factors\n9,241 landslide locations\n9,241 background negatives')
    arr(.31,.885,.355,.885)
    box(.355,.84,.275,.09,'Pythagorean tiling\n2.5 km repeat period\nSplit before negative sampling')
    arr(.63,.885,.67,.885)
    box(.67,.84,.305,.09,'Outer training: 12,928 samples\nSpatial test: 5,554 samples',c='#990000',fill='#FCF6F3')
    txt(.5,.802,'Fixed labels and spatial folds across model families',9.5)
    frame(.308,.448,'3. Supervised training and model comparison')
    cols=[(.025,.285),(.355,.275),(.67,.305)]
    labels=['L2 logistic regression','Supervised baseline','SSL-initialized CNNs']
    for (x,w),label in zip(cols,labels):txt(x+w/2,.692,label,10,True)
    box(.025,.565,.285,.09,'14 center-pixel features\nLinear log-odds model')
    box(.355,.565,.275,.09,'15 \u00d7 15 local patch\nRandom initialization',c=COLOR['scratch'])
    box(.67,.565,.305,.09,'15 \u00d7 15 local patch\nSSL initialization',c=COLOR['vicreg'],fill='#F6F3F9')
    arr(.31,.61,.355,.61);arr(.63,.61,.67,.61)
    txt(.33,.535,'Model + spatial input',9)
    txt(.66,.535,'Pretraining',9)
    box(.025,.365,.285,.10,'Five spatial folds\nL2 strength search\nSelect by OOF AUC')
    box(.355,.365,.62,.10,'Same single-view ResNet-18 and labeled patches\nFive spatial folds \u00d7 three seeds; common learning-rate grid\nSelect by OOF AUC and prediction stability',c='#426B95',fill='#F1F5FA')
    arr(.1675,.565,.1675,.465);arr(.4925,.565,.4925,.465);arr(.8225,.565,.8225,.465)
    txt(.1675,.332,'Five fold models',9.5);txt(.665,.332,'15 seed-fold models per selected CNN',9.5)
    frame(.12,.17,'2. Self-supervised encoder initialization')
    box(.025,.14,.285,.095,'50,000 unlabeled locations\n15 \u00d7 15 and 31 \u00d7 31 patches\nFull target-region coverage',c='#238879',fill='#F1F7F5',size=9.5)
    arr(.31,.1875,.355,.1875,c='#238879')
    box(.355,.14,.62,.095,'Masked reconstruction  |  SimCLR  |  VICReg  |  SimSiam\nEncoder weights only; new downstream classification head',c='#238879',fill='#F1F7F5',size=9.5)
    ax.plot([.975,.987,.987],[.6525,.6525,.422],color='#238879',lw=.85)
    ax.add_patch(FancyArrowPatch((.987,.422),(.975,.422),arrowstyle='-|>',mutation_scale=9,color='#238879',lw=.85))
    frame(.005,.095,'4. Test evaluation and regional mapping')
    txt(.5,.036,'Discrimination  |  Prediction stability  |  Error types  |  Susceptibility maps',9.5)
    export(fig,3,'Separate the model-plus-spatial-input comparison from the matched SSL initialization comparison.')

def selection():
    fig=plt.figure(figsize=(183/25.4,6.25))
    gs=fig.add_gridspec(2,2,left=.09,right=.985,bottom=.27,top=.94,hspace=.62,wspace=.34,height_ratios=[1,1.05])
    a=fig.add_subplot(gs[0,0]);b=fig.add_subplot(gs[0,1]);c=fig.add_subplot(gs[1,:])
    for k,n in enumerate(CNNS):
        g=profile[profile.model_family==n].sort_values('encoder_lr')
        for ax,col in [(a,'mean_spatial_oof_auc'),(b,'prediction_stability')]:
            off=(k-2)*.045 if ax is a else 0
            xx=np.arange(9)+off
            ax.plot(xx,g[col],color=COLOR[n],ls=LINE[n],lw=1.15)
            for x,row in zip(xx,g.itertuples()):ax.plot(x,getattr(row,col),marker=MARKERS[row.head_lr],color=COLOR[n],ms=3.8,ls='')
        err=t.ppf(.975,2)*g.seed_oof_auc_sd.to_numpy()/np.sqrt(3)
        a.errorbar(np.arange(9)+(k-2)*.045,g.mean_spatial_oof_auc,yerr=err,fmt='none',ecolor=COLOR[n],elinewidth=.55,capsize=1,alpha=.65)
        for h,m in MARKERS.items():
            q=settings[(settings.model_family==n)&(settings.head_lr==h)]
            c.scatter(q.mean_spatial_oof_auc,q.prediction_stability,s=22,c=COLOR[n],marker=m,alpha=.78,linewidths=0)
        win=winners.loc[n]
        c.scatter(win.mean_spatial_oof_auc,win.prediction_stability,marker='*',s=115,c='#D3AA45',edgecolors='black',linewidths=.6,zorder=5)
    for ax in (a,b):
        ax.set_xticks(range(9),[lrlabel(v) for v in sorted(settings.encoder_lr.unique())],rotation=32,ha='right',rotation_mode='anchor')
        ax.set_xlabel('Encoder learning rate')
    a.set_ylabel('Mean spatial OOF AUC');b.set_ylabel('Prediction stability')
    c.set(xlabel='Mean spatial OOF AUC',ylabel='Prediction stability')
    title(a,'a','Discrimination');title(b,'b','Prediction stability');title(c,'c','Configuration trade-offs')
    fig.legend(handles=[Line2D([],[],c=COLOR[n],ls=LINE[n],lw=1.6,label=LABEL[n]) for n in CNNS],loc='lower center',bbox_to_anchor=(.52,.069),ncol=3,frameon=False,columnspacing=1.2)
    hh=[Line2D([],[],c='black',ls='',marker=m,ms=4,label=lrlabel(h)) for h,m in MARKERS.items()]
    hh.append(Line2D([],[],c='#D3AA45',mec='black',mew=.5,ls='',marker='*',ms=8,label='Selected configuration'))
    fig.legend(handles=hh,title='Head learning rate',loc='lower center',bbox_to_anchor=(.52,-.004),ncol=4,frameon=False,title_fontsize=9,columnspacing=1.1)
    export(fig,4,'A common search grid selects family-specific discrimination-stability compromises.',{'selection':c})

def paired(ax,kind,include_linear=False,letters=True):
    models=(['scratch'] if include_linear else [])+SSLS
    yy=np.array([0,1.65,2.65,3.65,4.65]) if include_linear else np.arange(4)
    for j,n in zip(yy,models):
        ref='logistic_regression' if n=='scratch' else 'scratch'
        r=pairs[(pairs.model_a==n)&(pairs.model_b==ref)].iloc[0]
        val,lo,hi=[r[kind+'_'+suffix] for suffix in ['difference','lower95','upper95']]
        ax.errorbar(val,j,xerr=[[val-lo],[hi-val]],fmt='o',c=COLOR[n],ms=4.8,capsize=3,elinewidth=1.1)
    labs=['CNN vs logistic']+[SHORT[n] for n in SSLS] if include_linear else [SHORT[n] for n in SSLS]
    ax.set_yticks(yy,labs);ax.set_ylim(yy[-1]+.6,-.6)
    if include_linear:ax.axhline(.78,color='#C5CAD0',lw=.65)
    ax.axvline(0,c='black',lw=.7,ls=':')
    ax.set_xlabel('AUC difference' if kind=='auc' else 'Prediction stability difference')
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))
    ax.set_xlim((-.004,.113) if include_linear else (-.004,.040) if kind=='auc' else (-.004,.072))

def performance():
    fig=plt.figure(figsize=(183/25.4,6.2))
    gs=fig.add_gridspec(2,2,left=.10,right=.985,bottom=.16,top=.94,wspace=.56,hspace=.47)
    a,b,c,d=[fig.add_subplot(gs[r,col]) for r in range(2) for col in range(2)]
    for n in ORDER:
        fpr,tpr,_=roc_curve(test.label,test[n+'_mean'])
        a.plot(fpr,tpr,c=COLOR[n],ls=LINE[n],lw=1.35)
    a.plot([0,1],[0,1],c='black',ls=':',lw=.6)
    a.set(xlim=(0,1),ylim=(0,1.02),xlabel='False positive rate',ylabel='True positive rate')
    for n in CNNS:
        z=np.sort(1-test[n+'_sd'].to_numpy())
        c.plot(z,np.arange(1,len(z)+1)/len(z),c=COLOR[n],ls=LINE[n],lw=1.4)
    c.set(xlim=(.5,1),ylim=(0,1.01),xlabel='Prediction stability',ylabel='Cumulative fraction of test locations')
    paired(b,'auc',True);paired(d,'stability')
    for ax,l,txt in zip([a,b,c,d],'abcd',['Ensemble ROC curves','Paired AUC gains','CNN prediction stability','Paired stability gains']):title(ax,l,txt)
    fig.legend(handles=[Line2D([],[],c=COLOR[n],ls=LINE[n],lw=1.6,label=LABEL[n]) for n in ORDER],loc='lower center',bbox_to_anchor=(.52,.0),ncol=3,frameon=False,columnspacing=1.2)
    export(fig,5,'Both comparison levels improve AUC; all four SSL objectives also improve matched CNN stability.',{'roc':a,'paired_all_auc':b,'cdf':c,'stability':d})
    # The slide isolates the second comparison; all four saved paired estimates remain identical.
    with plt.rc_context({'font.size':12,'axes.labelsize':12,'axes.titlesize':12,'xtick.labelsize':11,'ytick.labelsize':12}):
        for kind,key,l,ttl in [('auc','ssl_auc','a','AUC gain'),('stability','ssl_stability','b','Prediction stability gain')]:
            fig,ax=plt.subplots(figsize=(4.1,3.7));fig.subplots_adjust(left=.38,right=.98,bottom=.18,top=.90)
            paired(ax,kind);title(ax,l,ttl)
            fig.savefig(ASSETS/(key+'.png'),dpi=300,bbox_inches='tight',pad_inches=.03);plt.close(fig)

def diagnostic():
    g=rates[rates.encoder_lr>0].sort_values('encoder_lr')
    fig,axs=plt.subplots(2,2,figsize=(183/25.4,5.3))
    fig.subplots_adjust(left=.095,right=.985,bottom=.12,top=.94,hspace=.57,wspace=.37)
    for ax,col,lab,l,ttl in zip(axs.ravel(),['roc_auc','bce','mean_best_epoch','mean_post_best_auc_decline'],
        ['Test AUC','Test BCE','Mean selected epoch','Post-best validation AUC decline'],'abcd',
        ['Test discrimination','Probability loss','Selected-epoch timing','Training trajectory']):
        ax.semilogx(g.encoder_lr,g[col],'-o',c=COLOR['scratch'],lw=1.3,ms=4)
        ax.set_xticks(g.encoder_lr,[lrlabel(x) for x in g.encoder_lr],rotation=30,ha='right',rotation_mode='anchor')
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.set_xlabel('Encoder learning rate');ax.set_ylabel(lab)
        title(ax,l,ttl)
        if col=='roc_auc':ax.fill_between(g.encoder_lr,g.roc_auc_lower95,g.roc_auc_upper95,color=COLOR['scratch'],alpha=.14,lw=0)
    export(fig,8,'Better selected-checkpoint test performance coexists with later validation decline.',{'rateauc':axs[0,0],'ratedecline':axs[1,1]})
    fig,ax=plt.subplots(figsize=(3.45,2.9));fig.subplots_adjust(left=.23,right=.97,bottom=.31,top=.88)
    ax.semilogx(g.encoder_lr,g.mean_post_best_auc_decline,'-o',c=COLOR['scratch'],lw=1.3,ms=4)
    ax.set_xticks(g.encoder_lr,[lrlabel(x) for x in g.encoder_lr],rotation=30,ha='right',rotation_mode='anchor')
    ax.xaxis.set_minor_locator(ticker.NullLocator());ax.set_xlabel('Encoder learning rate')
    ax.set_ylabel('Post-best validation AUC decline');title(ax,'b','Training trajectory')
    fig.savefig(ASSETS/'ratedecline.png',dpi=300,bbox_inches='tight',pad_inches=.03);plt.close(fig)

framework();selection();performance();diagnostic()
(WORK/'figure_contracts.json').write_text(json.dumps(CONTRACT,indent=2),encoding='utf8')
(WORK/'source_hashes.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in DATA.glob('*.csv')},indent=2))
print('Revised Figures 3, 4, 5 and 8; retained approved geographic and regional-map assets.')
