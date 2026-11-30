"""Resumable full-grid mapping of the selected course models, without training."""
from pathlib import Path
import sys
import argparse
import time
import json
from contextlib import ExitStack
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from numpy.lib.stride_tricks import sliding_window_view
import torch
import joblib
from src.geo542_single_view import (load_config, assert_selection_lock, build_manifest,
    SingleViewResNet18, dataset, digest, write_json, DEFAULT_CONFIG)
from src.geo542_portable import load_reference_inference_config
from src.kentucky_spatial_v2_data import load_spatial_v2_config
from src.kentucky_spatial_v2_stage4 import _factor_paths, _tile_windows
from src.kentucky_whole_region_inference import _read_reflect_window

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEST = ROOT/'outputs/geo542_course/regional_mapping'
DEFAULT_SPATIAL_CONFIG = ROOT/'Conditioning factor preparation/config/geo542_spatial_v2.yaml'
NODATA = -9999.0
KEYS = ['logistic_mean','logistic_sd','scratch_mean','scratch_sd','vicreg_mean','vicreg_sd','delta_mean','delta_sd']

def views(sources, window):
    values, external = _read_reflect_window(sources, int(window.row_off)-7,
        int(window.col_off)-7, int(window.height)+14, int(window.width)+14)
    valid = np.isfinite(values).all(0) & (values != NODATA).all(0) & external
    angle = np.deg2rad(values[0].astype('float64'))
    numeric = np.concatenate([np.sin(angle)[None],np.cos(angle)[None],values[1:]],0).astype('float32')
    return sliding_window_view(numeric,(15,15),axis=(1,2)), sliding_window_view(valid,(15,15))

def batch(data, rr, cc, means, stds):
    values = np.moveaxis(data[0][:,rr,cc],0,1).astype('float32',copy=True)
    valid = data[1][rr,cc].copy()
    # Interior patches need no median calculation; boundary patches retain the training rule.
    for i in np.flatnonzero(~valid.all(axis=(1,2))):
        if not valid[i].any(): raise ValueError('No valid context')
        values[i][:,~valid[i]] = np.median(values[i][:,valid[i]],axis=1)[:,None]
    values = (values-means[None,:,None,None])/(stds[None,:,None,None]+1e-6)
    return np.ascontiguousarray(np.concatenate([values,valid[:,None].astype('float32')],axis=1))

def models(cfg):
    root = Path(cfg['output_root'])
    winners = pd.read_csv(root/'selection/cnn_family_winners.csv')
    manifest = build_manifest(cfg)
    result, records = {}, []
    for family in ['scratch','vicreg']:
        winner = winners.loc[winners.model_family.eq(family)].iloc[0]
        rows = manifest.loc[manifest.model_family.eq(family)
            & np.isclose(manifest.encoder_lr,winner.encoder_lr,atol=0,rtol=1e-10)
            & np.isclose(manifest.head_lr,winner.head_lr,atol=0,rtol=1e-10)]
        assert len(rows)==15
        result[family]=[]
        for row in rows.itertuples():
            path=root/'cnn/jobs'/row.job_id/'best.pt'
            payload=torch.load(path,map_location='cpu',weights_only=False)
            assert payload['protocol']==cfg['protocol']
            model=SingleViewResNet18(cfg['dropout'])
            model.load_state_dict(payload['model_state_dict'],strict=True)
            result[family].append(model.cuda().eval().to(memory_format=torch.channels_last))
            records.append(dict(family=family,job_id=row.job_id,path=str(path),sha256=digest(path)))
    result['logistic']=[joblib.load(root/f'logistic/fold_{i}.joblib') for i in cfg['folds']]
    for i in cfg['folds']:
        path=root/f'logistic/fold_{i}.joblib'
        records.append(dict(family='logistic',job_id=f'fold_{i}',path=str(path),sha256=digest(path)))
    return result, records

@torch.inference_mode()
def predict(fitted, x):
    result={}
    tensor=torch.from_numpy(x).cuda().contiguous(memory_format=torch.channels_last)
    with torch.autocast('cuda',dtype=torch.float16):
        for family in ['scratch','vicreg']:
            matrix=torch.stack([model(tensor).sigmoid().float() for model in fitted[family]])
            result[family+'_mean']=matrix.mean(0).cpu().numpy()
            result[family+'_sd']=matrix.std(0,correction=0).cpu().numpy()
    features=x[:,:14,7,7].astype('float64')
    matrix=np.stack([m.predict_proba(features)[:,1] for m in fitted['logistic']])
    result['logistic_mean']=matrix.mean(0).astype('float32')
    result['logistic_sd']=matrix.std(0,ddof=0).astype('float32')
    result['delta_mean']=result['vicreg_mean']-result['scratch_mean']
    result['delta_sd']=result['vicreg_sd']-result['scratch_sd']
    if not all(np.isfinite(v).all() for v in result.values()): raise ValueError('Nonfinite predictions')
    return result

def run(args):
    DEST = args.output.resolve()
    DEST.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=True
    cfg=(load_reference_inference_config(args.reference_run, args.config)
         if args.reference_run else load_config(args.config))
    lock=assert_selection_lock(cfg)
    spatial=load_spatial_v2_config(args.spatial_config)
    normpath=Path(cfg['output_root'])/'inputs/normalization_stats_10m_14numerical_aspect_cyclic.json'
    assert digest(normpath)==digest(Path(cfg['source_outputs'])/'stage0_protocol'/normpath.name)
    norm=json.loads(normpath.read_text())
    means=np.array(norm['means'],dtype='float32');stds=np.array(norm['stds'],dtype='float32')
    fitted,records=models(cfg)
    print('Models loaded: 15 Scratch, 15 VICReg, 5 logistic.',flush=True)
    contract=dict(protocol=cfg['protocol'],selection_lock=lock,checkpoints=records,
        normalization_sha256=digest(normpath),patch_size=15,population_sd=True,tile_size=args.tile_size,
        input_origin=cfg.get('_reference_provenance', {'mode':'new_course_run','config_sha256':cfg['config_sha256']}))
    path=DEST/'inference_contract.json'
    if path.exists() and json.loads(path.read_text())!=contract: raise ValueError('Existing mapping contract differs')
    write_json(path,contract)
    with ExitStack() as stack:
        sources=[stack.enter_context(rasterio.open(p)) for p in _factor_paths(spatial)]
        mask=stack.enter_context(rasterio.open(spatial.paths.valid_mask))
        for source in sources:
            assert (source.crs,source.transform,source.shape)==(mask.crs,mask.transform,mask.shape)
        test=dataset(cfg['source_outputs'],'locked_outer_test_balanced')
        test_pred=pd.read_csv(Path(cfg['output_root'])/'final_evaluation/test_predictions.csv')
        indices=np.linspace(0,len(test)-1,64,dtype=int)
        patches=[]
        for i in indices:
            row=test.metadata.iloc[i]
            patches.append(batch(views(sources,Window(int(row.col),int(row.row),1,1)),np.array([0]),np.array([0]),means,stds)[0])
        patches=np.stack(patches)
        error=float(np.max(np.abs(patches-test.local[indices])))
        assert error<1e-5, ('Patch normalization mismatch',error)
        prediction=predict(fitted,patches)
        errors={}
        for name in ['scratch','vicreg','logistic']:
            source_name='logistic_regression' if name=='logistic' else name
            for metric in ['mean','sd']:
                e=float(np.max(np.abs(prediction[name+'_'+metric]-test_pred[source_name+'_'+metric].to_numpy()[indices])))
                errors[name+'_'+metric]=e
                assert e<0.001, ('Test reproduction mismatch',name,metric,e)
        qa=dict(passed=True,patch_max_absolute_error=error,test_prediction_max_absolute_errors=errors,
            test_locations=64,amp_tolerance=0.001,expected_valid_pixels=norm['n_valid_pixels'])
        write_json(DEST/'input_reproduction_QA.json',qa)
        print(json.dumps(qa),flush=True)
        if args.mode=='preflight':return
        windows=list(_tile_windows(mask.width,mask.height,args.tile_size))
        masks={i:mask.read(1,window=w)==1 for i,w in windows}
        valid_total=sum(int(m.sum()) for m in masks.values())
        assert valid_total==norm['n_valid_pixels']
        if args.mode=='benchmark':
            i,w=next((i,w) for i,w in windows if masks[i].sum()>args.tile_size**2*.95)
            rr,cc=np.nonzero(masks[i]); rr,cc=rr[:8192],cc[:8192]
            v=views(sources,w)
            predict(fitted,batch(v,rr[:args.batch_size],cc[:args.batch_size],means,stds))
            start=time.time()
            for k in range(0,len(rr),args.batch_size):
                predict(fitted,batch(v,rr[k:k+args.batch_size],cc[k:k+args.batch_size],means,stds))
            sec=time.time()-start
            report=dict(n=len(rr),seconds=sec,pixels_per_second=len(rr)/sec,estimated_hours=valid_total/len(rr)*sec/3600)
            write_json(DEST/'benchmark.json',report);print(json.dumps(report),flush=True);return
        tiles=DEST/'tiles';tiles.mkdir(exist_ok=True)
        start=time.time();new_pixels=0
        for i,w in windows:
            file=tiles/f'tile_{i:05d}.npz'
            if file.exists():continue
            rr,cc=np.nonzero(masks[i])
            values={key:np.full(masks[i].shape,NODATA,dtype='float32') for key in KEYS}
            if len(rr):
                v=views(sources,w)
                for k in range(0,len(rr),args.batch_size):
                    r,c=rr[k:k+args.batch_size],cc[k:k+args.batch_size]
                    prediction=predict(fitted,batch(v,r,c,means,stds))
                    for key in KEYS:values[key][r,c]=prediction[key]
            tmp=file.with_suffix('.tmp')
            with tmp.open('wb') as stream:np.savez_compressed(stream,**values)
            tmp.replace(file)
            new_pixels+=len(rr)
            completed=[j for j,_ in windows if (tiles/f'tile_{j:05d}.npz').exists()]
            count=sum(int(masks[j].sum()) for j in completed)
            elapsed=time.time()-start;rate=new_pixels/max(elapsed,1e-6)
            progress=dict(status='running',completed_tiles=len(completed),total_tiles=len(windows),
                completed_pixels=count,total_pixels=valid_total,pixels_per_second=rate,
                eta_hours=(valid_total-count)/max(rate,1e-6)/3600,updated=time.strftime('%Y-%m-%d %H:%M:%S'))
            write_json(DEST/'progress.json',progress)
            print(json.dumps(progress),flush=True)
        raster_dir=DEST/'rasters';raster_dir.mkdir(exist_ok=True)
        profile=mask.profile.copy();profile.update(dtype='float32',nodata=NODATA,count=1,
            compress='deflate',predictor=3,tiled=True,blockxsize=256,blockysize=256,BIGTIFF='IF_SAFER')
        sums={k:0. for k in KEYS};mins={k:np.inf for k in KEYS};maxs={k:-np.inf for k in KEYS}
        hist={k:np.zeros(1000,dtype='int64') for k in KEYS}
        edges={k:np.linspace(-1,1,1001) if k.startswith('delta') else np.linspace(0,1,1001) for k in KEYS}
        with ExitStack() as output_stack:
            outputs={k:output_stack.enter_context(rasterio.open(raster_dir/f'{k}.tif','w',**profile)) for k in KEYS}
            for i,w in windows:
                with np.load(tiles/f'tile_{i:05d}.npz') as tile:
                    for key in KEYS:
                        data=tile[key];valid=data[masks[i]]
                        assert np.isfinite(valid).all() and (data[~masks[i]]==NODATA).all()
                        if len(valid):
                            assert (abs(valid)<=1).all()
                            if not key.startswith('delta'):assert (valid>=0).all()
                            sums[key]+=float(valid.astype('float64').sum())
                            mins[key]=min(mins[key],float(valid.min()));maxs[key]=max(maxs[key],float(valid.max()))
                            hist[key]+=np.histogram(valid,bins=edges[key])[0]
                        outputs[key].write(data,1,window=w)
                    assert np.allclose(tile['delta_mean'][masks[i]],(tile['vicreg_mean']-tile['scratch_mean'])[masks[i]],atol=1e-7)
                    assert np.allclose(tile['delta_sd'][masks[i]],(tile['vicreg_sd']-tile['scratch_sd'])[masks[i]],atol=1e-7)
        summary=[dict(variable=k,mean=sums[k]/valid_total,minimum=mins[k],maximum=maxs[k],n=valid_total) for k in KEYS]
        pd.DataFrame(summary).to_csv(DEST/'regional_summary.csv',index=False)
        pd.DataFrame([dict(variable=k,lower=edges[k][j],upper=edges[k][j+1],count=int(hist[k][j]))
            for k in KEYS for j in range(1000)]).to_csv(DEST/'regional_histograms.csv',index=False)
        write_json(DEST/'completion.json',dict(qa_passed=True,valid_pixels=valid_total,summary=summary,
            protocol=cfg['protocol'],selection_lock=lock,completed=time.strftime('%Y-%m-%d %H:%M:%S'),
            outputs={k:dict(path=str(raster_dir/f'{k}.tif'),sha256=digest(raster_dir/f'{k}.tif')) for k in KEYS}))
        write_json(DEST/'progress.json',dict(status='complete',completed_pixels=valid_total,total_pixels=valid_total))
        print('Full-grid mapping and arithmetic QA complete.',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--spatial-config',type=Path,default=DEFAULT_SPATIAL_CONFIG)
    parser.add_argument('--output',type=Path,default=DEFAULT_DEST)
    parser.add_argument('--reference-run',type=Path,help='Inference only: verify and use the archived original course models.')
    parser.add_argument('--mode',choices=['preflight','benchmark','execute'],default='preflight')
    parser.add_argument('--tile-size',type=int,default=256)
    parser.add_argument('--batch-size',type=int,default=2048)
    run(parser.parse_args())
