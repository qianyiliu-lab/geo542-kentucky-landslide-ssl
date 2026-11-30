"""Independent native-grid and held-out-location audit of course regional maps."""
from pathlib import Path
import json
import argparse
import sys
import numpy as np
import pandas as pd
import rasterio
from contextlib import ExitStack
from sklearn.metrics import roc_auc_score,log_loss
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.geo542_single_view import load_config,assert_selection_lock,digest,write_json,DEFAULT_CONFIG
from src.geo542_portable import load_reference_inference_config
from src.kentucky_spatial_v2_data import load_spatial_v2_config
from src.kentucky_spatial_v2_stage4 import _tile_windows
DEFAULT_MAP=ROOT/'outputs/geo542_course/regional_mapping'

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--spatial-config',type=Path,default=ROOT/'Conditioning factor preparation/config/geo542_spatial_v2.yaml')
    parser.add_argument('--map-dir',type=Path,default=DEFAULT_MAP)
    parser.add_argument('--reference-run',type=Path)
    args=parser.parse_args()
    MAP=args.map_dir.resolve()
    cfg=(load_reference_inference_config(args.reference_run,args.config)
         if args.reference_run else load_config(args.config))
    lock=assert_selection_lock(cfg)
    completion=json.loads((MAP/'completion.json').read_text())
    assert completion['qa_passed'] and completion['selection_lock']==lock
    config=load_spatial_v2_config(args.spatial_config)
    test=pd.read_csv(Path(cfg['output_root'])/'final_evaluation/test_predictions.csv')
    hist=pd.read_csv(MAP/'regional_histograms.csv')
    rows=[];regional=[];n=0;lower_sd=0;lower_score=0
    with ExitStack() as stack:
        mask=stack.enter_context(rasterio.open(config.paths.valid_mask))
        rasters={key:stack.enter_context(rasterio.open(value['path'])) for key,value in completion['outputs'].items()}
        for key,source in rasters.items():
            assert (source.crs,source.transform,source.shape)==(mask.crs,mask.transform,mask.shape)
            assert source.dtypes==('float32',) and source.nodata==-9999
            assert digest(source.name)==completion['outputs'][key]['sha256']
        for _,w in _tile_windows(mask.width,mask.height,512):
            valid=mask.read(1,window=w)==1;n+=int(valid.sum())
            arrays={k:s.read(1,window=w) for k,s in rasters.items()}
            for key,a in arrays.items():
                assert np.array_equal(a!=-9999,valid)
                assert np.isfinite(a[valid]).all()
                if key.endswith('_sd') and not key.startswith('delta'):assert ((a[valid]>=0)&(a[valid]<=.5)).all()
                if key.endswith('_mean') and not key.startswith('delta'):assert ((a[valid]>=0)&(a[valid]<=1)).all()
            assert np.allclose(arrays['delta_mean'][valid],(arrays['vicreg_mean']-arrays['scratch_mean'])[valid],atol=1e-7,rtol=0)
            assert np.allclose(arrays['delta_sd'][valid],(arrays['vicreg_sd']-arrays['scratch_sd'])[valid],atol=1e-7,rtol=0)
            lower_sd+=int((arrays['delta_sd'][valid]<0).sum())
            lower_score+=int((arrays['delta_mean'][valid]<0).sum())
        assert n==completion['valid_pixels']==62292870
        assert (hist.groupby('variable')['count'].sum()==n).all()
        coords=list(zip(test.x,test.y))
        for family,source_name in [('logistic','logistic_regression'),('scratch','scratch'),('vicreg','vicreg')]:
            for metric in ['mean','sd']:
                key=family+'_'+metric
                mapped=np.array([v[0] for v in rasters[key].sample(coords)])
                saved=test[source_name+'_'+metric].to_numpy()
                error=np.abs(mapped-saved)
                tolerance=1e-6 if family=='logistic' else .001
                assert error.max()<tolerance,(key,error.max())
                rows.append(dict(model=family,metric=metric,n=len(test),max_absolute_error=float(error.max()),
                    mean_absolute_error=float(error.mean()),tolerance=tolerance,qa_passed=True))
                if metric=='mean':
                    regional.append(dict(model=family,saved_auc=roc_auc_score(test.label,saved),mapped_auc=roc_auc_score(test.label,mapped),
                        saved_bce=log_loss(test.label,saved),mapped_bce=log_loss(test.label,mapped),
                        threshold_classification_changes=int(((mapped>=.5)!=(saved>=.5)).sum())))
    pd.DataFrame(rows).to_csv(MAP/'held_out_location_reproduction.csv',index=False)
    pd.DataFrame(regional).to_csv(MAP/'held_out_metric_reproduction.csv',index=False)
    paired=dict(valid_cells=n,vicreg_lower_sd_cells=lower_sd,vicreg_lower_sd_fraction=lower_sd/n,
        vicreg_lower_score_cells=lower_score,vicreg_lower_score_fraction=lower_score/n)
    pd.DataFrame([paired]).to_csv(MAP/'regional_paired_comparison.csv',index=False)
    write_json(MAP/'independent_mapping_QA.json',dict(passed=True,valid_pixels=n,
        aligned_rasters=8,all_test_locations_reproduced_within_tolerance=True,test_n=len(test),
        statistics_use_native_cells=True,selection_lock_unchanged=True,held_out_metrics=regional,
        regional_paired_comparison=paired))
    print(json.dumps({'passed':True,'pixels':n,'test':rows,'metrics':regional},indent=2))

if __name__=='__main__':main()
