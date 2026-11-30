"""Optional: rebuild compact review inputs from the original output directory."""
import csv
from contextlib import ExitStack
from pathlib import Path
from shutil import copyfile
import sys
import numpy as np
import rasterio
from rasterio.windows import Window
from reproduce import FAMILIES, write

def prepare(package, dest):
    dest.mkdir(parents=True, exist_ok=True)
    src = package / "source_data"
    with (src/"Figure_05_test_predictions.csv").open(newline="",encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==len({r["sample_id"] for r in rows})==5554
    assert all(r["outer_split"]=="test" for r in rows)
    xy = np.array([[float(r["x"]), float(r["y"])] for r in rows])
    ids = np.unique(np.floor(xy/2000),axis=0,return_inverse=True)[1].reshape(-1)
    cols = [m+"_"+t for m in FAMILIES for t in ("mean","sd")]
    write(dest/"test_sites.csv",[dict(label=r["label"],spatial_block_id=i,**{k:r[k] for k in cols}) for r,i in zip(rows,ids)])
    for name,short in [("Table_03_selected_model_performance","paper_test_metrics"),("Figure_05_paired_spatial_block_intervals","paper_paired_intervals"),("Figure_05_paired_class_decisions","paper_class_decisions"),("regional_summary","paper_regional_summary")]:
        copyfile(src/(name+".csv"),dest/(short+".csv"))
    with ExitStack() as stack:
        files = {m+"_"+k:stack.enter_context(rasterio.open(package/"maps_10m"/(m+"_"+k+".tif"))) for m in ("logistic","scratch","vicreg") for k in ("mean","sd")}
        ref = next(iter(files.values()))
        assert all((f.crs,f.shape,f.transform)==(ref.crs,ref.shape,ref.transform) for f in files.values())
        stats = []
        for y in range(0,ref.height,512):
            for x in range(0,ref.width,512):
                win = Window(x,y,min(512,ref.width-x),min(512,ref.height-y))
                block = {k:f.read(1,window=win,masked=True) for k,f in files.items()}
                valid = ~np.ma.getmaskarray(next(iter(block.values())))
                assert all(np.array_equal(~np.ma.getmaskarray(v),valid) for v in block.values())
                if valid.any():
                    v = {k:a.data[valid] for k,a in block.items()}
                    assert all(np.isfinite(a).all() for a in v.values())
                    stats.append(dict(count=int(valid.sum()),**{k:a.sum(dtype=np.float64) for k,a in v.items()},vicreg_lower_sd=int((v["vicreg_sd"]<v["scratch_sd"]).sum())))
        write(dest/"raster_window_totals.csv",stats)

if __name__=="__main__":
    prepare(Path(sys.argv[1]), Path(__file__).resolve().parent/"data")
