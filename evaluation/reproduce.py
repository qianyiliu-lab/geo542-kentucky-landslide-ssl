"""Reproduce GEO 542 held-out results and region-wide summaries from fixed outputs."""
import csv
from pathlib import Path
import sys
import numpy as np

DATA = Path(__file__).resolve().parent / "data"
FAMILIES = ("logistic_regression", "scratch", "masked_reconstruction",
            "contrastive_learning", "vicreg", "simsiam")
METRICS = ("roc_auc", "bce", "balanced_accuracy", "f1", "landslide_recall",
           "specificity", "prediction_stability")

def read(name):
    with (DATA / name).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def col(rows, key, dtype=float):
    return np.array([row[key] for row in rows], dtype=dtype)

def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def run(out):
    out.mkdir(parents=True, exist_ok=True)
    data = read("test_sites.csv")
    y = col(data, "label", int)
    block = col(data, "spatial_block_id", int)
    np.testing.assert_array_equal(np.bincount(y), [2777, 2777])
    np.testing.assert_array_equal(np.unique(block), np.arange(1375))
    p = {m: col(data, m + "_mean") for m in FAMILIES}
    s = {m: col(data, m + "_sd") for m in FAMILIES}
    rng = np.random.default_rng(20261025)
    # The first draw is the observed test set; later draws resample entire 2 km blocks.
    weights = [np.ones(len(y))]
    for _ in range(1000):
        weights.append(np.bincount(rng.integers(1375, size=1375), minlength=1375)[block])
    fixed, reps = [], {}
    for m in FAMILIES:
        prob, sd = p[m], s[m]
        assert np.all((0 <= prob) & (prob <= 1)) and np.all((0 <= sd) & (sd <= .500001))
        pred = prob >= .5
        tp, fn = ((pred==k) & (y==1) for k in (1, 0))
        tn, fp = ((pred==k) & (y==0) for k in (0, 1))
        # Count weighted, correctly ordered positive/negative pairs, assigning half credit to ties.
        bins = np.unique(prob, return_inverse=True)[1]
        measures = []
        for w in weights:
            pos = np.bincount(bins, weights=w*y)
            neg = np.bincount(bins, weights=w*(1-y))
            auc = np.sum(pos*(np.cumsum(neg)-neg/2))/(pos.sum()*neg.sum())
            measures.append([auc, 1 - np.average(sd, weights=w), w[tp].sum()/pos.sum(), w[tn].sum()/neg.sum()])
        measures = np.asarray(measures)
        auc, stab, rec, spec = measures[0]
        safe = np.clip(prob, 1e-15, 1-1e-15)
        bce = -(np.log(safe[y==1]).sum() + np.log1p(-safe[y==0]).sum()) / len(y)
        vals = (auc, bce, (rec+spec)/2, 2*tp.sum()/(2*tp.sum()+fn.sum()+fp.sum()), rec, spec, stab)
        fixed.append(dict(model_family=m, **dict(zip(METRICS, vals))))
        reps[m] = measures
    write(out/"test_metrics.csv", fixed)
    expected = {r["model_family"]: r for r in read("paper_test_metrics.csv")}
    for row in fixed:
        ref = expected[row["model_family"]]
        np.testing.assert_allclose([row[k] for k in METRICS], [float(ref[k]) for k in METRICS], atol=2e-6, rtol=0)
    comparisons = []
    for r in read("paper_paired_intervals.csv"):
        a,b = r["model_a"],r["model_b"]
        delta = reps[a]-reps[b]
        for j,metric in enumerate(("auc","stability")):
            if not r[metric+"_lower95"]:
                continue
            lo,hi = np.percentile(delta[1:,j], [2.5,97.5])
            observed = [delta[0,j],lo,hi]
            ref = [float(r[metric+"_"+k]) for k in ("difference","lower95","upper95")]
            np.testing.assert_allclose(observed, ref, atol=2e-6,rtol=0)
            comparisons.append(dict(model=a,reference=b,metric=metric,difference=observed[0],lower95=lo,upper95=hi))
    write(out/"paired_intervals.csv",comparisons)
    decisions = []
    for r in read("paper_class_decisions.csv"):
        m = r["model"]
        label = int(r["metric"]=="Landslide recall")
        keep = y==label
        old = (p["scratch"][keep]>=.5)==label
        new = (p[m][keep]>=.5)==label
        corrected, introduced = int((~old & new).sum()), int((old & ~new).sum())
        assert (corrected,introduced)==(int(r["corrected"]),int(r["new_errors"]))
        j = 2 if label else 3
        d = 100*(reps[m][:,j]-reps["scratch"][:,j])
        lo,hi = np.percentile(d[1:], [2.5,97.5])
        np.testing.assert_allclose([d[0],lo,hi],[float(r[k]) for k in ("difference_pp","lower95_pp","upper95_pp")],atol=2e-6,rtol=0)
        decisions.append(dict(model=m,label=label,corrected=corrected,new_errors=introduced,net=corrected-introduced,difference_pp=d[0],lower95_pp=lo,upper95_pp=hi))
    write(out/"class_decisions.csv",decisions)
    reg = read("raster_window_totals.csv")
    n = int(col(reg,"count",int).sum())
    assert n == 62292870
    summaries = []
    for m in ("logistic","scratch","vicreg"):
        score, sd = [col(reg,m+"_"+k).sum()/n for k in ("mean","sd")]
        summaries.append(dict(model=m,mean_score=score,mean_stability=1-sd,valid_cells=n))
        expected_map = {r["variable"]:float(r["mean"]) for r in read("paper_regional_summary.csv")}
        np.testing.assert_allclose([score,sd],[expected_map[m+"_mean"],expected_map[m+"_sd"]],rtol=0,atol=1e-7)
    write(out/"regional_means.csv",summaries)
    lower = int(col(reg,"vicreg_lower_sd",int).sum())
    assert lower == 57781926
    print(f"PASS: 42 metrics; paired block intervals; class decisions; regional summaries.\nVICReg more stable: {lower}/{n} ({100*lower/n:.1f}%).\nResults: {out}")

if __name__ == "__main__":
    run(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/"results")
