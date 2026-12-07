"""Fit the pre-EWMA composite-increment target, preserving the archived origins."""
import numpy as np
import pandas as pd
from review_analysis import fit_comparisons, frontend, original, records, root, settings, write

def main():
    archived = pd.read_csv(root / "memory_mechanism/results/predictive_origins_h10.csv")
    fits = []
    for meta, data in records():
        old = archived[(archived.dataset==meta["dataset"])&(archived.run_id==meta["run_id"])].copy()
        if old.empty:
            continue
        _, level, scale = frontend(data, original)
        np.testing.assert_allclose(old.target, level[old.origin+10]-level[old.origin], rtol=1e-10,atol=1e-12)
        q = np.clip((data[settings["features"]].to_numpy()-scale["median"])/scale["scale"],0,50).mean(axis=1)
        old["composite_increment"] = q[old.origin+10]-q[old.origin]
        for lag in (1,2,3):
            old[f"AR{lag}"] = level[old.origin-lag]
        for span in (5,15,50,100,300):
            old[f"EW{span}"] = pd.Series(level).ewm(span=span,adjust=False).mean().iloc[old.origin].to_numpy()
        fits.append(old)
    fits = pd.concat(fits,ignore_index=True)
    assert len(fits)==len(archived)==7323
    rows = []
    fit_comparisons(fits,"reference",["composite_increment"],rows)
    result = pd.DataFrame(rows)
    write(result,"composite_prediction_paths.csv")
    datasets = result.groupby(["model","dataset","acquisition_group"])[["mse","mae"]].mean().groupby(["model","dataset"]).mean().reset_index()
    write(datasets,"composite_prediction_datasets.csv")
    write(datasets.groupby("model")[["mse","mae"]].mean().reset_index(),"composite_prediction_summary.csv")

if __name__=="__main__":
    main()
