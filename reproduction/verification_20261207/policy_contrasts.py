"""Replay published thresholds, compare campaign occupancy and pair the translation draws.

Usage: python policy_contrasts.py DEPOSIT --out results
The shared review_analysis module reads these same command-line arguments.
"""
import itertools
import numpy as np
import pandas as pd
from review_analysis import confirmed_alarms, decision_metrics, decision, intervals, manifest, out, rigid_shift, source

def compare_occupancy():
    frame = pd.read_csv(decision / "dataset_summary.csv").query("window_fraction == .3")
    grid = frame.pivot(index=["method","budget"], columns="dataset", values="monitoring_occupancy")
    feedback, pca = grid.loc["F1R0"], grid.loc["PCA-SPE"]
    # Preserve every frozen operating point, including unmatched pairs.
    metrics = ["dataset", "budget", "coverage", "monitoring_occupancy", "episode_count"]
    f_rows = frame.loc[frame.method.eq("F1R0"), metrics]
    p_rows = frame.loc[frame.method.eq("PCA-SPE"), metrics]
    details = f_rows.merge(p_rows, on="dataset", suffixes=("_feedback", "_pca"))
    details["occupancy_gap_pp"] = 100*(details.monitoring_occupancy_pca - details.monitoring_occupancy_feedback)
    details["within_one_point"] = details.occupancy_gap_pp.abs() <= 1+1e-10
    details.sort_values(["dataset", "budget_feedback", "budget_pca"]).to_csv(
        out/"within_campaign_policies.csv", index=False)
    rows = []
    for f,p in itertools.product(feedback.index,pca.index):
        delta = 100*(pca.loc[p]-feedback.loc[f])
        rows.append(dict(feedback_ceiling=f,pca_ceiling=p,**delta.to_dict(),
                         mean_difference_pp=delta.mean(),
                         mean_within_one_point=abs(delta.mean()) <= 1+1e-10,
                         all_campaigns_within_one_point=delta.abs().max() <= 1+1e-10))
    pd.DataFrame(rows).to_csv(out/"campaign_occupancy_contrasts.csv",index=False)

def replay_thresholds():
    data = pd.read_csv(decision / "scores/XJTU_SY__condition2_val_1.csv")
    thresholds = pd.read_csv(decision/"selected_thresholds.csv").query(
        "held_dataset == 'XJTU_SY' and budget == .05 and method in ['F0R0','F1R0']")
    time = data.time_hours.to_numpy()
    hold = 3*np.median(np.diff(time[:150]))
    rows = []
    for method in ("F0R0","F1R0"):
        for threshold in sorted(thresholds.threshold.unique()):
            alarm = confirmed_alarms(data[method].to_numpy(),time,threshold,3,150,hold)
            metrics, episodes = decision_metrics(alarm,time,150,hold,.3)
            rows.append(dict(method=method,threshold=threshold,coverage=metrics["coverage"],
                             episodes=len(episodes),occupancy=metrics["monitoring_occupancy"],
                             confirmations_h=";".join(f'{e["start_hours"]:.6f}' for e in episodes)))
    pd.DataFrame(rows).to_csv(out/"xjtu_threshold_replay.csv",index=False)

def paired_translations():
    episodes = pd.read_csv(decision/"episodes.csv").query("budget == .05")
    metrics = pd.read_csv(decision/"decision_metrics.csv").query("budget == .05 and window_fraction == .3")
    rng = np.random.default_rng(55092)
    draws = {key:rng.random(20000) for key in sorted(set(zip(manifest.dataset,manifest.acquisition_group)))}
    differences = {}
    for path in manifest.itertuples():
        if path.snapshots<=150:
            continue
        t = pd.read_csv(source/path.cache_file,usecols=["time_hours"]).time_hours.to_numpy()
        hold = 3*np.median(np.diff(t[:150]))
        segments = intervals(t,150,hold)
        boundary = t[-1]-.3*(t[-1]-t[150])
        key = (path.dataset,path.acquisition_group)
        group = episodes[(episodes.dataset==path.dataset)&(episodes.run_id==path.run_id)]
        coverage = metrics[(metrics.dataset==path.dataset)&(metrics.run_id==path.run_id)].set_index("method").coverage
        samples = {}
        for method in ("F0R0","F1R0"):
            selected = group[group.method==method].sort_values("start_index").to_dict("records")
            simulated,_ = rigid_shift(selected,segments,boundary,draws[key])
            samples[method] = np.r_[coverage[method],simulated.astype(float)]
        differences.setdefault(path.dataset,{}).setdefault(path.acquisition_group,[]).append(samples["F1R0"]-samples["F0R0"])
    # Path means within acquisitions, acquisition means within campaigns, then equal campaign means.
    campaign_means = []
    for groups in differences.values():
        campaign_means.append(np.mean([np.mean(paths,axis=0) for paths in groups.values()],axis=0))
    d = 100*np.mean(campaign_means,axis=0)
    q025,q975 = np.quantile(d[1:],[.025,.975])
    pd.DataFrame([dict(observed_pp=d[0],reference_mean_pp=d[1:].mean(),p025_pp=q025,
                       p975_pp=q975,draws=len(d)-1,seed=55092)]).to_csv(out/"paired_translation.csv",index=False)

if __name__ == "__main__":
    compare_occupancy()
    replay_thresholds()
    paired_translations()
