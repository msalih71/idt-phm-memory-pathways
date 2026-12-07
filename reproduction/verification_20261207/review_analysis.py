"""IEEE Access resubmission diagnostics on the versioned public feature deposit."""
import argparse
import itertools
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("deposit", type=Path)
parser.add_argument("--out", type=Path, default=Path("results"))
args = parser.parse_args()
root = args.deposit.resolve() / "historical/IDT_PHM_Research_20261013"
out = args.out.resolve()
out.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(root / "memory_mechanism/code"), str(root / "decision_audit/code")]
from mechanism_audit import BASE, aggregate_loss, errors_by_path, feature_history, fit_grid, frontend, targets
from decision_audit import all_scores, candidate_alarms, confirmed_alarms, decision_metrics, quantities, select, sha

source = root / "cross_dataset"
decision = root / "decision_audit/results"
manifest = pd.read_csv(source / "input_manifest.csv")
settings = json.loads((source / "protocol.json").read_text())
original = {**settings, **settings["prefixes"]["primary_inherited"]}
short = {**settings, **settings["prefixes"]["short_prefix_sensitivity"]}
ap = json.loads((root / "decision_audit/protocol.json").read_text())
alphas = json.loads((root / "memory_mechanism/protocol.json").read_text())["ridge_alphas"]
methods = ["F0R0", "F1R0", "PCA-SPE"]
pairs = ["State", "State-M", "State-G", "State-G-M", "State-AR3", "State-AR3-M", "State-MEWMA", "State-MEWMA-M"]


def write(frame, filename):
    pd.DataFrame(frame).to_csv(out / filename, index=False)


def records():
    for row in manifest.to_dict("records"):
        path = source / row["cache_file"]
        assert sha(path) == row["cache_sha256"]
        data = pd.read_csv(path)
        assert len(data) == row["snapshots"]
        yield row, data


def forecast_history(data, cfg, stored, metadata):
    time = data.time_hours.to_numpy()
    b = cfg["baseline_snapshots"]
    hold = 3 * np.median(np.diff(time[:b]))
    x, level = feature_history(data, cfg)
    _, check, scale = frontend(data, cfg)
    np.testing.assert_array_equal(level, check)
    raw = np.clip((data[settings["features"]].to_numpy() - scale["median"]) / scale["scale"], 0, 50).mean(axis=1)
    # Use the same bounded transform and the frozen smoothed reference to isolate target smoothing.
    ref = max(scale["reference"], .001)
    raw = raw / (raw + ref)
    for lag in (1, 2, 3):
        x[f"AR{lag}"] = x.level.shift(lag)
    for span in (5, 15, 50, 100, 300):
        x[f"EW{span}"] = x.level.ewm(span=span, adjust=False).mean()
    rows = targets(data, x, level, 10, b=b)
    if len(rows):
        idx = rows.origin.to_numpy(int)
        rows["bounded_pre_ewma_increment"] = raw[idx + 10] - raw[idx]
        for key, value in metadata.items():
            rows[key] = value
        if stored is not None:
            np.testing.assert_array_equal(idx, stored.origin)
            np.testing.assert_allclose(rows.target, stored.target, rtol=1e-10, atol=1e-12)
    elif stored is not None:
        assert stored.empty
    clock = []
    last_end = b + 30
    for i in range(b + 30, len(time) - 1):
        if i < last_end:
            continue
        j = int(np.searchsorted(time, time[i] + 1))
        options = [k for k in (j - 1, j) if i < k < len(time)]
        if not options:
            continue
        k = min(options, key=lambda q: abs(time[q] - time[i] - 1))
        if abs(time[k] - time[i] - 1) > 1 / 6 + 1e-10 or np.any(np.diff(time[i-30:k+1]) > hold):
            continue
        clock.append(dict(origin=i, target=level[k]-level[i], bounded_pre_ewma_increment=raw[k]-raw[i],
                          horizon_hours=time[k]-time[i], **metadata, **x.iloc[i].to_dict()))
        last_end = k
    return rows, pd.DataFrame(clock)


def fit_comparisons(data, setting, targets_to_run, output, use_short=False):
    lag = ["AR1", "AR2", "AR3"]
    ew = ["EW5", "EW15", "EW50", "EW100", "EW300"]
    columns = dict(zip(pairs, (BASE, BASE+["M"], BASE+["G"], BASE+["G","M"],
                                BASE+lag, BASE+lag+["M"], BASE+ew, BASE+ew+["M"])))
    for name in targets_to_run:
        frame = data.copy()
        frame["target"] = frame[name]
        for held in sorted(frame.dataset.unique()):
            train, test = frame[frame.dataset != held], frame[frame.dataset == held]
            for model, cols in {"persistence": [], **columns}.items():
                if cols:
                    losses = {a: [] for a in alphas}
                    for valid in sorted(train.dataset.unique()):
                        tr, va = train[train.dataset != valid], train[train.dataset == valid]
                        for a, yhat in fit_grid(tr, va, cols, 2, alphas).items():
                            losses[a].append(aggregate_loss(errors_by_path(va, yhat)).mse)
                    alpha = min(alphas, key=lambda a: (np.mean(losses[a]), -a))
                    pred = fit_grid(train, test, cols, 2, [alpha])[alpha]
                else:
                    alpha, pred = np.nan, np.zeros(len(test))
                subsets = [("all", np.ones(len(test), bool))]
                if use_short and held == "XJTU_SY":
                    subsets += [("original", test.original.to_numpy(bool)), ("new", ~test.original.to_numpy(bool))]
                for cohort, mask in subsets:
                    if np.any(mask):
                        rows = errors_by_path(test.loc[mask], pred[mask])
                        rows = rows.assign(scenario=setting, target_type=name, cohort=cohort, model=model, alpha=alpha)
                        output.extend(rows.to_dict("records"))
        print("Prediction", setting, name, flush=True)


def intervals(time, b, hold):
    start = time[b]
    end = start
    output = []
    for left, right in zip(time[b:-1], time[b+1:]):
        if left > end + 1e-10:
            output.append((start, end))
            start = left
        end = min(right, left + hold)
    return output + [(start, end), *([(time[-1], time[-1])] if time[-1] > end + 1e-10 else [])]


def rigid_shift(episodes, segments, boundary, u):
    """Uniform common translations preserving episode spans and their spacing."""
    if not episodes:
        return np.zeros(len(u), bool), 0.
    a, z = episodes[0]["start_hours"], episodes[-1]["end_hours"]
    allowed = [(segments[0][0]-a, segments[-1][1]-z)]
    for episode in episodes:
        a, z = episode["start_hours"], episode["end_hours"]
        choices = [(s-a, e-z) for s, e in segments if e-s >= z-a-1e-10]
        allowed = [(max(l, cl), min(r, cr)) for l, r in allowed for cl, cr in choices
                   if min(r, cr) > max(l, cl) + 1e-10]
    widths = np.array([r-l for l, r in allowed])
    measure = float(widths.sum())
    if measure:
        cum = np.cumsum(widths)
        pos = u * measure
        idx = np.searchsorted(cum, pos, side="right")
        shift = np.array([a for a, _ in allowed])[idx] + pos - (cum-widths)[idx]
    else:
        shift = np.zeros(len(u))
    coverage = np.zeros(len(u), bool)
    for episode in episodes:
        if episode["observed_duration_hours"] > 1e-10:
            coverage |= episode["end_hours"] + shift > boundary + 1e-10
    return coverage, measure


def plot_alarm_case(case):
    fig, axes = plt.subplots(2,1,sharex=True,figsize=(5.6,3.45), constrained_layout=True)
    case_summary = []
    for ax, (method,t,scores,th,boundary,ep) in zip(axes,case):
        ax.plot(t[150:],scores[150:], color="#125889", lw=1.1, label="Score")
        ax.axhline(th, color="#aa4120", ls="--", label=f"Threshold {th:.3f}")
        ax.axvspan(boundary,t[-1],color="#dfae51",alpha=.22,label="End window")
        for n,e in enumerate(ep):
            start = e["start_index"]
            ax.scatter(t[start], scores[start], s=20, c="#821b47", zorder=4, label="Confirmation" if n==0 else None)
        ax.set(ylabel=f"{method} score", xlim=(t[150]-.025*(t[-1]-t[150]), t[-1]+.015*(t[-1]-t[150])))
        ax.legend(loc="lower left", bbox_to_anchor=(0,1.015), borderaxespad=0, frameon=False,
                  fontsize=8, ncol=4, handlelength=1.3, columnspacing=.9)
        case_summary.append(dict(method=method,threshold=th,window_start_hours=boundary,
                                 episode_starts_hours=";".join(f'{e["start_hours"]:.6f}' for e in ep),
                                 episode_ends_hours=";".join(f'{e["end_hours"]:.6f}' for e in ep),
                                 positive_overlap=any(e["end_hours"]>boundary and e["observed_duration_hours"]>0 for e in ep)))
    axes[-1].set_xlabel("Elapsed time from record start (h)")
    fig.savefig(out / "xjtu_case.pdf")
    plt.close(fig)
    write(case_summary, "xjtu_case.csv")


def alarm_review():
    summaries = pd.read_csv(decision / "equal_dataset_summary.csv")
    subset = summaries[(summaries.window_fraction == .3) & summaries.method.isin(methods)]
    write(subset, "alarm_policy_grid.csv")
    matches = []
    for a, b in itertools.product(subset[subset.method == "F1R0"].to_dict("records"),
                                  subset[subset.method == "PCA-SPE"].to_dict("records")):
        if abs(a["monitoring_occupancy"]-b["monitoring_occupancy"]) <= ap["occupancy_tolerance_absolute"] + 1e-12:
            matches.append({**{"feedback_"+k:v for k,v in a.items()}, **{"pca_"+k:v for k,v in b.items()}})
    write(matches, "overlapping_alarm_policies.csv")
    selected = pd.read_csv(decision / "selected_thresholds.csv").query("budget == .05 and method in @methods")
    historical = pd.read_csv(decision / "decision_metrics.csv").query("budget == .05 and window_fraction == .3 and method in @methods")
    rng = np.random.default_rng(55092)
    group_draws = {(d,g): rng.random(20000) for d,g in sorted(set(zip(manifest.dataset, manifest.acquisition_group)))}
    null = []
    observed = []
    case = []
    nasa = []
    short_grid = []
    short_scores = []
    cohort = []
    forecasts = {"reference": [], "clock_1h": [], "short": []}
    stored = pd.read_csv(root / "memory_mechanism/results/predictive_origins_h10.csv")
    stored_groups = dict(tuple(stored.groupby(["dataset","run_id"])))
    xj_conditions = {1:(2100,12), 2:(2250,11), 3:(2400,10)}
    for row, data in records():
        t = data.time_hours.to_numpy()
        m = {k: row[k] for k in ["dataset","acquisition_group","run_id"]}
        d,g,r = m.values()
        orig_pred = stored_groups.get((d,r), stored.iloc[:0])
        if len(t) > 150:
            ref, clock = forecast_history(data, original, orig_pred, m)
            forecasts["reference"].append(ref)
            forecasts["clock_1h"].append(clock)
        short_origins = 0
        if len(t) > 35:
            if d == "XJTU_SY":
                sq, _ = forecast_history(data, short, None, m)
                short_origins = len(sq)
                forecasts["short"].append(sq.assign(original=len(orig_pred)>0))
            # Refit short-prefix thresholds on the three other campaigns for each fold.
            b0 = 35
            hold0 = 3*np.median(np.diff(t[:b0]))
            sc = all_scores(data, short)
            short_scores.append((m, sc, t, hold0))
            for method in methods:
                grid = np.r_[np.linspace(0,1,201), np.inf]
                decisions = candidate_alarms(sc[method].to_numpy(), grid, t, b0, hold0, 3)
                short_grid.append(quantities(decisions, t, b0, hold0, .3).assign(**m, method=method, threshold=grid))
        if d == "XJTU_SY":
            rpm, load = xj_conditions[int(r[len("condition")])]
            cohort.append(dict(**m, snapshots=len(t), duration_hours=t[-1]-t[0], rpm=rpm, load_kN=load,
                               original_alarm=len(t)>150, original_prediction_origins=len(orig_pred),
                               short_alarm=len(t)>35, short_prediction_origins=short_origins))
        if len(t) <= 150:
            continue
        scores = pd.read_csv(decision / "scores" / f"{d}__{r}.csv")
        np.testing.assert_allclose(t, scores.time_hours, atol=1e-12)
        hold = 3*np.median(np.diff(t[:150]))
        boundary = t[-1]-.30*(t[-1]-t[150])
        segments = intervals(t, 150, hold)
        for method in methods:
            th = selected[(selected.held_dataset==d)&(selected.method==method)].threshold.item()
            a = confirmed_alarms(scores[method].to_numpy(), t, th, 3, 150, hold)
            q, ep = decision_metrics(a,t,150,hold,.3)
            old = historical[(historical.dataset==d)&(historical.run_id==r)&(historical.method==method)].iloc[0]
            for key in ("coverage","monitoring_occupancy","episode_count"):
                assert np.isclose(q[key], old[key]), (m, method, key)
            draw, support = rigid_shift(ep,segments,boundary,group_draws[(d,g)])
            null.append(draw)
            observed.append(dict(**m, method=method, threshold=th, episodes=len(ep), observed_coverage=q["coverage"],
                                 admissible_shift_hours=support, null_coverage=draw.mean()))
            if d=="XJTU_SY" and r=="condition2_val_1" and method!="PCA-SPE":
                case.append((method,t,scores[method].to_numpy(),th,boundary,ep))
            if d=="NASA_IMS" and g=="set3":
                for n in (4448,6324):
                    qt,_=decision_metrics(a[:n],t[:n],150,hold,.3)
                    nasa.append(dict(**m, method=method, records=n, end_elapsed_hours=t[n-1], **qt))
    write(cohort, "xjtu_cohort.csv")
    write(nasa, "ims_endpoint_sensitivity.csv")
    write(observed, "alarm_shift_paths.csv")
    ob = pd.DataFrame(observed)
    simulated = np.vstack(null)
    shift_results = []
    for method, rows in ob.groupby("method"):
        ds = rows.groupby("dataset").acquisition_group.transform("nunique")
        paths = rows.groupby(["dataset","acquisition_group"]).run_id.transform("nunique")
        w = 1 / (rows.dataset.nunique()*ds*paths)
        sim = w.to_numpy() @ simulated[rows.index]
        value = w @ rows.observed_coverage
        shift_results.append(dict(method=method, coverage=value, null_mean=sim.mean(),
                                  null_p025=np.quantile(sim,.025), null_p975=np.quantile(sim,.975),
                                  fraction_null_ge_observed=np.mean(sim>=value-1e-12),
                                  nonempty_fixed_paths=int(((rows.episodes>0)&(rows.admissible_shift_hours==0)).sum())))
    write(shift_results, "alarm_shift_summary.csv")

    plot_alarm_case(case)

    grid = pd.concat(short_grid, ignore_index=True)
    qshort = []
    for held in sorted(grid.dataset.unique()):
        for method in methods:
            th = select(grid[(grid.dataset!=held)&(grid.method==method)],.05)["threshold"]
            for mm,sc,t,hold in short_scores:
                if mm["dataset"]!=held:
                    continue
                a=confirmed_alarms(sc[method].to_numpy(),t,th,3,35,hold)
                q,_=decision_metrics(a,t,35,hold,.3)
                qshort.append(dict(**mm, method=method, threshold=th, original=len(t)>150, **q))
    qs = pd.DataFrame(qshort)
    write(qs,"short_prefix_alarm_paths.csv")
    summ = qs[qs.dataset=="XJTU_SY"].groupby(["original","method"]).agg(
        paths=("coverage","size"), covered=("coverage","sum"), coverage=("coverage","mean"),
        occupancy=("monitoring_occupancy","mean"), episodes=("episode_count","mean")).reset_index()
    write(summ,"short_prefix_alarm_xjtu.csv")
    print("Alarm comparisons and case reproduced", flush=True)
    return forecasts


def run():
    f = alarm_review()
    rows = []
    scopes = []
    for setting, frames in f.items():
        frames = [x for x in frames if not x.empty]
        data = pd.concat(frames,ignore_index=True)
        subset = data.groupby("dataset").agg(origins=("origin","size"),paths=("run_id","nunique"),
                      median_hours=("horizon_hours","median"),min_hours=("horizon_hours","min"),
                      max_hours=("horizon_hours","max")).reset_index()
        scopes.extend(subset.assign(scenario=setting).to_dict("records"))
        if setting == "short":
            # Construct matching short-prefix training forecasts in all other campaigns.
            extra = []
            for r,data0 in records():
                if r["dataset"]=="XJTU_SY" or len(data0)<=35:
                    continue
                meta = {k:r[k] for k in ["dataset","acquisition_group","run_id"]}
                d0,_ = forecast_history(data0,short,None,meta)
                if len(d0):
                    extra.append(d0.assign(original=True))
            data = pd.concat([data,*extra],ignore_index=True)
        fit_comparisons(data,setting,["target","bounded_pre_ewma_increment"] if setting=="reference" else ["target"],
                        rows,use_short=(setting=="short"))
    write(scopes,"prediction_origin_elapsed.csv")
    p = pd.DataFrame(rows)
    write(p,"prediction_path_metrics.csv")
    grouping = ["scenario","target_type","cohort","model"]
    datasets = p.groupby(grouping+["dataset","acquisition_group"])[["mse","mae"]].mean().groupby(grouping+["dataset"]).mean().reset_index()
    write(datasets,"prediction_dataset_metrics.csv")
    write(datasets.groupby(grouping)[["mse","mae"]].mean().reset_index(),"prediction_summary.csv")


if __name__ == "__main__":
    run()
