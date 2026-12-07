"""Render the ten original empirical tables from the versioned deposit's CSVs."""
import argparse
from pathlib import Path
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("deposit", type=Path)
parser.add_argument("--out", type=Path, default=Path("tables"))
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
evidence = args.deposit / "evidence"

def load(name):
    return pd.read_csv(evidence / (name + ".csv"))

def render(name, rows):
    layout = (Path(__file__).parent / "layouts" / (name + ".tex")).read_text()
    body = "\n".join(" & ".join(map(str, row)) + r" \\" for row in rows)
    (args.out / (name + ".tex")).write_text(layout.replace("{rows}", body))

groups = ["NASA_IMS", "PRONOSTIA", "UPB", "XJTU_SY"]
methods = ["F0R0", "F1R0", "F0R1", "F1R1", "HI", "EWMA-level", "CUSUM",
           "PCA-SPE", "Isolation-Forest", "Generic-leaky", "Linear-3", "Linear-4"]
core = ["F0R0", "F1R0", "F1R1", "Linear-4"]
pred = load("prediction_summary").set_index(["horizon", "degree", "model"])
models = ["Persistence","State","State-M","State-G","State-G-M","State-clock",
          "State-clock-M","State-clock-G","State-clock-G-M","State-clock-lags","State-clock-lags-M"]
render("prediction", [[m] + [f"{pred.loc[(10, k, m), metric]:.6f}" for k in (1, 2)
                              for metric in ("mse", "mae")] for m in models])
render("prediction_horizons", [[h,k] + [f"{pred.loc[(h,k,m),'mse']:.6f}" for m in models[1:5]]
                               for h in (3,10,30) for k in (1,2)])
dataset_pred = load("prediction_dataset_summary").query("horizon==10 and degree==2").pivot(
    index="dataset", columns="model", values="mse")
rows = []
for d in groups:
    loss = dataset_pred.loc[d]
    pairs = [("State-M","State"), ("State-G","State"), ("State-G-M","State-G")]
    rows.append([d.replace("_"," ")] + [f"{100*(1-loss[m]/loss[c]):.3f}" for m,c in pairs])
render("prediction_datasets", rows)

alarm = load("alarm_summary").set_index(["budget","window_fraction","method"]).sort_index()
ref = alarm.loc[(.05,.3)]
render("alarms", [[m, f"{100*r.coverage:.2f}", f"{100*r.monitoring_occupancy:.2f}",
                   f"{100*r.prewindow_occupancy:.2f}", f"{r.episode_count:.2f}", f"{r.normalized_lead:.3f}"]
                  for m,r in ref.loc[methods].iterrows()])
render("durations", [[m, f"{60*r.mean_episode_hours:.2f}", f"{60*r.max_episode_hours:.2f}",
                      f"{r.censored_episode_count:.3f}", f"{r.new_episodes_in_window:.3f}"]
                     for m,r in ref.loc[methods[:4]+["Linear-4","PCA-SPE"]].iterrows()])

def coverage_occupancy(row, digits):
    return f"{100*row.coverage:.{digits}f} / {100*row.monitoring_occupancy:.{digits}f}"

render("budgets", [[f"{100*b:g}"] + [coverage_occupancy(alarm.loc[(b,.3,m)],2) for m in core]
                   for b in sorted(alarm.index.unique("budget"))])
render("windows", [[f"{v:g}"] + [f"{100*alarm.loc[(.05,v,m),'coverage']:.1f} / {alarm.loc[(.05,v,m),'normalized_lead']:.3f}"
                                  for m in core] for v in (.2,.3,.4)])
by_dataset = load("alarm_dataset_summary").query("budget==.05 and window_fraction==.3").set_index(["dataset","method"])
render("dataset_alarms", [[d.replace("_"," ")] +
                          [f"{100*r.coverage:.1f} / {100*r.monitoring_occupancy:.2f}"
                           for r in [by_dataset.loc[(d,m)] for m in core]] for d in groups])
paths = load("alarm_path_metrics").query("budget==.05 and window_fraction==.3")
rows = []
for d in groups:
    for m in core[:3]:
        g = paths[(paths.dataset==d) & (paths.method==m)]
        first, window = g.first_decision_record_end_lead_hours.dropna(), g.window_entry_record_end_lead_hours.dropna()
        rows.append([d.replace("_"," "),m,len(g),f"{len(first)} / {len(window)}",f"{first.median():.3f}",f"{window.median():.3f}"])
render("raw_leads", rows)
cohort = load("alarm_eligibility").query("prefix == 'primary_inherited'")
origins = load("prediction_eligibility").query("horizon==10 and origins>0")
rows = []
for d in ["NASA_IMS","PRONOSTIA","XJTU_SY","UPB"]:
    g = cohort[cohort.dataset==d]
    assert g.run_id.is_unique
    eligible = g[g.eligible]
    p = origins[origins.dataset==d]
    rows.append([{"NASA_IMS":"NASA IMS","XJTU_SY":"XJTU-SY"}.get(d,d),
                 len(g),g.snapshots.sum(),len(eligible),eligible.acquisition_group.nunique(),len(p),p.origins.sum()])
render("cohort", rows)
