"""Figure and table builders for the paper. Every function takes DataFrames the notebooks already produce and saves PDF+PNG under results/figures."""
from __future__ import annotations
import numpy as np, pandas as pd, matplotlib.pyplot as plt, pathlib

def _save(fig, out, name):
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True); fig.savefig(out / f"{name}.pdf", bbox_inches="tight"); fig.savefig(out / f"{name}.png", bbox_inches="tight", dpi=200); return fig

def fig_battery_audit(audit_df, out, name="fig_battery_audit"):
    fig, ax = plt.subplots(1, 2, figsize=(8, 3)); ax[0].bar(audit_df.battery, audit_df.rel_residual, color="#2980b9"); ax[0].set_ylabel("relative residual of candidate column"); ax[0].tick_params(axis="x", rotation=30)
    ax[1].bar(audit_df.battery, audit_df.predicted_power, color="#c0392b"); ax[1].set_ylabel("predicted detection power (deviance test)"); ax[1].set_ylim(0, 1.05); ax[1].tick_params(axis="x", rotation=30)
    ax[0].set_title("A: visibility of the omitted mechanism"); ax[1].set_title("B: detectability"); fig.tight_layout(); return _save(fig, out, name)

def fig_prediction(tabs, out, name="fig_prediction", predictors=("IID score", "mean diagnostic score (unfitted)", "multi-shift ridge (fitted, LOCO)", "CAPID selected")):
    """tabs: {(model, family): predictive_table DataFrame (index=predictor; cols rmse, rmse_lo, rmse_hi)}."""
    fams = sorted({f for _, f in tabs}); models = sorted({m for m, _ in tabs}); fig, ax = plt.subplots(1, len(fams), figsize=(5.2 * len(fams), 3.2), sharey=True); ax = np.atleast_1d(ax)
    w = .8 / len(predictors)
    for a, f in zip(ax, fams):
        for j, p in enumerate(predictors):
            v = np.array([tabs[(m, f)].loc[p, "rmse"] if (m, f) in tabs else np.nan for m in models]); lo = np.array([tabs[(m, f)].loc[p, "rmse_lo"] if (m, f) in tabs else np.nan for m in models]); hi = np.array([tabs[(m, f)].loc[p, "rmse_hi"] if (m, f) in tabs else np.nan for m in models])
            a.bar(np.arange(len(models)) + j * w, v, w, yerr=[v - lo, hi - v], label=p, capsize=1.5)
        a.set_xticks(np.arange(len(models)) + .4 - w / 2); a.set_xticklabels([m.split("/")[-1] for m in models], rotation=25, ha="right", fontsize=7); a.set_title(f"{f} shifts"); a.set_ylabel("RMSE (held-out success)")
    ax[0].legend(fontsize=6); fig.tight_layout(); return _save(fig, out, name)

def fig_detector(stat, names, groups, thr, out, name="fig_detector"):
    """stat: per-agent statistic; names: condition per agent; groups: {condition: 'position'|'natural'|'control'}. Strip plot on a log-ish axis."""
    order = sorted(set(names), key=lambda c: (groups.get(c, "z"), c)); col = {"position": "#c0392b", "natural": "#2980b9", "control": "#7f8c8d"}
    fig, ax = plt.subplots(figsize=(8, 3.2)); rng = np.random.default_rng(0)
    for i, c in enumerate(order):
        v = stat[np.asarray(names) == c]; ax.scatter(i + .12 * rng.standard_normal(len(v)), np.maximum(v, .1), s=10, color=col.get(groups.get(c), "k"))
    ax.set_yscale("log"); ax.axhline(thr, c="k", ls="--", lw=.8); ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=70, ha="right", fontsize=6); ax.set_ylabel("deviance(K=3) - deviance(K=4)")
    for k, c in col.items(): ax.scatter([], [], color=c, label=k)
    ax.legend(fontsize=7); fig.tight_layout(); return _save(fig, out, name)

def fig_quantification(df, out, name="fig_quantification"):
    """df columns: model, mae_without_P, mae_with_P."""
    fig, ax = plt.subplots(figsize=(4, 3)); x = np.arange(len(df)); ax.bar(x - .2, df.mae_without_P, .4, label="I0-I7 only"); ax.bar(x + .2, df.mae_with_P, .4, label="+ position intervention")
    ax.set_xticks(x); ax.set_xticklabels(df.model, rotation=20, ha="right", fontsize=7); ax.set_ylabel("MAE of w_pos vs behavioural proxy"); ax.legend(fontsize=7); fig.tight_layout(); return _save(fig, out, name)

def fig_certificates(cert_df, rc_df, out, name="fig_certificates"):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for m, g in cert_df[cert_df.region == "any"].groupby("method"): ax[0].plot(g.budget, g.coverage, "o-", ms=3, label=m)
    ax[0].axhline(.95, c="k", ls=":", lw=.8); ax[0].set_xscale("log"); ax[0].set_xlabel("evaluation cost"); ax[0].set_ylabel("region contains truth"); ax[0].set_ylim(.5, 1.02); ax[0].legend(fontsize=6); ax[0].set_title("A: anytime-valid coverage")
    for m, g in rc_df.groupby("method"): ax[1].plot(g.coverage, g.risk, "o-", ms=3, label=m)
    ax[1].set_xlabel("fraction certified"); ax[1].set_ylabel("false-certification risk"); ax[1].set_title("B: risk-coverage (boundary truths)"); ax[1].legend(fontsize=6); fig.tight_layout(); return _save(fig, out, name)

def to_latex(df, path, caption, label, fmt="%.3f"):
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True); s = df.to_latex(float_format=lambda x: fmt % x, escape=True, caption=caption, label=label, bold_rows=False)
    open(path, "w").write(s); return s

def cert_table(trials, budgets, indiff=(0.4, 0.6), methods=("IID-only", "random", "EIG", "targeted"), pick=(120, 240, 480, 960)):
    """Certificate statistics per method/budget/region from controlled-simulation trials (sim.run_chunk output)."""
    from .sim import aggregate
    AG = aggregate(trials, budgets); WT = np.array([t["w_true"] for t in trials]); wm = WT[:, 0]; oz = (wm < indiff[0]) | (wm > indiff[1]); tr = np.where(wm >= .5, 1, -1); rows = []
    for m in methods:
        for b in pick:
            if b not in budgets: continue
            j = budgets.index(b)
            for r in ("any", "lr"):
                dec = AG[m][f"dec_{r}"][:, j]; decl = (dec != 0) & oz
                rows.append(dict(method=m, budget=b, region=r, coverage=AG[m][f"cov_{r}"][:, j].mean(), acc_declared=(dec[decl] == tr[decl]).mean() if decl.any() else np.nan,
                                 false_cert=((dec != 0) & (dec != tr) & oz).sum() / max(oz.sum(), 1), abstain=(dec[oz] == 0).mean()))
    return pd.DataFrame(rows)
