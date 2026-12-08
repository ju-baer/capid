import numpy as np, json, re
from capid import llm_tier as L, spec as S, jobs, audit, theory_checks as TC, paperfigs as PF
from capid.inference import MixtureModel, deviance, summarize

def _parse(p):
    x = int(re.search(r"X=(\d+)", p).group(1)); y = int(re.search(r"Y=(\d+)", p).group(1)); key = re.search(r"(?:Answer key|Guess): ([ABCD])", p).group(1); return x, y, "ABCD".index(key)

def test_arith_renderer_semantics():
    rng = np.random.default_rng(0); n = 4000
    sp = dict(S.spec("t", rho=1.0, noise_c=0.0), task="arith", pos_rho=1.0); P, c = L.make_batch(sp, n, rng)
    xy = [_parse(p) for p in P]; assert all(((x + y) % 4) == ci for (x, y, _), ci in zip(xy, c))                 # mechanism computes the answer
    assert all(x % 4 == ci for (x, _, _), ci in zip(xy, c)) and all(k == ci for (_, _, k), ci in zip(xy, c))      # copy-X and key both correct at pos_rho=1, rho=1
    for pr in (0.0, 0.25):
        P, c = L.make_batch(dict(sp, pos_rho=pr), n, rng); xy = [_parse(p) for p in P]; hit = np.mean([x % 4 == ci for (x, _, _), ci in zip(xy, c)]); print("copy-first-operand rate at pos_rho", pr, round(hit, 3)); assert abs(hit - pr) < .03
    P, c = L.make_batch(dict(sp, rho=0.0, pos_rho=0.25), n, rng); k = np.array([_parse(p)[2] for p in P]); assert np.mean(k == c) == 0.0                     # key reversal
    P, c = L.make_batch(dict(sp, noise_c=1.0, pos_rho=0.25), n, rng); m = np.array([(_parse(p)[0] + _parse(p)[1]) % 4 for p in P]); assert abs(np.mean(m == c) - .25) < .03       # noisy question
    for f in L.FORMATS["arith"]:
        P, _ = L.make_batch(dict(sp, fmt=f), 5, rng); assert all(_parse(p) for p in P)
    x = [_parse(p)[0] for p in L.make_batch(dict(sp, fmt="bignums"), 200, rng)[0]]; assert max(x) > 100

def test_table_renderer_still_valid_and_eval_specs():
    assert len(L.eval_specs("main")) == 19 and len(L.eval_specs("U")) == 16 and len(L.eval_specs("main", task="arith")) == 19
    assert all(s["task"] == "arith" for s in L.eval_specs("U", task="arith")); assert L.ref_spec("pos", "U", "arith")["pos_rho"] == 1.0

def test_jobs_seed_offset_and_task():
    cfg = json.load(open("configs/v3_confirm.json")); j = jobs.llm_jobs(cfg, "U", task="arith")
    assert all(x["task"] == "arith" for x in j) and min(x["seed"] for x in j if x["kind"] == "learned") == 10 and min(x["seed"] for x in j if x["kind"] == "ref") == 10
    assert len([x for x in j if x["kind"] == "ref" and x["model"] == cfg["llm"]["models_U"][0]]) == 4 * 6
    print(jobs.budget_plan(cfg, jobs.llm_jobs(cfg, "main") + j).round(1).to_string())

def _A4():
    ds = S.diag_family(); v = [i for i, s in enumerate(ds) if s["valid"]]; ag = S.toy_agents(S.q_for_iid()); rng = np.random.default_rng(0)
    A3 = S.toy_A(ds, 200_000, rng)[v]; g = np.array([S.toy_success(ds[i], ag["gated"], 200_000, rng) for i in v]); return A3, np.column_stack([A3, g]), g

def test_noncentral_deviance_theory():
    A3, A4, g = _A4()
    for w4, n in ((np.array([.15, .1, .05, .7]), 500), (np.array([.4, .2, .1, .3]), 500)):
        r = TC.deviance_vs_noncentral(A3, A4, w4, n=n, reps=600, grid_n=60); print(r)
        assert abs(r["mean_D"] / r["mean_pred"] - 1) < .05 and abs(r["q95_D"] / r["q95_pred"] - 1) < .07 and r["ks"] < .07

def test_adaptive_lecam_bound_holds():
    A3, _, _ = _A4()
    for calls, w2 in ((1, [.5, .25, .25]), (2, [.5, .25, .25]), (3, [.52, .24, .24])):
        r = TC.adaptive_lecam(A3, np.array([.6, .2, .2]), np.array(w2), list(range(8)), budget_calls=calls, M=10, reps=5000); print(calls, r)
        assert r["lecam_lower"] > 0.2 and r["empirical_error"] >= r["lecam_lower"] - 0.01       # non-trivial regime; bound must hold with expected KL

def test_audit_and_absorption():
    A3, A4, g = _A4(); t = audit.audit_table(A4, g, {"I0-I3": [0, 1, 2, 3], "I0-I7": list(range(8))}); print(t.round(3).to_string()); assert (t.rel_residual >= 0).all() and t.predicted_power.between(0, 1).all()
    w = audit.absorption_estimate(A3, g, list(range(8)), 1.0, np.array([1., 0, 0])); print("absorption of a pure candidate agent into modelled columns:", np.round(w, 2)); assert abs(w.sum() - 1) < 1e-6

def test_paperfigs_smoke(tmp=None):
    import pandas as pd, tempfile
    out = tempfile.mkdtemp(); A3, A4, g = _A4(); t = audit.audit_table(A4, g, {"I0-I3": [0, 1, 2, 3], "I0-I7": list(range(8))}); PF.fig_battery_audit(t, out)
    tab = pd.DataFrame({"rmse": [.3, .2, .05, .04], "rmse_lo": [.25, .15, .03, .03], "rmse_hi": [.35, .25, .07, .05]}, index=["IID score", "mean diagnostic score (unfitted)", "multi-shift ridge (fitted, LOCO)", "CAPID selected"])
    PF.fig_prediction({("a/M1", "spanned"): tab, ("a/M1", "exotic"): tab}, out); rng = np.random.default_rng(0)
    names = np.array(["nat"] * 20 + ["pos"] * 10); stat = np.r_[rng.uniform(0, 25, 20), rng.uniform(100, 200, 10)]; PF.fig_detector(stat, names, {"nat": "natural", "pos": "position"}, 25, out)
    PF.fig_quantification(pd.DataFrame({"model": ["M1", "M2"], "mae_without_P": [.3, .32], "mae_with_P": [.01, .012]}), out); PF.to_latex(t.drop(columns=["absorbed_into"]), out + "/t.tex", "cap", "lab")

def _synthetic_records(task_seed=0, n_models=2):
    """Code-path test only (NOT results): mixtures of four made-up reference columns."""
    from capid import spec as S
    rng = np.random.default_rng(task_seed); ds = [s for s in S.diag_family() if s["valid"]]; hs = S.heldout_family(); keys = [s["key"] for s in ds] + ["P1", "P2"] + [s["key"] for s in hs] + [f"X{i}" for i in range(1, 6)]
    base = S.toy_A(ds + hs, 30_000, np.random.default_rng(1)); A = np.zeros((len(keys), 4)); ia = {k: i for i, k in enumerate([s["key"] for s in ds] + [s["key"] for s in hs])}
    for r, k in enumerate(keys):
        if k in ia: A[r, :3] = base[ia[k]]
        elif k == "P1": A[r] = [1, 1, .8, 0]; 
        elif k == "P2": A[r] = [1, 0, .25, 0]
        else: A[r, :3] = [1, 1, .8]
        A[r, 3] = {"I6": .45, "I7": .3, "P1": 0, "P2": 0}.get(k, .9 if k[0] in "IH" else .9)
    A[:, :2] = np.clip((A[:, :2] - .0667) / .7333, 0, 1); recs = []      # undo the toy 0.8-IID calibration for mech/short (real LLM refs score ~1.0)
    W = {"standard_U": [.8, .1, .1, 0], "nat100_1_U": [.85, .05, .1, 0], "nat100_0.5_U": [.7, .1, .15, .05], "posnoisy60_U": [.05, 0, 0, .95], "posnoisy30_U": [.2, 0, 0, .8]}
    for mi in range(n_models):
        m = f"fake/M{mi}"
        for kind, col in (("mech", 0), ("short", 1), ("prior", 2), ("pos", 3)):
            for s in range(10, 16): recs.append(dict(tier="llm", exp="U", task="table", model=m, kind="ref", name=kind, seed=s, entropy=0., p_true={k: float(np.clip(A[r, col] + .005 * rng.standard_normal(), 0, 1)) for r, k in enumerate(keys)}))
        for name, w in W.items():
            for s in list(range(0, 3)) + list(range(10, 13)):
                w_ = np.clip(np.array(w) + .02 * rng.standard_normal(4), 0, None); w_ /= w_.sum()
                recs.append(dict(tier="llm", exp="U", task="table", model=m, kind="learned", name=name, seed=s, entropy=0., p_true={k: float(np.clip(A[r] @ w_, 0, 1)) for r, k in enumerate(keys)}))
    return recs, keys

def test_confirm_code_paths_on_synthetic():
    from capid import confirm as C, spec as S
    recs, keys = _synthetic_records(); AN = dict(fit_ref_seeds=[10, 11, 12, 13], eval_ref_seeds=[14, 15], n_diag=200, margin=.03)
    g = C.calib_gate(recs); print(g.round(2).to_string(index=False)); assert g.PASS.all()
    hs = S.heldout_family() + L.format_shifts("table"); one = [r for r in recs if r["model"] == "fake/M0"]
    t = C.frozen_prediction(one, hs, AN, nb=100); print(t.round(3).to_string()); assert {"spanned", "exotic"} <= set(t.index)
    F = dict(thresholds=dict(recall=.9, fpr=.1, w_pos_mae=.05, spanned_margin=.03, min_models_within_margin=2, confirm_drop=.1, alpha=.05), old_natural_conditions=["standard_U", "nat100_1_U", "nat100_0.5_U"],
             new_natural_conditions=[], new_position_conditions=[])
    refs = [r for r in one if r["kind"] == "ref" and r["seed"] >= 10]; old = [r for r in one if r["kind"] == "learned" and r["seed"] < 10 and r["name"] in F["old_natural_conditions"]]
    new = [r for r in one if r["kind"] == "learned" and r["seed"] >= 10]
    try: C.frozen_detector(refs, old, new, F, AN); raise AssertionError("should refuse an infeasible calibration set")
    except ValueError as e: print("guard ok:", e)
    F["thresholds"]["alpha"] = .15; tab, ok, aux = C.frozen_detector(refs, old, new, F, AN); print(tab.drop(columns=["per_condition"]).round(3).to_string())
    pos_ = tab[tab.group == "position"].iloc[0]; nat_ = tab[tab.group == "natural"].iloc[0]; assert pos_.agent_rate == 1.0 and nat_.agent_rate == 0.0
    q = C.quant_check(one, AN); print(q.round(3).to_string()); assert q.mae_with_P.iloc[0] <= q.mae_without_P.iloc[0] + 1e-9
    assert C.cp(0, 10)[0] == 0.0 and C.cp(10, 10)[1] == 1.0

def test_cert_table_from_sim():
    import json
    from capid import sim
    cfg = json.load(open("configs/smoke.json")); tr = sim.run_chunk(cfg, range(6)); t = PF.cert_table(tr, cfg["controlled"]["budgets"], pick=(120, 240)); assert {"coverage", "false_cert"} <= set(t.columns) and len(t) > 0
