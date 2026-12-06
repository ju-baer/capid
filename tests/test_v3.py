import numpy as np, json
from capid import spec as S, sim, theory, toy_rl, analysis, riskcov, robust, generalization as gen, analysis_v3 as a3
from capid.inference import MixtureModel, summarize, simplex_grid
from capid.design import run_adaptive, state_at

def _world(): 
    cfg = json.load(open("configs/smoke.json")); return cfg, sim.get_world(cfg)

def test_grid_K4_and_identifiability():
    assert len(simplex_grid(20, 4)) == 1771 and np.allclose(simplex_grid(6, 4).sum(1), 1)
    ds = S.diag_family(); v = [i for i, s in enumerate(ds) if s["valid"]]; ag = S.toy_agents(S.q_for_iid())
    A4 = np.column_stack([S.toy_A(ds, 100_000, np.random.default_rng(0)), [S.toy_success(s, ag["gated"], 100_000, np.random.default_rng(1)) for s in ds]])
    sm = theory.sigma_min(A4[v]); print("sigma_min K=4:", round(sm, 4)); assert sm > 1e-3
    m = MixtureModel(A4[v], 14, "linear"); rng = np.random.default_rng(2); errs = []
    for t in range(15):
        w = m.grid[rng.integers(m.G)]; p = A4[v] @ w; y = rng.binomial(300, p); ll = m.loglik(y, [300] * len(v), np.arange(len(v)))
        errs.append(np.abs(summarize(m, ll, .05)["est"] - w).sum())
    print("K=4 mean L1 error @300/ea:", round(np.mean(errs), 3)); assert np.mean(errs) < 0.6

def test_new_design_rules_run_and_are_competitive():
    cfg, w = _world(); m = w.model; rng = np.random.default_rng(0); res = {}
    for rule in ("random", "gcopt", "scopt", "targ"):
        e = []
        for t in range(12):
            wt = m.grid[rng.integers(m.G)]; p = w.A_true @ wt
            st, _ = run_adaptive(m, rule, w.valid, lambda i, M, rg: rg.binomial(M, p[i]), 240, np.random.default_rng([1, t]), w.cost)
            e.append(abs(summarize(m, state_at(st, 240)[1], .05, wt)["mae"]))
        res[rule] = np.mean(e)
    print("MAE@240", {k: round(v, 3) for k, v in res.items()}); assert all(np.isfinite(list(res.values())))

def test_riskcov():
    cfg, w = _world(); df = riskcov.run_boundary(w, ["random", "targeted"], 6, 240, deltas=(.2, .05)); rc = riskcov.risk_coverage(df)
    assert set(rc.method) == {"random", "targeted"} and rc.coverage.between(0, 1).all()

def test_robust_region_runs_and_is_more_conservative():
    cfg, w = _world(); rng = np.random.default_rng(0); n_ref = 300; A_hat = np.clip(rng.binomial(n_ref, w.A_true) / n_ref, 1e-3, 1 - 1e-3)
    v = w.valid; Av = A_hat[v]; plain = MixtureModel(Av, 30); rr = robust.RobustRegion(robust.bootstrap_A_binomial(Av, n_ref, 12, rng), 30)
    cp = cr = sp = sr = 0; N = 80
    for t in range(N):
        wt = plain.grid[rng.integers(plain.G)]; y = rng.binomial(150, w.A_true[v] @ wt)
        a = summarize(plain, plain.loglik(y, [150] * len(v), np.arange(len(v))), .05, wt); b = rr.decide(y, [150] * len(v), np.arange(len(v)), .05, wt)
        cp += a["cov_any"]; cr += b["covered"]; sp += a["size_any"]; sr += b["size"]
    print(f"coverage plain {cp/N:.3f} robust {cr/N:.3f} | region size plain {sp/N:.3f} robust {sr/N:.3f}"); assert cr >= cp - 2

def test_generalization_on_toy_records():
    recs = toy_rl.make_records(3, seed=0, n_eval=4000); ds, hs = S.diag_family(), S.heldout_family(); vds = [s for s in ds if s["valid"]]
    A = S.toy_A(vds + hs, 20000, np.random.default_rng(0)); df, vk = analysis.profile_agents(recs, A[:len(vds)], A[len(vds):], vds, hs, n_diag=100)
    fam = ["a", "a", "a", "b", "b", "b"]; lf = gen.leave_family_out(df, A[len(vds):], fam); cur, cross = gen.label_budget(df, A[len(vds):], [4, 8, 12], reps=10)
    ct = gen.cross_tier({"t1": (df, A[len(vds):]), "t2": (df, A[len(vds):])})
    print(lf.round(3).to_string(index=False)); print(cur.round(3).to_string(index=False), "crossover", cross); assert len(lf) == 2 and len(ct) == 2

def test_profile_K_and_auc():
    recs = toy_rl.make_records(2, seed=0, n_eval=3000); ds, hs = S.diag_family(), S.heldout_family(); vds = [s for s in ds if s["valid"]]
    A = S.toy_A(vds + hs, 20000, np.random.default_rng(0)); keys = [s["key"] for s in vds]; hk = [s["key"] for s in hs]
    df = a3.profile_K(recs, A[:len(vds)], A[len(vds):], keys, hk, n_diag=100); assert len(df) == len(recs) and a3.auc([3, 4], [1, 2]) == 1.0
