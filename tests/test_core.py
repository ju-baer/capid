import numpy as np, json, pytest
from capid.spec import diag_family, heldout_family, toy_A, REF_SPECS
from capid.inference import MixtureModel, summarize
from capid.theory import sigma_min, is_identifying, ls_affine, perturbation_bound, lecam_error_lower
from capid.design import run_adaptive
from capid import sim, toy_rl, analysis

def test_validity_flags():
    f = diag_family(); assert [s["valid"] for s in f] == [True] * 8 + [False, False]

def test_iid_row_rank_one_and_two_interventions_identify():
    A = toy_A(diag_family(), 200_000, np.random.default_rng(0))
    assert not is_identifying(A[[0]]) and not is_identifying(A[[0, 2 - 1 + 0]][:1])   # IID alone cannot identify
    assert is_identifying(A[[1, 4]])                                                    # K-1 = 2 suffices
    assert sigma_min(A[:1]) == 0.0

def test_perturbation_bound_holds():
    rng = np.random.default_rng(1); A = toy_A(diag_family(), 200_000, rng)[:8]; sig = sigma_min(A)
    for _ in range(50):
        w = rng.dirichlet(np.ones(3)); dA = 0.02 * rng.standard_normal(A.shape); dp = 0.01 * rng.standard_normal(8)
        wh = ls_affine(A + dA, A @ w + dp); assert np.linalg.norm(wh - w) <= 1.5 * perturbation_bound(A, dA, dp, w, sig) + 1e-9

def test_anytime_region_valid_under_optional_stopping():
    cfg = json.load(open("configs/smoke.json")); cfg["controlled"]["n_trials"] = 0; w = sim.get_world(cfg); m = w.model
    miss = {"any": 0, "lr": 0}; n = 300
    for t in range(n):
        for region in miss:
            r = np.random.default_rng([7, t]); wt = m.grid[r.integers(m.G)]; p = w.A_hat @ wt   # model exactly correct
            stop = lambda ll, region=region: summarize(m, ll, .05)[f"dec_{region}"] != 0
            st, _ = run_adaptive(m, "targ", w.valid, lambda i, M, rg: rg.binomial(M, p[i]), 960, np.random.default_rng([8, t]), w.cost, stop)
            miss[region] += not summarize(m, st[-1][1], .05, wt)[f"cov_{region}"]
    assert miss["any"] / n <= 0.05 + 0.04          # Ville: <= delta (MC slack)
    print("optional-stopping miscoverage", {k: v / n for k, v in miss.items()})

def test_sim_chunk_and_aggregate():
    cfg = json.load(open("configs/smoke.json")); tr = sim.run_chunk(cfg, range(3)); ag = sim.aggregate(tr, cfg["controlled"]["budgets"])
    assert ag["targeted"]["mae"].shape == (3, len(cfg["controlled"]["budgets"])) and "any" in tr[0]["optstop"]

def test_toy_pipeline_end_to_end():
    recs = toy_rl.make_records(2, seed=0, n_eval=4000); ds, hs = diag_family(), heldout_family()
    rng = np.random.default_rng(0); A = toy_A(ds + hs, 20000, rng); Ad, Ah = A[:len(ds)], A[len(ds):]
    df, vk = analysis.profile_agents(recs, Ad, Ah, ds, hs, n_diag=100); t, v = analysis.predictive_table(df, vk, nb=100)
    assert "CAPID selected" in t.index and len(df) == len(recs)

def test_build_A_calibration():
    ds = diag_family(); keys = [s["key"] for s in ds]; recs = []
    for kind, p0 in zip(("mech", "short", "prior"), (.95, .9, .8)):
        for s in range(2): recs.append(dict(kind="ref", name=kind, seed=s, p_true={k: p0 if k == "I0" else .5 for k in keys}))
    A, q, raw, cnt = analysis.build_A(recs, keys); assert np.allclose(A[0], .8, atol=1e-9) and np.all(q <= 1)

def test_gridworld_env_scripted_policy():
    from capid.gridworld import KeyDoorVec, scripted_success
    from capid.spec import spec
    assert scripted_success(spec("t", c_dist="uniform", rho=.25), n=2000, seed=0) > 0.99
