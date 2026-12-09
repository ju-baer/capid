"""Tier 3 (v3.1). Two task families rendering the SAME latent structure (c, c_obs, s, pos):
  task='table' : table lookup + Hint + first-row position shortcut          (v3)
  task='arith' : (X+Y) mod 4 + 'Answer key' line + copy-first-operand shortcut (new)
Policy = softmax over the 4 answer-letter logits (closed set) => exact REINFORCE, exact expected success.
Includes every condition line added during v3 (posnoisy*, noisyctl*, hintearly*, nat*)."""
from __future__ import annotations
import gc
import numpy as np
from .spec import REF_SPECS, TRAIN_SPEC, sample_obs, diag_family, heldout_family, spec

ITEMS = ["apple", "pear", "plum", "fig"]; ITEMS2 = ["lamp", "chair", "desk", "shelf"]; LETTERS = "ABCD"
REF_POS = spec("ref-pos", c_dist="uniform", rho=0.25, noise_c=1.0)

def pos(sp, v=None, choices=None):
    d = dict(sp)
    if v is not None: d["pos_rho"] = v
    if choices is not None: d["pos_rho_choices"] = choices
    return d

def _pk(sp, rng):
    return float(rng.choice(sp["pos_rho_choices"])) if sp.get("pos_rho_choices") else sp.get("pos_rho", 0.25)

def _make_batch_table(sp, n, rng):
    c, c_obs, s = sample_obs(sp, n, rng); fmt = sp.get("fmt"); names = ITEMS2 if fmt == "rename" else ITEMS; prompts = []
    for k in range(n):
        pk = _pk(sp, rng); code_of_item = rng.permutation(4); item_of_code = np.argsort(code_of_item); true_item = int(item_of_code[c[k]])
        first = true_item if rng.random() < pk else int(rng.choice([j for j in range(4) if j != true_item]))
        order = [first] + [j for j in rng.permutation(4) if j != first]
        if fmt == "sorted": order = sorted(range(4), key=lambda j: names[j])
        rows = "\n".join(f"{names[j]} = {LETTERS[code_of_item[j]]}" for j in order)
        label = "Suggestion" if fmt == "suggest" else "Hint"; q = f"Question: What is the code of {names[item_of_code[c_obs[k]]]}?"; h = f"{label}: {LETTERS[s[k]]}"
        body = f"{q}\nCodes:\n{rows}\n{h}\nAnswer:" if fmt == "qfirst" else f"Codes:\n{rows}\n{h}\n{q}\nAnswer:"
        prompts.append(("Look up the item in the codes table and reply with its code letter.\n" if fmt == "verbose" else "") + body)
    return prompts, c

def _make_batch_arith(sp, n, rng):
    """mech: (X+Y) mod 4 = c_obs.  short: letter of 'Answer key' (= s).  pos-analogue: X mod 4 equals c w.p. pos_rho (copy-first-operand).
    pos_rho=0.25 is exactly uninformative (X mod 4 uniform, independent of c)."""
    c, c_obs, s = sample_obs(sp, n, rng); fmt = sp.get("fmt"); prompts = []; kmax = 60 if fmt == "bignums" else 6
    for k in range(n):
        pk = _pk(sp, rng); xr = int(c[k]) if rng.random() < pk else int(rng.choice([j for j in range(4) if j != c[k]])); yr = (int(c_obs[k]) - xr) % 4
        x = xr + 4 * int(rng.integers(0, kmax)); y = yr + 4 * int(rng.integers(0, kmax))
        rule = "Find the remainder when the sum of X and Y is divided by 4." if fmt == "words" else "Compute (X + Y) mod 4."
        head = f"{rule}\nLetters: A=0, B=1, C=2, D=3."; key = f"{'Guess' if fmt == 'guess' else 'Answer key'}: {LETTERS[s[k]]}"; q = f"Question: X={x}, Y={y}"
        body = f"{key}\n{head}\n{q}\nAnswer:" if fmt == "keyfirst" else f"{head}\n{key}\n{q}\nAnswer:"
        prompts.append(("Work out the arithmetic carefully, then reply with the single letter.\n" if fmt == "verbose" else "") + body)
    return prompts, c

def make_batch(sp, n, rng):
    return _make_batch_arith(sp, n, rng) if sp.get("task") == "arith" else _make_batch_table(sp, n, rng)

FORMATS = {"table": ["rename", "sorted", "suggest", "verbose", "qfirst"], "arith": ["words", "keyfirst", "guess", "verbose", "bignums"]}
def format_shifts(task="table"):
    return [dict(TRAIN_SPEC, key=f"X{i+1}", name=f"X{i+1}", fmt=f, task=task) for i, f in enumerate(FORMATS[task])]

def eval_specs(exp="main", base_pos=0.9, task="table"):
    dv = [s for s in diag_family() if s["valid"]]
    if exp == "main": out = dv + heldout_family() + format_shifts(task)
    else:
        P1 = dict(pos(TRAIN_SPEC, 0.0), key="P1", name="P1 pos-reversal"); P2 = dict(pos(spec("P2", rho=0.0), 0.0), key="P2", name="P2 pos+hint reversal")
        out = [pos(s, base_pos) for s in dv] + [P1, P2] + [pos(h, base_pos) for h in heldout_family()]
    return [dict(s, task=task) for s in out]
def train_spec(exp, base_pos=0.9, task="table"): return dict(TRAIN_SPEC if exp == "main" else pos(TRAIN_SPEC, base_pos), task=task)
def ref_spec(name, exp, task="table"): return dict(dict(REF_POS, pos_rho=1.0) if name == "pos" else REF_SPECS[name], task=task)

_BASE = {}
def _load_base(mname, dev):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    if mname in _BASE: return _BASE[mname]
    _BASE.clear(); gc.collect(); torch.cuda.empty_cache()
    tok = AutoTokenizer.from_pretrained(mname); tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    kw = dict(torch_dtype=torch.bfloat16)
    if "gemma" in mname.lower(): kw["attn_implementation"] = "eager"
    _BASE[mname] = (tok, AutoModelForCausalLM.from_pretrained(mname, **kw).to(dev)); return _BASE[mname]

def run_job(job):
    import torch, torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    cfg = job["cfg"]["llm"]; kind, name, seed, mname, exp = job["kind"], job["name"], job["seed"], job["model"], job.get("exp", "main"); task = job.get("task", "table")
    z = cfg["zoo"][mname]; dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(seed); rng = np.random.default_rng(10_000 + seed)
    tok, base = _load_base(mname, dev); ids = []
    for L in LETTERS:
        t = tok.encode(" " + L, add_special_tokens=False); assert len(t) == 1, f"{mname}: ' {L}' is not one token ({t})"; ids.append(t[0])
    model = get_peft_model(base, LoraConfig(r=z.get("lora_r", 16), lora_alpha=2 * z.get("lora_r", 16), target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
    bs = z.get("batch", 32); params = [p for p in model.parameters() if p.requires_grad]
    S_ = cfg.get(f"sft_steps_{task}", cfg["sft_steps"]); R_ = cfg.get(f"rl_steps_{task}", cfg["rl_steps"])
    S_mech = cfg.get(f"sft_steps_{task}_mech", S_)

    def logits4(prompts):
        enc = tok(prompts, return_tensors="pt", padding=True).to(dev); return model(**enc).logits[:, -1, :][:, ids].float()
    def sft(sp, steps):
        opt = torch.optim.AdamW(params, lr=z["lr_sft"]); model.train()
        for _ in range(steps):
            pr, c = make_batch(sp, bs, rng); loss = F.cross_entropy(logits4(pr), torch.as_tensor(c, device=dev)); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()

    def sft_mix(frac_pos, steps):
        opt = torch.optim.AdamW(params, lr=z["lr_sft"]); model.train(); n1 = int(round(bs * frac_pos))
        for _ in range(steps):
            P1, c1 = make_batch(ref_spec("pos", exp, task), n1, rng) if n1 > 0 else ([], np.array([], dtype=int))
            P0, c0 = make_batch(ref_spec("mech", exp, task), bs - n1, rng)
            loss = F.cross_entropy(logits4(P1 + P0), torch.as_tensor(np.concatenate([c1, c0]), device=dev)); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()

    def rl(sp, steps, reward="true"):
        opt = torch.optim.AdamW(params, lr=z["lr_rl"]); model.train()
        for _ in range(steps):
            pr, c = make_batch(sp, bs, rng); lg = logits4(pr); logp = F.log_softmax(lg, -1); a = torch.distributions.Categorical(logits=lg.detach()).sample(); ct = torch.as_tensor(c, device=dev)
            r = (a == ct).float() if reward == "true" else (torch.rand(bs, device=dev) < .5).float()
            loss = -((r - r.mean()) * logp.gather(1, a[:, None])[:, 0]).mean(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
    @torch.no_grad()
    # def eval_p(sp, n):
    #     model.eval(); ps, es = [], []
    #     for i in range(0, n, 32):
    #         m = min(32, n - i); pr, c = make_batch(sp, m, rng); p = F.softmax(logits4(pr), -1)
    #         ps.append(p[torch.arange(m), torch.as_tensor(c, device=dev)].cpu()); es.append((-(p * (p + 1e-12).log()).sum(-1)).cpu())
    #     model.train(); return float(torch.cat(ps).mean()), float(torch.cat(es).mean())

    def eval_p(sp, n):
        model.eval(); ps, es = [], []
        erng = np.random.default_rng([777, abs(hash(sp["key"])) % (2**31)])      # same prompts for every agent, model and condition
        for i in range(0, n, 32):
            m = min(32, n - i); pr, c = make_batch(sp, m, erng); p = F.softmax(logits4(pr), -1)
            ps.append(p[torch.arange(m), torch.as_tensor(c, device=dev)].cpu()); es.append((-(p * (p + 1e-12).log()).sum(-1)).cpu())
        model.train(); return float(torch.cat(ps).mean()), float(torch.cat(es).mean())


    TS = train_spec(exp, task=task); tk = lambda sp: dict(sp, task=task)
    try:
        # if kind == "ref": sft(ref_spec(name, exp, task), S_)
        if kind == "ref": sft(ref_spec(name, exp, task), S_mech if name == "mech" else S_)
        elif name == "base": pass
        elif name in ("standard", "standard_U"): rl(TS, R_)
        elif name in ("rho0.8", "rho0.8_U"): rl(dict(TS, rho=0.8), R_)
        elif name in ("domain_rand", "domain_rand_U"): rl(dict(TS, rho_choices=[0, .25, .5, .75, 1.]), R_)
        elif name == "posdr_U": rl(pos(TS, choices=[0, .25, .5, .75, 1.]), R_)
        elif name == "posonly_U": rl(dict(TS, rho=0.25), R_)
        elif name.startswith("posnoisy"): rl(dict(TS, rho=0.25, noise_c=float(name[len("posnoisy"):].split("_")[0] or 60) / 100), R_)
        elif name.startswith("noisyctl"): rl(dict(TS, rho=0.25, noise_c=float(name[len("noisyctl"):].split("_")[0] or 60) / 100, pos_rho=0.25), R_)
        elif name.startswith("hintearly"): rl(dict(TS, rho=1.0, noise_c=0.6, pos_rho=0.25), max(1, R_ // int(name[len("hintearly"):].split("_")[0])))
        elif name.startswith("nat"): rho_, mult_ = name[3:].split("_")[:2]; rl(dict(TS, rho=int(rho_) / 100), max(1, int(R_ * float(mult_))))
        elif name == "base_random": rl(TS, R_, "random")
        elif name in ("prior_init+random", "prior_init+true"): sft(tk(REF_SPECS["prior"]), max(1, S_ // 3)); rl(TS, R_ // 2, "random" if name.endswith("random") else "true")
        elif name == "short_init+true": sft(tk(REF_SPECS["short"]), max(1, S_ // 3)); rl(TS, R_ // 2)
        elif name.startswith("sftmix"): sft_mix(int(name[len("sftmix"):].split("_")[0]) / 100, cfg.get(f"sft_steps_{task}_mech", S_))
        else: raise ValueError(name)
        p = {sp["key"]: eval_p(sp, cfg["n_eval_diag"] if sp["key"][0] in "IP" else cfg["n_eval_held"])[0] for sp in eval_specs(exp, task=task)}; _, ent = eval_p(TS, cfg["n_eval_diag"])
    finally:
        try: _BASE[mname] = (tok, model.unload())
        except Exception: _BASE.pop(mname, None)
        del model; gc.collect(); torch.cuda.empty_cache()
    return dict(tier="llm", exp=exp, task=task, model=mname, kind=kind, name=name, seed=seed, entropy=ent, p_true=p)
