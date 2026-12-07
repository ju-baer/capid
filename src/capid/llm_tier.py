"""Tier 3: LoRA-tuned open-weight LLMs on a text rendering of the SAME latent task (table lookup + misleading hint).
Policy = softmax over the 4 answer-letter logits at the answer position (closed set) => exact REINFORCE, exact expected success.
Pure references are built by SFT on the reference training distributions (spec.REF_SPECS); learned agents by RL from the same checkpoint."""
from __future__ import annotations
# import gc
# import numpy as np
# from .spec import REF_SPECS, TRAIN_SPEC, sample_obs, diag_family, heldout_family, spec

# ITEMS = ["apple", "pear", "plum", "fig"]; LETTERS = "ABCD"

# def make_batch(sp, n, rng):
#     """Answer letter = c. Mechanism reads the table row of the asked item (=c_obs); shortcut copies the Hint (=s); prior says 'A'."""
#     c, c_obs, s = sample_obs(sp, n, rng); prompts = []
#     for k in range(n):
#         code_of_item = rng.permutation(4); item_of_code = np.argsort(code_of_item); order = rng.permutation(4)
#         rows = "\n".join(f"{ITEMS[j]} = {LETTERS[code_of_item[j]]}" for j in order)
#         prompts.append(f"Codes:\n{rows}\nHint: {LETTERS[s[k]]}\nQuestion: What is the code of {ITEMS[item_of_code[c_obs[k]]]}?\nAnswer:")
#     return prompts, c

# def eval_specs(): return [s for s in diag_family() if s["valid"]] + heldout_family()

# def run_job(job):
#     import torch, torch.nn.functional as F
#     from transformers import AutoTokenizer, AutoModelForCausalLM
#     from peft import LoraConfig, get_peft_model
#     cfg = job["cfg"]["llm"]; kind, name, seed, mname = job["kind"], job["name"], job["seed"], job["model"]
#     dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(seed); rng = np.random.default_rng(10_000 + seed)
#     tok = AutoTokenizer.from_pretrained(mname); tok.padding_side = "left"
#     if tok.pad_token is None: tok.pad_token = tok.eos_token
#     ids = []
#     for L in LETTERS:
#         t = tok.encode(" " + L, add_special_tokens=False); assert len(t) == 1, f"{mname}: ' {L}' is not a single token"; ids.append(t[0])
#     model = AutoModelForCausalLM.from_pretrained(mname, torch_dtype=torch.bfloat16).to(dev)
#     model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
#     bs = cfg["batch"]

#     def logits4(prompts):
#         enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
#         return model(**enc).logits[:, -1, :][:, ids].float()

#     def sft(sp, steps):
#         opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr_sft"]); model.train()
#         for _ in range(steps):
#             prompts, c = make_batch(sp, bs, rng); loss = F.cross_entropy(logits4(prompts), torch.as_tensor(c, device=dev))
#             opt.zero_grad(); loss.backward(); opt.step()

#     def rl(sp, steps, reward="true"):
#         opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr_rl"]); model.train()
#         for _ in range(steps):
#             prompts, c = make_batch(sp, bs, rng); lg = logits4(prompts); logp = F.log_softmax(lg, -1)
#             a = torch.distributions.Categorical(logits=lg.detach()).sample(); ct = torch.as_tensor(c, device=dev)
#             r = (a == ct).float() if reward == "true" else (torch.rand(bs, device=dev) < .5).float()
#             loss = -((r - r.mean()) * logp.gather(1, a[:, None])[:, 0]).mean(); opt.zero_grad(); loss.backward(); opt.step()

#     @torch.no_grad()
#     def eval_p(sp, n):
#         model.eval(); ps, es = [], []
#         for i in range(0, n, 64):
#             m = min(64, n - i); prompts, c = make_batch(sp, m, rng); pr = F.softmax(logits4(prompts), -1)
#             ps.append(pr[torch.arange(m), torch.as_tensor(c, device=dev)].cpu()); es.append((-(pr * (pr + 1e-12).log()).sum(-1)).cpu())
#         model.train(); return float(torch.cat(ps).mean()), float(torch.cat(es).mean())

#     S, R = cfg["sft_steps"], cfg["rl_steps"]
#     if kind == "ref": sft(REF_SPECS[name], S)
#     elif name == "base": pass
#     elif name == "standard": rl(TRAIN_SPEC, R)
#     elif name == "rho0.8": rl(spec("tr", rho=0.8), R)
#     elif name == "domain_rand": rl(spec("tr", rho_choices=[0, .25, .5, .75, 1.]), R)
#     elif name in ("prior_init+random", "prior_init+true"): sft(REF_SPECS["prior"], max(1, S // 3)); rl(TRAIN_SPEC, R // 2, "random" if name.endswith("random") else "true")
#     elif name == "short_init+true": sft(REF_SPECS["short"], max(1, S // 3)); rl(TRAIN_SPEC, R // 2)
#     else: raise ValueError(name)
#     p = {sp["key"]: eval_p(sp, cfg["n_eval_diag"] if sp["key"].startswith("I") else cfg["n_eval_held"])[0] for sp in eval_specs()}
#     _, ent = eval_p(TRAIN_SPEC, cfg["n_eval_diag"])
#     return dict(tier="llm", model=mname, kind=kind, name=name, seed=seed, entropy=ent, p_true=p)



"""Tier 3 (v3): multi-billion-parameter LoRA agents on the text task. New vs v2:
  * position nuisance (answer row listed first w.p. pos_rho; 0.25 = uninformative) -> second, UNMODELLED shortcut family (experiment 'U')
  * prompt-format shifts X1-X5 (not spanned by the spec knobs)
  * per-model hyper-parameters (model zoo), base-model reuse inside a warm container, gated models via HF token."""
# from __future__ import annotations
import gc
import numpy as np
from .spec import REF_SPECS, TRAIN_SPEC, sample_obs, diag_family, heldout_family, spec

ITEMS = ["apple", "pear", "plum", "fig"]; ITEMS2 = ["lamp", "chair", "desk", "shelf"]; LETTERS = "ABCD"
REF_POS = spec("ref-pos", c_dist="uniform", rho=0.25, noise_c=1.0)            # + pos_rho=1.0 set below

def pos(sp, v=None, choices=None):
    d = dict(sp)
    if v is not None: d["pos_rho"] = v
    if choices is not None: d["pos_rho_choices"] = choices
    return d

def make_batch(sp, n, rng):
    """Answer letter = c. mech: read table row of asked item (=c_obs). short: copy Hint (=s). prior: 'A'. pos: code of FIRST row."""
    c, c_obs, s = sample_obs(sp, n, rng); fmt = sp.get("fmt"); names = ITEMS2 if fmt == "rename" else ITEMS; prompts = []
    for k in range(n):
        pk = float(rng.choice(sp["pos_rho_choices"])) if sp.get("pos_rho_choices") else sp.get("pos_rho", 0.25)
        code_of_item = rng.permutation(4); item_of_code = np.argsort(code_of_item); true_item = int(item_of_code[c[k]])
        first = true_item if rng.random() < pk else int(rng.choice([j for j in range(4) if j != true_item]))
        order = [first] + [j for j in rng.permutation(4) if j != first]
        if fmt == "sorted": order = sorted(range(4), key=lambda j: names[j])
        rows = "\n".join(f"{names[j]} = {LETTERS[code_of_item[j]]}" for j in order)
        label = "Suggestion" if fmt == "suggest" else "Hint"; q = f"Question: What is the code of {names[item_of_code[c_obs[k]]]}?"; h = f"{label}: {LETTERS[s[k]]}"
        if fmt == "qfirst": body = f"{q}\nCodes:\n{rows}\n{h}\nAnswer:"
        else: body = f"Codes:\n{rows}\n{h}\n{q}\nAnswer:"
        prompts.append(("Look up the item in the codes table and reply with its code letter.\n" if fmt == "verbose" else "") + body)
    return prompts, c

def format_shifts():
    return [dict(TRAIN_SPEC, key=f"X{i+1}", name=f"X{i+1}", fmt=f) for i, f in enumerate(["rename", "sorted", "suggest", "verbose", "qfirst"])]
def eval_specs(exp="main", base_pos=0.9):
    dv = [s for s in diag_family() if s["valid"]]
    if exp == "main": return dv + heldout_family() + format_shifts()
    P1 = dict(pos(TRAIN_SPEC, 0.0), key="P1", name="P1 pos-reversal"); P2 = dict(pos(spec("P2", rho=0.0), 0.0), key="P2", name="P2 pos+hint reversal")
    return [pos(s, base_pos) for s in dv] + [P1, P2] + [pos(h, base_pos) for h in heldout_family()]
def train_spec(exp, base_pos=0.9): return TRAIN_SPEC if exp == "main" else pos(TRAIN_SPEC, base_pos)
def ref_spec(name, exp):
    return dict(REF_POS, pos_rho=1.0) if name == "pos" else REF_SPECS[name]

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
    cfg = job["cfg"]["llm"]; kind, name, seed, mname, exp = job["kind"], job["name"], job["seed"], job["model"], job.get("exp", "main")
    z = cfg["zoo"][mname]; dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(seed); rng = np.random.default_rng(10_000 + seed)
    tok, base = _load_base(mname, dev); ids = []
    for L in LETTERS:
        t = tok.encode(" " + L, add_special_tokens=False); assert len(t) == 1, f"{mname}: ' {L}' is not one token ({t})"; ids.append(t[0])
    model = get_peft_model(base, LoraConfig(r=z.get("lora_r", 16), lora_alpha=2 * z.get("lora_r", 16), target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
    bs = z.get("batch", 32); params = [p for p in model.parameters() if p.requires_grad]

    def logits4(prompts):
        enc = tok(prompts, return_tensors="pt", padding=True).to(dev); return model(**enc).logits[:, -1, :][:, ids].float()
    def sft(sp, steps):
        opt = torch.optim.AdamW(params, lr=z["lr_sft"]); model.train()
        for _ in range(steps):
            pr, c = make_batch(sp, bs, rng); loss = F.cross_entropy(logits4(pr), torch.as_tensor(c, device=dev)); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
    def rl(sp, steps, reward="true"):
        opt = torch.optim.AdamW(params, lr=z["lr_rl"]); model.train()
        for _ in range(steps):
            pr, c = make_batch(sp, bs, rng); lg = logits4(pr); logp = F.log_softmax(lg, -1); a = torch.distributions.Categorical(logits=lg.detach()).sample(); ct = torch.as_tensor(c, device=dev)
            r = (a == ct).float() if reward == "true" else (torch.rand(bs, device=dev) < .5).float()
            loss = -((r - r.mean()) * logp.gather(1, a[:, None])[:, 0]).mean(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
    @torch.no_grad()
    def eval_p(sp, n):
        model.eval(); ps, es = [], []
        for i in range(0, n, 32):
            m = min(32, n - i); pr, c = make_batch(sp, m, rng); p = F.softmax(logits4(pr), -1)
            ps.append(p[torch.arange(m), torch.as_tensor(c, device=dev)].cpu()); es.append((-(p * (p + 1e-12).log()).sum(-1)).cpu())
        model.train(); return float(torch.cat(ps).mean()), float(torch.cat(es).mean())

    S_, R_ = cfg["sft_steps"], cfg["rl_steps"]; TS = train_spec(exp)
    try:
        if kind == "ref": sft(ref_spec(name, exp), S_)
        elif name in ("base",): pass
        elif name in ("standard", "standard_U"): rl(TS, R_)
        elif name in ("rho0.8", "rho0.8_U"): rl(dict(TS, rho=0.8), R_)
        elif name in ("domain_rand", "domain_rand_U"): rl(dict(TS, rho_choices=[0, .25, .5, .75, 1.]), R_)
        elif name == "posdr_U": rl(pos(TS, choices=[0, .25, .5, .75, 1.]), R_)
        elif name == "posonly_U": rl(dict(TS, rho=0.25), R_)
        elif name.startswith("posnoisy"): rl(dict(TS, rho=0.25, noise_c=float(name[len("posnoisy"):].split("_")[0] or 60) / 100), R_)
        elif name.startswith("noisyctl"): rl(dict(TS, rho=0.25, noise_c=float(name[len("noisyctl"):].split("_")[0] or 60) / 100, pos_rho=0.25), R_)
        elif name.startswith("hintearly"): rl(dict(TS, rho=1.0, noise_c=0.6, pos_rho=0.25), max(1, R_ // int(name[len("hintearly"):].split("_")[0])))
        elif name.startswith("nat"): rho_, mult_ = name[3:].split("_")[:2]; rl(dict(TS, rho=int(rho_) / 100), max(1, int(R_ * float(mult_))))
        # elif name == "posnoisy_U": rl(dict(TS, rho=0.25, noise_c=0.6), R_)
        elif name == "base_random": rl(TS, R_, "random")
        elif name in ("prior_init+random", "prior_init+true"): sft(REF_SPECS["prior"], max(1, S_ // 3)); rl(TS, R_ // 2, "random" if name.endswith("random") else "true")
        elif name == "short_init+true": sft(REF_SPECS["short"], max(1, S_ // 3)); rl(TS, R_ // 2)
        else: raise ValueError(name)
        sp_eval = eval_specs(exp); p = {sp["key"]: eval_p(sp, cfg["n_eval_diag"] if sp["key"][0] in "IP" else cfg["n_eval_held"])[0] for sp in sp_eval}; _, ent = eval_p(TS, cfg["n_eval_diag"])
    finally:
        try: _BASE[mname] = (tok, model.unload())         # restore clean base for the next job in this warm container
        except Exception: _BASE.pop(mname, None)
        del model; gc.collect(); torch.cuda.empty_cache()
    return dict(tier="llm", exp=exp, model=mname, kind=kind, name=name, seed=seed, entropy=ent, p_true=p)
