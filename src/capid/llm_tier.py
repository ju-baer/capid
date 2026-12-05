"""Tier 3: LoRA-tuned open-weight LLMs on a text rendering of the SAME latent task (table lookup + misleading hint).
Policy = softmax over the 4 answer-letter logits at the answer position (closed set) => exact REINFORCE, exact expected success.
Pure references are built by SFT on the reference training distributions (spec.REF_SPECS); learned agents by RL from the same checkpoint."""
from __future__ import annotations
import numpy as np
from .spec import REF_SPECS, TRAIN_SPEC, sample_obs, diag_family, heldout_family, spec

ITEMS = ["apple", "pear", "plum", "fig"]; LETTERS = "ABCD"

def make_batch(sp, n, rng):
    """Answer letter = c. Mechanism reads the table row of the asked item (=c_obs); shortcut copies the Hint (=s); prior says 'A'."""
    c, c_obs, s = sample_obs(sp, n, rng); prompts = []
    for k in range(n):
        code_of_item = rng.permutation(4); item_of_code = np.argsort(code_of_item); order = rng.permutation(4)
        rows = "\n".join(f"{ITEMS[j]} = {LETTERS[code_of_item[j]]}" for j in order)
        prompts.append(f"Codes:\n{rows}\nHint: {LETTERS[s[k]]}\nQuestion: What is the code of {ITEMS[item_of_code[c_obs[k]]]}?\nAnswer:")
    return prompts, c

def eval_specs(): return [s for s in diag_family() if s["valid"]] + heldout_family()

def run_job(job):
    import torch, torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model
    cfg = job["cfg"]["llm"]; kind, name, seed, mname = job["kind"], job["name"], job["seed"], job["model"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(seed); rng = np.random.default_rng(10_000 + seed)
    tok = AutoTokenizer.from_pretrained(mname); tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    ids = []
    for L in LETTERS:
        t = tok.encode(" " + L, add_special_tokens=False); assert len(t) == 1, f"{mname}: ' {L}' is not a single token"; ids.append(t[0])
    model = AutoModelForCausalLM.from_pretrained(mname, torch_dtype=torch.bfloat16).to(dev)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
    bs = cfg["batch"]

    def logits4(prompts):
        enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
        return model(**enc).logits[:, -1, :][:, ids].float()

    def sft(sp, steps):
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr_sft"]); model.train()
        for _ in range(steps):
            prompts, c = make_batch(sp, bs, rng); loss = F.cross_entropy(logits4(prompts), torch.as_tensor(c, device=dev))
            opt.zero_grad(); loss.backward(); opt.step()

    def rl(sp, steps, reward="true"):
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr_rl"]); model.train()
        for _ in range(steps):
            prompts, c = make_batch(sp, bs, rng); lg = logits4(prompts); logp = F.log_softmax(lg, -1)
            a = torch.distributions.Categorical(logits=lg.detach()).sample(); ct = torch.as_tensor(c, device=dev)
            r = (a == ct).float() if reward == "true" else (torch.rand(bs, device=dev) < .5).float()
            loss = -((r - r.mean()) * logp.gather(1, a[:, None])[:, 0]).mean(); opt.zero_grad(); loss.backward(); opt.step()

    @torch.no_grad()
    def eval_p(sp, n):
        model.eval(); ps, es = [], []
        for i in range(0, n, 64):
            m = min(64, n - i); prompts, c = make_batch(sp, m, rng); pr = F.softmax(logits4(prompts), -1)
            ps.append(pr[torch.arange(m), torch.as_tensor(c, device=dev)].cpu()); es.append((-(pr * (pr + 1e-12).log()).sum(-1)).cpu())
        model.train(); return float(torch.cat(ps).mean()), float(torch.cat(es).mean())

    S, R = cfg["sft_steps"], cfg["rl_steps"]
    if kind == "ref": sft(REF_SPECS[name], S)
    elif name == "base": pass
    elif name == "standard": rl(TRAIN_SPEC, R)
    elif name == "rho0.8": rl(spec("tr", rho=0.8), R)
    elif name == "domain_rand": rl(spec("tr", rho_choices=[0, .25, .5, .75, 1.]), R)
    elif name in ("prior_init+random", "prior_init+true"): sft(REF_SPECS["prior"], max(1, S // 3)); rl(TRAIN_SPEC, R // 2, "random" if name.endswith("random") else "true")
    elif name == "short_init+true": sft(REF_SPECS["short"], max(1, S // 3)); rl(TRAIN_SPEC, R // 2)
    else: raise ValueError(name)
    p = {sp["key"]: eval_p(sp, cfg["n_eval_diag"] if sp["key"].startswith("I") else cfg["n_eval_held"])[0] for sp in eval_specs()}
    _, ent = eval_p(TRAIN_SPEC, cfg["n_eval_diag"])
    return dict(tier="llm", model=mname, kind=kind, name=name, seed=seed, entropy=ent, p_true=p)
