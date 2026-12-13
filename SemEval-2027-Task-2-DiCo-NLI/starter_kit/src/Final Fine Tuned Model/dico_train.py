"""DiCo-NLI fine-tuning worker (v2; EMA swap + eval-OOM fix merged in v4).  Run as:  python dico_train.py --cfg cfg.json --seeds 42 43

One process uses one GPU (the notebook launches one process per GPU).
Each seed saves  seed<S>.npz  with
  raw      : p(x) on Dev                                   (n, 4)   <- plain, single-input inference
  sym      : mean of p(x) and label-swapped p(x_rev)       (n, 4)   <- input-swap TTA (check the rules!)
  test_raw / test_sym : same for the optional test file

Training-time options (all off / neutral unless set in cfg):
  reverse_aug, consistency     reversal augmentation + symmetric-KL between f(x) and f(x_rev)   (Li et al. 2019)
  cons_warmup                  linear ramp of the consistency weight over this fraction of training (annealing)
  head_init="nli"              build the 4-way head from the pretrained 3-way NLI head (entail/neutral/contra)
  rdrop                        R-Drop: two dropout passes + symmetric KL                          (Liang et al. 2021)
  sam_rho                      Sharpness-Aware Minimization (rho)                                  (Foret 2021, Bahri 2022)
  fgm_eps                      FGM adversarial perturbation of the word embeddings                 (Miyato 2017 / FreeLB-style)
  ema                          exponential moving average of the weights
  fit_on="train+dev"           fit on Train+Dev (final model; Dev scores are then in-sample and meaningless)
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
    get_cosine_with_hard_restarts_schedule_with_warmup,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dico_eval import (LABELS, LABEL2ID, REV_IDX, align_reference, fmt, load_labeled,  # noqa: E402
                       load_reference, load_unlabeled, score)

DEFAULTS = dict(
    max_length=96, batch_size=16, epochs=6, lr=1e-5, head_lr_mult=3.0, llrd=0.95, weight_decay=0.01,
    warmup=0.1, scheduler="cosine", restart_cycles=2, label_smoothing=0.05,
    reverse_aug=True, consistency=0.5, cons_warmup=0.0, ema=0.99, fp16=True, grad_clip=1.0,
    dropout=None, attn_dropout=None, head_init="random", rdrop=0.0, sam_rho=0.0, fgm_eps=0.0,
    log_dev=True, fit_on="train", test_csv=None,
)


# ----------------------------------------------------------------------------- data
class PairDataset(Dataset):
    def __init__(self, df):
        self.t1, self.t2 = df["text1"].tolist(), df["text2"].tolist()
        self.y = [LABEL2ID[l] for l in df["label"]] if "label" in df.columns else [0] * len(df)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.t1[i], self.t2[i], self.y[i]


def make_collate(tok, max_length, with_reverse):
    """With with_reverse the batch is [forward pairs ; swapped pairs] -> one forward pass."""
    def collate(batch):
        t1, t2, y = zip(*batch)
        t1, t2 = list(t1), list(t2)
        a, b = (t1 + t2, t2 + t1) if with_reverse else (t1, t2)
        enc = tok(a, b, truncation=True, max_length=max_length, padding=True, return_tensors="pt")
        return dict(enc), torch.tensor(y, dtype=torch.long)
    return collate


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------- model
def _out_linear(model):
    """Return (final Linear layer of the classification head, setter) for BERT/DeBERTa/RoBERTa-style heads."""
    head = getattr(model, "classifier", None)
    if isinstance(head, nn.Linear):
        return head, (lambda new: setattr(model, "classifier", new))
    if head is not None and isinstance(getattr(head, "out_proj", None), nn.Linear):
        return head.out_proj, (lambda new: setattr(head, "out_proj", new))
    return None, None


def build_model(cfg):
    name = cfg["model_name"]
    kw = {}
    if cfg.get("dropout") is not None:
        kw["hidden_dropout_prob"] = float(cfg["dropout"])
    if cfg.get("attn_dropout") is not None:
        kw["attention_probs_dropout_prob"] = float(cfg["attn_dropout"])

    if cfg.get("head_init") == "nli":
        orig = AutoConfig.from_pretrained(name)
        names = {int(i): str(l).lower() for i, l in orig.id2label.items()}
        idx = {k: next((i for i, l in names.items() if l.startswith(k)), None)
               for k in ("entail", "neutral", "contra")}
        if orig.num_labels == 3 and all(v is not None for v in idx.values()):
            m = AutoModelForSequenceClassification.from_pretrained(name, **kw).float()
            lin, setter = _out_linear(m)
            if lin is not None and lin.out_features == 3:
                # premise=text1, hypothesis=text2.   EQ/FWD: text1 entails text2 -> "entailment";
                # BWD: text1 does NOT entail text2 (hypothesis is more specific) -> "neutral";
                # NEG: -> "contradiction".  The model starts from what it already knows about NLI.
                src = {"EQUIVALENCE": idx["entail"], "FORWARD_ENTAILMENT": idx["entail"],
                       "BACKWARD_ENTAILMENT": idx["neutral"], "NEGATIVE_OTHER": idx["contra"]}
                new = nn.Linear(lin.in_features, len(LABELS), bias=lin.bias is not None)
                with torch.no_grad():
                    for lab, s in src.items():
                        new.weight[LABEL2ID[lab]] = lin.weight[s]
                        if lin.bias is not None:
                            new.bias[LABEL2ID[lab]] = lin.bias[s]
                    # EQ and FWD start from the same row: break the exact tie with tiny noise
                    new.weight[LABEL2ID["FORWARD_ENTAILMENT"]] += 1e-3 * lin.weight.std() * torch.randn_like(
                        new.weight[LABEL2ID["FORWARD_ENTAILMENT"]])
                setter(new)
                try:
                    m.num_labels = len(LABELS)
                    m.config.num_labels = len(LABELS)
                    m.config.id2label = {i: l for i, l in enumerate(LABELS)}
                    m.config.label2id = dict(LABEL2ID)
                except Exception:
                    pass
                print(f"head_init=nli: 4-way head built from {names}", flush=True)
                return m
        print("head_init=nli requested but checkpoint has no entail/neutral/contra 3-way head -> random head",
              flush=True)

    m = AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=len(LABELS), id2label={i: l for i, l in enumerate(LABELS)}, label2id=LABEL2ID,
        ignore_mismatched_sizes=True, **kw)             # lets 3-way NLI checkpoints get a fresh 4-way head
    return m.float()                                    # AMP needs fp32 master weights


def build_param_groups(model, cfg):
    """Layer-wise LR decay (top layer = base lr), higher lr for the new head, no wd on bias / LayerNorm."""
    n_layers = model.config.num_hidden_layers
    base, llrd, head_mult = cfg["lr"], cfg["llrd"], cfg["head_lr_mult"]
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "layer_norm")
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        m = re.search(r"encoder\.layer\.(\d+)\.", name)
        if m:
            lr = base * llrd ** (n_layers - 1 - int(m.group(1)))
        elif "embeddings" in name and "rel_embeddings" not in name:
            lr = base * llrd ** n_layers
        elif "rel_embeddings" in name or "encoder.LayerNorm" in name or "encoder.conv" in name:
            lr = base
        else:                                   # pooler / classifier head
            lr = base * head_mult
        wd = 0.0 if any(nd in name for nd in no_decay) else cfg["weight_decay"]
        groups.setdefault((lr, wd), []).append(p)
    return [{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()]


class EMA:
    """Exponential moving average of the weights (foreach implementation)."""
    def __init__(self, model, decay):
        self.decay, self.t = decay, 0
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.shadow = [p.detach().clone().float() for p in self.params]

    @torch.no_grad()
    def update(self):
        self.t += 1
        d = min(self.decay, (1 + self.t) / (10 + self.t))
        torch._foreach_mul_(self.shadow, d)
        torch._foreach_add_(self.shadow, [p.detach().float() for p in self.params], alpha=1 - d)

    @torch.no_grad()
    def _swap(self):
        """Swap live weights and EMA weights in place (no extra GPU memory; call twice to undo)."""
        for i, p in enumerate(self.params):
            tmp = p.data
            p.data = self.shadow[i]
            self.shadow[i] = tmp

    def apply(self):
        self._swap()

    def restore(self, backup=None):
        self._swap()


# ----------------------------------------------------------------------------- inference
@torch.no_grad()
def predict_probs(model, loader, device, amp):
    """Returns (plain p(x), symmetric mean of p(x) and label-swapped p(x_rev)). Loader must use with_reverse=True."""
    model.eval()
    rev_idx = torch.tensor(REV_IDX)
    pf, pr = [], []
    for enc, y in loader:
        b = y.size(0)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(**enc).logits.float()
        p = F.softmax(logits, -1).cpu()
        pf.append(p[:b])
        pr.append(p[b:][:, rev_idx])        # reversed-pair probs mapped back to original labels
    pf, pr = torch.cat(pf).numpy(), torch.cat(pr).numpy()
    return pf, (pf + pr) / 2.0


# ----------------------------------------------------------------------------- SAM / FGM helpers
@torch.no_grad()
def sam_first_step(params, rho):
    """w <- w + rho * g/||g||.  The direction is invariant to the AMP loss scale, so grads need no unscaling.
    Returns the list of (param, delta) or None when the gradients are non-finite (the scaler then skips the step)."""
    ps = [p for p in params if p.grad is not None]
    if not ps:
        return None
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm([p.grad for p in ps])))
    if not bool(torch.isfinite(norm)) or float(norm) == 0.0:
        return None
    scale = rho / (norm + 1e-12)
    pert = []
    for p in ps:
        e = p.grad * scale
        p.add_(e)
        pert.append((p, e))
    return pert


@torch.no_grad()
def sam_restore(pert):
    for p, e in pert:
        p.sub_(e)


@torch.no_grad()
def fgm_attack(emb, eps):
    """Perturb the word-embedding matrix along its gradient; returns a backup (or None)."""
    g = emb.grad
    if g is None:
        return None
    norm = torch.linalg.vector_norm(g)
    if not bool(torch.isfinite(norm)) or float(norm) == 0.0:
        return None
    backup = emb.data.clone()
    emb.data.add_(g * (eps / norm))
    return backup


# ----------------------------------------------------------------------------- training
def train_one(cfg, seed, fit_df, dev_df, test_df, reference, device, tok):
    set_seed(seed)
    amp = bool(cfg["fp16"]) and device.type == "cuda"
    model = build_model(cfg).to(device)

    with_rev = bool(cfg["reverse_aug"]) or cfg["consistency"] > 0
    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(PairDataset(fit_df), batch_size=cfg["batch_size"], shuffle=True,
                              collate_fn=make_collate(tok, cfg["max_length"], with_rev),
                              generator=g, drop_last=False)
    eval_collate = make_collate(tok, cfg["max_length"], True)
    dev_loader = DataLoader(PairDataset(dev_df), batch_size=cfg["batch_size"] * 2, shuffle=False,
                            collate_fn=eval_collate)
    test_loader = None
    if test_df is not None:
        test_loader = DataLoader(PairDataset(test_df), batch_size=cfg["batch_size"] * 2, shuffle=False,
                                 collate_fn=eval_collate)

    steps_per_epoch = len(train_loader)
    total = steps_per_epoch * cfg["epochs"]
    warm = int(cfg["warmup"] * total)
    cons_warm = int(cfg["cons_warmup"] * total)
    opt = torch.optim.AdamW(build_param_groups(model, cfg), betas=(0.9, 0.999), eps=1e-6)  # bias-corrected Adam
    if cfg["scheduler"] == "cosine_restarts":
        sched = get_cosine_with_hard_restarts_schedule_with_warmup(opt, warm, total, num_cycles=cfg["restart_cycles"])
    else:
        sched = get_cosine_schedule_with_warmup(opt, warm, total)        # warmup -> cosine annealing to 0
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ce = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    rev_idx = torch.tensor(REV_IDX, device=device)
    ema = EMA(model, cfg["ema"]) if cfg["ema"] and cfg["ema"] > 0 else None
    params = [p for p in model.parameters() if p.requires_grad]
    use_sam, use_fgm, use_rdrop = cfg["sam_rho"] > 0, cfg["fgm_eps"] > 0, cfg["rdrop"] > 0
    if use_sam and use_fgm:
        raise ValueError("choose either sam_rho or fgm_eps, not both")
    emb = model.get_input_embeddings().weight if use_fgm else None

    def sym_kl(lp_a, lp_b):
        return 0.5 * (F.kl_div(lp_a, lp_b, log_target=True, reduction="batchmean")
                      + F.kl_div(lp_b, lp_a, log_target=True, reduction="batchmean"))

    def loss_from_logits(logits, y, cons_w):
        b = y.size(0)
        lf = logits[:b]
        loss = ce(lf, y)
        if with_rev:
            lr_ = logits[b:]
            if cfg["reverse_aug"]:
                loss = 0.5 * (loss + ce(lr_, rev_idx[y]))
            if cons_w > 0:                       # f(x)  ==  label-swap( f(x_rev) )
                loss = loss + cons_w * sym_kl(F.log_softmax(lf, -1), F.log_softmax(lr_, -1)[:, rev_idx])
        return loss

    def forward_loss(enc, y, cons_w, rdrop):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits1 = model(**enc).logits.float()
        loss = loss_from_logits(logits1, y, cons_w)
        if rdrop:                                # second pass = a different dropout mask
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits2 = model(**enc).logits.float()
            loss2 = loss_from_logits(logits2, y, cons_w)
            kl = sym_kl(F.log_softmax(logits1, -1), F.log_softmax(logits2, -1))
            loss = 0.5 * (loss + loss2) + cfg["rdrop"] * kl
        return loss

    def eval_all(loader):
        if ema:
            ema.apply()
        try:
            raw, sym = predict_probs(model, loader, device, amp)
        finally:
            if ema:
                ema.restore()
        if device.type == "cuda":
            torch.cuda.empty_cache()          # give eval activations back before training resumes (avoids fragmentation OOM)
        return raw, sym

    history = []
    t0 = time.time()
    step = 0
    monitor = bool(cfg["log_dev"]) and cfg["fit_on"] == "train"
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        run = 0.0
        for enc, y in train_loader:
            enc = {k: v.to(device) for k, v in enc.items()}
            y = y.to(device)
            step += 1
            cons_w = cfg["consistency"] * (min(1.0, step / cons_warm) if cons_warm > 0 else 1.0)

            opt.zero_grad(set_to_none=True)
            loss = forward_loss(enc, y, cons_w, use_rdrop)
            scaler.scale(loss).backward()
            if use_sam:
                pert = sam_first_step(params, cfg["sam_rho"])
                if pert is not None:             # non-finite grads: skip, the scaler will skip the step itself
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(forward_loss(enc, y, cons_w, use_rdrop)).backward()
                    sam_restore(pert)
            elif use_fgm:
                backup = fgm_attack(emb, cfg["fgm_eps"])
                if backup is not None:
                    scaler.scale(forward_loss(enc, y, cons_w, False)).backward()   # grads accumulate
                    emb.data.copy_(backup)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema is not None:
                ema.update()
            run += loss.item()

        rec = {"epoch": epoch, "loss": run / steps_per_epoch, "lr": sched.get_last_lr()[-1]}
        msg = (f"[seed {seed}] epoch {epoch}/{cfg['epochs']} loss {rec['loss']:.4f} "
               f"lr {rec['lr']:.2e} ({(time.time() - t0) / 60:.1f} min)")
        if monitor:                              # monitoring only; the LAST epoch is always the one used
            raw, sym = eval_all(dev_loader)
            mp, _ = score(dev_df, raw, reference)
            ms, _ = score(dev_df, sym, reference)
            rec.update({"plain_wf1": mp["weighted_f1"], "plain_soft": mp["soft_cons"], "plain_hard": mp["hard_cons"],
                        "sym_wf1": ms["weighted_f1"], "sym_soft": ms["soft_cons"], "sym_hard": ms["hard_cons"]})
            msg += " | dev(plain) " + fmt(mp) + f" | dev(sym) wF1 {ms['weighted_f1']:.4f} Hard {ms['hard_cons']:.4f}"
        history.append(rec)
        print(msg, flush=True)

    out = {}
    out["raw"], out["sym"] = eval_all(dev_loader)
    if test_loader is not None:
        out["test_raw"], out["test_sym"] = eval_all(test_loader)
    del model, opt, ema
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    a = ap.parse_args()
    cfg = {**DEFAULTS, **json.loads(Path(a.cfg).read_text())}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device} | model {cfg['model_name']} | fit_on {cfg['fit_on']} | seeds {a.seeds}", flush=True)

    train_df = load_labeled(cfg["train_csv"])
    dev_df = load_labeled(cfg["dev_csv"])
    reference = align_reference(dev_df, load_reference(cfg["ref_csv"]))
    overlap = set(train_df["pair_id"]) & set(dev_df["pair_id"])
    if overlap:
        raise ValueError(f"Train/Dev share pair_id values: {sorted(overlap)[:5]}")
    if cfg["fit_on"] == "train+dev":
        fit_df = pd.concat([train_df, dev_df], ignore_index=True)
    elif cfg["fit_on"] == "train":
        fit_df = train_df
    else:
        raise ValueError("fit_on must be 'train' or 'train+dev'")
    test_df = load_unlabeled(cfg["test_csv"]) if cfg.get("test_csv") else None
    print(f"fit rows {len(fit_df)} | dev rows {len(dev_df)} | test rows {0 if test_df is None else len(test_df)}",
          flush=True)
    tok = AutoTokenizer.from_pretrained(cfg["model_name"])

    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        path = out_dir / f"seed{seed}.npz"
        if path.exists():
            print(f"seed {seed}: already done, skipping", flush=True)
            continue
        out, hist = train_one(cfg, seed, fit_df, dev_df, test_df, reference, device, tok)
        np.savez(path, **out)
        (out_dir / f"seed{seed}_history.json").write_text(json.dumps(hist, indent=1))
        if cfg["fit_on"] == "train":
            mr, _ = score(dev_df, out["raw"], reference)
            ms, _ = score(dev_df, out["sym"], reference)
            print(f"[seed {seed}] FINAL plain : {fmt(mr)}", flush=True)
            print(f"[seed {seed}] FINAL symm. : {fmt(ms)}", flush=True)
        else:
            print(f"[seed {seed}] FINAL done (fit on train+dev; Dev scores would be in-sample, not shown)", flush=True)


if __name__ == "__main__":
    main()
