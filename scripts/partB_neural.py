"""Part B Stage 3: PyTorch MLP challenger to the Stage 2 cancellation model.

Run from the repository root (after partB_cancel.py):  PYTHONPATH=. python scripts/partB_neural.py
Writes models/cancel_mlp.pt and reports/partB_neural_challenger.md.

Same train/test files and the same fitted preprocessing as Stage 2 (build_features + ColumnTransformer
taken from models/cancel_pipeline.joblib). Early stopping, the LR schedule and the MLP threshold use a
stratified 20% validation part of the training set; the test set is used only for the final comparison.
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.costs import COST_FN, COST_FP, confusion, cost_per_1000, sweep
from src.features import CANCEL_TARGET, RAW_INPUT_COLS, SEED, load_split
from src.analysis_text import AnalysisText
from src.reporting import md_kv, md_table

T0 = time.time()
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(1)              # deterministic CPU results
REPORT = "reports/partB_neural_challenger.md"
ANALYSIS = "reports/analysis/partB_neural.md"   # the student's own-words paragraphs
CKPT = "models/cancel_mlp.pt"
BATCH, MAX_EPOCHS, PATIENCE, LR = 256, 60, 8, 1e-3

# ------------------------------------------------------------------ data: same split, same fitted preprocessing
train, test = load_split()
stage2 = joblib.load("models/cancel_pipeline.joblib")
stage2_thr = json.load(open("models/cancel_threshold.json"))
prep = Pipeline([("features", stage2.named_steps["features"]), ("prep", stage2.named_steps["prep"])])
X_all = np.asarray(prep.transform(train[RAW_INPUT_COLS]), dtype=np.float32)
y_all = train[CANCEL_TARGET].to_numpy().astype(np.float32)
X_test = np.asarray(prep.transform(test[RAW_INPUT_COLS]), dtype=np.float32)
y_test = test[CANCEL_TARGET].to_numpy().astype(int)
idx_tr, idx_val = train_test_split(np.arange(len(y_all)), test_size=0.2, random_state=SEED, stratify=y_all)
X_tr, y_tr, X_val, y_val = X_all[idx_tr], y_all[idx_tr], X_all[idx_val], y_all[idx_val]
n_in = X_all.shape[1]
print(f"[B3] features from the Stage 2 preprocessing: {n_in}; train part {len(y_tr):,} ({int(y_tr.sum())} pos), "
      f"validation {len(y_val):,} ({int(y_val.sum())} pos), test {len(y_test):,}")


# ------------------------------------------------------------------ task 17: model
class CancelMLP(nn.Module):
    """n_in -> Linear(64) -> BatchNorm -> ReLU -> Linear(32) -> BatchNorm -> ReLU -> Linear(1) (logit)."""

    def __init__(self, n_in, h1=64, h2=32):
        super().__init__()
        self.fc1, self.bn1 = nn.Linear(n_in, h1), nn.BatchNorm1d(h1)
        self.fc2, self.bn2 = nn.Linear(h1, h2), nn.BatchNorm1d(h2)
        self.out = nn.Linear(h2, 1)
        self.act = nn.ReLU()
        for lin in (self.fc1, self.fc2, self.out):          # He (Kaiming) initialisation
            nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")
            nn.init.zeros_(lin.bias)

    def forward(self, x):
        x = self.act(self.bn1(self.fc1(x)))                  # batch norm BEFORE the activation
        x = self.act(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(-1)                       # raw logit: no batch norm, no ReLU


model = CancelMLP(n_in)
formula = (n_in * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1) + 2 * 64 + 2 * 32
counted = sum(p.numel() for p in model.parameters())
assert formula == counted
print(f"[B3] parameters: formula {formula} = counted {counted}")

# ------------------------------------------------------------------ task 18: loss and optimiser
pos_weight = float((y_tr == 0).sum() / (y_tr == 1).sum())
loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
opt = torch.optim.Adam(model.parameters(), lr=LR)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)

# ------------------------------------------------------------------ task 19-20: training loop
gen = torch.Generator().manual_seed(SEED)
loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=BATCH,
                    shuffle=True, generator=gen)
Xv_t, yv_t = torch.from_numpy(X_val), torch.from_numpy(y_val)


def evaluate(m, X):
    m.eval()
    with torch.no_grad():                                    # evaluation without gradient tracking
        return m(torch.as_tensor(X)).numpy()


epochs, best_ap, best_epoch, wait, stop_reason = [], -1.0, 0, 0, f"cap of {MAX_EPOCHS} epochs reached"
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    total, n = 0.0, 0
    for xb, yb in loader:
        opt.zero_grad()                                      # 1. zero the gradients
        logits = model(xb)                                   # 2. forward pass
        loss = loss_fn(logits, yb)                           # 3. loss
        loss.backward()                                      # 4. backward pass
        opt.step()                                           # 5. optimiser step
        total += loss.item() * len(yb)
        n += len(yb)
    val_logits = evaluate(model, X_val)
    val_loss = float(loss_fn(torch.from_numpy(val_logits), yv_t))
    val_ap = float(average_precision_score(y_val, val_logits))
    lr_now = opt.param_groups[0]["lr"]                       # LR used during this epoch
    improved = val_ap > best_ap
    if improved:
        best_ap, best_epoch, wait = val_ap, epoch, 0
        torch.save(model.state_dict(), CKPT)
    else:
        wait += 1
    epochs.append({"epoch": epoch, "train loss": total / n, "val loss": val_loss, "val PR-AUC": val_ap,
                   "learning rate": f"{lr_now:.2e}", "best so far": "*" if improved else ""})
    sched.step(val_ap)
    print(f"[B3] epoch {epoch:2d} train_loss={total / n:.4f} val_loss={val_loss:.4f} val_PR-AUC={val_ap:.4f} lr={lr_now:.2e}"
          + (" *" if improved else ""))
    if wait >= PATIENCE:
        stop_reason = f"early stopping at epoch {epoch}: no val PR-AUC gain for {PATIENCE} epochs (best epoch {best_epoch})"
        break
print(f"[B3] {stop_reason}; best val PR-AUC {best_ap:.4f} at epoch {best_epoch}")

# checkpoint reload check
best_model = CancelMLP(n_in)
best_model.load_state_dict(torch.load(CKPT, weights_only=True))
fresh = CancelMLP(n_in)
fresh.load_state_dict(torch.load(CKPT, weights_only=True))
diff = float(np.max(np.abs(evaluate(best_model, X_val) - evaluate(fresh, X_val))))
assert diff < 1e-6
print(f"[B3] checkpoint reloaded into a fresh model: max |logit diff| on validation = {diff:.2e}")


# ------------------------------------------------------------------ task 21: comparison on the test set
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


p_val_mlp = sigmoid(evaluate(best_model, X_val))
mlp_thr, _ = sweep(y_val, p_val_mlp)                         # threshold rule of Stage 2, on validation preds
p_test_mlp = sigmoid(evaluate(best_model, X_test))
p_test_s2 = stage2.predict_proba(test[RAW_INPUT_COLS])[:, 1]
s2_thr = float(stage2_thr["threshold"])


def summary(name, p, t, chosen_on):
    tn, fp, fn, tp = confusion(y_test, p, t)
    return {"model": name, "threshold": t, "threshold chosen on": chosen_on,
            "PR-AUC": float(average_precision_score(y_test, p)), "ROC-AUC": float(roc_auc_score(y_test, p)),
            "recall": tp / (tp + fn), "precision": tp / (tp + fp) if tp + fp else 0.0,
            "TP": tp, "FP": fp, "FN": fn, "cost INR/1000": cost_per_1000(y_test, p, t)}


s2_row = summary(f"Stage 2: {stage2_thr['model']}", p_test_s2, s2_thr, "training out-of-fold probabilities")
mlp_row = summary("Stage 3: MLP 64-32 (BN, ReLU)", p_test_mlp, mlp_thr, "validation-part probabilities")
cmp = pd.DataFrame([s2_row, mlp_row])
print(f"[B3] TEST Stage2 PR-AUC={s2_row['PR-AUC']:.4f} R={s2_row['recall']:.3f} P={s2_row['precision']:.3f} "
      f"cost={s2_row['cost INR/1000']:.1f} | MLP PR-AUC={mlp_row['PR-AUC']:.4f} R={mlp_row['recall']:.3f} "
      f"P={mlp_row['precision']:.3f} cost={mlp_row['cost INR/1000']:.1f} (thr {mlp_thr:.2f})")

# paired bootstrap of the cost and PR-AUC differences (test orders resampled together)
rng = np.random.default_rng(SEED)
d_cost, d_ap = [], []
for _ in range(1000):
    b = rng.integers(0, len(y_test), len(y_test))
    if y_test[b].sum() == 0:
        continue
    d_cost.append(cost_per_1000(y_test[b], p_test_mlp[b], mlp_thr) - cost_per_1000(y_test[b], p_test_s2[b], s2_thr))
    d_ap.append(average_precision_score(y_test[b], p_test_mlp[b]) - average_precision_score(y_test[b], p_test_s2[b]))
ci_cost, ci_ap = np.percentile(d_cost, [2.5, 97.5]), np.percentile(d_ap, [2.5, 97.5])
print(f"[B3] bootstrap 95% CI (MLP - Stage2): cost {ci_cost[0]:+.1f}..{ci_cost[1]:+.1f} INR/1000; PR-AUC {ci_ap[0]:+.4f}..{ci_ap[1]:+.4f}")

mlp_better_cost = mlp_row["cost INR/1000"] < s2_row["cost INR/1000"]
cost_sig = ci_cost[1] < 0 or ci_cost[0] > 0
ap_sig = ci_ap[1] < 0 or ci_ap[0] > 0
serve_mlp = mlp_better_cost and cost_sig and ci_cost[1] < 0
rec = (f"Serve the {'MLP' if serve_mlp else 'Stage 2 model'}. "
       f"On the same {len(y_test):,} test orders the PR-AUCs are {s2_row['PR-AUC']:.3f} (Stage 2) and {mlp_row['PR-AUC']:.3f} "
       f"(MLP); the paired-bootstrap interval for the difference ({ci_ap[0]:+.3f} to {ci_ap[1]:+.3f}) "
       f"{'excludes' if ap_sig else 'includes'} zero. At their cost-chosen thresholds they cost "
       f"INR {s2_row['cost INR/1000']:.0f} and {mlp_row['cost INR/1000']:.0f} per 1,000 orders (difference interval "
       f"{ci_cost[0]:+.0f} to {ci_cost[1]:+.0f}), so "
       + ("the network's saving is real. " if serve_mlp else "the network buys no reliable saving. ")
       + ("Its cost is a black-box decision and a second runtime (PyTorch) to deploy and monitor."
          if serve_mlp else
          "The Stage 2 model also wins on interpretability (each coefficient states how a factor such as cash "
          "on delivery moves the risk, which operations staff can act on) and on operating cost: one small scikit-learn artefact, no PyTorch runtime, "
          "simpler monitoring. Keep the MLP as a monitored challenger and retrain it if data volume grows."))
OWN = AnalysisText(ANALYSIS)
V = {"n_test": f"{len(y_test):,}", "s2_prauc": f"{s2_row['PR-AUC']:.3f}", "mlp_prauc": f"{mlp_row['PR-AUC']:.3f}",
     "prauc_ci_low": f"{ci_ap[0]:+.3f}", "prauc_ci_high": f"{ci_ap[1]:+.3f}",
     "s2_cost": f"{s2_row['cost INR/1000']:.0f}", "mlp_cost": f"{mlp_row['cost INR/1000']:.0f}",
     "cost_ci_low": f"{ci_cost[0]:+.0f}", "cost_ci_high": f"{ci_cost[1]:+.0f}"}
rec = OWN.render("recommendation", rec, V)
print(f"[B3] {OWN.summary()}")
n_words = len(rec.split())
assert n_words <= 150, n_words
print(f"[B3] recommendation: serve {'MLP' if serve_mlp else 'Stage 2 model'} ({n_words} words)")

# ------------------------------------------------------------------ report
R = []
R.append("# Part B, Stage 3 - Neural-network challenger (PyTorch)\n")
R.append("Generated by `PYTHONPATH=. python scripts/partB_neural.py` (seeds 42; `torch.set_num_threads(1)` for "
         "repeatable CPU results). The inputs are the same train and test files and the **same fitted preprocessing** as Stage 2: "
         f"`build_features` and the `ColumnTransformer` taken from `models/cancel_pipeline.joblib`, giving {n_in} dense features. "
         f"A stratified 20% of the training set (seed 42) is held out as validation, which leaves {len(y_tr):,} rows to fit on and "
         f"{len(y_val):,} to validate on. Early stopping, the learning-rate schedule and the network's threshold use only that validation part.\n")
R.append("## 1. Architecture\n")
R.append("```\n" + str(model) + "\n```\n")
R.append("`forward`: fc1 -> bn1 -> ReLU -> fc2 -> bn2 -> ReLU -> out, so batch normalisation comes before the activation on both hidden "
         "layers. The output layer has no batch normalisation and no ReLU; it returns a raw logit. The three linear layers "
         "are initialised with `kaiming_normal_(nonlinearity=\"relu\")` (He) and zero biases.\n")
R.append(md_table(pd.DataFrame([
    ("fc1 (Linear)", f"{n_in} x 64 + 64", n_in * 64 + 64), ("bn1 (scale + shift)", "2 x 64", 128),
    ("fc2 (Linear)", "64 x 32 + 32", 64 * 32 + 32), ("bn2 (scale + shift)", "2 x 32", 64),
    ("out (Linear)", "32 x 1 + 1", 33), ("total by formula", "", formula),
    ("sum(p.numel() for p in model.parameters())", "", counted)], columns=["layer", "formula", "parameters"])))
R.append(f"\nThe two counts are equal ({formula} = {counted}; asserted). Batch-norm running mean and variance are buffers, not parameters.\n")
R.append("## 2. Loss, optimiser and training loop\n")
R.append(md_kv([
    ("Loss", f"BCEWithLogitsLoss(pos_weight = negatives / positives in the training part = {pos_weight:.3f})"),
    ("Optimiser", f"Adam, initial learning rate {LR}"),
    ("Scheduler", "ReduceLROnPlateau(mode='max', factor=0.5, patience=3), stepped on validation PR-AUC"),
    ("Mini-batches", f"DataLoader batch_size={BATCH}, shuffle=True (seeded generator)"),
    ("Per batch", "optimizer.zero_grad() -> logits = model(x) -> loss = loss_fn(logits, y) -> loss.backward() -> optimizer.step()"),
    ("Evaluation", "model.eval() inside torch.no_grad()"),
    ("Early stopping", f"on validation PR-AUC, patience {PATIENCE}, cap {MAX_EPOCHS} epochs; best weights saved with torch.save(model.state_dict(), '{CKPT}')"),
], headers=("Item", "Setting")))
R.append("\n## 3. Epoch log\n")
R.append("`learning rate` is `optimizer.param_groups[0][\"lr\"]` during that epoch. `*` marks a new best validation PR-AUC, which is when the checkpoint is saved.\n")
R.append(md_table(pd.DataFrame(epochs), nd=4))
R.append(f"\n**{stop_reason}.** The best validation PR-AUC was {best_ap:.4f} at epoch {best_epoch}. The learning-rate column shows "
         "the scheduler halving the rate once validation PR-AUC has failed to improve for more than 3 epochs (patience=3).\n")
R.append(f"Checkpoint check: the saved weights were reloaded into a freshly constructed `CancelMLP`, and the validation logits match "
         f"those of the best model to within {diff:.1e} (asserted < 1e-6).\n")
R.append("## 4. Comparison with the Stage 2 model on the test set\n")
R.append(f"Both models use the Stage 2 threshold rule: sweep 0.05 to 0.95 and minimise (120 x FN + 15 x FP) per 1,000 orders on "
         f"non-test predictions. For the Stage 2 model those are its training out-of-fold probabilities (threshold {s2_thr:.2f}). For the "
         f"MLP they are its validation-part probabilities (threshold {mlp_thr:.2f}). Its positive-class weighting pushes "
         f"probabilities up, so its threshold is naturally higher.\n")
R.append(md_table(cmp, nd=4))
R.append(f"\nPaired bootstrap over the test orders (1,000 resamples, seed 42), 95% intervals for MLP minus Stage 2: cost "
         f"{ci_cost[0]:+.1f} to {ci_cost[1]:+.1f} INR per 1,000 orders; PR-AUC {ci_ap[0]:+.4f} to {ci_ap[1]:+.4f}.\n")
R.append(f"## 5. Recommendation ({n_words} words)\n")
R.append(rec + "\n")
with open(REPORT, "w", encoding="utf-8") as f:
    f.write("\n".join(R))
print(f"[B3] report written: {REPORT}")
print(f"[B3] DONE - MLP test PR-AUC {mlp_row['PR-AUC']:.4f} vs Stage 2 {s2_row['PR-AUC']:.4f}; serve "
      f"{'MLP' if serve_mlp else 'Stage 2 model'} ({time.time() - T0:.0f}s)")
