#!/usr/bin/env python3
"""
QuantumFeatureOrbit (QFO) - full experimental pipeline for the paper
"QuantumFeatureOrbit: Orbit-Wise Aggregation of Data Re-uploading Quantum Kernels
Benchmarked Against Classical Learners".

It reproduces every table and figure in Section 5 from real model outputs:
  * Tables 7 and 9  comparative performance (9 models, mean +/- SD over runs)
  * Table 8         paired tests (from per_run_metrics.csv); McNemar vs. strongest classical model
  * Figure 3        QFO confusion matrices per run
  * Table 11        ablation A1-A6 (A4b, A7, A8 come from qfo_extra.py)
  * Table 12        Gaussian-noise robustness (tree ensembles from qfo_extra.py)
  * Table 13        fitting times (timing.csv)
  * Figures 2-6

The quantum circuits are simulated exactly (statevector) in PyTorch, which lets
the kernel for ~13,000 MAGIC training points be computed in seconds and the
circuit parameters be trained with automatic differentiation.

Circuit (matches Eqs. (5)-(17) of the revised paper):
  z = pi * tanh(alpha * standardised x)
  U_enc(z)  = S^(L) W S^(L-1) W ... W S^(1)      S^(r) = RY on each qubit, W = CNOT ring
  |psi_0>   = U_enc(z)|0>
  |psi_t>   = U_ent V(Theta_t) U_enc(z) |psi_{t-1}>   t = 1..T
  V(Theta_t)= tensor_k RX(th3) RZ(th2) RY(th1)
  K_t       = |<psi_t(a)|psi_t(b)>|^2,   K_QFO = sum_t softmax(gamma)_t K_t
  Theta, gamma trained by maximising kernel-target alignment (50 epochs, Adam),
  best epoch chosen on validation alignment; SVM C chosen on validation accuracy.

Usage
  pip install -r requirements.txt
  python qfo_experiments.py --dataset banknote            # ~5-10 min on a laptop
  python qfo_experiments.py --dataset magic               # a few hours (see README)
  python qfo_experiments.py --dataset magic --quick       # smoke test, minutes
"""
import argparse, json, math, os, time, warnings
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix)

warnings.filterwarnings("ignore", category=UserWarning)
torch.set_default_dtype(torch.float64)
CDT = torch.complex128


# =============================================================================
# 1. Data
# =============================================================================
def load_dataset(name, csv_path=None):
    """Return X (float array), y (0/1 array). Class 1 = gamma (MAGIC) / class 1 (Banknote)."""
    if name == "magic":
        if csv_path:   # UCI file magic04.data: 10 features + class g/h, no header
            df = pd.read_csv(csv_path, header=None)
            X, lab = df.iloc[:, :10].values, df.iloc[:, 10].astype(str).str.strip()
        else:
            from ucimlrepo import fetch_ucirepo
            ds = fetch_ucirepo(id=159)
            X, lab = ds.data.features.values, ds.data.targets.iloc[:, 0].astype(str).str.strip()
        y = (lab.values == "g").astype(int)
    elif name == "banknote":
        if csv_path:   # UCI file data_banknote_authentication.txt: 4 features + class, no header
            df = pd.read_csv(csv_path, header=None)
            X, y = df.iloc[:, :4].values, df.iloc[:, 4].values.astype(int)
        else:
            from ucimlrepo import fetch_ucirepo
            ds = fetch_ucirepo(id=267)
            X, y = ds.data.features.values, ds.data.targets.iloc[:, 0].values.astype(int)
    else:
        raise ValueError(name)
    return X.astype(float), y


def split_70_15_15(X, y, seed=42):
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=seed)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed)
    return X_tr, X_va, X_te, y_tr, y_va, y_te


# =============================================================================
# 2. Statevector simulator (batched, differentiable)
# =============================================================================
def ry(theta):  # theta: (...,) -> (...,2,2)
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2).to(CDT)

def rz(theta):
    e = torch.exp(-0.5j * theta.to(CDT)); z = torch.zeros_like(e)
    return torch.stack([torch.stack([e, z], -1), torch.stack([z, e.conj()], -1)], -2)

def rx(theta):
    c, s = torch.cos(theta / 2).to(CDT), torch.sin(theta / 2).to(CDT)
    return torch.stack([torch.stack([c, -1j * s], -1), torch.stack([-1j * s, c], -1)], -2)

def apply_1q(state, U, k, n):
    """state (B, 2^n); U (2,2) or (B,2,2); qubit 0 = most significant bit."""
    B = state.shape[0]
    s = state.reshape(B, 2 ** k, 2, 2 ** (n - k - 1))
    if U.dim() == 2:
        s = torch.einsum("ij,bajc->baic", U, s)
    else:
        s = torch.einsum("bij,bkjc->bkic", U, s)
    return s.reshape(B, 2 ** n)

def cnot_ring_perm(n):
    """Index permutation implementing CNOT(0,1) CNOT(1,2) ... CNOT(n-1,0)."""
    if n < 2:
        return np.arange(2 ** n)
    perm = np.arange(2 ** n)
    pairs = [(i, (i + 1) % n) for i in range(n)] if n > 2 else [(0, 1)]
    for c, t in pairs:
        p = np.arange(2 ** n)
        cbit, tbit = 1 << (n - 1 - c), 1 << (n - 1 - t)
        p = np.where(p & cbit, p ^ tbit, p)
        perm = perm[p]
    return perm


class QFOCircuit:
    def __init__(self, n_qubits, n_features, T, entangle=True):
        self.n, self.d, self.T, self.entangle = n_qubits, n_features, T, entangle
        self.L = math.ceil(n_features / n_qubits)
        self.perm = torch.tensor(cnot_ring_perm(n_qubits))

    def _ent(self, s):
        return s[:, self.perm] if self.entangle else s

    def encode(self, state, z):
        """Apply U_enc(z) (Eq. 8) to a batch of states. z: (B, d)."""
        B = z.shape[0]
        zp = torch.zeros(B, self.L * self.n, dtype=z.dtype)
        zp[:, : self.d] = z
        for r in range(self.L):
            if r > 0:
                state = self._ent(state)
            for k in range(self.n):
                state = apply_1q(state, ry(zp[:, r * self.n + k]), k, self.n)
        return state

    def orbit(self, z, theta):
        """Return list of T+1 state batches [psi_0 ... psi_T]. theta: (T, n, 3)."""
        B = z.shape[0]
        s = torch.zeros(B, 2 ** self.n, dtype=CDT); s[:, 0] = 1.0
        s = self.encode(s, z)
        states = [s]
        for t in range(self.T):
            s = self.encode(s, z)                       # data re-uploading
            for k in range(self.n):                     # V(Theta_t)
                s = apply_1q(s, ry(theta[t, k, 0]), k, self.n)
                s = apply_1q(s, rz(theta[t, k, 1]), k, self.n)
                s = apply_1q(s, rx(theta[t, k, 2]), k, self.n)
            s = self._ent(s)                            # U_ent(beta_t)
            states.append(s)
        return states


def fidelity_kernel(A, B):
    return (A @ B.conj().T).abs() ** 2


def angles(Xs, alpha=1.0):
    return math.pi * np.tanh(alpha * Xs)


# =============================================================================
# 3. Quantum kernel models (QFO and its variants)
# =============================================================================
class QuantumKernelModel:
    """
    mode:
      'qfo'          train Theta and gamma (full QFO)                      -> A6
      'standard'     encoding only, K_0                                    -> A1 / Standard QK-SVM
      'fixed_multi'  random fixed Theta, uniform weights                   -> Fixed multi-stage kernel
      'trainable_qk' train Theta, kernel from final stage K_T only         -> Trainable quantum kernel
      'uniform_w'    train Theta, uniform (frozen) weights                 -> A2
      'agg_only'     random fixed Theta, train gamma only                  -> A3
    """
    def __init__(self, n_qubits, n_features, T, mode="qfo", entangle=True, epochs=50,
                 steps_per_epoch=10, batch=200, lr=0.05, lam=1e-4, seed=0, C_grid=(0.1, 1, 10, 100),
                 c_select_n=3000, verbose=True):
        self.circ = QFOCircuit(n_qubits, n_features, T, entangle)
        self.mode, self.T = mode, T
        self.epochs, self.spe, self.batch, self.lr, self.lam = epochs, steps_per_epoch, batch, lr, lam
        self.seed, self.C_grid, self.c_select_n, self.verbose = seed, C_grid, c_select_n, verbose
        g = torch.Generator().manual_seed(seed)
        self.theta = (torch.rand(T, n_qubits, 3, generator=g) * 2 - 1) * math.pi
        self.gamma = torch.zeros(T + 1)
        if mode == "trainable_qk":
            self.gamma = torch.full((T + 1,), -30.0); self.gamma[-1] = 30.0
        self.train_theta = mode in ("qfo", "trainable_qk", "uniform_w")
        self.train_gamma = mode in ("qfo", "agg_only")
        self.history = []

    def weights(self, gamma=None):
        if self.mode == "standard":
            w = torch.zeros(self.T + 1); w[0] = 1.0; return w
        return torch.softmax(self.gamma if gamma is None else gamma, 0)

    def _kernel(self, Za, Zb, theta, gamma):
        Sa = self.circ.orbit(Za, theta)
        Sb = Sa if Zb is None else self.circ.orbit(Zb, theta)
        w = self.weights(gamma)
        return sum(w[t] * fidelity_kernel(Sa[t], Sb[t]) for t in range(self.T + 1))

    @staticmethod
    def alignment(K, y):
        Y = torch.outer(y, y)
        return (K * Y).sum() / (torch.linalg.norm(K) * torch.linalg.norm(Y) + 1e-12)

    # ---------------- kernel-target alignment training --------------
    def fit_kernel(self, Z_tr, y_tr, Z_va, y_va):
        if not (self.train_theta or self.train_gamma) or self.epochs == 0:
            return self
        rng = np.random.default_rng(self.seed)
        theta = self.theta.clone().requires_grad_(self.train_theta)
        gamma = self.gamma.clone().requires_grad_(self.train_gamma)
        params = [p for p in (theta, gamma) if p.requires_grad]
        opt = torch.optim.Adam(params, lr=self.lr)
        ytr = torch.tensor(2 * y_tr - 1, dtype=torch.float64)
        nv = min(len(y_va), 500)
        vi = rng.choice(len(y_va), nv, replace=False)
        Zv, yv = torch.tensor(Z_va[vi]), torch.tensor(2 * y_va[vi] - 1, dtype=torch.float64)
        best = (-np.inf, self.theta.clone(), self.gamma.clone())
        for ep in range(self.epochs):
            for _ in range(self.spe):
                # class-balanced mini-batch
                idx = np.concatenate([rng.choice(np.where(y_tr == c)[0], self.batch // 2, replace=False) for c in (0, 1)])
                Zb = torch.tensor(Z_tr[idx]); yb = ytr[idx]
                K = self._kernel(Zb, None, theta, gamma)
                loss = -self.alignment(K, yb) + self.lam * (theta ** 2).sum()
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                va = self.alignment(self._kernel(Zv, None, theta, gamma), yv).item()
            self.history.append(va)
            if va > best[0]:
                best = (va, theta.detach().clone(), gamma.detach().clone())
            if self.verbose and (ep % 10 == 0 or ep == self.epochs - 1):
                print(f"      [{self.mode}] epoch {ep+1:3d}/{self.epochs}  val alignment {va:.4f}")
        self.best_val_alignment, self.theta, self.gamma = best
        return self

    # ---------------- full kernel matrices --------------------------
    @torch.no_grad()
    def states(self, Z):
        out = []
        for i in range(0, len(Z), 4096):
            out.append(self.circ.orbit(torch.tensor(Z[i:i + 4096]), self.theta))
        return [torch.cat([o[t] for o in out]) for t in range(self.T + 1)]

    @torch.no_grad()
    def gram(self, SA, SB, chunk=2048):
        w = self.weights()
        K = np.zeros((SA[0].shape[0], SB[0].shape[0]))
        for i in range(0, SA[0].shape[0], chunk):
            blk = sum(w[t].item() * fidelity_kernel(SA[t][i:i + chunk], SB[t]) for t in range(self.T + 1) if w[t] > 1e-12)
            K[i:i + chunk] = blk.numpy()
        return K

    # ---------------- SVM on the fixed kernel -----------------------
    def fit(self, Z_tr, y_tr, Z_va, y_va):
        t0 = time.time()
        self.fit_kernel(Z_tr, y_tr, Z_va, y_va)
        self.t_kernel_train = time.time() - t0
        t0 = time.time()
        self.S_tr = self.states(Z_tr); S_va = self.states(Z_va)
        self.y_tr = y_tr
        # choose C on validation using a stratified subsample of the training set (speed)
        rng = np.random.default_rng(self.seed)
        sub = np.arange(len(y_tr)) if len(y_tr) <= self.c_select_n else \
            train_test_split(np.arange(len(y_tr)), train_size=self.c_select_n, stratify=y_tr, random_state=self.seed)[0]
        Ssub = [s[sub] for s in self.S_tr]
        K_ss, K_vs = self.gram(Ssub, Ssub), self.gram(S_va, Ssub)
        scores = {C: accuracy_score(y_va, SVC(kernel="precomputed", C=C).fit(K_ss, y_tr[sub]).predict(K_vs)) for C in self.C_grid}
        self.C = max(scores, key=scores.get)
        K_tr = self.gram(self.S_tr, self.S_tr)
        self.svm = SVC(kernel="precomputed", C=self.C, cache_size=2000).fit(K_tr, y_tr)
        del K_tr
        self.t_svm = time.time() - t0
        return self

    def decision_function(self, Z):
        S = self.states(Z)
        return self.svm.decision_function(self.gram(S, self.S_tr))


# =============================================================================
# 4. Classical baselines (tuned on validation)
# =============================================================================
def tune(make, grid, X_tr, y_tr, X_va, y_va):
    best, best_acc = None, -1
    for params in grid:
        m = make(**params).fit(X_tr, y_tr)
        acc = accuracy_score(y_va, m.predict(X_va))
        if acc > best_acc:
            best, best_acc = m, acc
    return best

def classical_models(seed):
    from xgboost import XGBClassifier
    return {
        "Logistic Regression": (lambda **p: LogisticRegression(max_iter=5000, **p), [{"C": c} for c in (0.01, 0.1, 1, 10, 100)]),
        "SVM (RBF)": (lambda **p: SVC(kernel="rbf", cache_size=2000, **p),
                      [{"C": c, "gamma": g} for c in (1, 10, 100) for g in ("scale", 0.05, 0.2)]),
        "Random Forest": (lambda **p: RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=seed, **p),
                          [{"max_depth": d} for d in (None, 20, 10)]),
        "XGBoost": (lambda **p: XGBClassifier(n_estimators=500, random_state=seed, n_jobs=-1, eval_metric="logloss", **p),
                    [{"max_depth": d, "learning_rate": lr} for d in (4, 6, 8) for lr in (0.05, 0.1)]),
        "Classical MLP": (lambda **p: MLPClassifier(max_iter=500, early_stopping=True, random_state=seed, **p),
                          [{"hidden_layer_sizes": h, "alpha": a} for h in ((64, 64), (128, 64)) for a in (1e-4, 1e-3)]),
    }
DETERMINISTIC = {"Logistic Regression", "SVM (RBF)"}   # identical every run -> fitted once


def scores_of(model, X):
    return model.decision_function(X) if hasattr(model, "decision_function") else model.predict_proba(X)[:, 1]


def metrics(y, score, thr=0.0):
    pred = (score > thr).astype(int)
    return dict(accuracy=100 * accuracy_score(y, pred), precision=100 * precision_score(y, pred, zero_division=0),
                recall=100 * recall_score(y, pred), f1=100 * f1_score(y, pred), roc_auc=roc_auc_score(y, score),
                pr_auc=average_precision_score(y, score)), pred


def mcnemar_exact(y, p1, p2):
    b = int(np.sum((p1 == y) & (p2 != y))); c = int(np.sum((p1 != y) & (p2 == y)))
    p = 1.0 if b + c == 0 else stats.binomtest(min(b, c), b + c, 0.5).pvalue
    return b, c, p


# =============================================================================
# 5. Experiment driver
# =============================================================================
QUANTUM = {  # display name -> (mode, entangle, T multiplier)
    "Standard Quantum-Kernel SVM": ("standard", True, 1),
    "Fixed Multi-stage Quantum Kernel": ("fixed_multi", True, 1),
    "Trainable Quantum Kernel": ("trainable_qk", True, 1),
    "QFO (proposed)": ("qfo", True, 1),
}
ABLATION = {
    "A1: Initial encoding only": ("standard", True, 1),
    "A2: Successive stages, fixed uniform weights": ("uniform_w", True, 1),
    "A3: Successive stages, trainable weights (fixed circuit)": ("agg_only", True, 1),
    "A4: Successive stages without entanglement": ("qfo", False, 1),
    "A5: Reduced orbit depth": ("qfo", True, 0.5),
    "A6: Complete QuantumFeatureOrbit": None,   # = QFO row
}
ALPHA_GRID = [0.05, 0.1, 0.2, 0.35, 0.5, 1.0]
NOISE = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["magic", "banknote"], required=True)
    ap.add_argument("--csv", help="local UCI data file (magic04.data or data_banknote_authentication.txt)")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--T", type=int, default=4, help="orbit depth")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--alpha", default="auto", help="angle scale alpha; 'auto' = choose on validation")
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--skip-ablation", action="store_true")
    ap.add_argument("--skip-robustness", action="store_true")
    ap.add_argument("--quick", action="store_true", help="smoke test: 2 runs, 5 epochs, 3000 train points")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    if a.quick:
        a.runs, a.epochs = 2, 5

    out = os.path.join(a.out, a.dataset); os.makedirs(out, exist_ok=True)
    X, y = load_dataset(a.dataset, a.csv)
    X_tr, X_va, X_te, y_tr, y_va, y_te = split_70_15_15(X, y)
    if a.quick and len(y_tr) > 3000:
        X_tr, _, y_tr, _ = train_test_split(X_tr, y_tr, train_size=3000, stratify=y_tr, random_state=42)
    sc = StandardScaler().fit(X_tr)                        # fitted on training data only
    Xs_tr, Xs_va, Xs_te = sc.transform(X_tr), sc.transform(X_va), sc.transform(X_te)
    d = X.shape[1]; n_q = 5 if a.dataset == "magic" else 4
    if a.alpha == "auto":   # kernel bandwidth: chosen once on validation with the standard quantum kernel
        res = {}
        for al in ALPHA_GRID:
            qm = QuantumKernelModel(n_q, d, a.T, mode="standard", seed=0, c_select_n=3000, verbose=False)
            sub = np.arange(len(y_tr)) if len(y_tr) <= 3000 else train_test_split(np.arange(len(y_tr)), train_size=3000, stratify=y_tr, random_state=0)[0]
            qm.fit(angles(Xs_tr[sub], al), y_tr[sub], angles(Xs_va, al), y_va)
            res[al] = accuracy_score(y_va, (qm.decision_function(angles(Xs_va, al)) > 0).astype(int))
        a.alpha = max(res, key=res.get)
        print("alpha selection (validation accuracy):", {k: round(v, 4) for k, v in res.items()}, "-> alpha =", a.alpha)
    a.alpha = float(a.alpha)
    Z_tr, Z_va, Z_te = (angles(v, a.alpha) for v in (Xs_tr, Xs_va, Xs_te))
    seeds = list(range(a.runs))

    split_info = {nm: dict(total=len(yy), class0=int((yy == 0).sum()), class1=int((yy == 1).sum()))
                  for nm, yy in (("train", y_tr), ("val", y_va), ("test", y_te))}
    config = dict(vars(a), n_qubits=n_q, encoding_rounds=math.ceil(d / n_q),
                  trainable_circuit_params=3 * n_q * a.T, aggregation_weights=a.T + 1, seeds=seeds,
                  split=split_info, torch=torch.__version__, simulator="exact statevector (PyTorch, complex128)")
    json.dump(config, open(os.path.join(out, "config.json"), "w"), indent=2)
    print(json.dumps(split_info))

    rows, cms, preds, timing, qfo_models, aligns = [], [], {}, [], {}, {}
    clf_cache = {}

    def record(name, run, score, t_fit):
        m, pred = metrics(y_te, score)
        rows.append(dict(model=name, run=run, **m)); preds[(name, run)] = pred
        timing.append(dict(model=name, run=run, fit_seconds=t_fit))
        return pred

    for run in seeds:
        print(f"\n=== run {run+1}/{len(seeds)} (seed {run}) ===")
        for name, (make, grid) in classical_models(run).items():
            if name in DETERMINISTIC and name in clf_cache:
                m, t = clf_cache[name]
            else:
                t0 = time.time(); m = tune(make, grid, Xs_tr, y_tr, Xs_va, y_va); t = time.time() - t0
                if name in DETERMINISTIC: clf_cache[name] = (m, t)
            s = scores_of(m, Xs_te); thr = 0.0 if hasattr(m, "decision_function") else 0.5
            met, pred = metrics(y_te, s, thr); rows.append(dict(model=name, run=run, **met))
            preds[(name, run)] = pred; timing.append(dict(model=name, run=run, fit_seconds=t))
            clf_cache.setdefault(("obj", name, run), m)
            print(f"  {name:35s} acc {met['accuracy']:.2f}")
        for name, (mode, ent, tm) in QUANTUM.items():
            if mode == "standard" and run > 0:          # no parameters -> identical every run
                rows.append({**[r for r in rows if r["model"] == name][0], "run": run})
                preds[(name, run)] = preds[(name, 0)]; continue
            t0 = time.time()
            qm = QuantumKernelModel(n_q, d, a.T, mode=mode, entangle=ent, epochs=a.epochs, lr=a.lr, seed=run).fit(Z_tr, y_tr, Z_va, y_va)
            pred = record(name, run, qm.decision_function(Z_te), time.time() - t0)
            print(f"  {name:35s} acc {rows[-1]['accuracy']:.2f}  (C={qm.C}, {time.time()-t0:.0f}s)")
            if mode == "qfo":
                qfo_models[run] = qm
                cms.append(dict(run=run + 1, **dict(zip(["TN", "FP", "FN", "TP"], confusion_matrix(y_te, pred).ravel().tolist()))))
                aligns[run] = dict(history=qm.history, weights=qm.weights().tolist())
            else:
                del qm

    raw = pd.DataFrame(rows); raw.to_csv(os.path.join(out, "per_run_metrics.csv"), index=False)
    order = list(classical_models(0)) + list(QUANTUM)
    summ = raw.groupby("model").agg(["mean", "std"]).drop(columns="run").reindex(order)
    tbl = pd.DataFrame({c: [f"{summ.loc[m, (c, 'mean')]:.2f} ± {summ.loc[m, (c, 'std')]:.2f}" if c not in ("roc_auc", "pr_auc")
                            else f"{summ.loc[m, (c, 'mean')]:.4f} ± {summ.loc[m, (c, 'std')]:.4f}" for m in order]
                        for c in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]}, index=order)
    tbl.to_csv(os.path.join(out, "table_comparison.csv")); print("\n", tbl.to_string())
    cm = pd.DataFrame(cms); cm["correct"] = cm.TN + cm.TP; cm.to_csv(os.path.join(out, "table_confusion_qfo.csv"), index=False)
    pd.DataFrame(timing).to_csv(os.path.join(out, "timing.csv"), index=False)
    json.dump(aligns, open(os.path.join(out, "qfo_training_history.json"), "w"))

    # ---- statistics: QFO vs strongest classical baseline (by mean test accuracy)
    classical = list(classical_models(0))
    best_cl = summ.loc[classical, ("accuracy", "mean")].idxmax()
    st = []
    for run in seeds:
        b, c, p = mcnemar_exact(y_te, preds[("QFO (proposed)", run)], preds[(best_cl, run)])
        st.append(dict(run=run, comparator=best_cl, qfo_only_correct=b, comparator_only_correct=c, mcnemar_p=p))
    acc_q = raw[raw.model == "QFO (proposed)"].sort_values("run").accuracy.values
    acc_c = raw[raw.model == best_cl].sort_values("run").accuracy.values
    tt = stats.ttest_rel(acc_q, acc_c) if len(seeds) > 1 and np.std(acc_q - acc_c) > 0 else None
    pd.DataFrame(st).to_csv(os.path.join(out, "stats_mcnemar.csv"), index=False)
    json.dump(dict(comparator=best_cl, paired_t_p=None if tt is None else float(tt.pvalue),
                   mean_diff_pp=float(np.mean(acc_q - acc_c))), open(os.path.join(out, "stats_paired.json"), "w"), indent=2)

    # ---- ablation
    if not a.skip_ablation:
        ab = []
        for run in seeds:
            for name, spec in ABLATION.items():
                if spec is None:
                    acc = raw[(raw.model == "QFO (proposed)") & (raw.run == run)].accuracy.item()
                elif spec[0] == "standard":
                    acc = raw[(raw.model == "Standard Quantum-Kernel SVM") & (raw.run == run)].accuracy.item()
                else:
                    mode, ent, tm = spec; T = max(1, int(round(a.T * tm)))
                    qm = QuantumKernelModel(n_q, d, T, mode=mode, entangle=ent, epochs=a.epochs, lr=a.lr, seed=run, verbose=False).fit(Z_tr, y_tr, Z_va, y_va)
                    acc = metrics(y_te, qm.decision_function(Z_te))[0]["accuracy"]; del qm
                ab.append(dict(config=name, run=run, accuracy=acc)); print(f"  ablation {name:55s} run {run}: {acc:.2f}")
        ab = pd.DataFrame(ab); ab.to_csv(os.path.join(out, "ablation_per_run.csv"), index=False)
        abs_ = ab.groupby("config", sort=False).accuracy.agg(["mean", "std"]); abs_.to_csv(os.path.join(out, "table_ablation.csv"))

    # ---- robustness (same trained models, noise on standardised test features)
    if not a.skip_robustness:
        rb = []; svm_rbf = clf_cache["SVM (RBF)"][0]
        for run in seeds:
            rng = np.random.default_rng(1000 + run)
            for s in NOISE:
                Xn = Xs_te + rng.normal(0, s, Xs_te.shape)
                acc_q = metrics(y_te, qfo_models[run].decision_function(angles(Xn, a.alpha)))[0]["accuracy"]
                acc_s = metrics(y_te, svm_rbf.decision_function(Xn))[0]["accuracy"]
                rb.append(dict(sigma=s, run=run, qfo=acc_q, svm_rbf=acc_s))
        rb = pd.DataFrame(rb); rb.to_csv(os.path.join(out, "robustness_per_run.csv"), index=False)
        rb.groupby("sigma")[["qfo", "svm_rbf"]].agg(["mean", "std"]).to_csv(os.path.join(out, "table_robustness.csv"))

    make_figures(out, raw, order, cm, a)
    print(f"\nAll outputs written to {out}/")


def make_figures(out, raw, order, cm, a):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    g = raw.groupby("model").accuracy.agg(["mean", "std"]).reindex(order)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(range(len(g)), g["mean"], yerr=g["std"], capsize=3, color=["#4C72B0"] * 5 + ["#DD8452"] * 3 + ["#C44E52"])
    ax.set_xticks(range(len(g))); ax.set_xticklabels(g.index, rotation=30, ha="right", fontsize=8)
    lo = max(0, g["mean"].min() - 5); ax.set_ylim(lo, 100); ax.set_ylabel("Test accuracy (%)")
    ax.set_title(f"{a.dataset}: test accuracy, mean ± SD over {a.runs} runs"); fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_comparison.png"), dpi=300); plt.close(fig)

    fig, axs = plt.subplots(1, len(cm), figsize=(2.4 * len(cm), 2.4))
    axs = np.atleast_1d(axs)
    for axx, (_, r) in zip(axs, cm.iterrows()):
        M = np.array([[r.TN, r.FP], [r.FN, r.TP]]); axx.imshow(M, cmap="Blues")
        for i in range(2):
            for j in range(2): axx.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=9)
        axx.set_xticks([0, 1]); axx.set_yticks([0, 1]); axx.set_xlabel("Predicted"); axx.set_ylabel("True"); axx.set_title(f"Run {int(r.run)}")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_confusion_qfo.png"), dpi=300); plt.close(fig)

    p = os.path.join(out, "table_ablation.csv")
    if os.path.exists(p):
        ab = pd.read_csv(p, index_col=0)
        fig, ax = plt.subplots(figsize=(8, 3.6)); ax.bar(range(len(ab)), ab["mean"], yerr=ab["std"], capsize=3, color="#4C72B0")
        ax.set_xticks(range(len(ab))); ax.set_xticklabels([s.split(":")[0] for s in ab.index]); ax.set_ylabel("Test accuracy (%)")
        ax.set_ylim(max(0, ab["mean"].min() - 5), 100); ax.set_title(f"{a.dataset}: ablation"); fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_ablation.png"), dpi=300); plt.close(fig)
    p = os.path.join(out, "robustness_per_run.csv")
    if os.path.exists(p):
        rb = pd.read_csv(p).groupby("sigma")[["qfo", "svm_rbf"]].agg(["mean", "std"])
        fig, ax = plt.subplots(figsize=(5, 3.6))
        for col, lab in (("qfo", "QFO"), ("svm_rbf", "SVM (RBF)")):
            ax.errorbar(rb.index, rb[(col, "mean")], yerr=rb[(col, "std")], marker="o", capsize=3, label=lab)
        ax.set_xlabel("Gaussian noise σ (standardised features)"); ax.set_ylabel("Test accuracy (%)"); ax.legend()
        ax.set_title(f"{a.dataset}: robustness"); fig.tight_layout(); fig.savefig(os.path.join(out, "fig_robustness.png"), dpi=300); plt.close(fig)


if __name__ == "__main__":
    main()
