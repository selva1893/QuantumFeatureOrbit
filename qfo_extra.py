#!/usr/bin/env python3
"""
Additional experiments requested in review of the QuantumFeatureOrbit paper.
Run it next to qfo_experiments.py (it imports the model code from there).

Parts (choose with --parts; default: all five)
  reg     QFO with an entropy penalty on the aggregation weights, to test whether
          the intermediate orbit stages help once the weights cannot collapse.
          loss = -alignment + lam*||Theta||^2 - beta * H(softmax(gamma)),  beta in --betas
  noent   Entanglement control: no CNOT gates anywhere, but one feature per qubit
          (n = d qubits, one encoding round), so no feature information is lost.
          Separates the effect of entanglement from the feature-sum effect in ablation A4.
  robust  Gaussian-noise robustness of XGBoost and random forest (and the RBF SVM),
          with exactly the same noise draws as the main robustness experiment.
  kalign  How similar the quantum kernels are to classical RBF kernels: centred kernel alignment
          between each quantum kernel and RBF kernels over a grid of bandwidths, on 2,000 training points.
          Tests the paper's explanation that the low-bandwidth quantum kernels behave like smooth classical kernels.
  splits  Five different stratified 70:15:15 splits (split seeds 0-4), one run each, for
          QFO, trainable quantum kernel, standard quantum kernel, RBF SVM, random forest
          and XGBoost, so that variability includes partition-to-partition variation.

Usage (Colab):
  python qfo_extra.py --dataset banknote                 # about 5-10 min
  python qfo_extra.py --dataset magic                    # about 1.5 h on a Colab CPU
  python qfo_extra.py --dataset magic --parts reg noent  # run parts separately if you like
Results go to results_extra/<dataset>/ ; zip that folder and send it back.
"""
import argparse, json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import qfo_experiments as Q
from qfo_experiments import (QuantumKernelModel, QFOCircuit, load_dataset, split_70_15_15, angles, metrics,
                             classical_models, tune, scores_of, NOISE)

ALPHA = {"magic": 0.1, "banknote": 0.05}      # values selected on validation in the main run
NQ = {"magic": 5, "banknote": 4}


class EntropyQFO(QuantumKernelModel):
    """QFO whose alignment loss also rewards spread-out aggregation weights."""
    def __init__(self, *a, beta=0.1, **k):
        super().__init__(*a, mode="qfo", **k); self.beta = beta

    def fit_kernel(self, Z_tr, y_tr, Z_va, y_va):
        rng = np.random.default_rng(self.seed)
        theta = self.theta.clone().requires_grad_(True); gamma = self.gamma.clone().requires_grad_(True)
        opt = torch.optim.Adam([theta, gamma], lr=self.lr)
        ytr = torch.tensor(2 * y_tr - 1, dtype=torch.float64)
        vi = rng.choice(len(y_va), min(len(y_va), 500), replace=False)
        Zv, yv = torch.tensor(Z_va[vi]), torch.tensor(2 * y_va[vi] - 1, dtype=torch.float64)
        best = (-np.inf, self.theta.clone(), self.gamma.clone())
        for ep in range(self.epochs):
            for _ in range(self.spe):
                idx = np.concatenate([rng.choice(np.where(y_tr == c)[0], self.batch // 2, replace=False) for c in (0, 1)])
                K = self._kernel(torch.tensor(Z_tr[idx]), None, theta, gamma)
                w = torch.softmax(gamma, 0); H = -(w * torch.log(w + 1e-12)).sum()
                loss = -self.alignment(K, ytr[idx]) + self.lam * (theta ** 2).sum() - self.beta * H
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                va = self.alignment(self._kernel(Zv, None, theta, gamma), yv).item()
            self.history.append(va)
            if va > best[0]:
                best = (va, theta.detach().clone(), gamma.detach().clone())
        self.best_val_alignment, self.theta, self.gamma = best
        return self


class ProductQFO(QuantumKernelModel):
    """No entanglement and one feature per qubit: the state is a product state, so the kernel
    factorises over qubits and can be computed exactly without the 2^n statevector."""
    def __init__(self, d, T, **k):
        super().__init__(d, d, T, mode="qfo", entangle=False, **k)
        self.one = QFOCircuit(1, 1, T, entangle=False)

    @torch.no_grad()
    def states(self, Z):
        per = [self.one.orbit(torch.tensor(Z[:, k:k + 1]), self.theta[:, k:k + 1, :]) for k in range(self.circ.n)]
        return [torch.stack([per[k][t] for k in range(self.circ.n)], 1) for t in range(self.T + 1)]   # (B, d, 2)

    @torch.no_grad()
    def gram(self, SA, SB, chunk=2048):
        w = self.weights(); K = np.zeros((SA[0].shape[0], SB[0].shape[0]))
        for i in range(0, SA[0].shape[0], chunk):
            blk = 0
            for t in range(self.T + 1):
                if w[t] <= 1e-12: continue
                Kt = torch.ones(min(chunk, SA[0].shape[0] - i), SB[0].shape[0], dtype=torch.float64)
                for k in range(self.circ.n):
                    Kt *= (SA[t][i:i + chunk, k] @ SB[t][:, k].conj().T).abs() ** 2
                blk = blk + w[t].item() * Kt
            K[i:i + chunk] = blk.numpy()
        return K


def check_product(d, T, Z):
    """The factorised kernel must equal the full statevector kernel."""
    m = ProductQFO(d, T, seed=3, verbose=False)
    Kf = QuantumKernelModel.gram(m, QuantumKernelModel.states(m, Z), QuantumKernelModel.states(m, Z))
    Kp = m.gram(m.states(Z), m.states(Z))
    err = np.abs(Kf - Kp).max(); assert err < 1e-10, err
    return err


def prepare(X, y, split_seed, alpha):
    X_tr, X_va, X_te, y_tr, y_va, y_te = split_70_15_15(X, y, seed=split_seed)
    sc = StandardScaler().fit(X_tr)
    Xs = [sc.transform(v) for v in (X_tr, X_va, X_te)]
    return Xs, [angles(v, alpha) for v in Xs], (y_tr, y_va, y_te)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["magic", "banknote"], required=True)
    ap.add_argument("--csv"); ap.add_argument("--runs", type=int, default=5); ap.add_argument("--T", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=50); ap.add_argument("--alpha", type=float)
    ap.add_argument("--betas", type=float, nargs="+", default=[0.05, 0.2])
    ap.add_argument("--parts", nargs="+", default=["reg", "noent", "robust", "kalign", "splits"])
    ap.add_argument("--out", default="results_extra"); ap.add_argument("--synthetic", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    out = os.path.join(a.out, a.dataset); os.makedirs(out, exist_ok=True)
    alpha = a.alpha or ALPHA[a.dataset]; n_q = NQ[a.dataset]
    if a.synthetic:   # smoke test only
        rng = np.random.default_rng(0); d = 10 if a.dataset == "magic" else 4
        X = rng.normal(size=(600, d)); y = (X[:, 0] + X[:, 1] ** 2 + 0.3 * rng.normal(size=600) > 1).astype(int)
    else:
        X, y = load_dataset(a.dataset, a.csv)
    d = X.shape[1]; seeds = list(range(a.runs))
    (Xs_tr, Xs_va, Xs_te), (Z_tr, Z_va, Z_te), (y_tr, y_va, y_te) = prepare(X, y, 42, alpha)
    json.dump(dict(vars(a), alpha=alpha, n_qubits=n_q), open(os.path.join(out, "config_extra.json"), "w"), indent=2)

    def log(name, rows):
        df = pd.DataFrame(rows); df.to_csv(os.path.join(out, name), index=False); print(df.tail(len(seeds) * 2).to_string()); return df

    if "reg" in a.parts:
        rows = []
        for beta in a.betas:
            for run in seeds:
                t0 = time.time()
                m = EntropyQFO(n_q, d, a.T, beta=beta, epochs=a.epochs, seed=run, verbose=False).fit(Z_tr, y_tr, Z_va, y_va)
                met = metrics(y_te, m.decision_function(Z_te))[0]
                rows.append(dict(beta=beta, run=run, accuracy=met["accuracy"], roc_auc=met["roc_auc"], C=m.C,
                                 weights=json.dumps([round(v, 4) for v in m.weights().tolist()]), seconds=time.time() - t0))
                print(f"reg beta={beta} run {run}: acc {met['accuracy']:.2f}  weights {rows[-1]['weights']}")
        log("entropy_reg_per_run.csv", rows)

    if "noent" in a.parts:
        print("product-kernel check, max |difference| =", check_product(d, a.T, Z_tr[:40]))
        rows = []
        for run in seeds:
            m = ProductQFO(d, a.T, epochs=a.epochs, seed=run, verbose=False).fit(Z_tr, y_tr, Z_va, y_va)
            acc = metrics(y_te, m.decision_function(Z_te))[0]["accuracy"]
            rows.append(dict(config=f"No entanglement, {d} qubits, one feature per qubit", run=run, accuracy=acc,
                             weights=json.dumps([round(v, 4) for v in m.weights().tolist()])))
            print(f"noent run {run}: acc {acc:.2f}")
        log("ablation_noent_onefeature.csv", rows)

    if "robust" in a.parts:
        rows = []
        for run in seeds:
            models = {}
            for name, (make, grid) in classical_models(run).items():
                if name in ("Random Forest", "XGBoost", "SVM (RBF)"):
                    if name == "SVM (RBF)" and run > 0: models[name] = prev_svm; continue
                    models[name] = tune(make, grid, Xs_tr, y_tr, Xs_va, y_va)
                    if name == "SVM (RBF)": prev_svm = models[name]
            rng = np.random.default_rng(1000 + run)       # same draws as the main robustness experiment
            for s in NOISE:
                Xn = Xs_te + rng.normal(0, s, Xs_te.shape)
                for name, m in models.items():
                    rows.append(dict(sigma=s, run=run, model=name, accuracy=100 * accuracy_score(y_te, m.predict(Xn))))
            print(f"robust run {run} done")
        df = log("robustness_classical_per_run.csv", rows)
        df.groupby(["model", "sigma"]).accuracy.agg(["mean", "std"]).to_csv(os.path.join(out, "table_robustness_classical.csv"))

    if "kalign" in a.parts:
        from sklearn.metrics.pairwise import rbf_kernel
        from sklearn.model_selection import train_test_split
        sub = (np.arange(len(y_tr)) if len(y_tr) <= 2000 else
               train_test_split(np.arange(len(y_tr)), train_size=2000, stratify=y_tr, random_state=0)[0])
        H = np.eye(len(sub)) - 1.0 / len(sub)
        def cka(A, B):
            A, B = H @ A @ H, H @ B @ H
            return float((A * B).sum() / (np.linalg.norm(A) * np.linalg.norm(B)))
        quantum = {}
        m = QuantumKernelModel(n_q, d, a.T, mode="standard", seed=0, verbose=False)
        quantum["Standard Quantum-Kernel SVM"] = m.gram(m.states(Z_tr[sub]), m.states(Z_tr[sub]))
        for name, mode in (("Trainable Quantum Kernel", "trainable_qk"), ("QFO (proposed)", "qfo")):
            m = QuantumKernelModel(n_q, d, a.T, mode=mode, epochs=a.epochs, seed=0, verbose=False)
            m.fit_kernel(Z_tr, y_tr, Z_va, y_va)
            S = m.states(Z_tr[sub]); quantum[name] = m.gram(S, S)
        gammas = np.logspace(-3, 1, 25); Ytgt = np.outer(2 * y_tr[sub] - 1, 2 * y_tr[sub] - 1).astype(float)
        rows = []
        for name, Kq in quantum.items():
            al = [cka(Kq, rbf_kernel(Xs_tr[sub], gamma=g)) for g in gammas]
            k = int(np.argmax(al))
            rows.append(dict(kernel=name, best_rbf_gamma=gammas[k], cka_with_best_rbf=al[k],
                             cka_with_rbf_gamma_0_05=cka(Kq, rbf_kernel(Xs_tr[sub], gamma=0.05)),
                             cka_with_rbf_gamma_0_2=cka(Kq, rbf_kernel(Xs_tr[sub], gamma=0.2)),
                             target_alignment=cka(Kq, Ytgt)))
        for g in (0.05, 0.1, 0.2):
            rows.append(dict(kernel=f"RBF gamma={g}", target_alignment=cka(rbf_kernel(Xs_tr[sub], gamma=g), Ytgt)))
        log("kernel_similarity.csv", rows)

    if "splits" in a.parts:
        rows = []
        for sp in range(5):
            (s_tr, s_va, s_te), (z_tr, z_va, z_te), (a_tr, a_va, a_te) = prepare(X, y, sp, alpha)
            for name, mode in (("QFO (proposed)", "qfo"), ("Trainable Quantum Kernel", "trainable_qk"),
                               ("Standard Quantum-Kernel SVM", "standard")):
                m = QuantumKernelModel(n_q, d, a.T, mode=mode, epochs=a.epochs, seed=0, verbose=False).fit(z_tr, a_tr, z_va, a_va)
                rows.append(dict(split=sp, model=name, accuracy=metrics(a_te, m.decision_function(z_te))[0]["accuracy"]))
            for name, (make, grid) in classical_models(0).items():
                if name in ("SVM (RBF)", "Random Forest", "XGBoost"):
                    m = tune(make, grid, s_tr, a_tr, s_va, a_va)
                    rows.append(dict(split=sp, model=name, accuracy=100 * accuracy_score(a_te, m.predict(s_te))))
            print(f"split {sp}:", {r['model']: round(r['accuracy'], 2) for r in rows if r['split'] == sp})
        df = log("splits_per_split.csv", rows)
        piv = df.pivot(index="split", columns="model", values="accuracy")
        summ = piv.agg(["mean", "std"]).T
        summ["paired_t_p_vs_QFO"] = [np.nan if c == "QFO (proposed)" else stats.ttest_rel(piv["QFO (proposed)"], piv[c]).pvalue
                                     for c in summ.index]
        summ.to_csv(os.path.join(out, "table_splits.csv")); print(summ.round(4).to_string())
    print("\nDone. Zip the folder", out, "and send it back.")


if __name__ == "__main__":
    main()
