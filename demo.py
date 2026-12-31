"""Reproduce Table 3, Table 4 (MVTec AD / VisA), Eq. (1), and FPR@90% recall on CPU.

    python demo.py
"""
from pathlib import Path

import numpy as np

import calibrate as C

ROOT = Path(__file__).resolve().parent / "scores"


def run_benchmark(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = dict(np.load(ROOT / f"{name}.npz"))
    detectors = [str(d) for d in data["detectors"]]
    ref = data["ref"]
    test = data["test"]
    ref_cat = data["ref_category"]
    test_cat = data["test_category"]
    y = data["test_label"].astype(bool)
    nb_idx = data["neighbor_idx"]
    nb_dist = data["neighbor_dist"]

    cal = C.vica_from_neighbors(test, ref, nb_idx, nb_dist, weighted=False)
    cal_w = C.vica_from_neighbors(test, ref, nb_idx, nb_dist, weighted=True)
    grp = C.group_standardize(test, ref, test_cat, ref_cat)

    print(f"\n=== {name.upper()} (pooled across {len(data['categories'])} categories) ===")
    print(f"{'Detector':12s} | {'Baseline (AUC/AP/F1)':22s} | {'ViCA (AUC/AP/F1)':22s} | "
          f"{'Weighted':8s} | {'Label':8s} | {'FPR@90 (raw->ViCA)':18s}")
    print("-" * 105)

    fprs = []
    aucs_u, aucs_w = [], []
    for i, det in enumerate(detectors):
        r_auc, r_ap, r_f1 = 100 * C.auroc(test[i], y), 100 * C.average_precision(test[i], y), 100 * C.f1_max(test[i], y)
        v_auc, v_ap, v_f1 = 100 * C.auroc(cal[i], y), 100 * C.average_precision(cal[i], y), 100 * C.f1_max(cal[i], y)
        w_auc = 100 * C.auroc(cal_w[i], y)
        g_auc = 100 * C.auroc(grp[i], y)
        fr = 100 * C.fpr_at_recall(test[i], y, 90)
        fv = 100 * C.fpr_at_recall(cal[i], y, 90)
        fg = 100 * C.fpr_at_recall(grp[i], y, 90)
        fprs.append((fr, fv, fg))
        aucs_u.append(v_auc)
        aucs_w.append(w_auc)
        print(f"{det:12s} | {r_auc:6.2f} / {r_ap:5.2f} / {r_f1:5.2f} | "
              f"{v_auc:6.2f} / {v_ap:5.2f} / {v_f1:5.2f} | {w_auc:8.2f} | {g_auc:8.2f} | "
              f"{fr:5.2f}% -> {fv:5.2f}%")

    pooled, w_in, a_in, a_cross = C.decompose_pairs(test[5], test_cat, y)
    _, _, v_in, v_cross = C.decompose_pairs(cal[5], test_cat, y)
    print(f"Mean AUROC: ViCA={np.mean(aucs_u):.2f}%, ViCA-weighted={np.mean(aucs_w):.2f}%")
    print(f"Eq. (1) Dinomaly: within-pair share w={100*w_in:.1f}%, "
          f"A_in/A_cross {100*a_in:.2f}/{100*a_cross:.2f}% -> {100*v_in:.2f}/{100*v_cross:.2f}%")
    return np.array(fprs), np.array(aucs_u), np.array(aucs_w)


if __name__ == "__main__":
    all_fpr = []
    for ds in ("mvtec", "visa"):
        f, _, _ = run_benchmark(ds)
        all_fpr.append(f)
    fpr = np.concatenate(all_fpr, axis=0)
    raw, cal, grp = fpr.mean(axis=0)
    improved = int((fpr[:, 1] < fpr[:, 0]).sum())
    print(f"\n=== SUMMARY ACROSS ALL {len(fpr)} SETTINGS (MVTec AD + VisA) ===")
    print(f"Mean FPR@90% recall: Baseline {raw:.2f}% -> ViCA {cal:.2f}% "
          f"(product label: {grp:.2f}%), reduced in {improved}/{len(fpr)} settings")
