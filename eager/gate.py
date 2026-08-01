import numpy as np

def gate_decision(calibrated_conf, tau):
    return "apply" if calibrated_conf >= tau else "defer"

def simulate_cost(confs, correct, tau, lam_fp, lam_defer):
    confs = np.asarray(confs); correct = np.asarray(correct, dtype=bool)
    applied = confs >= tau
    deferred = ~applied
    fp = int((applied & ~correct).sum())
    df = int(deferred.sum())
    N = len(confs)
    return (lam_fp * fp + lam_defer * df) / N

def sweep_tau(confs, correct, taus, lam_fp, lam_defer):
    table = [{"tau": float(t), "cost": simulate_cost(confs, correct, t, lam_fp, lam_defer)}
             for t in taus]
    best = min(table, key=lambda r: r["cost"])["tau"]
    return best, table
