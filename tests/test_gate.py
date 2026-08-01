import numpy as np
from eager.gate import gate_decision, simulate_cost, sweep_tau

def test_gate_decision():
    assert gate_decision(0.8, 0.6) == "apply"
    assert gate_decision(0.5, 0.6) == "defer"

def test_cost_all_deferred():
    confs = np.zeros(10)
    correct = np.ones(10, dtype=bool)
    # tau=1.0 -> all defer -> cost = lam_defer
    assert abs(simulate_cost(confs, correct, 1.01, 1.0, 0.2) - 0.2) < 1e-9

def test_sweep_picks_min():
    rng = np.random.default_rng(0)
    confs = rng.uniform(size=200)
    correct = confs > 0.5           # higher conf tends correct
    best, table = sweep_tau(confs, correct, np.linspace(0.1, 0.9, 9), 1.0, 0.2)
    assert 0.1 <= best <= 0.9
    assert min(r["cost"] for r in table) == table[[r["tau"] for r in table].index(best)]["cost"]
