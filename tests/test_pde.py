import numpy as np

from universe.pdes import simulate_burgers
from symbolica.weak_sindy import weak_sindy


def test_weak_sindy_recovers_burgers():
    """Weak-form discovery should recover u_t = -u u_x + nu u_xx."""
    nu = 0.02
    x, t, U = simulate_burgers(nu=nu, L=2.0, Nx=128, T=1.5, Nt=60, seed=1)
    d = weak_sindy(x, t, U, nx_bumps=5, nt_bumps=5, threshold=0.05)
    coef = dict(d.terms)
    assert abs(coef.get("u*u_x", 0) - (-1.0)) < 0.1
    assert abs(coef.get("u_xx", 0) - nu) < 0.005
    # no significant spurious terms
    extras = {k: v for k, v in coef.items() if k not in ("u*u_x", "u_xx")}
    assert all(abs(v) < 0.05 for v in extras.values())


def test_weak_sindy_fisher_kpp():
    """Fisher-KPP: u_t = D u_xx + r u - r u^2 with parsimonious library."""
    from universe.pdes import simulate_fisher_kpp
    x, t, U = simulate_fisher_kpp(D=0.1, r=1.0, L=10.0, Nx=128, T=3.0,
                                  Nt=60, seed=4)
    d = weak_sindy(x, t, U, candidate_names=["u_xx", "u", "u^2"],
                   nx_bumps=6, nt_bumps=6, threshold=0.05)
    coef = dict(d.terms)
    assert abs(coef.get("u_xx", 0) - 0.1) < 0.02
    assert abs(coef.get("u", 0) - 1.0) < 0.1
    assert abs(coef.get("u^2", 0) - (-1.0)) < 0.1


def test_weak_sindy_noise_robust():
    """Weak formulation integrates noise out — recovery should survive."""
    nu = 0.01
    x, t, U = simulate_burgers(nu=nu, L=2.0, Nx=128, T=1.5, Nt=60, seed=2)
    rng = np.random.default_rng(3)
    Un = U + rng.normal(0, 0.002, size=U.shape)
    d = weak_sindy(x, t, Un, nx_bumps=5, nt_bumps=5, threshold=0.05)
    coef = dict(d.terms)
    assert abs(coef.get("u*u_x", 0) - (-1.0)) < 0.15
    assert abs(coef.get("u_xx", 0) - nu) < 0.01
