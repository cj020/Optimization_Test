"""FISTA for dwell times on a fixed candidate mesh.

The simultaneous loss is

    L(t) = J_dose(A t) + w_l2 * ||t||_2,    t >= 0

``J_dose`` is the hinge penalty in ``cost_function`` (target under-dose and
over-dose, OAR over-dose). ``A`` is the TG-43 influence matrix, Gy per second
of dwell time, so the dose on the objective voxels is linear in ``t``.

FISTA (Beck and Teboulle, 2009) minimises ``f + g`` when ``f`` has a Lipschitz
gradient and ``g`` has a proximal map. The hinges in ``J_dose`` are convex
but not differentiable, so each hinge is replaced by its Moreau envelope of
width ``mu_gy`` (a Huber ramp of that width, in Gy). The envelope converges
to the hinge as ``mu_gy`` goes to 0, and for one hinge of weight ``w`` it
lies at most ``w * mu_gy / 2`` below the hinge. The nonsmooth piece is

    g(t) = w_l2 * ||t||_2    for t >= 0,    +infinity otherwise.

Its proximal map is group soft-thresholding of the nonnegative part: every
positive component is scaled by the same factor, and the whole vector becomes
0 when its nonnegative part is shorter than the threshold. That is not
per-dwell soft-thresholding; a single dwell reaches 0 when the dose gradient
drives it there and the bound ``t >= 0`` keeps it there.

Dwell positions stay on the candidate mesh. Sliding a dwell along a catheter
is the search IPSA does, and it is not a proximal step.

The times returned are the iterate with the smallest true simultaneous loss
(the original hinges, not the envelope).
"""

import time

import numpy as np

from cost_function import active_objectives
from dose_contribution import dose_influence_matrix
from simultaneous_loss import copy_simultaneous_loss_params


FISTA_DEFAULTS = {
    # Safety cap. The loop also stops when the dwell-time step is small.
    "max_iterations": 2000,
    # Relative change ||t_new - t|| / max(1, ||t_new||).
    "tol": 1e-6,
    # Consecutive iterations inside ``tol`` before stopping.
    "patience": 3,
    # Width (Gy) of the Huber ramp that smooths each dose hinge.
    "mu_gy": 0.05,
    "backtrack_eta": 2.0,
    "backtrack_max": 40,
    # Power iteration underestimates the largest curvature slightly.
    "lipschitz_inflate": 1.05,
    "power_iterations": 40,
    # O'Donoghue & Candes adaptive restart.
    "restart": True,
    "verbose": False,
    "verbose_every": 50,
    # Float32 influence matrix. Above this, stop instead of allocating it.
    "influence_max_bytes": 3e9,
}


def prox_dwell_l2(v, threshold):
    """Prox of ``threshold * ||x||_2`` on ``x >= 0``.

    ``threshold`` is ``step_size * w_l2``. Negative components of ``v`` are
    set to 0, then the remaining vector is scaled by
    ``(1 - threshold / ||v_+||)_+``.
    """
    u = np.maximum(np.asarray(v, dtype=np.float64), 0.0)
    if threshold <= 0.0:
        return u
    nrm = float(np.linalg.norm(u))
    if nrm <= threshold or nrm == 0.0:
        return np.zeros_like(u)
    return (1.0 - threshold / nrm) * u


def _resolve_fista_params(params):
    resolved = dict(FISTA_DEFAULTS)
    if params:
        resolved.update(params)
    return resolved


def _hinge_envelope(z, mu):
    """Moreau envelope of ``max(z, 0)`` and its derivative, width ``mu``."""
    z = np.asarray(z, dtype=np.float64)
    value = np.empty_like(z)
    deriv = np.empty_like(z)
    ramp = (z > 0.0) & (z < mu)
    above = z >= mu
    value[:] = 0.0
    deriv[:] = 0.0
    if np.any(ramp):
        zr = z[ramp]
        value[ramp] = (zr * zr) / (2.0 * mu)
        deriv[ramp] = zr / mu
    if np.any(above):
        value[above] = z[above] - 0.5 * mu
        deriv[above] = 1.0
    return value, deriv


def _empty_terms():
    return []


def _normalize_terms(terms, n_rows):
    """Copy objective terms and check their voxel rows."""
    out = []
    for term in terms:
        rows = np.asarray(term["rows"], dtype=np.int64).reshape(-1)
        if rows.size and (np.any(rows < 0) or np.any(rows >= n_rows)):
            raise IndexError("Objective row is outside the influence matrix.")
        lo = term.get("lo")
        hi = term.get("hi")
        out.append({
            "rows": rows,
            "lo": None if lo is None else float(lo),
            "hi": None if hi is None else float(hi),
            "w_lo": float(term.get("w_lo") or 0.0),
            "w_hi": float(term.get("w_hi") or 0.0),
        })
    return out


def _smooth_and_true(dose, terms, mu):
    """Smoothed dose penalty, true hinge penalty, and d(smoothed)/d(dose).

    ``dose`` is the vector ``A @ t`` on the union of objective voxels.
    """
    f = 0.0
    true_j = 0.0
    g = np.zeros(dose.shape[0], dtype=np.float64)
    for term in terms:
        rows = term["rows"]
        if rows.size == 0:
            continue
        d = dose[rows]
        w_lo, w_hi = term["w_lo"], term["w_hi"]
        if term["lo"] is not None and w_lo > 0.0:
            z = term["lo"] - d
            val, deriv = _hinge_envelope(z, mu)
            f += w_lo * float(val.sum())
            true_j += w_lo * float(np.maximum(z, 0.0).sum())
            g[rows] += w_lo * (-deriv)
        if term["hi"] is not None and w_hi > 0.0:
            z = d - term["hi"]
            val, deriv = _hinge_envelope(z, mu)
            f += w_hi * float(val.sum())
            true_j += w_hi * float(np.maximum(z, 0.0).sum())
            g[rows] += w_hi * deriv
    return f, true_j, g


def _curvature(n_rows, terms, mu):
    """Upper bound on d²(smoothed J) / d(dose)² at each voxel."""
    curve = np.zeros(n_rows, dtype=np.float64)
    for term in terms:
        c = 0.0
        if term["lo"] is not None and term["w_lo"] > 0.0:
            c += term["w_lo"]
        if term["hi"] is not None and term["w_hi"] > 0.0:
            c += term["w_hi"]
        if c > 0.0 and term["rows"].size:
            curve[term["rows"]] += c / mu
    return curve


def _lipschitz(A, curvature, n_iter):
    """Largest eigenvalue of ``A.T @ diag(curvature) @ A``."""
    n = A.shape[1]
    if n == 0 or not np.any(curvature > 0.0):
        return 0.0
    rng = np.random.default_rng(0)
    v = rng.normal(size=n)
    v /= np.linalg.norm(v)
    lam = 0.0
    for _ in range(int(n_iter)):
        weighted = curvature * np.asarray(A @ v, dtype=np.float64)
        w = np.asarray(A.T @ weighted, dtype=np.float64)
        nrm = float(np.linalg.norm(w))
        if nrm <= 0.0 or not np.isfinite(nrm):
            return 0.0
        v = w / nrm
        Av = np.asarray(A @ v, dtype=np.float64)
        lam = float(np.dot(Av, curvature * Av))
    return max(lam, 0.0)


def _true_loss(true_j, t, w_l2):
    return float(true_j) + float(w_l2) * float(np.linalg.norm(t))


def fista_times(A, t_init, terms, w_l2, fista_params=None):
    """Run FISTA on ``L(t) = J_dose(A t) + w_l2 * ||t||_2``, ``t >= 0``.

    Parameters
    ----------
    A : (M, N) array
        Dose (Gy) per second on the objective voxels.
    t_init : (N,) array
        Starting dwell times (s). Negative entries are clipped to 0.
    terms : list of dict
        Each dict has ``rows`` (indices into the rows of ``A``), ``lo``,
        ``hi``, ``w_lo``, ``w_hi``. ``lo`` / ``hi`` are ``None`` when that
        hinge is off. Rows of one term must be unique.
    w_l2 : float
        Weight on ``||t||_2``.
    fista_params : dict or None
        Overrides for ``FISTA_DEFAULTS``.

    Returns
    -------
    times : (N,) array
        Iterate with the smallest true hinge loss.
    history : dict
        Per-iteration true loss, the Lipschitz estimate, and the stop reason.
    """
    cfg = _resolve_fista_params(fista_params)
    mu = float(cfg["mu_gy"])
    if mu <= 0.0:
        raise ValueError("mu_gy must be > 0.")
    w_l2 = float(w_l2)
    if w_l2 < 0.0:
        raise ValueError("w_l2 must be >= 0.")
    eta = float(cfg["backtrack_eta"])
    if eta <= 1.0:
        raise ValueError("backtrack_eta must be > 1.")

    A = np.asarray(A)
    if A.ndim != 2:
        raise ValueError("A must have shape (n_voxels, n_dwells).")
    t = np.maximum(np.asarray(t_init, dtype=np.float64).reshape(-1), 0.0)
    n_vox, n_dwells = A.shape
    if t.shape[0] != n_dwells:
        raise ValueError("t_init must have one dwell time per column of A.")
    terms = _normalize_terms(terms, n_vox)

    verbose = bool(cfg["verbose"])
    every = max(1, int(cfg["verbose_every"]))
    max_iter = int(cfg["max_iterations"])
    tol = float(cfg["tol"])
    patience = int(cfg["patience"])
    restart = bool(cfg["restart"])

    curvature = _curvature(n_vox, terms, mu)
    lip = _lipschitz(A, curvature, cfg["power_iterations"])
    L_est = max(lip * float(cfg["lipschitz_inflate"]), 1e-12)

    def dose_of(times):
        return np.asarray(A @ times, dtype=np.float64)

    dose = dose_of(t)
    f_val, j_val, _ = _smooth_and_true(dose, terms, mu)
    true0 = _true_loss(j_val, t, w_l2)
    best_t = t.copy()
    best_true = true0
    best_j = float(j_val)
    y = t.copy()
    theta = 1.0
    stable = 0
    n_backtracks = 0
    stop_reason = "max_iterations"
    f_new = f_val
    history_loss = [true0]

    if verbose:
        print(f"    Lipschitz estimate : {L_est:.6g}")
        print(f"    Initial true loss  : {true0:.6g}")

    t_start = time.time()
    k_done = 0
    for k in range(max_iter):
        k_done = k + 1
        dose_y = dose_of(y)
        f_y, _, g_dose = _smooth_and_true(dose_y, terms, mu)
        grad = np.asarray(A.T @ g_dose, dtype=np.float64)
        accepted = False
        t_new = t
        f_new = f_y
        j_new = j_val
        for _trial in range(int(cfg["backtrack_max"])):
            alpha = 1.0 / L_est
            t_new = prox_dwell_l2(y - alpha * grad, alpha * w_l2)
            diff = t_new - y
            f_new, j_new, _ = _smooth_and_true(dose_of(t_new), terms, mu)
            predicted = (f_y + float(np.dot(grad, diff))
                         + 0.5 * L_est * float(np.dot(diff, diff)))
            if f_new <= predicted + 1e-8 * (1.0 + abs(f_y)):
                accepted = True
                break
            L_est *= eta
            n_backtracks += 1
        if not accepted:
            raise RuntimeError(
                "FISTA backtracking did not find a Lipschitz step. "
                f"Last estimate was {L_est:.6g}."
            )

        true_new = _true_loss(j_new, t_new, w_l2)
        if not np.isfinite(true_new):
            raise RuntimeError("FISTA produced a non-finite loss.")
        history_loss.append(true_new)
        if true_new < best_true:
            best_true = true_new
            best_j = float(j_new)
            best_t = t_new.copy()

        step = float(np.linalg.norm(t_new - t))
        scale = max(1.0, float(np.linalg.norm(t_new)))
        if step / scale < tol:
            stable += 1
        else:
            stable = 0

        # Gradient-scheme restart: momentum is pointing back uphill.
        if restart and float(np.dot(y - t_new, t_new - t)) > 0.0:
            y = t_new.copy()
            theta = 1.0
        else:
            theta_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * theta * theta))
            beta = (theta - 1.0) / theta_next
            y = t_new + beta * (t_new - t)
            theta = theta_next
        t = t_new

        if verbose and (k_done == 1 or k_done % every == 0):
            print(f"    iter {k_done:4d}  true {true_new:.6g}  "
                  f"best {best_true:.6g}  step {step / scale:.3e}")

        if stable >= patience:
            stop_reason = "tolerance"
            break

    final_t = t.copy()
    final_smooth = float(f_new) + w_l2 * float(np.linalg.norm(final_t))

    if verbose and (k_done % every != 0):
        print(f"    iter {k_done:4d}  true {history_loss[-1]:.6g}  "
              f"best {best_true:.6g}")

    peak = float(np.max(best_t)) if best_t.size else 0.0
    if peak > 0.0:
        best_t = best_t.copy()
        best_t[best_t < 1e-12 * peak] = 0.0
        # Recompute so the reported loss matches the snapped times.
        _, best_j, _ = _smooth_and_true(dose_of(best_t), terms, mu)
        best_true = _true_loss(best_j, best_t, w_l2)

    elapsed = time.time() - t_start
    history = {
        "loss": history_loss,
        "best_true_loss": best_true,
        "best_J": float(best_j),
        "best_P_l2": best_true - float(best_j),
        "initial_true_loss": true0,
        "lipschitz": float(L_est),
        "lipschitz_power": float(lip),
        "mu_gy": mu,
        "w_l2": w_l2,
        "n_iterations": k_done,
        "n_backtracks": n_backtracks,
        "elapsed_s": elapsed,
        "stop_reason": stop_reason,
        "stop_detail": (
            f"dwell-time step < {tol:g} for {patience} iterations"
            if stop_reason == "tolerance"
            else f"reached {max_iter} iterations"
        ),
        "n_active": int(np.sum(best_t > 0.0)),
        "final_t": final_t,
        "final_smooth_loss": final_smooth,
    }
    if verbose:
        print(f"    Stopped ({stop_reason}): {history['stop_detail']}")
        print(f"    Best true loss     : {best_true:.6g}  "
              f"(J {best_j:.6g}, P_l2 {history['best_P_l2']:.6g})")
        print(f"    Active dwells      : {history['n_active']} / {n_dwells}")
        print(f"    FISTA time         : {elapsed:.2f} s")
    return best_t, history


def _objective_layout(masks, ctv_names, oar_names, shape, rx_params):
    """Union of objective voxels and the hinge terms on that union."""
    objectives = active_objectives(masks, ctv_names, oar_names, rx_params)
    union = np.zeros(shape, dtype=bool)
    for obj in objectives:
        union |= masks[obj["name"]]
    terms = []
    for obj in objectives:
        rows = np.flatnonzero(masks[obj["name"]][union])
        terms.append({
            "rows": rows,
            "lo": obj["lo"],
            "hi": obj["hi"],
            "w_lo": obj["w_lo"] if obj["lo"] is not None else 0.0,
            "w_hi": obj["w_hi"] if obj["hi"] is not None else 0.0,
        })
    return union, terms


def run_fista(dwell_positions, dwell_directions, dwell_times,
              masks, ctv_names, oar_names,
              volume, spacing, origin,
              L, S_k, Lambda,
              rx_params=None, loss_params=None, fista_params=None,
              n_workers=None):
    """Optimise dwell times with FISTA. Positions stay on the candidate mesh.

    Parameters match ``run_ipsa`` except that there is no position move and
    no initial dose grid: the influence matrix is built here.

    Returns
    -------
    optimized_times : (N,) array
    history : dict
    """
    cfg = _resolve_fista_params(fista_params)
    verbose = bool(cfg["verbose"])
    loss_params = copy_simultaneous_loss_params(loss_params)
    w_l2 = float(loss_params["w_l2"])
    t0 = np.asarray(dwell_times, dtype=np.float64).reshape(-1)
    positions = np.asarray(dwell_positions, dtype=np.float64)
    directions = np.asarray(dwell_directions, dtype=np.float64)
    if len(positions) != len(t0) or len(directions) != len(t0):
        raise ValueError("positions, directions, and dwell times must agree.")

    print(f"\n{'='*70}")
    print("FISTA OPTIMISATION (dwell time, fixed mesh, simultaneous loss)")
    print(f"{'='*70}")
    print("  f = Huber envelope of J_dose, width "
          f"{float(cfg['mu_gy']):.4g} Gy")
    print(f"  g = w_l2 * ||t||_2 on t >= 0,  w_l2 = {w_l2:.4g}")
    print(f"  Candidate mesh vertices : {len(t0)}")

    if len(t0) == 0:
        raise ValueError("FISTA needs at least one candidate dwell.")

    union, terms = _objective_layout(
        masks, ctv_names, oar_names, volume.shape, rx_params,
    )
    n_vox = int(union.sum())
    if n_vox == 0:
        print("  No objective voxels. The L2 term drives every dwell time to 0.")
        times = np.zeros_like(t0) if w_l2 > 0.0 else np.maximum(t0, 0.0)
        history = {
            "loss": [0.0],
            "best_true_loss": 0.0,
            "best_J": 0.0,
            "best_P_l2": 0.0,
            "initial_true_loss": 0.0,
            "n_iterations": 0,
            "elapsed_s": 0.0,
            "stop_reason": "no_objectives",
            "stop_detail": "no objective voxels",
            "n_active": int(np.sum(times > 0.0)),
            "mu_gy": float(cfg["mu_gy"]),
            "w_l2": w_l2,
        }
        return times, history

    nbytes = 4.0 * n_vox * len(t0)
    max_bytes = float(cfg["influence_max_bytes"])
    print(f"  Objective voxels        : {n_vox}")
    print(f"  Influence matrix        : {nbytes / 1e6:.0f} MB")
    if nbytes > max_bytes:
        raise ValueError(
            f"Influence matrix would need {nbytes / 1e9:.1f} GB "
            f"(limit {max_bytes / 1e9:.1f} GB). Use a coarser calculation "
            "grid, or raise fista_params['influence_max_bytes']."
        )
    A = dose_influence_matrix(
        positions, directions, np.nonzero(union), volume,
        spacing, origin, L, S_k, Lambda,
        n_workers=n_workers, verbose=verbose,
    )
    inner = dict(cfg)
    inner["verbose"] = verbose
    times, history = fista_times(A, t0, terms, w_l2, inner)

    print(f"\n  FISTA completed in {history['elapsed_s']:.2f}s "
          f"({history['n_iterations']} iterations, "
          f"{history['n_backtracks']} backtracks)")
    print(f"  Stopped ({history['stop_reason']}): {history['stop_detail']}")
    print(f"  True loss L : {history['best_true_loss']:.2f}  "
          f"(initial {history['initial_true_loss']:.2f})")
    if abs(history["initial_true_loss"]) > 1e-12:
        reduction = (1.0 - history["best_true_loss"] / history["initial_true_loss"]) * 100.0
        print(f"  Reduction   : {reduction:.1f}%")
    print(f"  Active dwells : {history['n_active']} / {len(t0)} mesh vertices")
    return times, history


def self_check():
    """Check the proximal map, a known 1-D minimum, and a TG-43 grid."""
    from dose_contribution import dose_contribution
    from simultaneous_loss import evaluate_simultaneous_loss

    # Group soft-threshold: scale the nonnegative part, or zero it out.
    v = np.array([0.3, -0.2, 0.4])
    got = prox_dwell_l2(v, 0.1)
    expect = 0.8 * np.array([0.3, 0.0, 0.4])
    if not np.allclose(got, expect):
        raise AssertionError(f"prox scale: {got} != {expect}")
    if np.any(prox_dwell_l2(v, 1.0) != 0.0):
        raise AssertionError("prox should zero a vector inside the threshold.")

    # One dwell, one target voxel. Smoothed minimum is analytic.
    mu = 0.05
    a, d_p, w, lam = 2.0, 4.0, 3.0, 1.0
    z_star = lam * mu / (w * a)          # 0.008333...
    t_star = (d_p - z_star) / a          # 1.995833...
    A = np.array([[a]])
    terms = [{"rows": [0], "lo": d_p, "hi": None, "w_lo": w, "w_hi": 0.0}]
    t_hat, hist = fista_times(
        A, np.array([1.0]), terms, lam,
        {"mu_gy": mu, "tol": 1e-12, "max_iterations": 2000, "verbose": False},
    )
    # The last iterate matches the analytic minimiser of the envelope.
    # The returned time is the iterate with the best hinge loss. A point
    # slightly past the kink can score better on that hinge than the
    # envelope minimiser does.
    t_final = float(hist["final_t"][0])
    if abs(t_final - t_star) > 1e-4:
        raise AssertionError(
            f"1-D FISTA time {t_final:.6f} != analytic {t_star:.6f} "
            f"(loss {hist['best_true_loss']:.6f}, {hist['stop_reason']}, "
            f"{hist['n_iterations']} iters)"
        )
    # True hinge loss is minimised at t = 2 (loss 2). The envelope minimum
    # sits slightly below that, so its true loss is a little higher. The
    # returned time is whichever iterate scored best on the hinge.
    true_at_envelope = w * z_star + lam * t_star
    if hist["best_true_loss"] > true_at_envelope + 1e-6:
        raise AssertionError(
            f"best true loss {hist['best_true_loss']:.6f} is worse than "
            f"the envelope point ({true_at_envelope:.6f})"
        )
    if hist["best_true_loss"] > 2.02:
        raise AssertionError(
            f"best true loss {hist['best_true_loss']:.6f} is far from the "
            f"hinge minimum 2 at t = 2 (returned t = {float(t_hat[0]):.4f})"
        )
    if hist["best_true_loss"] > hist["initial_true_loss"]:
        raise AssertionError("1-D true loss increased.")
    summary_1d = (
        float(t_hat[0]), t_final, hist["best_true_loss"],
        hist["initial_true_loss"], hist["n_iterations"],
    )

    # Finite-difference check of the smoothed dose gradient, in the ramp.
    t_fd = np.array([1.99])
    _, _, g_dose = _smooth_and_true(A @ t_fd, _normalize_terms(terms, 1), mu)
    grad = float(np.asarray(A.T @ g_dose).reshape(-1)[0])
    eps = 1e-6
    fp, _, _ = _smooth_and_true(A @ (t_fd + eps), _normalize_terms(terms, 1), mu)
    fm, _, _ = _smooth_and_true(A @ (t_fd - eps), _normalize_terms(terms, 1), mu)
    fd = (fp - fm) / (2.0 * eps)
    if abs(grad - fd) > 1e-4:
        raise AssertionError(f"gradient {grad} != finite difference {fd}")

    # Two dwells: one only overdoses an OAR and must turn off.
    A2 = np.array([[1.0, 0.0],
                   [0.0, 1.0]])
    terms2 = [
        {"rows": [1], "lo": 2.0, "hi": None, "w_lo": 5.0, "w_hi": 0.0},
        {"rows": [0], "lo": None, "hi": 0.0, "w_lo": 0.0, "w_hi": 5.0},
    ]
    t2, hist2 = fista_times(
        A2, np.array([0.4, 0.4]), terms2, 0.01,
        {"mu_gy": mu, "tol": 1e-12, "max_iterations": 3000, "verbose": False},
    )
    if t2[0] > 1e-3 or abs(t2[1] - 1.9999) > 1e-2:
        raise AssertionError(f"expected [0, ~2], got {t2} (loss {hist2['best_true_loss']})")

    # Independent solver on the same smoothed objective.
    from scipy.optimize import minimize

    rng = np.random.default_rng(0)
    Ar = rng.random((30, 4))
    terms_r = [
        {"rows": np.arange(0, 20), "lo": 1.0, "hi": 3.0, "w_lo": 2.0, "w_hi": 1.0},
        {"rows": np.arange(20, 30), "lo": None, "hi": 0.8, "w_lo": 0.0, "w_hi": 4.0},
    ]
    w_r = 0.3
    mu_r = 0.1
    terms_n = _normalize_terms(terms_r, Ar.shape[0])

    def smooth_obj(t):
        f, _, g = _smooth_and_true(Ar @ t, terms_n, mu_r)
        nrm = float(np.linalg.norm(t))
        val = f + w_r * nrm
        jac = np.asarray(Ar.T @ g, dtype=np.float64)
        if nrm > 1e-12:
            jac = jac + w_r * t / nrm
        return val, jac

    t_ref0 = np.full(4, 0.2)
    ref = minimize(
        lambda x: smooth_obj(x)[0], t_ref0, jac=lambda x: smooth_obj(x)[1],
        method="L-BFGS-B", bounds=[(0.0, None)] * 4,
        options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 400},
    )
    if not ref.success:
        raise AssertionError(f"L-BFGS-B failed: {ref.message}")
    t_r, hist_r = fista_times(
        Ar, t_ref0, terms_r, w_r,
        {"mu_gy": mu_r, "tol": 1e-12, "max_iterations": 4000, "verbose": False},
    )
    fista_smooth = smooth_obj(hist_r["final_t"])[0]
    ref_smooth = float(ref.fun)
    scale = max(1.0, abs(ref_smooth))
    if abs(fista_smooth - ref_smooth) / scale > 1e-4:
        raise AssertionError(
            f"smoothed loss {fista_smooth:.6g} vs L-BFGS-B {ref_smooth:.6g}"
        )

    # Tiny TG-43 grid: FISTA's hinge must match evaluate_simultaneous_loss.
    shape = (11, 11, 11)
    volume = np.zeros(shape, dtype=np.float64)
    spacing = (2.0, 2.0, 2.0)
    origin = (-10.0, -10.0, -10.0)
    zz, yy, xx = np.mgrid[0:11, 0:11, 0:11]
    target = (zz - 5) ** 2 + (yy - 5) ** 2 + (xx - 5) ** 2 <= 4
    oar = (xx >= 8)
    masks = {"T": target, "O": oar}
    rx = {"objectives": [
        {"name": "T", "role": "Target", "enabled": True,
         "min_dose": 2.0, "min_weight": 2.0,
         "max_dose": 15.0, "max_weight": 1.0},
        {"name": "O", "role": "OAR", "enabled": True,
         "min_dose": None, "min_weight": 0.0,
         "max_dose": 1.0, "max_weight": 3.0},
    ]}
    positions = np.array([[0.0, 0.0, 0.0], [6.0, 0.0, 0.0]], dtype=np.float64)
    directions = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    t0 = np.array([0.05, 0.05])
    loss_params = {"w_l2": 0.05}
    times, hist = run_fista(
        positions, directions, t0, masks, ["T"], ["O"],
        volume, spacing, origin,
        L=3.5, S_k=10000.0, Lambda=1.113,
        rx_params=rx, loss_params=loss_params,
        fista_params={"max_iterations": 400, "verbose": False, "tol": 1e-6},
        n_workers=1,
    )
    dose_cgy = dose_contribution(
        positions, directions, times, volume, spacing, origin,
        L=3.5, S_k=10000.0, Lambda=1.113, n_workers=1, verbose=False,
    )
    total, breakdown = evaluate_simultaneous_loss(
        dose_cgy / 100.0, times, masks, ["T"], ["O"], rx, loss_params,
    )
    if abs(breakdown["J_dose"] - hist["best_J"]) > 1e-2 * max(1.0, abs(breakdown["J_dose"])):
        raise AssertionError(
            f"influence J {hist['best_J']:.4f} != grid J {breakdown['J_dose']:.4f}"
        )
    if abs(total - hist["best_true_loss"]) > 1e-2 * max(1.0, abs(total)):
        raise AssertionError(
            f"influence L {hist['best_true_loss']:.4f} != grid L {total:.4f}"
        )
    if np.any(times < 0.0):
        raise AssertionError("negative dwell time")
    if hist["best_true_loss"] > hist["initial_true_loss"] + 1e-4:
        raise AssertionError("TG-43 FISTA increased the true loss")

    print("\nFISTA self-check passed.")
    print(f"  1-D envelope time  : {summary_1d[1]:.6f} s  (analytic {t_star:.6f})")
    print(f"  1-D hinge-best time: {summary_1d[0]:.6f} s  "
          f"true loss {summary_1d[2]:.6f} from {summary_1d[3]:.6f} "
          f"in {summary_1d[4]} iterations")
    print(f"  OAR dwell shut off : [{t2[0]:.3e}, {t2[1]:.4f}] s")
    print(f"  vs L-BFGS-B        : smoothed loss {fista_smooth:.6f} "
          f"(reference {ref_smooth:.6f})")
    print(f"  TG-43 grid         : L {hist['initial_true_loss']:.2f} -> "
          f"{hist['best_true_loss']:.2f} "
          f"({hist['n_iterations']} iterations, "
          f"{hist['n_active']} active), "
          f"full-grid L {total:.2f}")


if __name__ == "__main__":
    self_check()
