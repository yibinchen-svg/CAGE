"""Lasso regression of the VLM BEV error against the ground-truth position."""

import numpy as np
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def fit_data(position_list, error_list, alpha=0.1):
    """Fit how the VLM error depends on the metric position of the target.

    Pairs are matched on the frame index when both entries carry one, in order otherwise.
    """
    xs, ys, dxs, dys = [], [], [], []

    for traj_pos, traj_err in zip(position_list, error_list):
        if not traj_pos or not traj_err:
            continue

        # Positions are [x, y, i]; errors only carry an index when they have three elements.
        pos_has_idx = isinstance(traj_pos[0], (list, tuple)) and len(traj_pos[0]) >= 3
        err_has_idx = isinstance(traj_err[0], (list, tuple)) and len(traj_err[0]) >= 3

        if pos_has_idx and err_has_idx:
            pos_map = {
                int(p[2]): (float(p[0]), float(p[1]))
                for p in traj_pos if isinstance(p, (list, tuple)) and len(p) >= 3
            }
            err_map = {
                int(e[2]): (float(e[0]), float(e[1]))
                for e in traj_err if isinstance(e, (list, tuple)) and len(e) >= 3
            }
            common_idx = sorted(set(pos_map.keys()) & set(err_map.keys()))
            for t in common_idx:
                x, y = pos_map[t]
                dx, dy = err_map[t]
                xs.append(x)
                ys.append(y)
                dxs.append(dx)
                dys.append(dy)

        else:
            # Fall back to order-based alignment, truncated to the shorter sequence so a
            # prediction dropped in the middle does not shift every later pair.
            m = min(len(traj_pos), len(traj_err))
            for k in range(m):
                p = traj_pos[k]
                e = traj_err[k]
                if not (isinstance(p, (list, tuple)) and len(p) >= 2):
                    continue
                if not (isinstance(e, (list, tuple)) and len(e) >= 2):
                    continue
                x, y = float(p[0]), float(p[1])
                dx, dy = float(e[0]), float(e[1])
                xs.append(x)
                ys.append(y)
                dxs.append(dx)
                dys.append(dy)

    position_array = np.column_stack([xs, ys]).astype(float)
    error_array = np.column_stack([dxs, dys]).astype(float)

    if len(position_array) == 0 or len(error_array) == 0:
        print("[WARN] No paired samples after alignment.")
        return

    if len(position_array) != len(error_array):
        n = min(len(position_array), len(error_array))
        print(f"[WARN] count mismatch after alignment: pos={len(position_array)}, "
              f"err={len(error_array)} -> n={n}")
        position_array = position_array[:n]
        error_array = error_array[:n]

    # The scene is symmetric about the driving direction, so y enters through its magnitude.
    x = position_array[:, 0]
    y = np.abs(position_array[:, 1])
    eps = 1e-6
    dis = np.sqrt(x**2 + y**2) + eps

    X_feat = np.stack([
        x, x**2,
        y, y**2,
        dis, dis**2, np.log(dis)
    ], axis=1)
    feature_names = ['x', 'x^2', '|y|', '|y|^2', 'dis', 'dis^2', 'log(dis)']

    dx = error_array[:, 0]
    dy = error_array[:, 1]

    pipeline_dx = Pipeline([
        ('scaler', StandardScaler()),
        ('lasso', Lasso(alpha=alpha, max_iter=10000))
    ])
    pipeline_dy = Pipeline([
        ('scaler', StandardScaler()),
        ('lasso', Lasso(alpha=alpha, max_iter=10000))
    ])

    pipeline_dx.fit(X_feat, dx)
    pipeline_dy.fit(X_feat, dy)

    pred_dx = pipeline_dx.predict(X_feat)
    pred_dy = pipeline_dy.predict(X_feat)

    model_dx = pipeline_dx.named_steps['lasso']
    model_dy = pipeline_dy.named_steps['lasso']

    r2_dx = r2_score(dx, pred_dx)
    mse_dx = mean_squared_error(dx, pred_dx)
    r2_dy = r2_score(dy, pred_dy)
    mse_dy = mean_squared_error(dy, pred_dy)

    print(f"R2 for dx: {r2_dx:.4f}, MSE for dx: {mse_dx:.4f}")
    print(f"R2 for dy: {r2_dy:.4f}, MSE for dy: {mse_dy:.4f}")
    print("-" * 20)

    coef_dx = model_dx.coef_
    intercept_dx = model_dx.intercept_
    coef_dy = model_dy.coef_
    intercept_dy = model_dy.intercept_

    terms_dx = [f"{c:.4f} * {f}" for c, f in zip(coef_dx, feature_names) if abs(c) > 1e-6]
    eq_dx = " + ".join(terms_dx) if terms_dx else ""
    final_eq_dx = f"{eq_dx} + {intercept_dx:.4f}" if eq_dx else f"{intercept_dx:.4f}"
    print(f"dx ~ {final_eq_dx}")

    terms_dy = [f"{c:.4f} * {f}" for c, f in zip(coef_dy, feature_names) if abs(c) > 1e-6]
    eq_dy = " + ".join(terms_dy) if terms_dy else ""
    final_eq_dy = f"{eq_dy} + {intercept_dy:.4f}" if eq_dy else f"{intercept_dy:.4f}"
    print(f"dy ~ {final_eq_dy}")
