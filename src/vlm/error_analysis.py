"""Statistics of the per-frame BEV errors produced by the VLM stage."""

import numpy as np


def analyze_errors(errors):
    """Summarise start, end and overall error spread plus the per-trajectory ADE.

    ``errors`` holds one ``(T, 2)`` sequence of metric errors per trajectory.
    """
    results = {}

    start_points = np.array([error[0] for error in errors])
    mean_start_xy = np.mean(start_points, axis=0)
    var_start_xy = np.var(start_points, axis=0)

    dist_start = np.linalg.norm(start_points, axis=1)
    mean_dist_start = np.mean(dist_start)
    var_dist_start = np.var(dist_start)

    results['start_point_analysis'] = {
        'x_mean': mean_start_xy[0], 'x_variance': var_start_xy[0],
        'y_mean': mean_start_xy[1], 'y_variance': var_start_xy[1],
        'distance__mean': mean_dist_start,
        'distance_variance': var_dist_start
    }

    end_points = np.array([error[-1] for error in errors])
    mean_end_xy = np.mean(end_points, axis=0)
    var_end_xy = np.var(end_points, axis=0)

    dist_end = np.linalg.norm(end_points, axis=1)
    mean_dist_end = np.mean(dist_end)
    var_dist_end = np.var(dist_end)

    results['end_point_analysis'] = {
        'x_mean': mean_end_xy[0], 'x_variance': var_end_xy[0],
        'y_mean': mean_end_xy[1], 'y_variance': var_end_xy[1],
        'distance_mean': mean_dist_end,
        'distance_variance': var_dist_end
    }

    all_points = np.vstack(errors)
    mean_all_xy = np.mean(all_points, axis=0)
    var_all_xy = np.var(all_points, axis=0)

    dist_all = np.linalg.norm(all_points, axis=1)
    mean_dist_all = np.mean(dist_all)
    var_dist_all = np.var(dist_all)

    results['overall_analysis'] = {
        'x_mean': mean_all_xy[0], 'x_variance': var_all_xy[0],
        'y_mean': mean_all_xy[1], 'y_variance': var_all_xy[1],
        'distance_mean': mean_dist_all,
        'distance_variance': var_dist_all
    }

    ade_list = []

    for error in errors:
        distances = np.linalg.norm(error, axis=1)
        ade = np.mean(distances)
        ade_list.append(ade)

    variance_of_ade = np.var(ade_list)

    results['ade_analysis'] = {
        'per_trajectory_ADE_variance': variance_of_ade
    }

    return results
