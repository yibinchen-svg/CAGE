"""Back-projecting VLM image predictions into the BEV frame and scoring them."""

import os

import numpy as np


def project_image_to_bev(u, v, d, K, calib):
    """Lift a pixel with metric depth to a camera point and project it to BEV."""
    fx = calib[0, 0]
    fy = calib[1, 1]
    cx = calib[0, 2]
    cy = calib[1, 2]

    X_c = (u - cx) * d / fx
    Y_c = (v - cy) * d / fy
    Z_c = d

    # Homogeneous camera point, ready for the projection matrix.
    p_camera_homogeneous = np.array([X_c, Y_c, Z_c, 1])

    # A single product with the 2x4 matrix K turns the camera point into BEV coordinates.
    p_bev = K @ p_camera_homogeneous

    bev_x = p_bev[0]
    bev_y = p_bev[1]

    return bev_x, bev_y


def calculate_error(config, response, depth_maps, Ks, calibs, target_infos, sample_data_tokens):
    """Turn predicted image locations into BEV points and their metric errors.

    Depth is read from the real-depth directory, one ``.npy`` per sample data
    token, so ``depth_maps`` is only kept for call compatibility.
    """
    rea_list = []
    error_list = []
    re_list = []

    generated_locations = response['location']

    for i in range(len(generated_locations)):
        pred_u = float(generated_locations[i][0])
        pred_v = float(generated_locations[i][1])

        if pred_u < 0 or pred_v < 0:
            print('invalid prediction')
            continue

        u_idx, v_idx = int(round(pred_u)), int(round(pred_v))

        full_path = os.path.join(config.paths.real_depth_root, f"{sample_data_tokens[i]}.npy")

        depth_map = np.load(full_path)
        height, width = depth_map.shape

        if not (0 <= v_idx < height and 0 <= u_idx < width):
            continue

        K = np.array(Ks[i])
        calib = np.array(calibs[i])

        depth = depth_map[v_idx, u_idx]

        pred_bev_x, pred_bev_y = project_image_to_bev(pred_u, pred_v, depth, K, calib)

        x, y, _ = target_infos[i]['center']

        error_x = pred_bev_x - x
        error_y = pred_bev_y - y
        error_list.append([error_x, error_y])

        rea_list.append([x, y, i])
        re_list.append([pred_bev_x, pred_bev_y, i])

    return error_list, rea_list, re_list
