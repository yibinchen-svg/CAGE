"""Per-frame agent annotations: ego-relative pose, visibility type and velocity."""

import numpy as np

from src.common.bev_geometry import meters_to_pixel, normalize_angle, rotated_box_mask


def process_agent_data(nuscenes, obj_entries, obj_mask, config, obj_info_dict,
                       former_sample_data_token, ego_state, delta_t=0.5):
    """Collect the vehicle annotations of one frame, made relative to the ego state."""
    obj_infos = []

    prev_objs = obj_info_dict.get(former_sample_data_token, [])

    height, width = obj_mask.shape

    for entry in obj_entries:
        if entry["category"] not in ["car", "truck", "bus", "trailer", "construction_vehicle"]:
            continue

        center_x, center_y, _ = entry["center"]
        length_m, width_m, _ = entry["size"]

        yaw = normalize_angle(entry["yaw"] - ego_state["yaw"])

        token = entry["token"]
        category = entry["category"]

        annotation = nuscenes.get("sample_annotation", token)
        instance_token = annotation["instance_token"]

        center_px = meters_to_pixel(entry["center"], config.bev.extents, config.bev.resolution)
        px, py = float(center_px[0]), float(center_px[1])

        agent_type = 0

        box_mask = rotated_box_mask(
            entry["center"], (length_m, width_m), yaw,
            (height, width), config.bev.extents, config.bev.resolution,
        )

        if not np.any(obj_mask[box_mask]):
            agent_type = 2

        if not (0 <= px < width and 0 <= py < height):
            agent_type = 1

        prev_obj = next(
            (candidate for candidate in prev_objs if candidate["instance_token"] == instance_token),
            {},
        )

        if prev_obj:
            prev_x, prev_y, _ = prev_obj["center"]
            prev_yaw = prev_obj["yaw"]

            velocity_x = (center_x - prev_x) / delta_t
            velocity_y = (center_y - prev_y) / delta_t
            omega = normalize_angle(yaw - prev_yaw) / delta_t
        else:
            velocity_x, velocity_y = -1000, -1000
            omega = -1000

        obj_infos.append({
            "center": entry["center"],
            "yaw": yaw,
            "size": entry["size"],
            "token": token,
            "instance_token": instance_token,
            "category": category,
            "pcenter": [px, py],
            "type": agent_type,
            "v": [velocity_x, velocity_y],
            "omega": omega,
        })

    return obj_infos
