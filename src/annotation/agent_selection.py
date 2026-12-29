"""Picks the agents that stay annotated across every frame of a sample group."""

from collections import OrderedDict


def select_proper_agent(samples, obj_info_dict, camera, config):
    """Group the frames of a scene and keep the agents annotated in all frames of a group."""
    final_results = []

    vital_frame_groups = []

    group_size = config.annotation.group_size
    interval = config.annotation.interval
    overlap = config.annotation.overlap

    num_frames = len(samples)
    max_start = max(1, num_frames + 1 - (group_size - 1) * interval)

    for start in range(1, max_start, interval * (group_size - overlap)):
        group = [
            start + i * interval
            for i in range(group_size)
            if start + i * interval < num_frames
        ]

        if len(group) == group_size:
            vital_frame_groups.append(group)

    for vital_frame in vital_frame_groups:

        print(f"\nProcessing Group: {vital_frame}")

        selected_samples = [samples[i] for i in vital_frame]

        sample2data = {
            sample["token"]: [
                sample["data"][camera]
            ]
            for sample in selected_samples
        }
        valid_data_tokens = {
            token
            for token_list in sample2data.values()
            for token in token_list
        }

        candidates = {
            data_token: [obj for obj in objs if obj.get("type", -1) == 0]
            for data_token, objs in obj_info_dict.items()
            if data_token in valid_data_tokens
            and any(obj.get("type", -1) == 0 for obj in objs)
        }

        supplement_candidates = {
            data_token: [
                obj for obj in objs if obj.get("type", -1) == 1 or obj.get("type", -1) == 2
            ]
            for data_token, objs in obj_info_dict.items()
            if data_token in valid_data_tokens
            and any(obj.get("type", -1) == 1 or obj.get("type", -1) == 2 for obj in objs)
        }

        obj_counts = {}

        for sample_data_token, obj_list in candidates.items():
            for obj in obj_list:
                instance_token = obj["instance_token"]
                obj_counts.setdefault(instance_token, []).append((sample_data_token, obj))

        ordered_obj_counts = OrderedDict(
            sorted(obj_counts.items(), key=lambda item: len(item[1]), reverse=True)
        )

        supplement_counts = {}

        for sample_data_token, obj_list in supplement_candidates.items():
            for obj in obj_list:
                instance_token = obj["instance_token"]
                supplement_counts.setdefault(instance_token, []).append((sample_data_token, obj))

        valid_objs = []

        for instance_token, obj_infos in ordered_obj_counts.items():

            main_count = len(obj_infos)
            supplement_count = len(supplement_counts.get(instance_token, []))

            if main_count + supplement_count != group_size:
                continue

            valid_objs.append(obj_infos)

        results = OrderedDict()

        for sample in selected_samples:

            sample_token = sample["token"]
            results[sample_token] = OrderedDict()

            sample_data_token = sample["data"][camera]

            for obj_infos in valid_objs:
                matched = False

                for token, obj in obj_infos:
                    if sample_data_token == token:
                        results[sample_token].setdefault(sample_data_token, []).append(obj)
                        matched = True
                        break

                if not matched:
                    for supplement_obj_infos in supplement_counts.values():
                        for token, obj in supplement_obj_infos:
                            if (
                                sample_data_token == token
                                and obj["instance_token"] == obj_infos[0][1]["instance_token"]
                            ):
                                results[sample_token].setdefault(sample_data_token, []).append(obj)
                                matched = True
                                break

                assert matched is True, f"Errors for {sample_data_token}"

        assert len(results) == group_size, f"Errors for {vital_frame}"

        all_lengths = []

        for sample_token in results:
            for sample_data_token in results[sample_token]:
                all_lengths.append(len(results[sample_token][sample_data_token]))

        assert all(length == all_lengths[0] for length in all_lengths), (
            f"Inconsistent object lengths: {all_lengths}"
        )

        final_results.append(results)

    return final_results
