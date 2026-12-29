"""Check that the camera-to-BEV and BEV-to-camera matrices of a sample agree.

NOTE ON PROVENANCE: the round-trip below was reconstructed by an AI assistant.
The original implementation was lost, and what remained indexed a third row of
a 2x4 product, so it could not run on the stored matrices. This version was
derived from the matrix definitions written by scripts/build_patched_dataset.py
and has not been exercised against real samples; it is not guaranteed to
reproduce the original check.
"""

import argparse
import os

import numpy as np

from src.common.config import load_config


def round_trip_error(u, v, d, C, K, KT):
    """Mismatch between a camera point and its round trip through the BEV plane.

    ``K`` (2x4) maps a camera point to the BEV plane, ``KT`` (3x4) maps a
    vehicle point to homogeneous image coordinates and ``C`` (3x3) is the camera
    intrinsic matrix, so the vehicle-to-camera matrix is ``C^-1 @ KT``.

    Returns the error in metres together with the original and the reprojected
    camera point.
    """
    fx, fy, cx, cy = C[0, 0], C[1, 1], C[0, 2], C[1, 2]
    p_cam = np.array([(u - cx) * d / fx, (v - cy) * d / fy, d])

    bev = K @ np.append(p_cam, 1.0)

    # The height of the vehicle point is unknown, so it is solved from the two
    # projection equations h0 - u * h2 = 0 and h1 - v * h2 = 0, which are linear
    # in the height because h = b + a * z.
    a = KT[:, 2]
    b = KT[:, :2] @ bev + KT[:, 3]
    projector = np.array([[1.0, 0.0, -u], [0.0, 1.0, -v]])
    lhs = projector @ a
    rhs = -(projector @ b)
    z = float(lhs @ rhs / max(lhs @ lhs, 1e-12))

    p_vehicle = np.array([bev[0], bev[1], z, 1.0])
    p_cam_reprojected = np.linalg.solve(C, KT @ p_vehicle)

    return float(np.linalg.norm(p_cam - p_cam_reprojected)), p_cam, p_cam_reprojected


def main():
    config = load_config()

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--singapore-root", default=config.paths.singapore_dataset_root)
    parser.add_argument("--boston-root", default=config.paths.boston_dataset_root)
    parser.add_argument("--pixel", type=float, nargs=2, default=(800.0, 450.0))
    parser.add_argument("--depth", type=float, default=10.0)
    parser.add_argument("--limit", type=int, default=50, help="samples checked per root")
    args = parser.parse_args()

    dataset_roots = {"singapore": args.singapore_root, "boston": args.boston_root}

    for prefix, dataset_root in dataset_roots.items():
        if not os.path.isdir(dataset_root):
            print(f"{prefix}: {dataset_root} is not a directory, skipped")
            continue

        files = sorted(name for name in os.listdir(dataset_root) if name.endswith(".npz"))
        errors = []
        for filename in files[: args.limit]:
            with np.load(os.path.join(dataset_root, filename), allow_pickle=True) as sample:
                for K, KT, C in zip(sample["Ks"], sample["KTs"], sample["calibs"]):
                    error, _, _ = round_trip_error(args.pixel[0], args.pixel[1], args.depth, C, K, KT)
                    errors.append(error)

        if errors:
            print(f"{prefix}: {len(errors)} matrices, mean error {np.mean(errors):.4f} m, "
                  f"max {np.max(errors):.4f} m")
        else:
            print(f"{prefix}: no matrices checked")


if __name__ == "__main__":
    main()
