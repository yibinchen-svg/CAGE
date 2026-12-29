"""Static map layers of one nuScenes location, ready to be rasterised."""

from collections import OrderedDict

from nuscenes.map_expansion.map_api import NuScenesMap
from shapely.strtree import STRtree

from third_party.stsu.nuscenes.utils import STATIC_CLASSES


def load_map_data(dataroot, location):
    """Return an ``STRtree`` of polygons per static layer of ``location``."""
    nusc_map = NuScenesMap(dataroot, location)

    map_data = OrderedDict()

    for layer in STATIC_CLASSES:
        records = getattr(nusc_map, layer)

        polygons = list()

        if layer == "drivable_area":
            for record in records:
                for token in record["polygon_tokens"]:
                    poly = nusc_map.extract_polygon(token)

                    if poly.is_valid:
                        polygons.append(poly)
        else:
            for record in records:
                poly = nusc_map.extract_polygon(record["polygon_token"])

                if poly.is_valid:
                    polygons.append(poly)

        map_data[layer] = STRtree(polygons)

    return map_data
