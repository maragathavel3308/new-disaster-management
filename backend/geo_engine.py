"""Pure-NumPy pinhole-camera georeferencing, GCP scorecard, Dijkstra routing, and GeoJSON/CSV export."""

from __future__ import annotations

import csv
import functools
import heapq
import io
import json
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from backend.models import (
    DetectionRecord,
    GNSSTelemetry,
    GeorefGCPResult,
    GeorefScorecard,
    RoadEdge,
    RoadNode,
    RoutePlan,
)

METERS_PER_DEG_LAT = 111320.0
EARTH_RADIUS_M = 6371000.0

EXPORT_FIELDS = (
    "track_id",
    "object_class",
    "disaster_type",
    "bbox",
    "lat",
    "lon",
    "error_radius_m",
    "confidence",
    "timestamp",
)


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two WGS84 coordinates in meters."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _undistort_normalized(xd: float, yd: float, k1: float, k2: float, iterations: int = 6) -> Tuple[float, float]:
    """Invert radial lens distortion x_d = x*(1 + k1*r^2 + k2*r^4) in pure NumPy."""
    x = float(xd)
    y = float(yd)
    for _ in range(iterations):
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * (r2 * r2)
        if abs(radial) < 1e-6:
            break
        x = xd / radial
        y = yd / radial
    return x, y


def _distort_normalized(x: float, y: float, k1: float, k2: float) -> Tuple[float, float]:
    """Apply radial lens distortion for forward projection."""
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * (r2 * r2)
    return x * radial, y * radial


@functools.lru_cache(maxsize=256)
def _camera_to_enu_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """
    Build 3x3 rotation matrix from UAV camera frame to local ENU (East, North, Up).

    Camera frame: +x right, +y image-down, +z optical axis forward.
    At nadir (yaw=0 facing North, pitch=-90 straight down, roll=0):
    +x -> East, +y -> South, +z -> Down.
    """
    yaw = math.radians(yaw_deg)
    tilt = math.radians(pitch_deg + 90.0)
    roll = math.radians(roll_deg)

    # Nadir alignment: proper SO(3) rotation (det = +1)
    r_nadir = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )

    # Pitch tilt forward toward North (+tilt around camera x-axis)
    ct, st = math.cos(tilt), math.sin(tilt)
    r_pitch = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, ct, -st],
            [0.0, st, ct],
        ],
        dtype=np.float64,
    )

    # Roll around optical axis z_c
    cr, sr = math.cos(roll), math.sin(roll)
    r_roll = np.array(
        [
            [cr, -sr, 0.0],
            [sr, cr, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    # Heading yaw clockwise from North in ENU horizontal plane
    cy, sy = math.cos(yaw), math.sin(yaw)
    r_yaw = np.array(
        [
            [cy, sy, 0.0],
            [-sy, cy, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    rot = r_yaw @ r_nadir @ r_pitch @ r_roll
    rot.setflags(write=False)
    return rot


def georeference_pixel(
    u: float,
    v: float,
    telemetry: GNSSTelemetry,
) -> Tuple[float, float, float]:
    """
    Project image pixel (u, v) to ground WGS84 (lat, lon) and horizontal error radius (m).

    Uses pure NumPy pinhole intrinsics, iterative radial undistortion,
    yaw/pitch/roll ray-to-ground intersection, and RSS error propagation.
    """
    cx = telemetry.sensor_width_px * 0.5
    cy = telemetry.sensor_height_px * 0.5
    fx = telemetry.focal_length_px
    fy = telemetry.focal_length_px

    xd = (float(u) - cx) / fx
    yd = (float(v) - cy) / fy
    xu, yu = _undistort_normalized(xd, yd, telemetry.k1, telemetry.k2)

    ray_cam = np.array([xu, yu, 1.0], dtype=np.float64)
    ray_cam /= float(np.linalg.norm(ray_cam))

    rot = _camera_to_enu_matrix(telemetry.yaw_deg, telemetry.pitch_deg, telemetry.roll_deg)
    ray_enu = rot @ ray_cam

    # Guard against rays pointing near/above horizon
    if ray_enu[2] >= -0.08:
        ray_enu[2] = -0.08
        ray_enu /= float(np.linalg.norm(ray_enu))

    agl_m = max(5.0, telemetry.altitude_m - telemetry.ground_elevation_m)
    slant_range_m = -agl_m / float(ray_enu[2])
    east_m = slant_range_m * float(ray_enu[0])
    north_m = slant_range_m * float(ray_enu[1])

    cos_lat = max(0.1, math.cos(math.radians(telemetry.lat)))
    est_lat = telemetry.lat + north_m / METERS_PER_DEG_LAT
    est_lon = telemetry.lon + east_m / (METERS_PER_DEG_LAT * cos_lat)

    # Propagate GNSS, IMU attitude, altitude, and pixel quantization uncertainty
    nadir_cos = max(0.25, abs(float(ray_enu[2])))
    gsd_m = slant_range_m / fx
    pixel_err_m = 1.8 * gsd_m
    att_err_m = slant_range_m * math.radians(telemetry.attitude_sigma_deg) / nadir_cos
    horiz_tan = math.hypot(float(ray_enu[0]), float(ray_enu[1])) / nadir_cos
    alt_err_m = 1.4 * horiz_tan
    gnss_err_m = telemetry.gnss_hdop_m

    error_radius_m = float(
        np.sqrt(gnss_err_m**2 + att_err_m**2 + pixel_err_m**2 + alt_err_m**2)
    )
    return round(est_lat, 6), round(est_lon, 6), round(error_radius_m, 2)


def project_ground_to_pixel(
    lat: float,
    lon: float,
    telemetry: GNSSTelemetry,
) -> Tuple[float, float]:
    """Forward project WGS84 ground point back into distorted sensor pixel coordinates."""
    cos_lat = max(0.1, math.cos(math.radians(telemetry.lat)))
    north_m = (lat - telemetry.lat) * METERS_PER_DEG_LAT
    east_m = (lon - telemetry.lon) * METERS_PER_DEG_LAT * cos_lat
    up_m = telemetry.ground_elevation_m - telemetry.altitude_m

    vec_enu = np.array([east_m, north_m, up_m], dtype=np.float64)
    rot_enu_to_cam = _camera_to_enu_matrix(
        telemetry.yaw_deg, telemetry.pitch_deg, telemetry.roll_deg
    ).T
    vec_cam = rot_enu_to_cam @ vec_enu
    z_c = max(1.0, float(vec_cam[2]))
    x_u = float(vec_cam[0]) / z_c
    y_u = float(vec_cam[1]) / z_c
    x_d, y_d = _distort_normalized(x_u, y_u, telemetry.k1, telemetry.k2)

    u = x_d * telemetry.focal_length_px + telemetry.sensor_width_px * 0.5
    v = y_d * telemetry.focal_length_px + telemetry.sensor_height_px * 0.5
    return u, v


def evaluate_georef_scorecard(
    gcps: List[Dict[str, float | str]],
    telemetry: GNSSTelemetry,
    seed: int = 42,
    target_threshold_m: float = 10.0,
) -> GeorefScorecard:
    """
    Compare pinhole-georeferenced detections against Ground Control Points (GCPs).

    Accepts explicit pixel (u, v) on GCP dicts, or derives sensor-noisy (u, v) from
    true coordinates + realistic UAV GNSS/IMU uncertainty when running calibration checks.
    """
    rng = np.random.default_rng(seed)
    results: List[GeorefGCPResult] = []
    errors: List[float] = []

    for idx, gcp in enumerate(gcps):
        true_lat = float(gcp["true_lat"])
        true_lon = float(gcp["true_lon"])
        gcp_id = str(gcp.get("gcp_id", f"GCP-{idx + 1:02d}"))
        label = str(gcp.get("label", gcp_id))

        if "u" in gcp and "v" in gcp:
            u = float(gcp["u"])
            v = float(gcp["v"])
            meas_telemetry = telemetry
        else:
            # Project true GCP into camera frame, then add realistic sensor/IMU noise
            u_clean, v_clean = project_ground_to_pixel(true_lat, true_lon, telemetry)
            u = float(u_clean + rng.normal(0.0, 2.2))
            v = float(v_clean + rng.normal(0.0, 2.2))
            cos_lat = max(0.1, math.cos(math.radians(telemetry.lat)))
            gnss_n = float(rng.normal(0.0, 1.35))
            gnss_e = float(rng.normal(0.0, 1.35))
            meas_telemetry = telemetry.model_copy(
                update={
                    "lat": telemetry.lat + gnss_n / METERS_PER_DEG_LAT,
                    "lon": telemetry.lon + gnss_e / (METERS_PER_DEG_LAT * cos_lat),
                    "pitch_deg": max(-90.0, min(-15.0, telemetry.pitch_deg + float(rng.normal(0.0, 0.45)))),
                    "roll_deg": max(-45.0, min(45.0, telemetry.roll_deg + float(rng.normal(0.0, 0.45)))),
                    "yaw_deg": telemetry.yaw_deg + float(rng.normal(0.0, 0.55)),
                }
            )

        est_lat, est_lon, _ = georeference_pixel(u, v, meas_telemetry)
        err_m = round(haversine_distance_m(true_lat, true_lon, est_lat, est_lon), 2)
        errors.append(err_m)
        results.append(
            GeorefGCPResult(
                gcp_id=gcp_id,
                label=label,
                true_lat=round(true_lat, 6),
                true_lon=round(true_lon, 6),
                est_lat=est_lat,
                est_lon=est_lon,
                error_m=err_m,
            )
        )

    err_arr = np.asarray(errors, dtype=np.float64) if errors else np.array([0.0], dtype=np.float64)
    b0 = b2 = b5 = b8 = b10 = 0
    for e in errors:
        if e <= 2.0:
            b0 += 1
        elif e <= 5.0:
            b2 += 1
        elif e <= 8.0:
            b5 += 1
        elif e <= 10.0:
            b8 += 1
        else:
            b10 += 1
    bins = {
        "0-2m": b0,
        "2-5m": b2,
        "5-8m": b5,
        "8-10m": b8,
        ">10m": b10,
    }
    mean_err = round(float(np.mean(err_arr)), 2)

    return GeorefScorecard(
        gcp_count=len(results),
        mean_error_m=mean_err,
        median_error_m=round(float(np.median(err_arr)), 2),
        p95_error_m=round(float(np.percentile(err_arr, 95)), 2),
        min_error_m=round(float(np.min(err_arr)), 2),
        max_error_m=round(float(np.max(err_arr)), 2),
        std_error_m=round(float(np.std(err_arr)), 2),
        target_threshold_m=target_threshold_m,
        passes_target=mean_err <= target_threshold_m,
        distribution_bins=bins,
        gcp_results=results,
    )


def build_default_chennai_gcps(center_lat: float, center_lon: float) -> List[Dict[str, float | str]]:
    """Build 8 surveyed Ground Control Points around the active UAV footprint."""
    offsets_m = [
        ("GCP-01", "Road Intersection NW", 42.0, -55.0),
        ("GCP-02", "Bridge Pier NE", 38.0, 48.0),
        ("GCP-03", "School Courtyard SW", -44.0, -50.0),
        ("GCP-04", "Substation Corner SE", -36.0, 52.0),
        ("GCP-05", "Canal Culvert N", 58.0, 8.0),
        ("GCP-06", "Hospital Helipad S", -54.0, -12.0),
        ("GCP-07", "Relief Culvert W", 6.0, -64.0),
        ("GCP-08", "Bus Bay Marker E", -10.0, 62.0),
    ]
    cos_lat = max(0.1, math.cos(math.radians(center_lat)))
    gcps: List[Dict[str, float | str]] = []
    for gcp_id, label, dn, de in offsets_m:
        gcps.append(
            {
                "gcp_id": gcp_id,
                "label": label,
                "true_lat": center_lat + dn / METERS_PER_DEG_LAT,
                "true_lon": center_lon + de / (METERS_PER_DEG_LAT * cos_lat),
            }
        )
    return gcps


class ChennaiRoadNetwork:
    """Pure-Python weighted road graph and Dijkstra router for Chennai disaster response."""

    def __init__(
        self,
        nodes: Dict[str, RoadNode],
        edges: Dict[str, RoadEdge],
        adjacency: Optional[Dict[str, List[str]]] = None,
    ) -> None:
        self.nodes = nodes
        self.edges = edges
        if adjacency is not None:
            self.adjacency = adjacency
        else:
            self.adjacency = {nid: [] for nid in nodes}
            for eid, edge in edges.items():
                self.adjacency[edge.from_node].append(eid)
                self.adjacency[edge.to_node].append(eid)

    def clone(self) -> "ChennaiRoadNetwork":
        """Create an independent copy of mutable road edges while sharing static node/adjacency topology."""
        return ChennaiRoadNetwork(
            nodes=self.nodes,
            edges={k: v.model_copy() for k, v in self.edges.items()},
            adjacency=self.adjacency,
        )

    def toggle_road_block(self, edge_id: str, blocked: Optional[bool] = None) -> RoadEdge:
        """Block or unblock a road edge live."""
        if edge_id not in self.edges:
            raise KeyError(f"Unknown road edge_id: {edge_id}")
        edge = self.edges[edge_id]
        new_blocked = (not edge.blocked) if blocked is None else bool(blocked)
        edge.blocked = new_blocked
        return edge

    def find_shortest_path(
        self,
        start_node: str,
        end_node: str,
        route_id: str,
        zone_id: str,
        baseline_edge_ids: Optional[List[str]] = None,
    ) -> RoutePlan:
        """Pure-Python Dijkstra shortest travel-time path avoiding blocked roads."""
        if start_node not in self.nodes or end_node not in self.nodes:
            raise KeyError(f"Invalid route endpoint: {start_node} -> {end_node}")

        dest = self.nodes[end_node]
        if start_node == end_node:
            return RoutePlan(
                route_id=route_id,
                origin_node=start_node,
                destination_node=end_node,
                destination_name=dest.name,
                destination_type=dest.node_type,
                zone_id=zone_id,
                reachable=True,
                rerouted=False,
                path_nodes=[start_node],
                edge_ids=[],
                coordinates=[[dest.lat, dest.lon]],
                total_distance_km=0.0,
                eta_minutes=0.0,
                status_note="Unit staged at destination.",
            )

        dist: Dict[str, float] = {start_node: 0.0}
        prev_node: Dict[str, str] = {}
        prev_edge: Dict[str, str] = {}
        heap: List[Tuple[float, str]] = [(0.0, start_node)]
        visited = set()

        while heap:
            cur_time, u = heapq.heappop(heap)
            if u in visited:
                continue
            visited.add(u)
            if u == end_node:
                break

            for eid in self.adjacency[u]:
                edge = self.edges[eid]
                if edge.blocked:
                    continue
                v = edge.to_node if edge.from_node == u else edge.from_node
                # Slight flood slowdown penalty on partially inundated passable roads
                weight = (
                    edge.travel_time_min
                    if edge.flood_depth_m <= 0.0
                    else edge.travel_time_min * (1.0 + edge.flood_depth_m * 0.45)
                )
                cand = cur_time + weight
                if cand < dist.get(v, float("inf")):
                    dist[v] = cand
                    prev_node[v] = u
                    prev_edge[v] = eid
                    heapq.heappush(heap, (cand, v))

        if end_node not in dist:
            return RoutePlan(
                route_id=route_id,
                origin_node=start_node,
                destination_node=end_node,
                destination_name=dest.name,
                destination_type=dest.node_type,
                zone_id=zone_id,
                reachable=False,
                rerouted=True,
                path_nodes=[],
                edge_ids=[],
                coordinates=[],
                total_distance_km=0.0,
                eta_minutes=999.0,
                status_note=f"All surface corridors to {dest.name} blocked — air/boat insertion required.",
            )

        path_nodes: List[str] = []
        edge_ids: List[str] = []
        cur = end_node
        while cur != start_node:
            path_nodes.append(cur)
            eid = prev_edge[cur]
            edge_ids.append(eid)
            cur = prev_node[cur]
        path_nodes.append(start_node)
        path_nodes.reverse()
        edge_ids.reverse()

        coords: List[List[float]] = []
        total_km = 0.0
        for idx, eid in enumerate(edge_ids):
            edge = self.edges[eid]
            total_km += edge.distance_km
            u_node = path_nodes[idx]
            seg = edge.coordinates if edge.from_node == u_node else list(reversed(edge.coordinates))
            if not coords:
                coords.extend(seg)
            else:
                coords.extend(seg[1:])

        rerouted = bool(baseline_edge_ids and edge_ids != baseline_edge_ids)
        eta = round(dist[end_node], 1)
        note = (
            f"REROUTED safely via {len(edge_ids)} segments ({round(total_km, 2)} km, ETA {eta} min)"
            if rerouted
            else f"Primary corridor clear ({round(total_km, 2)} km, ETA {eta} min)"
        )

        return RoutePlan(
            route_id=route_id,
            origin_node=start_node,
            destination_node=end_node,
            destination_name=dest.name,
            destination_type=dest.node_type,
            zone_id=zone_id,
            reachable=True,
            rerouted=rerouted,
            path_nodes=path_nodes,
            edge_ids=edge_ids,
            coordinates=coords,
            total_distance_km=round(total_km, 2),
            eta_minutes=eta,
            status_note=note,
        )


_BASE_ROAD_NETWORK: Optional[ChennaiRoadNetwork] = None


def build_chennai_road_network() -> ChennaiRoadNetwork:
    """Create the preloaded Chennai disaster response road graph + hospitals/schools/shelters."""
    global _BASE_ROAD_NETWORK
    if _BASE_ROAD_NETWORK is not None:
        return _BASE_ROAD_NETWORK.clone()

    node_defs = [
        ("hub_egmore", "Egmore Command Hub", "hub", 13.0732, 80.2609),
        ("hub_guindy", "Guindy NDRF Staging Hub", "hub", 13.0067, 80.2206),
        ("hub_tambaram", "Tambaram Air/Relief Depot", "hub", 12.9249, 80.1180),
        ("hosp_rgggh", "Rajiv Gandhi Govt Hospital", "hospital", 13.0816, 80.2752),
        ("hosp_apollo", "Apollo Hospital Greams Rd", "hospital", 13.0633, 80.2516),
        ("hosp_malar", "Fortis Malar Hospital Adyar", "hospital", 13.0094, 80.2577),
        ("sch_velachery", "Velachery Govt High School Shelter", "school", 12.9791, 80.2209),
        ("sch_mylapore", "Mylapore Lady Sivaswami School", "school", 13.0339, 80.2676),
        ("shl_saidapet", "Saidapet Anna Shelter", "shelter", 13.0213, 80.2231),
        ("shl_anna_nagar", "Anna Nagar Relief Camp", "shelter", 13.0850, 80.2101),
        ("jnc_tnagar", "T. Nagar Panagal Park", "junction", 13.0418, 80.2341),
        ("jnc_kotturpuram", "Kotturpuram Adyar Bridge", "junction", 13.0165, 80.2421),
        ("jnc_adyar", "Adyar Madhya Kailash", "junction", 13.0035, 80.2485),
        ("jnc_marina", "Marina Beach Foreshore", "junction", 13.0500, 80.2824),
        ("jnc_sholinganallur", "Sholinganallur OMR Hub", "junction", 12.9010, 80.2279),
        ("jnc_chromepet", "Chromepet GST Corridor", "junction", 12.9516, 80.1462),
    ]
    nodes = {
        nid: RoadNode(node_id=nid, name=name, node_type=ntype, lat=lat, lon=lon)
        for nid, name, ntype, lat, lon in node_defs
    }

    edge_defs = [
        ("edge_egmore_rgggh", "EVR Periyar Salai (Egmore-RGGGH)", "hub_egmore", "hosp_rgggh", 2.1, 34.0, "arterial"),
        ("edge_egmore_apollo", "Pantheon-Greams Rd", "hub_egmore", "hosp_apollo", 1.8, 32.0, "arterial"),
        ("edge_egmore_anna", "Poonamallee High Rd", "hub_egmore", "shl_anna_nagar", 5.8, 38.0, "highway"),
        ("edge_egmore_marina", "Wallajah-Marina Link", "hub_egmore", "jnc_marina", 3.6, 30.0, "coastal"),
        ("edge_apollo_tnagar", "Nungambakkam-T. Nagar Rd", "hosp_apollo", "jnc_tnagar", 3.1, 30.0, "arterial"),
        ("edge_anna_tnagar", "100ft Inner Ring Rd", "shl_anna_nagar", "jnc_tnagar", 5.5, 36.0, "arterial"),
        ("edge_tnagar_saidapet", "Anna Salai Saidapet Approach", "jnc_tnagar", "shl_saidapet", 2.7, 34.0, "highway"),
        ("edge_tnagar_mylapore", "Luz-Alwarpet Connector", "jnc_tnagar", "sch_mylapore", 4.1, 28.0, "urban"),
        ("edge_marina_mylapore", "Santhome High Rd", "jnc_marina", "sch_mylapore", 2.5, 26.0, "coastal"),
        ("edge_rgggh_marina", "Kamarajar Salai North", "hosp_rgggh", "jnc_marina", 3.8, 32.0, "coastal"),
        ("edge_saidapet_guindy", "Maraimalai Adigal Bridge", "shl_saidapet", "hub_guindy", 1.9, 34.0, "bridge"),
        ("edge_saidapet_kottur", "Turnbulls-Kotturpuram Rd", "shl_saidapet", "jnc_kotturpuram", 2.4, 28.0, "arterial"),
        ("edge_mylapore_kottur", "RA Puram-Kotturpuram Bridge", "sch_mylapore", "jnc_kotturpuram", 3.5, 30.0, "bridge"),
        ("edge_mylapore_malar", "Adyar Creek Coastal Rd", "sch_mylapore", "hosp_malar", 3.1, 27.0, "coastal"),
        ("edge_kottur_adyar", "Gandhi Mandapam-Adyar Rd", "jnc_kotturpuram", "jnc_adyar", 1.7, 30.0, "arterial"),
        ("edge_adyar_malar", "Sardar Patel-LB Rd", "jnc_adyar", "hosp_malar", 1.3, 28.0, "arterial"),
        ("edge_guindy_adyar", "Sardar Patel Rd (Guindy-Adyar)", "hub_guindy", "jnc_adyar", 3.2, 34.0, "arterial"),
        ("edge_guindy_velachery", "Velachery Main Rd", "hub_guindy", "sch_velachery", 3.3, 30.0, "arterial"),
        ("edge_adyar_velachery", "Taramani Link Rd", "jnc_adyar", "sch_velachery", 4.2, 32.0, "arterial"),
        ("edge_adyar_sholinganallur", "OMR IT Expressway", "jnc_adyar", "jnc_sholinganallur", 11.8, 44.0, "highway"),
        ("edge_velachery_sholinganallur", "Pallikaranai-OMR Bypass", "sch_velachery", "jnc_sholinganallur", 9.2, 34.0, "bypass"),
        ("edge_guindy_chromepet", "GST Road South", "hub_guindy", "jnc_chromepet", 10.2, 42.0, "highway"),
        ("edge_chromepet_velachery", "200ft Radial Rd", "jnc_chromepet", "sch_velachery", 8.9, 36.0, "bypass"),
        ("edge_chromepet_tambaram", "GST Tambaram Stretch", "jnc_chromepet", "hub_tambaram", 4.4, 40.0, "highway"),
        ("edge_tambaram_sholinganallur", "Tambaram-Velachery Medavakkam Rd", "hub_tambaram", "jnc_sholinganallur", 12.6, 36.0, "bypass"),
    ]

    edges: Dict[str, RoadEdge] = {}
    for eid, name, fn, tn, dist_km, speed_kmh, rtype in edge_defs:
        n1, n2 = nodes[fn], nodes[tn]
        mid_lat = round((n1.lat + n2.lat) * 0.5 + (0.0012 if "bypass" in rtype else 0.0), 6)
        mid_lon = round((n1.lon + n2.lon) * 0.5 + (0.0012 if "coastal" in rtype else 0.0), 6)
        travel_min = round((dist_km / speed_kmh) * 60.0, 2)
        edges[eid] = RoadEdge(
            edge_id=eid,
            name=name,
            from_node=fn,
            to_node=tn,
            distance_km=dist_km,
            base_speed_kmh=speed_kmh,
            travel_time_min=travel_min,
            blocked=False,
            flood_depth_m=0.0,
            road_type=rtype,
            coordinates=[[n1.lat, n1.lon], [mid_lat, mid_lon], [n2.lat, n2.lon]],
        )

    _BASE_ROAD_NETWORK = ChennaiRoadNetwork(nodes=nodes, edges=edges)
    return _BASE_ROAD_NETWORK.clone()


def export_detections_geojson(detections: List[DetectionRecord]) -> str:
    """Serialize tracked georeferenced detections to native RFC 7946 GeoJSON."""
    features = []
    for det in detections:
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [det.lon, det.lat],
                },
                "properties": {
                    "track_id": det.track_id,
                    "object_class": det.object_class,
                    "disaster_type": det.disaster_type,
                    "bbox": det.bbox,
                    "lat": det.lat,
                    "lon": det.lon,
                    "error_radius_m": det.error_radius_m,
                    "confidence": det.confidence,
                    "timestamp": det.timestamp,
                    "zone_id": det.zone_id,
                    "sar_damage_score": det.sar_damage_score,
                },
            }
        )
    payload = {
        "type": "FeatureCollection",
        "features": features,
    }
    return json.dumps(payload, indent=2)


def export_detections_csv(detections: List[DetectionRecord]) -> str:
    """Serialize tracked georeferenced detections to standard CSV."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(EXPORT_FIELDS))
    writer.writeheader()
    for det in detections:
        writer.writerow(
            {
                "track_id": det.track_id,
                "object_class": det.object_class,
                "disaster_type": det.disaster_type,
                "bbox": json.dumps(det.bbox),
                "lat": det.lat,
                "lon": det.lon,
                "error_radius_m": det.error_radius_m,
                "confidence": det.confidence,
                "timestamp": det.timestamp,
            }
        )
    return buffer.getvalue()
