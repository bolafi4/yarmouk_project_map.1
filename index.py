"""
Yarmouk University Pathfinding + Google Maps (Realistic walking distances)

Meets requirements:
- Represent university as a graph: buildings=nodes, roads=edges with distances.
- User selects current location and destination.
- User chooses a search method: DFS, BFS, UCS, GBFS, A*
- Output the path + total distance + interactive map plot.

Dependencies:
  pip install googlemaps folium polyline

Google API requirements:
- Enable these APIs in Google Cloud Console:
  1) Geocoding API
  2) Directions API
- Set API key in environment variable GOOGLE_MAPS_API_KEY
  (Windows PowerShell)  setx GOOGLE_MAPS_API_KEY "YOUR_KEY"
  (macOS/Linux)         export GOOGLE_MAPS_API_KEY="YOUR_KEY"

Run:
  python yu_map_pathfinding.py
"""

from __future__ import annotations

import os
import math
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Callable
from collections import deque
import heapq

import googlemaps
import folium
import polyline as polyline_lib


# ----------------------------
# Helpers: distance + geometry
# ----------------------------
def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in meters (fallback heuristic)."""
    R = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


@dataclass(frozen=True)
class Node:
    name: str
    lat: float
    lon: float


class Graph:
    """Adjacency list graph with edge weights in meters."""
    def __init__(self) -> None:
        self.nodes: Dict[str, Node] = {}
        self.adj: Dict[str, List[Tuple[str, float]]] = {}

    def add_node(self, node: Node) -> None:
        self.nodes[node.name] = node
        self.adj.setdefault(node.name, [])

    def add_edge_undirected(self, a: str, b: str, w_meters: float) -> None:
        self.adj.setdefault(a, []).append((b, w_meters))
        self.adj.setdefault(b, []).append((a, w_meters))

    def neighbors(self, name: str) -> List[Tuple[str, float]]:
        return self.adj.get(name, [])


# ----------------------------
# Google Maps client wrappers
# ----------------------------
class GoogleMapsCampus:
    def __init__(self, api_key: str, rate_limit_sleep: float = 0.15) -> None:
        self.gmaps = googlemaps.Client(key=api_key)
        self.rate_limit_sleep = rate_limit_sleep
        self._geocode_cache: Dict[str, Tuple[float, float]] = {}
        self._directions_cache: Dict[Tuple[str, str], Tuple[float, List[Tuple[float, float]]]] = {}

    def geocode_building(self, building_name: str) -> Tuple[float, float]:
        """
        Geocode building name constrained to Yarmouk University.
        Uses caching to avoid repeated calls.
        """
        if building_name in self._geocode_cache:
            return self._geocode_cache[building_name]

        query = f"{building_name}, Yarmouk University, Irbid, Jordan"
        results = self.gmaps.geocode(query)
        time.sleep(self.rate_limit_sleep)

        if not results:
            raise ValueError(f"Geocoding failed for: {building_name}")

        loc = results[0]["geometry"]["location"]
        lat, lon = float(loc["lat"]), float(loc["lng"])
        self._geocode_cache[building_name] = (lat, lon)
        return lat, lon

    def walking_distance_and_path(self, a: Node, b: Node) -> Tuple[float, List[Tuple[float, float]]]:
        """
        Returns (distance_meters, polyline_points_latlon) using Directions API (walking).
        Caches results by (a.name, b.name).
        """
        key = (a.name, b.name)
        if key in self._directions_cache:
            return self._directions_cache[key]

        directions = self.gmaps.directions(
            origin=(a.lat, a.lon),
            destination=(b.lat, b.lon),
            mode="walking"
        )
        time.sleep(self.rate_limit_sleep)

        if not directions:
            # Fallback: straight-line estimate if Directions fails
            dist = haversine_m(a.lat, a.lon, b.lat, b.lon)
            self._directions_cache[key] = (dist, [(a.lat, a.lon), (b.lat, b.lon)])
            return dist, [(a.lat, a.lon), (b.lat, b.lon)]

        route = directions[0]
        legs = route.get("legs", [])
        if not legs:
            dist = haversine_m(a.lat, a.lon, b.lat, b.lon)
            self._directions_cache[key] = (dist, [(a.lat, a.lon), (b.lat, b.lon)])
            return dist, [(a.lat, a.lon), (b.lat, b.lon)]

        dist = float(legs[0]["distance"]["value"])  # meters
        overview_poly = route.get("overview_polyline", {}).get("points")
        if overview_poly:
            pts = polyline_lib.decode(overview_poly)  # list[(lat, lon)]
        else:
            pts = [(a.lat, a.lon), (b.lat, b.lon)]

        self._directions_cache[key] = (dist, pts)
        return dist, pts


# ----------------------------
# Search algorithms
# ----------------------------
def reconstruct_path(parent: Dict[str, Optional[str]], start: str, goal: str) -> List[str]:
    if goal not in parent:
        return []
    path = []
    cur = goal
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    return path if path and path[0] == start else []


def dfs(graph: Graph, start: str, goal: str) -> List[str]:
    stack = [start]
    parent: Dict[str, Optional[str]] = {start: None}
    visited = set()

    while stack:
        u = stack.pop()
        if u in visited:
            continue
        visited.add(u)

        if u == goal:
            return reconstruct_path(parent, start, goal)

        # deterministic-ish order: by neighbor name
        for v, _w in sorted(graph.neighbors(u), key=lambda x: x[0], reverse=True):
            if v not in visited and v not in parent:
                parent[v] = u
                stack.append(v)
    return []


def bfs(graph: Graph, start: str, goal: str) -> List[str]:
    q = deque([start])
    parent: Dict[str, Optional[str]] = {start: None}

    while q:
        u = q.popleft()
        if u == goal:
            return reconstruct_path(parent, start, goal)

        for v, _w in sorted(graph.neighbors(u), key=lambda x: x[0]):
            if v not in parent:
                parent[v] = u
                q.append(v)
    return []


def ucs(graph: Graph, start: str, goal: str) -> List[str]:
    pq: List[Tuple[float, str]] = [(0.0, start)]
    parent: Dict[str, Optional[str]] = {start: None}
    best_g: Dict[str, float] = {start: 0.0}

    while pq:
        g, u = heapq.heappop(pq)
        if u == goal:
            return reconstruct_path(parent, start, goal)
        if g > best_g.get(u, float("inf")):
            continue

        for v, w in graph.neighbors(u):
            ng = g + w
            if ng < best_g.get(v, float("inf")):
                best_g[v] = ng
                parent[v] = u
                heapq.heappush(pq, (ng, v))
    return []


def gbfs(graph: Graph, start: str, goal: str, h: Callable[[str], float]) -> List[str]:
    pq: List[Tuple[float, str]] = [(h(start), start)]
    parent: Dict[str, Optional[str]] = {start: None}
    visited = set()

    while pq:
        _hv, u = heapq.heappop(pq)
        if u in visited:
            continue
        visited.add(u)

        if u == goal:
            return reconstruct_path(parent, start, goal)

        for v, _w in graph.neighbors(u):
            if v not in visited and v not in parent:
                parent[v] = u
                heapq.heappush(pq, (h(v), v))
    return []


def astar(graph: Graph, start: str, goal: str, h: Callable[[str], float]) -> List[str]:
    pq: List[Tuple[float, float, str]] = [(h(start), 0.0, start)]  # (f, g, node)
    parent: Dict[str, Optional[str]] = {start: None}
    best_g: Dict[str, float] = {start: 0.0}

    while pq:
        f, g, u = heapq.heappop(pq)
        if u == goal:
            return reconstruct_path(parent, start, goal)
        if g > best_g.get(u, float("inf")):
            continue

        for v, w in graph.neighbors(u):
            ng = g + w
            if ng < best_g.get(v, float("inf")):
                best_g[v] = ng
                parent[v] = u
                nf = ng + h(v)
                heapq.heappush(pq, (nf, ng, v))
    return []


def path_cost_m(graph: Graph, path: List[str]) -> float:
    if len(path) < 2:
        return 0.0
    total = 0.0
    for a, b in zip(path, path[1:]):
        # find edge weight
        w = None
        for nb, ww in graph.neighbors(a):
            if nb == b:
                w = ww
                break
        if w is None:
            # shouldn't happen if graph consistent
            return float("inf")
        total += w
    return total


# ----------------------------
# Build campus graph (realistic)
# ----------------------------
def build_campus_graph(
    building_names: List[str],
    campus: GoogleMapsCampus,
    k_neighbors: int = 3
) -> Tuple[Graph, Dict[Tuple[str, str], List[Tuple[float, float]]]]:
    """
    Creates nodes from geocoding, and edges using walking distances.
    To model "roads network" without manually listing roads, we connect each building
    to its k nearest buildings (by walking distance). This gives a sparse, road-like graph.
    """
    g = Graph()

    # 1) Nodes via Geocoding
    for name in building_names:
        lat, lon = campus.geocode_building(name)
        g.add_node(Node(name=name, lat=lat, lon=lon))

    # 2) Pairwise walking distances (for neighbor selection)
    names = list(g.nodes.keys())
    dist_matrix: Dict[Tuple[str, str], float] = {}
    poly_cache: Dict[Tuple[str, str], List[Tuple[float, float]]] = {}

    for i, a_name in enumerate(names):
        a = g.nodes[a_name]
        for j in range(i + 1, len(names)):
            b_name = names[j]
            b = g.nodes[b_name]
            d, pts = campus.walking_distance_and_path(a, b)
            dist_matrix[(a_name, b_name)] = d
            dist_matrix[(b_name, a_name)] = d
            poly_cache[(a_name, b_name)] = pts
            poly_cache[(b_name, a_name)] = list(reversed(pts))

    # 3) Add edges: k nearest neighbors per node
    for a_name in names:
        neighbors_sorted = sorted(
            [(b_name, dist_matrix[(a_name, b_name)]) for b_name in names if b_name != a_name],
            key=lambda x: x[1]
        )
        for b_name, d in neighbors_sorted[:k_neighbors]:
            # avoid duplicate heavy additions: add undirected edge once
            if all(nb != b_name for nb, _ in g.neighbors(a_name)):
                g.add_edge_undirected(a_name, b_name, d)

    return g, poly_cache


# ----------------------------
# Map plotting
# ----------------------------
def plot_route_google_like(
    graph: Graph,
    poly_cache: Dict[Tuple[str, str], List[Tuple[float, float]]],
    path: List[str],
    out_html: str = "YU_route_map.html"
) -> str:
    if not path:
        raise ValueError("Empty path - nothing to plot.")

    # center map at average of nodes in path
    lats = [graph.nodes[n].lat for n in path]
    lons = [graph.nodes[n].lon for n in path]
    center = (sum(lats) / len(lats), sum(lons) / len(lons))

    m = folium.Map(location=center, zoom_start=16)

    # markers for all nodes (optional: only path nodes)
    for name, node in graph.nodes.items():
        folium.Marker(
            location=(node.lat, node.lon),
            popup=name,
            tooltip=name
        ).add_to(m)

    # draw route segments using cached polylines
    full_pts: List[Tuple[float, float]] = []
    for a, b in zip(path, path[1:]):
        seg = poly_cache.get((a, b))
        if not seg:
            # fallback straight line
            na, nb = graph.nodes[a], graph.nodes[b]
            seg = [(na.lat, na.lon), (nb.lat, nb.lon)]
        if full_pts and seg:
            # avoid repeating the joint point
            full_pts.extend(seg[1:])
        else:
            full_pts.extend(seg)

    folium.PolyLine(locations=full_pts, weight=6).add_to(m)
    m.save(out_html)
    return out_html


# ----------------------------
# CLI
# ----------------------------
def choose_from_list(prompt: str, options: List[str]) -> str:
    print(prompt)
    for i, opt in enumerate(options, start=1):
        print(f"  {i}) {opt}")
    while True:
        raw = input("اختر رقمًا: ").strip()
        if raw.isdigit():
            idx = int(raw)
            if 1 <= idx <= len(options):
                return options[idx - 1]
        print("اختيار غير صالح، حاول مرة أخرى.")


def main() -> None:
    api_key = os.getenv("GOOGLE_MAPS_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "لم يتم العثور على GOOGLE_MAPS_API_KEY.\n"
            "ضع مفتاح Google API في متغير البيئة GOOGLE_MAPS_API_KEY ثم أعد التشغيل."
        )

    # عدّل أسماء المباني حسب ما تريده/موجود عندك في المشروع.
    # الكود سيحاول تحديد مواقعها داخل جامعة اليرموك تلقائيًا.
    building_names = [
        "Yarmouk University Main Gate",
        "Faculty of Information Technology and Computer Science, Yarmouk University",
        "Faculty of Engineering, Yarmouk University",
        "Faculty of Science, Yarmouk University",
        "Yarmouk University Library",
        "Student Center, Yarmouk University",
        "Yarmouk University Stadium",
        "Faculty of Medicine, Yarmouk University",
    ]

    campus = GoogleMapsCampus(api_key=api_key)

    print("\nيبني الرسم البياني للجامعة باستخدام Google Maps (مشي) لمسافات أقرب للواقع...\n")
    graph, poly_cache = build_campus_graph(building_names, campus, k_neighbors=3)

    nodes_list = list(graph.nodes.keys())
    start = choose_from_list("\nاختر موقعك الحالي:", nodes_list)
    goal = choose_from_list("\nاختر وجهتك:", nodes_list)

    methods = ["DFS", "BFS", "UCS", "GBFS", "A*"]
    method = choose_from_list("\nاختر خوارزمية البحث:", methods)

    goal_node = graph.nodes[goal]

    def h(n_name: str) -> float:
        n = graph.nodes[n_name]
        return haversine_m(n.lat, n.lon, goal_node.lat, goal_node.lon)

    if method == "DFS":
        path = dfs(graph, start, goal)
    elif method == "BFS":
        path = bfs(graph, start, goal)
    elif method == "UCS":
        path = ucs(graph, start, goal)
    elif method == "GBFS":
        path = gbfs(graph, start, goal, h=h)
    elif method == "A*":
        path = astar(graph, start, goal, h=h)
    else:
        raise ValueError("Unknown method.")

    if not path:
        print("\nلم يتم العثور على مسار ضمن شبكة الطرق (جرّب زيادة k_neighbors أو تعديل المباني).")
        return

    total_m = path_cost_m(graph, path)
    print("\n✅ المسار الناتج:")
    print(" -> ".join(path))
    print(f"📏 المسافة الكلية التقريبية (مشي): {total_m:.0f} متر")

    out = plot_route_google_like(graph, poly_cache, path, out_html="YU_route_map.html")
    print(f"\n🗺️ تم إنشاء خريطة المسار: {out}")
    print("افتح الملف بالمتصفح لرؤية المخطط التفاعلي.")


if __name__ == "__main__":
    main()
