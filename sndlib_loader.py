"""
Topology and demand loading.

Primary source: SNDlib native-format instances (e.g. cost266.txt), which carry
node coordinates, links and a demand matrix. Instances can be downloaded from
the SNDlib site or through the TopoHub repository (see README). A networkx
node-link JSON file (the layout TopoHub distributes) is also accepted; if it
holds no demands, a gravity model over node degree is used and a warning is
printed.

If no file is present, `synthetic_topology` builds a connected geometric graph
so the pipeline can be smoke-tested. Synthetic topologies are not the paper's
substrate.
"""
import json
import math
import os
import re
import warnings

import networkx as nx
import numpy as np

EARTH_R_KM = 6371.0


def haversine_km(lon1, lat1, lon2, lat2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R_KM * math.asin(math.sqrt(a))


def _section(text, name):
    m = re.search(name + r"\s*\((.*?)\n\)", text, flags=re.S)
    return m.group(1) if m else ""


def load_sndlib_native(path):
    """Parse an SNDlib native-format file.

    Returns
    -------
    G : nx.Graph with node attribute 'pos'=(lon, lat) and edge attribute 'length_km'
    demands : dict {(src, dst): value}
    """
    with open(path, encoding="utf8") as f:
        text = f.read()
    G = nx.Graph()
    for line in _section(text, "NODES").splitlines():
        m = re.match(r"\s*(\S+)\s*\(\s*([-\d.eE]+)\s+([-\d.eE]+)\s*\)", line)
        if m:
            G.add_node(m.group(1), pos=(float(m.group(2)), float(m.group(3))))
    for line in _section(text, "LINKS").splitlines():
        m = re.match(r"\s*(\S+)\s*\(\s*(\S+)\s+(\S+)\s*\)", line)
        if m:
            u, v = m.group(2), m.group(3)
            if u == v or G.has_edge(u, v):
                continue
            (x1, y1), (x2, y2) = G.nodes[u]["pos"], G.nodes[v]["pos"]
            G.add_edge(u, v, length_km=max(1.0, haversine_km(x1, y1, x2, y2)))
    demands = {}
    for line in _section(text, "DEMANDS").splitlines():
        m = re.match(r"\s*(\S+)\s*\(\s*(\S+)\s+(\S+)\s*\)\s+\S+\s+([-\d.eE]+)", line)
        if m and m.group(2) != m.group(3):
            key = (m.group(2), m.group(3))
            demands[key] = demands.get(key, 0.0) + float(m.group(4))
    if G.number_of_nodes() == 0:
        raise ValueError(f"No NODES section parsed from {path}")
    return G, demands


def load_nodelink_json(path):
    with open(path, encoding="utf8") as f:
        data = json.load(f)
    key = "links" if "links" in data else "edges"
    G0 = nx.node_link_graph(data, edges=key)
    G = nx.Graph()
    for n, d in G0.nodes(data=True):
        if "pos" in d:
            lon, lat = d["pos"][0], d["pos"][1]
        else:
            lon, lat = d.get("lon", d.get("x", 0.0)), d.get("lat", d.get("y", 0.0))
        G.add_node(str(n), pos=(float(lon), float(lat)))
    for u, v, d in G0.edges(data=True):
        u, v = str(u), str(v)
        if u == v:
            continue
        (x1, y1), (x2, y2) = G.nodes[u]["pos"], G.nodes[v]["pos"]
        L = d.get("length_km", d.get("dist", None)) or haversine_km(x1, y1, x2, y2)
        G.add_edge(u, v, length_km=max(1.0, float(L)))
    demands = {}
    for item in data.get("demands", []):
        demands[(str(item["source"]), str(item["target"]))] = float(item["value"])
    if not demands:
        warnings.warn(f"{path} carries no demand matrix; using a degree gravity model.")
        demands = gravity_demands(G)
    return G, demands


def gravity_demands(G, total=10000.0):
    deg = dict(G.degree())
    nodes = list(G.nodes)
    raw = {(a, b): deg[a] * deg[b] for a in nodes for b in nodes if a != b}
    s = sum(raw.values())
    return {k: total * v / s for k, v in raw.items()}


def synthetic_topology(n_nodes=37, seed=0, name="synthetic"):
    """Connected geometric graph on a European-sized lon/lat box (smoke tests only)."""
    rng = np.random.default_rng(abs(hash(name)) % (2 ** 31) + seed)
    lon = rng.uniform(-9, 28, n_nodes)
    lat = rng.uniform(36, 60, n_nodes)
    G = nx.Graph()
    for i in range(n_nodes):
        G.add_node(f"n{i}", pos=(float(lon[i]), float(lat[i])))
    names = list(G.nodes)
    d = np.array([[haversine_km(lon[i], lat[i], lon[j], lat[j]) for j in range(n_nodes)] for i in range(n_nodes)])
    T = nx.minimum_spanning_tree(nx.from_numpy_array(d))
    for i, j in T.edges:
        G.add_edge(names[i], names[j], length_km=float(d[i, j]))
    target = int(round(1.54 * n_nodes))
    order = np.dstack(np.unravel_index(np.argsort(d, axis=None), d.shape))[0]
    for i, j in order:
        if G.number_of_edges() >= target:
            break
        if i < j and not G.has_edge(names[i], names[j]):
            G.add_edge(names[i], names[j], length_km=float(d[i, j]))
    dem = {}
    w = rng.lognormal(0.0, 0.6, n_nodes)
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i != j:
                dem[(names[i], names[j])] = float(10.0 * w[i] * w[j])
    return G, dem


def load_topology(name, data_dir="data", seed=0):
    """Resolve a topology by name: data/<name>.txt (SNDlib native),
    data/<name>.json (node-link), otherwise a synthetic graph."""
    for ext, fn in ((".txt", load_sndlib_native), (".json", load_nodelink_json)):
        p = os.path.join(data_dir, name + ext)
        if os.path.exists(p):
            G, dem = fn(p)
            return G, dem, False
    warnings.warn(f"Topology '{name}' not found in {data_dir}/; using a SYNTHETIC "
                  f"graph. Results will not correspond to the manuscript.")
    n = 37 if name == "cost266" else 30
    G, dem = synthetic_topology(n, seed=seed, name=name)
    return G, dem, True


def describe(G, demands):
    L = np.array([d["length_km"] for _, _, d in G.edges(data=True)])
    return {"sites": G.number_of_nodes(), "links": G.number_of_edges(),
            "len_min": float(L.min()), "len_mean": float(L.mean()), "len_max": float(L.max()),
            "demand_pairs": len(demands)}
