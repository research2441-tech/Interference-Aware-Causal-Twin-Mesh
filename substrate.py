"""
Substrate construction: administrative domains, link ownership, shortest-path
routing, routing footprints and the coupling matrix of Eq. (6).
"""
import networkx as nx
import numpy as np
from sklearn.cluster import KMeans


class Substrate:
    def __init__(self, G, demands, n_domains=6, seed=0, n_critical_dest=8):
        self.G = G
        self.nodes = list(G.nodes)
        self.idx = {n: i for i, n in enumerate(self.nodes)}
        self.pos = np.array([G.nodes[n]["pos"] for n in self.nodes], dtype=float)
        self.D = n_domains
        self.seed = seed
        self.n_critical_dest = n_critical_dest
        self._partition()
        self.all_edges = [tuple(sorted((u, v), key=lambda x: self.idx[x])) for u, v in G.edges]
        self.length = np.array([G.edges[u, v]["length_km"] for u, v in self.all_edges])
        self.owner = np.array([self.domain_of[self.idx[u]] for u, _ in self.all_edges])
        self.pairs = [(s, t) for (s, t), v in demands.items() if v > 0 and s in self.idx and t in self.idx]
        self.base_demand = np.array([demands[p] for p in self.pairs], dtype=float)
        self.src_dom = np.array([self.domain_of[self.idx[s]] for s, _ in self.pairs])
        self.failed = set()
        self.route()
        self.dom_demand = np.bincount(self.src_dom, weights=self.base_demand, minlength=self.D)
        self.nu = self.dom_demand / self.dom_demand.sum()

    # ------------------------------------------------------------------ partition
    def _partition(self):
        km = KMeans(n_clusters=self.D, n_init=20, random_state=self.seed)
        lab = km.fit_predict(self.pos)
        # relabel domains west-to-east for readability
        order = np.argsort(km.cluster_centers_[:, 0])
        remap = {old: new for new, old in enumerate(order)}
        self.domain_of = np.array([remap[l] for l in lab])
        self.domain_sizes = np.bincount(self.domain_of, minlength=self.D)

    # ------------------------------------------------------------------ routing
    def route(self):
        """Shortest path by distance on the surviving links; builds the pair-link
        incidence matrix P, the critical-pair mask and the coupling matrix."""
        H = nx.Graph()
        H.add_nodes_from(self.nodes)
        alive = [k for k in range(len(self.all_edges)) if k not in self.failed]
        for k in alive:
            u, v = self.all_edges[k]
            H.add_edge(u, v, length_km=self.length[k], k=k)
        paths = dict(nx.all_pairs_dijkstra_path(H, weight="length_km"))
        nP, nL = len(self.pairs), len(self.all_edges)
        P = np.zeros((nP, nL), dtype=bool)
        plen = np.full(nP, np.inf)
        for i, (s, t) in enumerate(self.pairs):
            if t not in paths.get(s, {}):
                continue
            p = paths[s][t]
            ks = [H.edges[a, b]["k"] for a, b in zip(p[:-1], p[1:])]
            P[i, ks] = True
            plen[i] = self.length[ks].sum()
        self.P = P
        self.reachable = np.isfinite(plen)
        self.path_km = np.where(self.reachable, plen, 0.0)
        self.prop_ms = self.path_km / 200.0
        # critical slice: each source site's nearest destinations (regional edge traffic)
        crit = np.zeros(nP, dtype=bool)
        by_src = {}
        for i, (s, _) in enumerate(self.pairs):
            by_src.setdefault(s, []).append(i)
        for s, ids in by_src.items():
            ids = [i for i in ids if self.reachable[i]]
            ids.sort(key=lambda i: plen[i])
            crit[ids[: self.n_critical_dest]] = True
        self.crit_mask = crit
        # foreign-owner mask per pair-link (for transit permeability)
        self.foreign = P & (self.owner[None, :] != self.src_dom[:, None])
        self.coupling()

    def coupling(self, load=None):
        """omega[r, j] = share of domain r's routed demand volume carried on links
        owned by domain j (Eq. 6)."""
        w = self.base_demand if load is None else load
        z = np.zeros((self.D, len(self.all_edges)))
        for r in range(self.D):
            m = self.src_dom == r
            z[r] = (self.P[m] * w[m, None]).sum(0)
        self.z = z
        om = np.zeros((self.D, self.D))
        tot = z.sum(1, keepdims=True) + 1e-12
        for j in range(self.D):
            om[:, j] = z[:, self.owner == j].sum(1)
        self.omega = om / tot
        return self.omega

    def baseline_link_load(self):
        return self.base_demand @ self.P

    def fail_link(self, k):
        self.failed.add(int(k))
        self.route()

    def reset_failures(self):
        if self.failed:
            self.failed = set()
            self.route()

    def owned_links(self, r):
        return np.where(self.owner == r)[0]
