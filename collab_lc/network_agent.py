"""Network Agent: co-authorship graph, node metrics, communities and pair features.

Edge weight = sum over shared papers of 1/(n_authors-1) (Newman weighting), so a
50-author paper does not create 1,225 "strong" ties.
"""
import itertools
import math

import networkx as nx
import numpy as np
import pandas as pd

from .base import AgentRunnable


class NetworkAgent(AgentRunnable):
    name = "NetworkAgent"

    def run(self, state: dict) -> dict:
        authors, pa = state["authors"], state["paper_authors"]
        G = nx.Graph()
        G.add_nodes_from(authors["author_id"])
        for _, g in pa.groupby("paper_id"):
            ids = sorted(set(g["author_id"]))
            k = len(ids)
            if k < 2:
                continue
            w = 1.0 / (k - 1)
            for a, b in itertools.combinations(ids, 2):
                if G.has_edge(a, b):
                    G[a][b]["weight"] += w
                    G[a][b]["count"] += 1
                else:
                    G.add_edge(a, b, weight=w, count=1)
        self.G = G
        self.log.info("Graph: %d nodes, %d edges", G.number_of_nodes(), G.number_of_edges())

        n = G.number_of_nodes()
        seed = self.cfg.random_state
        pagerank = nx.pagerank(G, weight="weight", max_iter=100)
        btw = nx.betweenness_centrality(G, k=min(self.cfg.betweenness_samples, n), seed=seed)
        clustering = nx.clustering(G)
        comms = nx.community.louvain_communities(G, weight="weight", seed=seed)
        community = {node: ci for ci, c in enumerate(comms) for node in c}
        component = {node: ci for ci, c in enumerate(nx.connected_components(G)) for node in c}
        self.community = community

        bridging = {}
        for node in G:
            tot = other = 0.0
            for nb, d in G[node].items():
                tot += d["weight"]
                if community[nb] != community[node]:
                    other += d["weight"]
            bridging[node] = other / tot if tot > 0 else 0.0

        metrics = pd.DataFrame({
            "author_id": list(G.nodes()),
            "degree": [G.degree(x) for x in G],
            "weighted_degree": [G.degree(x, weight="weight") for x in G],
            "pagerank": [pagerank[x] for x in G],
            "betweenness": [btw[x] for x in G],
            "clustering": [clustering[x] for x in G],
            "community": [community[x] for x in G],
            "component": [component[x] for x in G],
            "bridging": [bridging[x] for x in G],
        }).set_index("author_id").loc[authors["author_id"]]
        self.metrics = metrics
        self.names = dict(zip(authors["author_id"], authors["name"]))
        return {"graph": G, "net_metrics": metrics.reset_index(),
                "communities": community,
                "n_components": len(set(component.values())),
                "largest_component": int(pd.Series(component).value_counts().iloc[0])}

    # ---------- queries used by the Recommendation / Explainability agents ----------
    def neighborhood(self, author_id, cutoff=3):
        """{author_id: hop distance} for every researcher within `cutoff` hops."""
        return nx.single_source_shortest_path_length(self.G, author_id, cutoff=cutoff)

    def pair_features(self, a, cand_ids, hop_map):
        """Network features of query `a` against candidate ids (vector-friendly rows)."""
        G = self.G
        na = set(G[a])
        rows = []
        for c in cand_ids:
            nc = set(G[c])
            common = na & nc
            aa = sum(1.0 / math.log(G.degree(z)) for z in common if G.degree(z) > 1)
            union = len(na | nc)
            hops = hop_map.get(c, 99)
            same = int(self.community.get(a) == self.community.get(c))
            rows.append({
                "hops": hops, "common_neighbors": len(common), "adamic_adar": aa,
                "jaccard": len(common) / union if union else 0.0, "same_community": same,
                "network_proximity": self.proximity(hops, aa, same),
            })
        return pd.DataFrame(rows)

    @staticmethod
    def proximity(hops, aa, same_comm):
        """Interpretable 0-1 score. 2-3 hop strangers are the most useful
        recommendations; existing (1-hop) collaborators are filtered out later."""
        if hops == 2:
            base = 0.6
        elif hops == 3:
            base = 0.3
        elif hops == 1:
            return 1.0
        else:
            return 0.05 * same_comm
        return min(1.0, base + 0.3 * min(1.0, aa / 2.0) + 0.1 * same_comm)

    def shortest_path_names(self, a, b, max_hops=4):
        try:
            path = nx.shortest_path(self.G, a, b)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return []
        if len(path) - 1 > max_hops:
            return []
        return [self.names.get(p, p) for p in path]

    def common_collaborators(self, a, b, n=3):
        common = set(self.G[a]) & set(self.G[b])
        common = sorted(common, key=lambda z: -self.G.degree(z))[:n]
        return [self.names.get(z, z) for z in common]
