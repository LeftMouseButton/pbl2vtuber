"""
VTuber Knowledge Graph Pipeline (with Node2Vec + advanced edge weighting)
-------------------------------------------------------------------------

Graph:
  - VTubers (type="vtuber")
  - Games/topics (type="game")
  - VTuber→Game edges (kind="plays")
      * weight uses exponential recency decay + duration weighting
  - VTuber↔VTuber edges (kind="collab")
      * includes number of collabs and total collab duration

Features:
  - Tag-based similarity
  - Popularity (distinct games played)
  - Collaboration centrality
  - Optional Node2Vec embeddings (128-dimensional)

Outputs:
  - Pickled NetworkX graph
  - Probability predictions in [0, 1] for VTuber playing a new game.
"""

import os
import re
import json
import math
import pickle
import random
from datetime import datetime, timezone
from typing import Dict, List, Tuple, Optional

import numpy as np
import networkx as nx
from gensim.models import Word2Vec



# ---------------------------------------------------------------------
# Global hyperparameters
# ---------------------------------------------------------------------

RECENCY_LAMBDA = 0.02          # exponential decay rate for recency
COLLAB_DURATION_GAMMA = 0.1    # scale factor for collab duration impact
EMBEDDING_DIM = 128            # Node2Vec embedding dimensionality


# ---------------------------------------------------------------------
# Utility: Normalize strings
# ---------------------------------------------------------------------

def normalize_str(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


# ---------------------------------------------------------------------
# Load tags.json and build synonym map
# ---------------------------------------------------------------------

def load_tags(tags_path: str) -> Tuple[Dict[str, dict], Dict[str, str]]:
    with open(tags_path, "r", encoding="utf-8") as f:
        tags = json.load(f)

    synonyms: Dict[str, str] = {}
    for canonical, entry in tags.items():
        synonyms[normalize_str(canonical)] = canonical
        for inp in entry.get("inputs", []):
            synonyms[normalize_str(inp)] = canonical

    return tags, synonyms


# ---------------------------------------------------------------------
# Timestamp parser: ALWAYS timezone-aware UTC datetime
# ---------------------------------------------------------------------

def parse_timestamp(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)

    return dt


# ---------------------------------------------------------------------
# Duration handling
# ---------------------------------------------------------------------

def get_stream_duration_seconds(entry: dict) -> float:
    """
    Extract duration from stream entry.

    Priority:
      1) explicit "duration" (in seconds)
      2) start_actual / end_actual difference
      3) fallback to 60 seconds if nothing valid is present
    """
    dur = entry.get("duration")
    if isinstance(dur, (int, float)) and dur > 0:
        return float(dur)

    start = parse_timestamp(entry.get("start_actual"))
    end = parse_timestamp(entry.get("end_actual"))
    if start and end and end > start:
        return float((end - start).total_seconds())

    # Fallback: treat as a very short stream
    return 60.0


# ---------------------------------------------------------------------
# Build Graph
# ---------------------------------------------------------------------

def build_graph(
    stream_dir: str,
    tags_def: Dict[str, dict],
    synonym_map: Dict[str, str],
    reference_date: Optional[datetime] = None,
) -> nx.Graph:

    # Always use timezone-aware UTC for reference
    if reference_date is None:
        ref = datetime.now(timezone.utc)
    else:
        ref = (
            reference_date.replace(tzinfo=timezone.utc)
            if reference_date.tzinfo is None
            else reference_date.astimezone(timezone.utc)
        )

    G = nx.Graph()

    for filename in os.listdir(stream_dir):
        if not filename.endswith(".json"):
            continue

        path = os.path.join(stream_dir, filename)
        with open(path, "r", encoding="utf-8") as f:
            streams = json.load(f)
        if not streams:
            continue

        # VTuber metadata
        ch = streams[0].get("channel", {})
        vt_id = ch.get("id") or os.path.splitext(filename)[0]
        vt_name = ch.get("english_name") or ch.get("name") or vt_id

        G.add_node(
            vt_id,
            type="vtuber",
            name=vt_name,
            org=ch.get("org", ""),
            suborg=ch.get("suborg", "")
        )

        # Process each stream entry
        for entry in streams:
            ts = parse_timestamp(entry.get("published_at") or entry.get("available_at"))
            if not ts:
                continue

            days = max((ref - ts).days, 0)
            # Exponential recency decay
            w_recency = math.exp(-RECENCY_LAMBDA * days)

            # Duration weighting (longer streams → stronger edge)
            duration_sec = get_stream_duration_seconds(entry)
            w_duration = math.log(1.0 + duration_sec)

            # Combined stream contribution
            w_stream = w_recency * w_duration

            topic_id = entry.get("topic_id")
            if not topic_id:
                continue

            canonical = synonym_map.get(normalize_str(topic_id))
            if not canonical:
                continue

            game_id = f"game:{canonical}"
            meta = tags_def.get(canonical, {})

            G.add_node(
                game_id,
                type="game",
                name=canonical,
                is_game=meta.get("is_game", True),
                tags=meta.get("tags", [])
            )

            # VTuber → Game edge: accumulate weight
            if G.has_edge(vt_id, game_id):
                G[vt_id][game_id]["weight"] += w_stream
                G[vt_id][game_id]["n_streams"] += 1
                G[vt_id][game_id]["total_duration"] += duration_sec
            else:
                G.add_edge(
                    vt_id,
                    game_id,
                    kind="plays",
                    weight=w_stream,
                    n_streams=1,
                    total_duration=duration_sec,
                )

            # VTuber ↔ VTuber collaborations
            for collab in entry.get("collabs") or []:
                cid = collab.get("id")
                if not cid or cid == vt_id:
                    continue

                cname = collab.get("english_name") or collab.get("name") or cid

                G.add_node(cid, type="vtuber", name=cname)

                if G.has_edge(vt_id, cid):
                    edge = G[vt_id][cid]
                    edge["n_collabs"] = edge.get("n_collabs", 0) + 1
                    edge["total_duration"] = edge.get("total_duration", 0.0) + duration_sec
                else:
                    G.add_edge(
                        vt_id,
                        cid,
                        kind="collab",
                        n_collabs=1,
                        total_duration=duration_sec,
                        weight=0.0,  # will recompute below
                    )

                # Recompute collab weight:
                edge = G[vt_id][cid]
                n_collabs = edge.get("n_collabs", 0)
                total_dur = edge.get("total_duration", 0.0)
                edge["weight"] = n_collabs + COLLAB_DURATION_GAMMA * math.log(1.0 + total_dur)

    # -------------------------------------------------------------
    # AGGRESSIVE CLEANUP STEP:
    # Remove VTuber nodes that have *zero* played-game edges
    # -------------------------------------------------------------
    to_remove = []
    for n, data in G.nodes(data=True):
        if data.get("type") != "vtuber":
            continue

        has_played = False
        for _, v, ed in G.edges(n, data=True):
            if ed.get("kind") == "plays":
                has_played = True
                break

        if not has_played:
            to_remove.append(n)

    if to_remove:
        print(f"[CLEANUP] Removing {len(to_remove)} VTubers with no played-game edges.")
        G.remove_nodes_from(to_remove)

    return G


# ---------------------------------------------------------------------
# Node helpers
# ---------------------------------------------------------------------

def vtubers(G: nx.Graph) -> List[str]:
    return [n for n, d in G.nodes(data=True) if d.get("type") == "vtuber"]


def games(G: nx.Graph) -> List[str]:
    return [n for n, d in G.nodes(data=True) if d.get("type") == "game"]


# ---------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------

def compute_structural_features(G: nx.Graph):
    vt = vtubers(G)
    game_nodes = set(games(G))

    # Popularity = distinct games streamed
    deg = {v: sum(1 for x in G.neighbors(v) if x in game_nodes) for v in vt}
    max_deg = max(deg.values() or [1])
    popularity = {v: deg[v] / max_deg for v in vt}

    # Collaboration centrality on collab subgraph
    C = nx.Graph()
    for u, v, d in G.edges(data=True):
        if d.get("kind") == "collab":
            C.add_edge(u, v, weight=d.get("weight", 1.0))

    if C.number_of_nodes() > 0:
        cent = nx.degree_centrality(C)
    else:
        cent = {}

    collab_score = {v: float(cent.get(v, 0.0)) for v in vt}

    return popularity, collab_score


# ---------------------------------------------------------------------
# Tag profile vectors
# ---------------------------------------------------------------------

def build_tag_profiles(G: nx.Graph):
    vt = vtubers(G)
    game_nodes = games(G)

    vocab = sorted({tag for g in game_nodes for tag in G.nodes[g].get("tags", [])})
    idx = {t: i for i, t in enumerate(vocab)}

    profiles: Dict[str, np.ndarray] = {}
    for v in vt:
        vec = np.zeros(len(vocab), dtype=float)
        for g in G.neighbors(v):
            if G.nodes[g]["type"] != "game":
                continue
            w = G[v][g].get("weight", 1.0)
            for tag in G.nodes[g].get("tags", []):
                vec[idx[tag]] += w

        n = np.linalg.norm(vec)
        if n > 0:
            vec = vec / n

        profiles[v] = vec

    return vocab, profiles


# ---------------------------------------------------------------------
# Node2Vec Implementation (Self-Contained, Gensim-4 Compatible)
# ---------------------------------------------------------------------

def _alias_setup(probs):
    """
    Create alias tables for O(1) sampling.
    """
    K = len(probs)
    q = np.zeros(K)
    J = np.zeros(K, dtype=np.int32)

    smaller = []
    larger = []

    for i, p_val in enumerate(probs):
        q[i] = K * p_val
        if q[i] < 1.0:
            smaller.append(i)
        else:
            larger.append(i)

    while smaller and larger:
        s = smaller.pop()
        l = larger.pop()

        J[s] = l
        q[l] = q[l] - (1.0 - q[s])
        if q[l] < 1.0:
            smaller.append(l)
        else:
            larger.append(l)

    return J, q


def _alias_draw(J, q):
    """
    Draw sample using alias method.
    """
    K = len(J)
    kk = int(np.floor(np.random.rand() * K))
    return kk if np.random.rand() < q[kk] else J[kk]


def _get_alias_edge(G, src, dst, p, q_param):
    """
    Compute transition probabilities for edge-weighted Node2Vec walks.
    """
    unnormalized = []
    neighbors = list(G.neighbors(dst))

    for nbr in neighbors:
        w = G[dst][nbr].get("weight", 1.0)

        if nbr == src:
            # return parameter
            unnormalized.append(w / p)
        elif G.has_edge(nbr, src):
            # in-out parameter (1-hop neighborhood)
            unnormalized.append(w)
        else:
            # explore further away
            unnormalized.append(w / q_param)

    norm = sum(unnormalized)
    probs = [u / norm for u in unnormalized]

    return _alias_setup(probs)


def _create_transition_probs(G, p, q_param):
    """
    Precompute alias tables for faster Node2Vec walks.
    """
    alias_nodes = {}
    alias_edges = {}

    # Node-level alias (1st step)
    for node in G.nodes():
        neighbors = list(G.neighbors(node))
        if not neighbors:
            continue
        weights = [G[node][nbr].get("weight", 1.0) for nbr in neighbors]
        norm = sum(weights)
        probs = [w / norm for w in weights]
        alias_nodes[node] = _alias_setup(probs)

    # Edge-level alias (2nd+ steps)
    for src in G.nodes():
        for dst in G.neighbors(src):
            alias_edges[(src, dst)] = _get_alias_edge(G, src, dst, p, q_param)

    return alias_nodes, alias_edges


def _node2vec_walk(G, walk_length, start, alias_nodes, alias_edges, p, q_param):
    """
    Simulate a Node2Vec walk.
    """
    walk = [start]
    neighbors = list(G.neighbors(start))
    if len(neighbors) == 0:
        return walk

    # Choose first step
    J, qtab = alias_nodes[start]
    idx = _alias_draw(J, qtab)
    next_node = neighbors[idx]
    walk.append(next_node)

    # Continue walk
    for _ in range(2, walk_length):
        prev = walk[-2]
        curr = walk[-1]
        nbrs = list(G.neighbors(curr))
        if len(nbrs) == 0:
            break

        J2, q2 = alias_edges[(prev, curr)]
        idx2 = _alias_draw(J2, q2)
        walk.append(nbrs[idx2])

    return walk


def compute_node2vec_embeddings(
    G: nx.Graph,
    dimensions: int = EMBEDDING_DIM,
    walk_length: int = 40,
    num_walks: int = 10,
    p: float = 1.0,
    q: float = 1.0,
):
    """
    Self-contained Node2Vec implementation:
      - weighted random walks
      - alias sampling
      - Gensim 4 Word2Vec (vector_size=...)
    """
    print("Preparing Node2Vec transition probabilities...")
    alias_nodes, alias_edges = _create_transition_probs(G, p, q)

    print("Generating random walks...")
    walks = []
    nodes = list(G.nodes())
    for _ in range(num_walks):
        random.shuffle(nodes)
        for node in nodes:
            if node not in alias_nodes:
                # isolated node or no neighbors with weights
                walks.append([str(node)])
                continue
            walk = _node2vec_walk(
                G, walk_length, node,
                alias_nodes, alias_edges,
                p, q
            )
            walks.append([str(x) for x in walk])

    print("Training Word2Vec (Gensim 4)...")
    model = Word2Vec(
        sentences=walks,
        vector_size=dimensions,
        window=10,
        min_count=1,
        sg=1,            # skip-gram
        workers=1,
        epochs=5
    )

    print("Storing embeddings in graph...")
    for node in G.nodes():
        G.nodes[node]["embedding"] = np.array(model.wv[str(node)], dtype=float)

    print("Embeddings added to graph.")


# ---------------------------------------------------------------------
# Helper: Get embedding vector safely
# ---------------------------------------------------------------------

def get_node_embedding(G: nx.Graph, node: str) -> Optional[np.ndarray]:
    """
    Returns the node's embedding as a numpy array, or None if not present.
    """
    emb = G.nodes[node].get("embedding")
    if emb is None:
        return None
    return np.asarray(emb, dtype=float)


# ---------------------------------------------------------------------
# Prediction model (0–1 probability) — baseline (no embeddings)
# ---------------------------------------------------------------------

def predict_game_affinity(
    G: nx.Graph,
    game_tags: List[str],
    w_sim: float = 0.6,
    w_pop: float = 0.25,
    w_col: float = 0.15,
):
    vt = vtubers(G)
    vocab, profiles = build_tag_profiles(G)
    popularity, collab = compute_structural_features(G)

    idx = {t: i for i, t in enumerate(vocab)}

    # Build new game tag vector
    new_vec = np.zeros(len(vocab), dtype=float)
    for tag in game_tags:
        t = tag.lower()
        if t in idx:
            new_vec[idx[t]] = 1.0

    if new_vec.sum() > 0:
        new_vec = new_vec / np.linalg.norm(new_vec)

    results = []
    for v in vt:
        vec = profiles[v]
        sim = float(vec.dot(new_vec)) if new_vec.sum() > 0 else 0.0
        pop = float(popularity.get(v, 0.0))
        col = float(collab.get(v, 0.0))

        # normalize weights
        total_w = max(w_sim + w_pop + w_col, 1e-9)
        w1, w2, w3 = w_sim / total_w, w_pop / total_w, w_col / total_w

        p_val = w1 * sim + w2 * pop + w3 * col
        p_val = max(0.0, min(1.0, p_val))  # clamp to [0–1]

        results.append({
            "vtuber_id": v,
            "name": G.nodes[v]["name"],
            "probability": p_val,
            "similarity": sim,
            "popularity": pop,
            "collab_score": col,
        })

    results.sort(key=lambda r: r["probability"], reverse=True)
    return results


# ---------------------------------------------------------------------
# Prediction model using embeddings
# ---------------------------------------------------------------------

def predict_game_affinity_with_embeddings(
    G: nx.Graph,
    game_tags: List[str],
    w_sim: float = 0.5,
    w_pop: float = 0.25,
    w_col: float = 0.15,
    w_emb: float = 0.10,
):
    """
    Enhanced predictor that also uses Node2Vec embeddings, with an
    aggressive activity-based penalty for low-activity VTubers.

    Components:
      - Tag similarity (content-based)
      - Popularity (distinct games)
      - Collab centrality
      - Embedding similarity
      - Activity factor (total play weight across all games)
    """
    vt = vtubers(G)
    vocab, profiles = build_tag_profiles(G)
    popularity, collab = compute_structural_features(G)

    # ------------------------------------------------------------------
    # NEW: activity factor per VTuber (aggressive)
    #   - use total weight of all VTuber→Game edges
    #   - then normalize to [0, 1]
    # ------------------------------------------------------------------
    activity_raw: Dict[str, float] = {}
    max_act = 0.0
    for v in vt:
        total_w = 0.0
        for nbr in G.neighbors(v):
            if G.nodes[nbr].get("type") != "game":
                continue
            edge_data = G[v][nbr]
            total_w += float(edge_data.get("weight", 0.0))
        activity_raw[v] = total_w
        if total_w > max_act:
            max_act = total_w

    if max_act <= 0.0:
        # degenerate case: no one has game edges; avoid div-by-zero
        activity_norm = {v: 1.0 for v in vt}
    else:
        activity_norm = {v: (activity_raw[v] / max_act) for v in vt}

    # Check that embeddings exist
    if any(G.nodes[v].get("embedding") is None for v in vt):
        raise RuntimeError(
            "Embeddings not found on nodes. Run `compute_node2vec_embeddings(G)` first."
        )

    # Build tag vector for new game
    idx = {t: i for i, t in enumerate(vocab)}
    new_vec_tags = np.zeros(len(vocab), dtype=float)
    for tag in game_tags:
        t = tag.lower()
        if t in idx:
            new_vec_tags[idx[t]] = 1.0
    if new_vec_tags.sum() > 0:
        new_vec_tags = new_vec_tags / np.linalg.norm(new_vec_tags)

    # Build "pseudo-embedding" for the new game:
    # average embeddings of existing games that share at least one tag
    game_nodes = games(G)
    tagset = set(t.lower() for t in game_tags)
    emb_list = []
    for g in game_nodes:
        g_tags = G.nodes[g].get("tags", [])
        if not g_tags:
            continue
        if tagset & {t.lower() for t in g_tags}:
            emb_g = get_node_embedding(G, g)
            if emb_g is not None:
                emb_list.append(emb_g)

    if emb_list:
        game_emb = np.mean(emb_list, axis=0)
        norm = np.linalg.norm(game_emb)
        if norm > 0:
            game_emb = game_emb / norm
    else:
        game_emb = None

    results = []

    # normalize weights
    total_w = max(w_sim + w_pop + w_col + w_emb, 1e-9)
    ws, wp, wc, we = (
        w_sim / total_w,
        w_pop / total_w,
        w_col / total_w,
        w_emb / total_w,
    )

    for v in vt:
        vec = profiles[v]
        sim = float(vec.dot(new_vec_tags)) if new_vec_tags.sum() > 0 else 0.0
        pop = float(popularity.get(v, 0.0))
        col = float(collab.get(v, 0.0))

        emb_v = get_node_embedding(G, v)
        if game_emb is not None and emb_v is not None:
            ev = emb_v / (np.linalg.norm(emb_v) + 1e-9)
            emb_sim = float(np.dot(ev, game_emb))
            emb_sim = max(-1.0, min(1.0, emb_sim))  # numerical safety
            emb_sim = 0.5 * (emb_sim + 1.0)        # [-1,1] -> [0,1]
        else:
            emb_sim = 0.0

        # base linear score
        base = ws * sim + wp * pop + wc * col + we * emb_sim

        # activity factor: heavily penalize low-activity vtubers
        #   activity_norm ∈ [0,1]
        #   factor ∈ [0.4, 1.0]
        act = activity_norm.get(v, 0.0)
        activity_factor = 0.4 + 0.6 * act

        p_val = base * activity_factor
        p_val = max(0.0, min(1.0, p_val))

        results.append({
            "vtuber_id": v,
            "name": G.nodes[v]["name"],
            "probability": p_val,
            "similarity": sim,
            "popularity": pop,
            "collab_score": col,
            "embedding_similarity": emb_sim,
            "activity": act,
        })

    results.sort(key=lambda r: r["probability"], reverse=True)
    return results



# ---------------------------------------------------------------------
# CLI Entry
# ---------------------------------------------------------------------

def main():
    import argparse

    parser = argparse.ArgumentParser(description="VTuber Game Adoption Predictor (with embeddings)")
    parser.add_argument("--streams", default="streams/vtuber_streams_with_collabs")
    parser.add_argument("--tags", default="tags.json")
    parser.add_argument("--game-tags", nargs="*", default=["action", "fps"])
    parser.add_argument("--graph-out", default="vtuber_graph.pkl")
    parser.add_argument("--compute-embeddings", action="store_true",
                        help="Compute and store Node2Vec embeddings in the graph.")
    parser.add_argument("--use-embeddings", action="store_true",
                        help="Use embedding-enhanced predictor instead of baseline.")

    args = parser.parse_args()

    tags_def, syn = load_tags(args.tags)

    print("Building graph...")
    G = build_graph(args.streams, tags_def, syn)
    print(f"Graph built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    if args.compute_embeddings:
        print("Computing Node2Vec embeddings...")
        compute_node2vec_embeddings(G, dimensions=EMBEDDING_DIM)
        print("Embeddings computed and stored in graph nodes.")

    print("Saving graph (pickle)...")
    with open(args.graph_out, "wb") as f:
        pickle.dump(G, f)
    print(f"Graph saved to {args.graph_out}")

    # Prediction
    from vtuber_ml_supervised import (
    train_supervised_model_for_tags,
    predict_game_probability_supervised,
)


    print("Training tag-focused supervised model...")
    model = train_supervised_model_for_tags(G, args.game_tags)

    print(f"\nPredicting VTuber probabilities for tags {args.game_tags}...\n")
    preds = predict_game_probability_supervised(G, model, args.game_tags)

    print("\nTop 20 VTubers:\n")
    for i, (vt_id, name, prob) in enumerate(preds[:20], 1):
        print(f"{i:2d}. {name} | p={prob:.3f}")





if __name__ == "__main__":
    main()
