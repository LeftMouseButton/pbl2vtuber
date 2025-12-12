"""
Supervised VTuber–Game Prediction Module (Tag-Focused, Specialization-Aware)
----------------------------------------------------------------------------

Designed to be imported from vtuber_nx_pipeline.py.

Core ideas:
  - Train a classifier only on games whose tags match a target genre
    (e.g. ["fps", "multiplayer", "battle_royale"]).
  - Use features that encode not just "does this VTuber sometimes play this
    genre" but "how much of their total activity is in this genre":
        • tag similarity
        • popularity (distinct games)
        • collab centrality
        • embedding similarity
        • total play activity (all games)
        • focus-genre activity (sum of weights on focus games)
        • focus-genre fraction (focus / total)
        • degrees

Public API (for vtuber_nx_pipeline.py):

    from vtuber_ml_supervised import (
        train_supervised_model_for_tags,
        predict_game_probability_supervised,
        show_genre_activity,   # optional debug
    )

    model = train_supervised_model_for_tags(G, ["fps", "multiplayer", "battle_royale"])
    preds = predict_game_probability_supervised(G, model, ["fps", "multiplayer", "battle_royale"])

Debug CLI (from shell):

    python vtuber_ml_supervised.py --graph vtuber_graph.pkl \
        --tags fps multiplayer battle_royale \
        --show-genre-activity

This will print the VTubers with the highest focus-genre activity and fraction.
"""

from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np
import networkx as nx

from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score


# ---------------------------------------------------------------------
# Basic node helpers
# ---------------------------------------------------------------------

def is_vtuber(G: nx.Graph, n) -> bool:
    return G.nodes[n].get("type") == "vtuber"


def is_game(G: nx.Graph, n) -> bool:
    return G.nodes[n].get("type") == "game"


def vtubers(G: nx.Graph) -> List[str]:
    return [n for n in G.nodes if is_vtuber(G, n)]


def games(G: nx.Graph) -> List[str]:
    return [n for n in G.nodes if is_game(G, n)]


# ---------------------------------------------------------------------
# Tag profiles (vtuber & game vectors)
# ---------------------------------------------------------------------

def build_tag_profiles(G: nx.Graph):
    """
    Returns:
      vocab          list of all tags
      vt_tag_vecs    dict: vtuber -> normalized tag vector (weighted by plays)
      game_tag_vecs  dict: game   -> normalized tag indicator vector
    """
    vt_list = vtubers(G)
    game_list = games(G)

    vocab = sorted({tag for g in game_list for tag in G.nodes[g].get("tags", [])})
    idx = {t: i for i, t in enumerate(vocab)}

    vt_vecs: Dict[str, np.ndarray] = {}
    for vt in vt_list:
        vec = np.zeros(len(vocab), float)
        for g in G.neighbors(vt):
            if not is_game(G, g):
                continue
            w = float(G[vt][g].get("weight", 1.0))
            for tag in G.nodes[g].get("tags", []):
                vec[idx[tag]] += w
        nrm = np.linalg.norm(vec)
        vt_vecs[vt] = vec / (nrm + 1e-9)

    game_vecs: Dict[str, np.ndarray] = {}
    for g in game_list:
        vec = np.zeros(len(vocab), float)
        for tag in G.nodes[g].get("tags", []):
            vec[idx[tag]] = 1.0
        nrm = np.linalg.norm(vec)
        game_vecs[g] = vec / (nrm + 1e-9)

    return vocab, vt_vecs, game_vecs


# ---------------------------------------------------------------------
# Structural features (popularity & collab centrality)
# ---------------------------------------------------------------------

def compute_structural_features(G: nx.Graph):
    vt_list = vtubers(G)
    game_set = set(games(G))

    # Popularity: number of distinct games
    popularity: Dict[str, float] = {}
    for vt in vt_list:
        popularity[vt] = sum(1 for x in G.neighbors(vt) if x in game_set)

    maxp = max(popularity.values() or [1])
    popularity = {v: p / maxp for v, p in popularity.items()}

    # Collab centrality on collab-only subgraph
    collab_graph = nx.Graph()
    for u, v, d in G.edges(data=True):
        if d.get("kind") == "collab":
            collab_graph.add_edge(u, v, weight=d.get("weight", 1.0))

    if collab_graph.number_of_nodes() > 0:
        cent = nx.degree_centrality(collab_graph)
    else:
        cent = {vt: 0.0 for vt in vt_list}

    collab_score = {v: float(cent.get(v, 0.0)) for v in vt_list}

    return popularity, collab_score


# ---------------------------------------------------------------------
# Activity & focus-activity
# ---------------------------------------------------------------------

def compute_total_activity(G: nx.Graph) -> Dict[str, float]:
    """
    Total play 'weight' for each VTuber across all games.
    This reuses the edge weights that already encode recency+duration.
    """
    vt_list = vtubers(G)
    total: Dict[str, float] = {}
    for vt in vt_list:
        total_weight = 0.0
        for g in G.neighbors(vt):
            if not is_game(G, g):
                continue
            total_weight += float(G[vt][g].get("weight", 0.0))
        total[vt] = total_weight
    return total


def compute_focus_activity(
    G: nx.Graph,
    focus_games: List[str],
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
    """
    Returns:
      focus_abs   dict vtuber -> total weight on focus games
      total_abs   dict vtuber -> total weight on all games
      focus_frac  dict vtuber -> focus_abs / (total_abs + 1e-9)
    """
    vt_list = vtubers(G)
    focus_set = set(focus_games)
    total_abs = compute_total_activity(G)

    focus_abs: Dict[str, float] = {}
    for vt in vt_list:
        w_focus = 0.0
        for g in G.neighbors(vt):
            if g in focus_set:
                w_focus += float(G[vt][g].get("weight", 0.0))
        focus_abs[vt] = w_focus

    focus_frac: Dict[str, float] = {}
    for vt in vt_list:
        tot = total_abs.get(vt, 0.0)
        focus_frac[vt] = focus_abs[vt] / (tot + 1e-9)

    return focus_abs, total_abs, focus_frac


# ---------------------------------------------------------------------
# Genre tag expansion via co-occurrence
# ---------------------------------------------------------------------

def expand_focus_tags(
    G: nx.Graph,
    focus_tags: List[str],
    cooc_threshold: int = 3,
) -> set:
    """
    Expand the base focus_tags to include tags that co-occur with them
    frequently in the graph.

    Example:
        ['fps'] might become:
        ['fps', 'shooter', 'battle_royale', 'team_shooter', 'competitive', ...]
    """
    base = {t.lower() for t in focus_tags}
    tag_co = {}

    # Build co-occurrence map: tag -> {other_tag: count}
    for g in games(G):
        tags = [t.lower() for t in G.nodes[g].get("tags", [])]
        for t in tags:
            if t not in tag_co:
                tag_co[t] = {}
            for u in tags:
                if u == t:
                    continue
                tag_co[t][u] = tag_co[t].get(u, 0) + 1

    expanded = set(base)
    for t in base:
        if t not in tag_co:
            continue
        for u, count in tag_co[t].items():
            if count >= cooc_threshold:
                expanded.add(u)

    return expanded


def _game_matches_tags_with_expanded(
    G: nx.Graph,
    game: str,
    expanded_tags: set,
) -> bool:
    g_tags = {t.lower() for t in G.nodes[game].get("tags", [])}
    return bool(expanded_tags & g_tags)


# ---------------------------------------------------------------------
# Feature extraction for (vtuber, game) in the focus-genre context
# ---------------------------------------------------------------------

def extract_pair_features_focus(
    G: nx.Graph,
    vt: str,
    game: str,
    vt_vecs: Dict[str, np.ndarray],
    vt_pop: Dict[str, float],
    vt_col: Dict[str, float],
    game_vecs: Dict[str, np.ndarray],
    focus_abs: Dict[str, float],
    total_abs: Dict[str, float],
    focus_frac: Dict[str, float],
):
    # Tag similarity (vtuber profile vs that game's tags)
    vt_vec = vt_vecs[vt]
    g_vec = game_vecs.get(game, np.zeros_like(vt_vec))
    tag_sim = float(vt_vec.dot(g_vec))

    # Popularity & collab centrality
    popularity = float(vt_pop.get(vt, 0.0))
    collab = float(vt_col.get(vt, 0.0))

    # Embedding similarity
    emb_v = G.nodes[vt].get("embedding")
    emb_g = G.nodes[game].get("embedding")
    if emb_v is not None and emb_g is not None:
        ev = emb_v / (np.linalg.norm(emb_v) + 1e-9)
        eg = emb_g / (np.linalg.norm(emb_g) + 1e-9)
        emb_sim = float(ev.dot(eg))
    else:
        emb_sim = 0.0

    # Activity signals
    total_activity = float(total_abs.get(vt, 0.0))
    focus_activity = float(focus_abs.get(vt, 0.0))
    focus_fraction = float(focus_frac.get(vt, 0.0))

    vt_deg = G.degree(vt)
    g_deg = G.degree(game)

    return np.array([
        tag_sim,
        popularity,
        collab,
        emb_sim,
        total_activity,
        focus_activity,
        focus_fraction,
        vt_deg,
        g_deg,
    ], dtype=float)


# ---------------------------------------------------------------------
# Build a tag-focused supervised dataset
# ---------------------------------------------------------------------

def build_supervised_dataset_for_tags(
    G: nx.Graph,
    focus_tags: List[str],
    negative_ratio: float = 3.0,
):
    """
    Build a supervised dataset restricted to games whose tags overlap
    with focus_tags (after expansion via co-occurrence).

    Positive examples:
        (vt, game) where vt actually played the game, and game in focus set.
    Negative examples:
        (vt, game) where game is in focus set but vt did NOT play it.
    """
    vt_list = vtubers(G)
    game_list = games(G)

    expanded_tags = expand_focus_tags(G, focus_tags)
    print(f"[ML] Focus tags expanded from {focus_tags} to {sorted(expanded_tags)}")

    # Focus games = games that have at least one expanded tag
    focus_games = [g for g in game_list if _game_matches_tags_with_expanded(G, g, expanded_tags)]
    if not focus_games:
        raise RuntimeError(f"[ML] No games match expanded focus tags {expanded_tags}")

    focus_set = set(focus_games)
    print(f"[ML] Found {len(focus_games)} focus games for tags {focus_tags}")

    vocab, vt_vecs, game_vecs = build_tag_profiles(G)
    vt_pop, vt_col = compute_structural_features(G)
    focus_abs, total_abs, focus_frac = compute_focus_activity(G, focus_games)

    X: List[np.ndarray] = []
    y: List[int] = []
    samples: List[Tuple[str, str]] = []

    for vt in vt_list:
        played = {g for g in G.neighbors(vt) if is_game(G, g)}
        played_focus = played & focus_set
        not_played_focus = list(focus_set - played_focus)

        # POSITIVES
        for g in played_focus:
            feat = extract_pair_features_focus(
                G, vt, g, vt_vecs, vt_pop, vt_col,
                game_vecs, focus_abs, total_abs, focus_frac
            )
            X.append(feat)
            y.append(1)
            samples.append((vt, g))

        # NEGATIVES
        k = min(int(len(played_focus) * negative_ratio) + 1, len(not_played_focus))
        if k > 0:
            negs = np.random.choice(not_played_focus, k, replace=False)
            for g in negs:
                feat = extract_pair_features_focus(
                    G, vt, g, vt_vecs, vt_pop, vt_col,
                    game_vecs, focus_abs, total_abs, focus_frac
                )
                X.append(feat)
                y.append(0)
                samples.append((vt, g))

    if not X:
        raise RuntimeError("[ML] No supervised samples constructed for these focus tags; check tag coverage.")

    return np.array(X), np.array(y), samples


# ---------------------------------------------------------------------
# Train a tag-focused supervised model
# ---------------------------------------------------------------------

def train_supervised_model_for_tags(G: nx.Graph, focus_tags: List[str]):
    """
    Train a GradientBoosting model restricted to games whose tags overlap
    with focus_tags (after expansion). This is recommended for genre-specific
    prediction (e.g., FPS / battle_royale).
    """
    print(f"[ML] Building supervised dataset for focus tags: {focus_tags}")
    X, y, samples = build_supervised_dataset_for_tags(G, focus_tags)

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y)
    print(f"[ML] Training GradientBoosting on {len(Xtr)} samples (tag-focused).")

    model = GradientBoostingClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.7,
    )
    model.fit(Xtr, ytr)

    auc = roc_auc_score(yte, model.predict_proba(Xte)[:, 1])
    print(f"[ML] TAG-FOCUSED AUC = {auc:.4f}")

    return model


# ---------------------------------------------------------------------
# Predicting for a NEW game (only tags given)
# ---------------------------------------------------------------------

def predict_game_probability_supervised(
    G: nx.Graph,
    model,
    game_tags: List[str],
):
    """
    Predict P(VTuber will play a NEW game whose tags are game_tags.

    Uses the same expanded focus-tag logic as training:
      - focus games = existing games whose tags overlap with expanded tags
      - features include focus activity / fraction.
    """
    vt_list = vtubers(G)
    game_list = games(G)

    vocab, vt_vecs, game_vecs = build_tag_profiles(G)
    idx = {t: i for i, t in enumerate(vocab)}

    # New game tag vector for tag-sim features
    new_vec = np.zeros(len(vocab), float)
    for t in game_tags:
        tl = t.lower()
        if tl in idx:
            new_vec[idx[tl]] = 1.0
    new_vec = new_vec / (np.linalg.norm(new_vec) + 1e-9)

    # Expanded focus tags
    expanded_tags = expand_focus_tags(G, game_tags)

    # Focus games and activity/statistics
    focus_games = [g for g in game_list if _game_matches_tags_with_expanded(G, g, expanded_tags)]
    if not focus_games:
        print("[ML] WARNING: No focus games match these tags during prediction.")
    focus_abs, total_abs, focus_frac = compute_focus_activity(G, focus_games)

    # Build "pseudo-embedding" of new game as avg embedding of similar games
    tagset = expanded_tags
    emb_list = []
    for g in game_list:
        gtags = {t.lower() for t in G.nodes[g].get("tags", [])}
        if tagset & gtags:
            emb = G.nodes[g].get("embedding")
            if emb is not None:
                emb_list.append(emb)

    if emb_list:
        game_emb = np.mean(emb_list, axis=0)
        game_emb = game_emb / (np.linalg.norm(game_emb) + 1e-9)
    else:
        game_emb = None

    vt_pop, vt_col = compute_structural_features(G)

    results: List[Tuple[str, str, float]] = []

    for vt in vt_list:
        vt_vec = vt_vecs[vt]

        # tag similarity vs new game
        tag_sim = float(vt_vec.dot(new_vec))

        popularity = float(vt_pop.get(vt, 0.0))
        collab = float(vt_col.get(vt, 0.0))

        # embedding similarity vs new game embedding
        emb_v = G.nodes[vt].get("embedding")
        if emb_v is not None and game_emb is not None:
            ev = emb_v / (np.linalg.norm(emb_v) + 1e-9)
            emb_sim = float(ev.dot(game_emb))
        else:
            emb_sim = 0.0

        total_activity = float(total_abs.get(vt, 0.0))
        focus_activity = float(focus_abs.get(vt, 0.0))
        focus_fraction = float(focus_frac.get(vt, 0.0))

        vt_deg = G.degree(vt)

        feat = np.array([
            tag_sim,
            popularity,
            collab,
            emb_sim,
            total_activity,
            focus_activity,
            focus_fraction,
            vt_deg,
            0.0,  # new game degree unknown
        ], float).reshape(1, -1)

        prob = float(model.predict_proba(feat)[0, 1])
        results.append((vt, G.nodes[vt].get("name", vt), prob))

    results.sort(key=lambda r: r[2], reverse=True)
    return results


# ---------------------------------------------------------------------
# Debug helper: show genre activity
# ---------------------------------------------------------------------

def show_genre_activity(
    G: nx.Graph,
    focus_tags: List[str],
    top_k: int = 20,
):
    """
    Debug function: print VTubers ranked by focus-genre activity and fraction.

    This shows which VTubers truly specialize in the focus genre, according to
    the recency+duration-weighted edges in the graph.

    Example:
        show_genre_activity(G, ["fps", "multiplayer", "battle_royale"])
    """
    game_list = games(G)
    expanded = expand_focus_tags(G, focus_tags)
    focus_games = [g for g in game_list if _game_matches_tags_with_expanded(G, g, expanded)]
    focus_abs, total_abs, focus_frac = compute_focus_activity(G, focus_games)

    rows = []
    for vt in vtubers(G):
        name = G.nodes[vt].get("name", vt)
        fa = focus_abs.get(vt, 0.0)
        ta = total_abs.get(vt, 0.0)
        ff = focus_frac.get(vt, 0.0)
        rows.append((vt, name, fa, ta, ff))

    # Sort primarily by focus_abs, secondarily by focus_fraction
    rows.sort(key=lambda r: (r[2], r[4]), reverse=True)

    print(f"\n[DEBUG] Genre activity for tags {focus_tags} (expanded: {sorted(expanded)})")
    print(f"Top {top_k} VTubers by focus-genre activity:\n")
    print("rank | focus_weight | total_weight | focus_frac | name")
    print("-----+--------------+-------------+------------+-----------------------------")

    for i, (_, name, fa, ta, ff) in enumerate(rows[:top_k], 1):
        print(f"{i:4d} | {fa:12.3f} | {ta:11.3f} | {ff:10.3f} | {name}")

    #for g in G.neighbors("UC1uv2Oq6kNxgATlCiez59hw"):
    #    if G.nodes[g]["type"] == "game":
    #        print(g, G.nodes[g].get("name"), G.nodes[g].get("tags"))

    #vt = "UC1uv2Oq6kNxgATlCiez59hw"   # whatever key you use
    #for g in G.neighbors(vt):
    #    print(G.nodes[g].get("name"), G.nodes[g].get("tags"))

    #vt = "UC1uv2Oq6kNxgATlCiez59hw"

    #for g in G.neighbors(vt):
    #    if G.nodes[g]["type"] == "game":
    #        print(g, G.nodes[g]["name"], G.nodes[g].get("tags"),
     #           G[vt][g].get("weight"))



# ---------------------------------------------------------------------
# CLI entry for debugging
# ---------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import pickle
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description="Debug tools for VTuber genre activity and supervised model."
    )
    parser.add_argument(
        "--graph",
        default="vtuber_graph.pkl",
        help="Path to pickled NetworkX graph (from vtuber_nx_pipeline).",
    )
    parser.add_argument(
        "--tags",
        nargs="+",
        required=True,
        help="Genre tags, e.g. --tags fps multiplayer battle_royale",
    )
    parser.add_argument(
        "--show-genre-activity",
        action="store_true",
        help="Print VTubers ranked by focus-genre activity and fraction.",
    )
    parser.add_argument(
        "--train-and-preview",
        action="store_true",
        help="Train a tag-focused model and print a small top-10 preview.",
    )

    args = parser.parse_args()

    graph_path = Path(args.graph)
    if not graph_path.exists():
        raise FileNotFoundError(f"Graph file not found: {graph_path}")

    with graph_path.open("rb") as f:
        G = pickle.load(f)

    if args.show_genre_activity:
        show_genre_activity(G, args.tags, top_k=20)

    if args.train_and_preview:
        print("\n[ML] Training tag-focused model for preview...")
        model = train_supervised_model_for_tags(G, args.tags)
        preds = predict_game_probability_supervised(G, model, args.tags)

        print("\n[ML] Top 10 VTubers by predicted probability:\n")
        for i, (_, name, prob) in enumerate(preds[:10], 1):
            print(f"{i:2d}. {name} | p={prob:.3f}")
