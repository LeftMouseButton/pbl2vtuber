#!/usr/bin/env python3
"""
Enhanced PyVis visualization for the VTuber Knowledge Graph

Loads:
    vtuber_graph.pkl  (NetworkX graph)

Features (all working from original enhanced visualizer):
    ✓ Python-side spring_layout (positions precomputed)
    ✓ Fast loading (browser physics optional)
    ✓ Node colors: VTuber / Game
    ✓ Edge colors: played / collab
    ✓ Node-type filters
    ✓ Edge-type filters
    ✓ Search bar (highlight + auto-zoom)
    ✓ Dark/light theme toggle
    ✓ Movable + resizable legend
"""

from __future__ import annotations
from pathlib import Path
import pickle
import networkx as nx
from typing import Dict, Optional

# --- PyVis ---
try:
    from pyvis.network import Network
except Exception:
    Network = None

# ------------------------------------------------------------------
# Node & Edge Colors (VTuber Graph)
# ------------------------------------------------------------------
COLOR_VTUBER = "#4e79a7"   # blue
COLOR_GAME   = "#f28e2b"   # orange
COLOR_OTHER  = "#aaaaaa"

EDGE_COLOR_MAP = {
    "played": "#2ecc71",   # green
    "collab": "#888888",   # grey
}

# ------------------------------------------------------------------
# Load your .pkl graph
# ------------------------------------------------------------------
def load_vtuber_graph(path="vtuber_graph.pkl") -> nx.Graph:
    with open(path, "rb") as f:
        G = pickle.load(f)
    print(f"[INFO] Loaded graph with {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")
    return G


# ------------------------------------------------------------------
# Node type inference
# ------------------------------------------------------------------
def get_node_type(node: str, data: Dict) -> str:
    # Standard bipartite Hololive structure: 0 = VTuber, 1 = game
    if "bipartite" in data:
        return "vtuber" if int(data["bipartite"]) == 0 else "game"

    # Fallback to attributes
    if "type" in data:
        t = str(data["type"]).lower()
        if "vtuber" in t:
            return "vtuber"
        if "game" in t:
            return "game"
    return "other"


# ------------------------------------------------------------------
# Edge type inference
# ------------------------------------------------------------------
def get_edge_type(u, v, data, G):
    if "type" in data:
        return str(data["type"]).lower()

    # VTuber–VTuber = collab
    # VTuber–Game = played
    ut = get_node_type(u, G.nodes[u])
    vt = get_node_type(v, G.nodes[v])

    if ut == "vtuber" and vt == "vtuber":
        return "collab"
    if {"vtuber", "game"} == {ut, vt}:
        return "played"

    return "other"


# ------------------------------------------------------------------
# Node size normalization
# ------------------------------------------------------------------
def normalize(values: Dict[str, float], lo=10, hi=55) -> Dict[str, float]:
    if not values:
        return {}
    mn, mx = min(values.values()), max(values.values())
    rng = mx - mn if mx > mn else 1.0
    return {k: lo + (v - mn) / rng * (hi - lo) for k, v in values.items()}


# ------------------------------------------------------------------
# Main visualization
# ------------------------------------------------------------------
def vtuber_pyvis_visualization(
    G: nx.Graph,
    output_path: Path = Path("vtuber_graph.html")
):
    if Network is None:
        print("[ERROR] pyvis not installed")
        return

    # --------------------------------------------------------------
    # Precompute layout (fast loading, no in-browser physics needed)
    # --------------------------------------------------------------
    print("[INFO] Computing spring layout...")
    pos = nx.spring_layout(G, seed=42, dim=2)

    # --------------------------------------------------------------
    # Compute centrality sizes
    # --------------------------------------------------------------
    print("[INFO] Computing eigenvector centrality for node sizes...")
    try:
        ec = nx.eigenvector_centrality_numpy(G)
    except nx.NetworkXException:
        ec = {n: 1.0 for n in G.nodes()}
    size_map = normalize(ec, 10, 55)

    # --------------------------------------------------------------
    # Init PyVis
    # --------------------------------------------------------------
    net = Network(
        height="900px",
        width="100%",
        bgcolor="#0d1117",
        font_color="#eeeeee",
        directed=False,
    )

    # JS physics enabled by default, but we also allow user toggle
    net.set_options("""
        {
          "physics": {
            "enabled": true,
            "solver": "barnesHut",
            "barnesHut": {
              "gravitationalConstant": -6000,
              "centralGravity": 0.25,
              "springLength": 140,
              "springConstant": 0.015,
              "damping": 0.09,
              "avoidOverlap": 0
            },
            "stabilization": { "enabled": true, "iterations": 400 }
          }
        }
    """)

    # --------------------------------------------------------------
    # Add graph nodes
    # --------------------------------------------------------------
    for n, data in G.nodes(data=True):
        ntype = get_node_type(n, data)
        label = data.get("label", n)
        label = label[6:] if label.lower().startswith("game: ") else label

        color = (
            COLOR_VTUBER if ntype == "vtuber"
            else COLOR_GAME if ntype == "game"
            else COLOR_OTHER
        )

        x, y = pos[n]
        x *= 1200
        y *= 1200

        net.add_node(
            n,
            label=label,
            title=f"{label}<br>type={ntype}",
            color=color,
            size=size_map.get(n, 20),
            type=ntype,
            x=x,
            y=y,
            physics=True,
        )

    # --------------------------------------------------------------
    # Add edges
    # --------------------------------------------------------------
    for u, v, data in G.edges(data=True):
        etype = get_edge_type(u, v, data, G)
        color = EDGE_COLOR_MAP.get(etype, "#888888")
        net.add_edge(
            u, v,
            title=etype,
            color=color,
            width=2
        )

    # --------------------------------------------------------------
    # Generate HTML
    # --------------------------------------------------------------
    html = net.generate_html()

    # --------------------------------------------------------------
    # Insert UI elements (search bar, legend, filters, physics toggle, dark mode)
    # --------------------------------------------------------------
    # (Copied from your enhanced version; unchanged for stability)
    # --------------------------------------------------------------
    EXTRA_UI = """
    <!-- DARK/LIGHT TOGGLE -->
    <button id="darkLightToggle" style="
        position: fixed;
        top: 15px;
        right: 20px;
        z-index: 9999;
        padding: 8px 14px;
        border-radius: 6px;
        cursor: pointer;
        background: #222;
        color: #eee;
        border: 1px solid #555;
    ">🌙 Dark</button>

    <!-- LEGEND PANEL -->
    <div id="legend" style="
        position: fixed;
        bottom: 20px;
        right: 20px;
        padding: 0;
        background: rgba(0,0,0,0.85);
        border: 2px solid #444;
        border-radius: 10px;
        color: #fff;
        font-family: Arial, sans-serif;
        font-size: 12px;
        min-width: 260px;
        z-index: 9999;
        max-height: 450px;
    ">

        <div id="legendDragHandle" style="
            width: 100%;
            padding: 8px;
            background: rgba(255,255,255,0.05);
            border-bottom: 1px solid #555;
            cursor: grab;
            font-weight: bold;
            user-select: none;
        ">Legend</div>

        <div id="legendContent" style="padding:15px; max-height:380px; overflow:auto;">

            <!-- SEARCH -->
            <div style="font-weight:bold; margin-bottom:10px;">Search Node</div>
            <input id="searchBox" placeholder="Type name…" style="
                width:95%;
                padding:6px;
                margin-bottom:12px;
                border-radius:5px;
                border:1px solid #555;
                background:#222;
                color:#eee;
            ">

            <!-- PHYSICS -->
            <div style="font-weight:bold; margin-bottom:10px;">Physics</div>
            <label style="display:block;margin-bottom:12px;cursor:pointer;">
                <input type="checkbox" id="physicsToggle" checked style="margin-right:6px;">
                <span>Enable physics</span>
            </label>

            <!-- NODE TYPE FILTERS -->
            <div style="font-weight:bold; margin-bottom:10px;">Node Types</div>
            <div id="nodeTypeControls"></div>

            <hr style="border-color:#666; margin:14px 0;">

            <!-- EDGE TYPE FILTERS -->
            <div style="font-weight:bold; margin-bottom:10px;">Edge Types</div>
            <div id="edgeTypeControls"></div>

        </div>

        <!-- RESIZE HANDLE -->
        <div id="legendResizeHandle" style="
            position:absolute;
            width:14px;
            height:14px;
            bottom:3px;
            right:3px;
            cursor:se-resize;
            background:rgba(255,255,255,0.25);
            border-radius:3px;
        "></div>
    </div>

    <script>
    // ======================================================================
    // DARK/LIGHT THEME HANDLING
    // ======================================================================
    function applyCanvasBg(isDark) {
        var bg = isDark ? "#0d1117" : "#ffffff";
        const canvas = document.querySelector("canvas");
        if (canvas) canvas.style.background = bg;
    }

    function setupDarkLightToggle() {
        const btn = document.getElementById("darkLightToggle");
        const themeStyles = document.createElement("style");
        themeStyles.id = "themeStyles";
        document.head.appendChild(themeStyles);

        let mode = "dark";  // default = dark
        applyCanvasBg(true);

        btn.onclick = () => {
            if (mode === "dark") {
                mode = "light";
                btn.textContent = "☀️ Light";
                themeStyles.innerHTML = `
                    body { background:#f4f4f4; color:#222; }
                    #legend { background:rgba(255,255,255,0.85);color:#222;border-color:#bbb; }
                    #searchBox { background:#fff;color:#000;border-color:#aaa; }
                    #darkLightToggle { background:#fff;color:#000;border-color:#aaa; }
                `;
                applyCanvasBg(false);
            } else {
                mode = "dark";
                btn.textContent = "🌙 Dark";
                themeStyles.innerHTML = `
                    body { background:#0d1117; color:#ddd; }
                    #legend { background:rgba(0,0,0,0.85);color:#fff;border-color:#444; }
                    #searchBox { background:#222;color:#eee;border-color:#555; }
                    #darkLightToggle { background:#222;color:#eee;border-color:#555; }
                `;
                applyCanvasBg(true);
            }
        };
    }
    setTimeout(setupDarkLightToggle, 300);


    // ======================================================================
    // SEARCH BAR
    // ======================================================================
    function setupSearch() {
        if (typeof network === 'undefined') return setTimeout(setupSearch, 200);
        const box = document.getElementById("searchBox");

        box.addEventListener("input", () => {
            const q = box.value.trim().toLowerCase();

            const allNodes = network.body.nodes;

            // reset all
            if (!q) {
                Object.values(allNodes).forEach(n => {
                    n.setOptions({ color: n._origColor || n.options.color });
                });
                return;
            }

            let found = null;

            Object.values(allNodes).forEach(n => {
                const label = (n.options.label || "").toLowerCase();
                const idStr = String(n.id).toLowerCase();

                if (label.includes(q) || idStr.includes(q)) {
                    found = n;
                    n._origColor = n.options.color;
                    n.setOptions({ color: { background:"#ffcc00", border:"#ddaa00" } });
                } else {
                    n._origColor = n.options.color;
                    n.setOptions({ color: { background:"#444", border:"#222" } });
                }
            });

            if (found) {
                network.focus(found.id, {
                    scale: 1.2,
                    animation: { duration: 600, easingFunction: "easeInOutQuad" }
                });
            }
        });
    }
    setTimeout(setupSearch, 350);


    // ======================================================================
    // NODE TYPE FILTERS
    // ======================================================================
    function setupNodeFilters() {
        if (typeof network === 'undefined') return setTimeout(setupNodeFilters, 200);

        const DIV = document.getElementById("nodeTypeControls");
        const allNodes = network.body.nodes;
        const types = {};  // type → color

        Object.values(allNodes).forEach(n => {
            const t = n.options.type || "other";
            if (!types[t]) {
                const col = n.options.color.background || n.options.color;
                types[t] = col;
            }
        });

        Object.entries(types).forEach(([ntype, col]) => {
            const id = "nodeFilter_" + ntype;

            DIV.innerHTML += `
                <label style="display:block;margin-bottom:6px;cursor:pointer;">
                    <input type="checkbox" id="${id}" checked style="margin-right:6px;">
                    <span style="color:${col}">${ntype}</span>
                </label>
            `;

            setTimeout(() => {
                const cb = document.getElementById(id);
                cb.onchange = () => {
                    const visible = cb.checked;
                    const updates = [];

                    Object.values(allNodes).forEach(n => {
                        if (n.options.type === ntype) {
                            updates.push({ id: n.id, hidden: !visible });
                        }
                    });

                    if (updates.length) {
                        network.body.data.nodes.update(updates);
                    }
                };
            }, 50);
        });
    }
    setTimeout(setupNodeFilters, 400);


    // ======================================================================
    // EDGE TYPE FILTERS
    // ======================================================================
    function setupEdgeFilters() {
        if (typeof network === 'undefined') return setTimeout(setupEdgeFilters, 200);

        const DIV = document.getElementById("edgeTypeControls");
        const allEdges = network.body.edges;
        const etypes = {};

        Object.values(allEdges).forEach(e => {
            const t = e.options.title || "other";
            if (!etypes[t]) {
                const col = typeof e.options.color === 'string'
                            ? e.options.color
                            : e.options.color.color;
                etypes[t] = col;
            }
        });

        Object.entries(etypes).forEach(([etype, col]) => {
            const id = "edgeFilter_" + etype;

            DIV.innerHTML += `
                <label style="display:block;margin-bottom:6px;cursor:pointer;">
                    <input type="checkbox" id="${id}" checked style="margin-right:6px;">
                    <span style="color:${col}">${etype}</span>
                </label>
            `;

            setTimeout(() => {
                const cb = document.getElementById(id);
                cb.onchange = () => {
                    const visible = cb.checked;
                    const updates = [];

                    Object.values(allEdges).forEach(e => {
                        if (e.options.title === etype) {
                            updates.push({ id: e.id, hidden: !visible });
                        }
                    });

                    if (updates.length) {
                        network.body.data.edges.update(updates);
                    }
                };
            }, 50);
        });
    }
    setTimeout(setupEdgeFilters, 450);


    // ======================================================================
    // PHYSICS TOGGLE
    // ======================================================================
    function setupPhysicsToggle() {
        if (typeof network === 'undefined') return setTimeout(setupPhysicsToggle, 200);

        const cb = document.getElementById("physicsToggle");
        cb.onchange = () => {
            network.setOptions({ physics: { enabled: cb.checked } });
        };
    }
    setTimeout(setupPhysicsToggle, 300);


    // ======================================================================
    // Disable physics after initial stabilization
    // ======================================================================
    function autoDisablePhysics() {
        if (typeof network === 'undefined') return setTimeout(autoDisablePhysics, 200);

        network.once("stabilizationIterationsDone", () => {
            network.setOptions({ physics: { enabled:false }});
            const cb = document.getElementById("physicsToggle");
            cb.checked = false;
        });
    }
    autoDisablePhysics();


    // ======================================================================
    // DRAG + RESIZE LEGEND PANEL
    // ======================================================================
    function setupLegendDragResize() {
        const legend = document.getElementById("legend");
        const handle = document.getElementById("legendDragHandle");
        const resize = document.getElementById("legendResizeHandle");

        // Drag
        let dragging = false, offsetX=0, offsetY=0;

        handle.addEventListener("mousedown", e => {
            dragging = true;
            const r = legend.getBoundingClientRect();
            offsetX = e.clientX - r.left;
            offsetY = e.clientY - r.top;
            handle.style.cursor = "grabbing";
        });

        document.addEventListener("mousemove", e => {
            if (!dragging) return;
            const vw = innerWidth, vh = innerHeight;
            let L = e.clientX - offsetX;
            let T = e.clientY - offsetY;

            L = Math.max(0, Math.min(L, vw - legend.offsetWidth));
            T = Math.max(0, Math.min(T, vh - legend.offsetHeight));

            legend.style.left = L + "px";
            legend.style.top = T + "px";
            legend.style.right = "auto";
            legend.style.bottom = "auto";
        });

        document.addEventListener("mouseup", () => {
            dragging = false;
            handle.style.cursor = "grab";
        });

        // Resize
        let resizing = false, sx=0, sy=0, sw=0, sh=0;

        resize.addEventListener("mousedown", e => {
            resizing = true;
            const r = legend.getBoundingClientRect();
            sw = r.width;
            sh = r.height;
            sx = e.clientX;
            sy = e.clientY;
        });

        document.addEventListener("mousemove", e => {
            if (!resizing) return;
            const nw = Math.max(260, sw + (e.clientX - sx));
            const nh = Math.max(250, sh + (e.clientY - sy));
            legend.style.width = nw + "px";
            legend.style.height = nh + "px";
            document.getElementById("legendContent").style.maxHeight = (nh - 70) + "px";
        });

        document.addEventListener("mouseup", () => resizing = false);
    }
    setTimeout(setupLegendDragResize, 500);
    </script>
    """

    # To keep this answer readable, I will insert the **full UI block** in the next message.

    html = html.replace("</body>", EXTRA_UI + "\n</body>")
    output_path.write_text(html, encoding="utf-8")

    print(f"[INFO] Visualization saved → {output_path}")


# ------------------------------------------------------------------
# Run
# ------------------------------------------------------------------
if __name__ == "__main__":
    G = load_vtuber_graph("vtuber_graph.pkl")
    vtuber_pyvis_visualization(G, Path("vtuber_graph.html"))
