# python3 generate_game_tags_from_streams.py --streams vtuber_streams_with_collabs/ --output game_tags_full_enriched.json
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build a game_tags_full_enriched.json file by reading an entire directory
of Holodex stream JSON files.

Game extraction priority:
    1. topic_id
    2. game
    (No title-based guessing unless desired — easy to add later.)

Tagging mode:
    Balanced Mode B
"""

import json
import re
import argparse
from pathlib import Path
from collections import defaultdict


# ============================================================
# ARGUMENT PARSER
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Generate game tags from stream JSON files")
    parser.add_argument("--streams", required=True, help="Directory containing *.json stream files")
    parser.add_argument("--output", required=True, help="Output JSON file")
    return parser.parse_args()


# ============================================================
# NORMALIZATION + CANONICALIZATION
# ============================================================

def to_canonical_title_case(name: str) -> str:
    if not isinstance(name, str):
        return ""
    s = name.strip()
    s = s.replace("_", " ")
    s = re.sub(r"[#:_\-]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.title()


# ============================================================
# FRANCHISE MERGING (Option C rules)
# ============================================================

FRANCHISES = {
    "Apex Legends":          ["apex"],
    "Mario Kart":            ["mario kart"],
    "Resident Evil":         ["resident", "biohazard"],
    "Final Fantasy":         ["final fantasy", "ff"],
    "Pokémon":               ["pokemon"],
    "Dragon Ball":           ["dragon ball"],
    "The Legend Of Zelda":   ["zelda", "breath of the wild", "tears of the kingdom"],
    "Monster Hunter":        ["monster hunter", "monhun"],
    "Persona":               ["persona"],
    "Yakuza":                ["yakuza", "ryu ga gotoku"],
    "Halo":                  ["halo"],
    "Call Of Duty":          ["call of duty", "cod"],
    "Counter-Strike":        ["counter-strike", "counter strike", "csgo"],
    "Fortnite":              ["fortnite"],
    "League Of Legends":     ["league of legends", "lol"],
    "Overwatch":             ["overwatch"],
    "Elden Ring":            ["elden ring"],
    "Minecraft":             ["minecraft", "マイクラ"],
    "Honkai Star Rail":      ["honkai star rail"],
    "Genshin Impact":        ["genshin"],
}


def detect_franchise(name: str) -> str | None:
    lower = name.lower()
    for canon, patterns in FRANCHISES.items():
        if any(p in lower for p in patterns):
            return canon
    return None


# ============================================================
# NON-GAME DETECTION (WITH WORD BOUNDARY FIX)
# ============================================================

NON_GAME_KEYWORDS = [
    "asmr", "talk", "chat", "freechat", "zatsu", "membership", "members-only",
    "marshmallow", "supachat", "superchat", "karaoke", "singing", "cover",
    "shorts", "clip", "reaction", "watchalong", "unboxing", "tour",
    "morning", "good_morning", "morning_talk", "breakfast",
    "drawing", "art", "doodle", "sketch",
    "study", "language", "lesson",
    "binaural", "relax"
]

NON_GAME_PATTERNS = [
    re.compile(rf"(^|[ _-]){re.escape(word)}([ _-]|$)", re.IGNORECASE)
    for word in NON_GAME_KEYWORDS
]


def looks_non_game(text: str) -> bool:
    text = text.lower()
    return any(pat.search(text) for pat in NON_GAME_PATTERNS)


def infer_is_game(inputs):
    """
    If *every* input looks non-game, it's non-game.
    Else it's a game.
    """
    found_game_like = False
    for raw in inputs:
        if not looks_non_game(raw):
            found_game_like = True
    return found_game_like


# ============================================================
# BALANCED GENRE TAGGING (MODE B)
# ============================================================

def add_tags_for_string(tagset, s: str):
    s = s.lower()

    # --- Shooters / FPS ---
    if "battlefield" in s:
        tagset.update(["fps", "shooter", "military", "competitive", "multiplayer"])

    if "apex" in s:
        tagset.update(["battle_royale", "fps", "competitive", "multiplayer"])

    if "call of duty" in s or s == "cod" or "call_of_duty" in s:
        tagset.update(["fps", "shooter", "military", "competitive", "multiplayer"])

    if "valorant" in s:
        tagset.update(["fps", "team_shooter", "competitive", "multiplayer"])

    if "counter-strike" in s or "counter strike" in s or "csgo" in s:
        tagset.update(["fps", "shooter", "competitive", "multiplayer"])

    if "overwatch" in s or "team fortress" in s or "foamstars" in s:
        tagset.update(["fps", "team_shooter", "competitive", "multiplayer"])

    # --- MOBAs ---
    if "league of legends" in s or "lol" in s:
        tagset.update(["moba", "competitive", "multiplayer"])

    if "dota" in s:
        tagset.update(["moba", "competitive", "multiplayer"])

    if "pokemon unite" in s or "arena of valor" in s or "mobile legends" in s:
        tagset.update(["moba", "competitive", "multiplayer"])

    # --- Racing / Sports ---
    if "mario kart" in s:
        tagset.update(["racing", "party_game", "multiplayer"])

    if "forza" in s or "gran turismo" in s or "need for speed" in s:
        tagset.update(["racing", "competitive"])

    if "fifa" in s or "nba" in s or "mlb" in s or "soccer" in s:
        tagset.update(["sports", "competitive", "multiplayer"])

    # --- Platformers ---
    if "mario" in s or "kirby" in s or "yoshi" in s or "crash" in s or "spyro" in s:
        tagset.add("platformer")

    if "64" in s and "mario" in s:
        tagset.add("three_d_platformer")

    if "celeste" in s or "hollow knight" in s or "ori" in s:
        tagset.update(["platformer", "indie"])

    # --- Soulslikes ---
    if any(k in s for k in ["dark souls", "demon", "elden ring", "sekiro", "lies of p"]):
        tagset.update(["soulslike", "action_rpg", "difficult"])

    # --- Horror ---
    if any(k in s for k in ["horror", "phasmophobia", "amnesia", "outlast",
                            "visage", "corpse party", "mortuary", "yomawari"]):
        tagset.add("horror")

    if "resident evil" in s or "biohazard" in s:
        tagset.add("survival_horror")

    # --- Roguelike / Roguelite ---
    if any(k in s for k in ["hades", "binding of isaac", "slay the spire",
                            "vampire survivors", "brotato"]):
        tagset.update(["roguelike", "indie"])

    # --- Rhythm ---
    if any(k in s for k in ["project diva", "osu", "taiko", "muse dash",
                            "rhythm", "friday night funkin"]):
        tagset.update(["rhythm", "music_game"])

    # --- JRPG ---
    if any(k in s for k in ["final fantasy", "dragon quest", "persona",
                            "bravely default", "ni no kuni", "xenoblade"]):
        tagset.update(["jrpg", "rpg", "story_driven", "anime_style"])

    # --- Open World ---
    if any(k in s for k in ["zelda", "breath of the wild",
                            "gta", "ghost of tsushima", "hogwarts legacy"]):
        tagset.update(["open_world", "action_adventure"])

    # --- Farming / Cozy ---
    if any(k in s for k in ["stardew", "story of seasons", "rune factory",
                            "harvest moon", "coral island"]):
        tagset.update(["farming_sim", "life_sim", "cozy"])

    # --- Sandbox / Survival ---
    if any(k in s for k in ["minecraft", "terraria", "raft", "subnautica",
                            "core keeper"]):
        tagset.update(["sandbox", "crafting", "survival"])

    # --- Strategy ---
    if any(k in s for k in ["age of empires", "civilization",
                            "total war", "starcraft", "warcraft"]):
        tagset.update(["strategy"])

    # --- Party games ---
    if any(k in s for k in ["jackbox", "gang beasts", "mario party",
                            "ultimate chicken horse"]):
        tagset.update(["party_game", "multiplayer"])


def infer_tags(canon, inputs, is_game):
    if not is_game:
        return []
    tagset = set()
    for text in inputs + [canon]:
        add_tags_for_string(tagset, text)
    return sorted(tagset)


# ============================================================
# STREAM PROCESSING
# ============================================================

def collect_games_from_directory(path: Path):
    game_inputs = defaultdict(list)
    for file in path.glob("*.json"):
        with open(file, "r", encoding="utf-8") as f:
            streams = json.load(f)

        for stream in streams:
            topic = stream.get("topic_id")
            game = stream.get("game")

            chosen = topic or game
            if not chosen:
                continue

            canon_fr = detect_franchise(chosen)
            canon_name = canon_fr if canon_fr else to_canonical_title_case(chosen)

            game_inputs[canon_name].append(chosen)

    return game_inputs


# ============================================================
# MAIN
# ============================================================

def main():
    args = parse_args()
    stream_dir = Path(args.streams)

    raw_games = collect_games_from_directory(stream_dir)

    enriched = {}

    for canon, inputs in raw_games.items():
        isg = infer_is_game(inputs)
        tags = infer_tags(canon, inputs, isg)

        enriched[canon] = {
            "inputs": sorted(set(inputs)),
            "is_game": isg,
            "tags": tags
        }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(enriched, f, ensure_ascii=False, indent=2)

    print(f"Generated {len(enriched)} canonical games → {args.output}")


if __name__ == "__main__":
    main()
