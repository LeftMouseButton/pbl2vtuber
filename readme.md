1) fetch streams (set holodex api key first):   python holodex_collab_client.py
2) add tags: python3 generate_game_tags_from_streams.py --streams vtuber_streams_with_collabs/ --output tags.json

3) python vtuber_nx_pipeline.py   --streams streams/vtuber_streams_with_collabs   --tags tags.json   --graph-out vtuber_graph.pkl   --compute-embeddings   --use-embeddings   --game-tags fps multiplayer battle_royale


extra) python vtuber_ml_supervised.py --graph vtuber_graph.pkl     --tags rpg jrpg     --show-genre-activity















3) python vtuber_nx_pipeline.py \
  --streams streams/vtuber_streams_with_collabs \
  --tags tags.json \
  --graph-out vtuber_graph.pkl \
  --compute-embeddings \
  --use-embeddings \
  --game-tags action fps roguelike