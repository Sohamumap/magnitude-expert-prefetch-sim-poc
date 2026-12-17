"""Mock routing trace: 8 layers, 32 experts per layer, top-2 routing. Tokens come in topics; each
topic prefers a small set of experts per layer, and experts in consecutive layers are correlated."""
import json, random
rng = random.Random(5)
LAYERS, EXPERTS, TOPK = 8, 32, 2
topics = [[rng.sample(range(EXPERTS), 4) for _ in range(LAYERS)] for _ in range(4)]
trace = []
topic = 0
for t in range(1500):
    if rng.random() < 0.01:
        topic = rng.randrange(len(topics))
    tok = []
    for l in range(LAYERS):
        pref = topics[topic][l]
        chosen = set()
        while len(chosen) < TOPK:
            chosen.add(rng.choice(pref) if rng.random() < 0.85 else rng.randrange(EXPERTS))
        tok.append(sorted(chosen))
    trace.append(tok)
json.dump(trace, open("data/trace.json", "w"))
