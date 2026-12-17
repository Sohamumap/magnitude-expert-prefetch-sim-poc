import json
from sim import run
trace = json.load(open("data/trace.json"))
print("8 layers x 32 experts, top-2 routing, 1500 tokens. Fast tier holds 24 of 256 experts, RAM 96.\n")
for kw in [dict(policy="lru"), dict(policy="freq"), dict(policy="lru", prefetch=True), dict(policy="freq", prefetch=True)]:
    r = run(trace, 24, 96, **kw)
    print(f"{r['policy']:16} {r['tok_per_s']:>6} tok/s   fast-tier hit rate {r['hit_rate']:.1%}   SSD loads {r['ssd_loads']:>4}   RAM loads {r['ram_loads']:>5}")
