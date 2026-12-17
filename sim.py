"""Simulate where mixture-of-experts weights live while a large model runs on a laptop.

A big MoE model doesn't fit in GPU memory, but each token only uses a few experts per layer. So
experts move between tiers: GPU/unified memory (fast, small), system RAM (medium) and SSD (slow,
large). This replays a routing trace (which experts each token used per layer) and compares:
- lru: keep the most recently used experts in the fast tier, load on a miss;
- freq: keep experts with the highest recency-decayed use count, so one stray routing to a rare
  expert doesn't push out an expert every token needs;
- + prefetch: while layer L computes, predict layer L+1's experts from how often experts in
  consecutive layers were used together so far, and load the likely ones during compute.
Load time is added as a stall on a miss; a prefetch that finishes inside the layer's compute time
costs nothing. Reports tokens per second, fast-tier hit rate and loads from each tier."""
from collections import OrderedDict, defaultdict

LOAD_MS = {"ram": 4.0, "ssd": 22.0}  # ms to bring one expert into the fast tier


class Tier:
    def __init__(self, capacity, policy="lru", half_life=200):
        self.capacity, self.policy = capacity, policy
        self.decay = 0.5 ** (1 / half_life)
        self.items = OrderedDict()
        self.score, self.last = defaultdict(float), defaultdict(int)
        self.clock = 0

    def tick(self):
        self.clock += 1

    def _s(self, k):
        return self.score[k] * self.decay ** (self.clock - self.last[k])

    def touch(self, k):
        self.score[k] = self._s(k) + 1
        self.last[k] = self.clock
        if k in self.items:
            self.items.move_to_end(k)

    def __contains__(self, k):
        return k in self.items

    def add(self, k, force=False):
        if k in self.items:
            return
        if len(self.items) >= self.capacity:
            if self.policy == "lru":
                self.items.popitem(last=False)
            else:
                victim = min(self.items, key=self._s)
                if not force and self._s(victim) > self._s(k):
                    return  # not worth caching: colder than everything already here
                del self.items[victim]
        self.items[k] = True


def run(trace, fast_slots, ram_slots, policy="lru", prefetch=False, compute_ms=1.5, prefetch_k=2):
    fast, ram = Tier(fast_slots, policy), Tier(ram_slots, "lru")
    nxt = defaultdict(lambda: defaultdict(int))  # (layer, expert) -> next-layer expert -> count
    st = {"hits": 0, "ram": 0, "ssd": 0, "prefetched": 0}
    total = 0.0
    for token in trace:
        fast.tick()
        for li, experts in enumerate(token):
            stall = 0.0
            for e in experts:
                k = (li, e)
                fast.touch(k); ram.touch(k)
                if k in fast:
                    st["hits"] += 1
                    continue
                src = "ram" if k in ram else "ssd"
                st[src] += 1
                stall += LOAD_MS[src]
                fast.add(k); ram.add(k)
            total += compute_ms + stall
            if li + 1 < len(token):
                if prefetch:
                    votes = defaultdict(int)
                    for e in experts:
                        for e2, c in nxt[(li, e)].items():
                            votes[e2] += c
                    budget = compute_ms * 4  # a few loads run in parallel with compute
                    for e2 in sorted(votes, key=votes.get, reverse=True)[:prefetch_k]:
                        k2 = (li + 1, e2)
                        cost = LOAD_MS["ram"] if k2 in ram else LOAD_MS["ssd"]
                        if k2 not in fast and cost <= budget:
                            budget -= cost
                            fast.add(k2, force=True); ram.add(k2)
                            st["prefetched"] += 1
                for e in experts:
                    for e2 in token[li + 1]:
                        nxt[(li, e)][e2] += 1
    lookups = st["hits"] + st["ram"] + st["ssd"]
    return {"policy": policy + (" + prefetch" if prefetch else ""), "tok_per_s": round(1000 * len(trace) / total, 1),
            "hit_rate": round(st["hits"] / lookups, 3), "ssd_loads": st["ssd"], "ram_loads": st["ram"],
            "prefetched": st["prefetched"]}
