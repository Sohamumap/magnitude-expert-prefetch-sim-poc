import json
from sim import Tier, run

T = json.load(open("data/trace.json"))

def test_lru_evicts_oldest():
    t = Tier(2, "lru")
    for k in "abc":
        t.touch(k); t.add(k)
    assert "a" not in t and "b" in t and "c" in t

def test_freq_keeps_hot_item_over_one_off():
    t = Tier(2, "freq")
    for _ in range(5):
        t.touch("hot"); t.add("hot")
    t.touch("b"); t.add("b")
    t.touch("stray"); t.add("stray")
    assert "hot" in t

def test_everything_fits_means_only_cold_misses():
    r = run(T[:50], 256, 256)
    assert r["ssd_loads"] <= 256 and r["ram_loads"] == 0

def test_prefetch_beats_plain_lru():
    base, pf = run(T, 24, 96, "lru"), run(T, 24, 96, "lru", prefetch=True)
    assert pf["tok_per_s"] > base["tok_per_s"] and pf["hit_rate"] > base["hit_rate"]

def test_freq_beats_lru_without_prefetch():
    assert run(T, 24, 96, "freq")["hit_rate"] > run(T, 24, 96, "lru")["hit_rate"]
