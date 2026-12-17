# Expert cache and prefetch simulator for MoE models on laptops

**An independent proof of concept for Magnitude, built by Soham Umap ([Narrator Systems](https://narrator.systems)).**

> I am not affiliated with Magnitude. I read your public site and launch post, worked out a problem I think you are likely to face as you grow, and built a small working answer to it. Everything here runs on made-up sample data. Nothing comes from your systems.

## What I understand you do

Magnitude is an open source engine that runs large models on everyday Macs and PCs.

## The problem I think you face

Big mixture-of-experts models don't fit in a laptop's GPU or unified memory, but each token only uses a few experts per layer. Speed then depends almost entirely on which experts are already in fast memory when a layer needs them, and on hiding SSD and RAM loads behind compute. Choosing the eviction policy and prefetch strategy by intuition is risky: they interact with how routing clusters by topic, and every model routes differently.

## What this proof of concept does

- Replays a routing trace (which experts each token used per layer) through a fast tier, RAM and SSD.
- Compares plain LRU with a recency-decayed frequency policy that won't let one stray routing evict a hot expert.
- Adds predictive prefetch: while layer L computes, loads the layer L+1 experts that usually follow the current ones.
- Reports tokens per second, hit rate and loads per tier, so policies can be compared on a real trace before changing the engine.

## How it works

```mermaid
flowchart TD
    T[Routing trace: token x layer -> experts] --> L[For each layer]
    L --> H{Expert in fast tier?}
    H -->|yes| C[Compute]
    H -->|no| R{In RAM?}
    R -->|yes| LR[Load from RAM, stall 4 ms]
    R -->|no| LS[Load from SSD, stall 22 ms]
    LR --> E[Evict by policy: LRU or decayed frequency]
    LS --> E
    E --> C
    C --> P{Prefetch on?}
    P -->|yes| N[Predict next layer's experts from co-occurrence]
    N --> PL[Load during compute if it fits the time budget]
    P -->|no| L
    PL --> L
    C --> S[Tokens/s, hit rate, loads per tier]
```

## Architecture

```mermaid
flowchart LR
    ENGINE[Inference engine] --> TRACE[(Router trace logging)]
    TRACE --> SIM[sim.run]
    CFG[Tier sizes, load costs] --> SIM
    SIM --> CMP[Policy comparison]
    CMP --> ENGINE
```

## Run it

Needs Python 3.10 or newer. No other packages are needed except `pytest` for the tests.

```bash
python3 demo.py          # runs the end-to-end demo on the sample data
python3 -m pytest -q     # runs the tests (5 passed)
```

## Demo output

```text
8 layers x 32 experts, top-2 routing, 1500 tokens. Fast tier holds 24 of 256 experts, RAM 96.

lru                11.7 tok/s   fast-tier hit rate 38.8%   SSD loads 2848   RAM loads 11842
freq               12.4 tok/s   fast-tier hit rate 43.2%   SSD loads 2673   RAM loads 10960
lru + prefetch     13.3 tok/s   fast-tier hit rate 54.7%   SSD loads 2847   RAM loads  8013
freq + prefetch    13.0 tok/s   fast-tier hit rate 48.9%   SSD loads 2682   RAM loads  9581
```

## What's in the repo

| File | What it does |
|---|---|
| `sim.py` | Tiers, eviction policies, prefetch and the replay loop |
| `data/make_trace.py` | Generates a topic-clustered top-2 routing trace for 8 layers x 32 experts |
| `demo.py` | Compares four strategies on the trace |
| `tests/` | Eviction behaviour, cold misses and policy ordering |

## What I inferred, and the limits

I inferred this from Magnitude's public description of running large models on everyday computers. I don't know how your engine places experts today; the trace is generated, load times are rough guesses for RAM and NVMe on a laptop, and a real study would use traces logged from your router.

This is a starting point, sized to show the approach in an afternoon's read, not a finished product. In a real engagement I would build it against your actual stack, data and edge cases.

## Work with me

I'm Soham Umap, founder of [Narrator Systems](https://narrator.systems). I build practical AI agents and automation, and I'd be glad to take this further with your team, whether that means hardening this idea, building something adjacent, or a written review of where your product could improve.

- Website: [narrator.systems](https://narrator.systems)
- GitHub: [@Sohamumap](https://github.com/Sohamumap)
