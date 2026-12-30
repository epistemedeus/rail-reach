# Rail Reach

**Practice score 52.2**  
The solver starts with a tree through every peak and searches for shared routes that keep trips direct. It then moves junctions, bends lines and extends branches to reach more people per kilometre.  
Allowing branches around sparsely populated peaks saved 104 km across the five cities compared with targeting zero vulnerable track everywhere.  
It may fail where a dense network of loops already serves scattered population peaks.

## Practice results

Each row compares one network with that city's railway under the [official scoring rules](https://github.com/LordSecretive/beat-the-slime-mould/tree/867823f0b931eba8429a84e243f0974560872afa). A lower score means less track. A city gets 150 if it misses any of the three service tests.

| City | Score | Track, km | People within 1 km | Mean detour | Track vulnerable to one break |
| --- | ---: | ---: | ---: | ---: | ---: |
| Berlin | 35.6 | 328.2 | 68.53% | 1.3156 | 0.00% |
| Madrid | 52.4 | 372.3 | 76.00% | 1.3537 | 4.44% |
| Seoul | 46.8 | 515.5 | 76.00% | 1.3518 | 0.40% |
| Vienna | 50.8 | 309.4 | 71.40% | 1.4044 | 16.01% |
| Warsaw | 75.6 | 318.4 | 60.00% | 1.3939 | 16.28% |

All five passed. The [score file](score.json) has the reference railways and tree baselines. The kit's baseline scored 129.5 and passed two cities. The organizers report 55.6 for their best practice method. The final uses five unseen cities.

**Why bend the track?** A small detour on an existing line can bring a whole neighborhood within walking distance. The solver tries eight initial designs, ranks them after adding branches, then moves junctions and trims excess track. This last refinement saved 56.2 km against stopping before it. That comparison is separate from the 104 km above.

**Where the result is fragile.** I measured coverage again without moving any track. At 998 m all five networks still led the existing railways on reach. At 990 m Madrid, Seoul and Vienna fell behind. This makes the service radius an important design choice for a new use.

## Run

Use Python 3.12. Place `entry.py` beside `score.py` in the [official kit at 867823f](https://github.com/LordSecretive/beat-the-slime-mould/tree/867823f0b931eba8429a84e243f0974560872afa). From that directory run

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt numba==0.61.2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python score.py
```

The kit writes `out/score.json`, `out/preview.png` and the networks. The first invocation in each process includes compilation. Seeds and iteration counts are fixed. To replay one input, use

```sh
python score.py --strip inputs
python entry.py inputs/berlin/city.json network.json
```

The solver reads only its input JSON and runs offline. It estimates service goals from density and the distribution of population peaks. An unusually dense existing railway can exceed those estimates. The design is a geometric sketch and omits terrain, station costs and operations.

The kit uses [WorldPop](https://www.worldpop.org/) 2020 population data (1 km, UN adjusted, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) and railways © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) (1 December 2026, ODbL). The kit draws its poster with Jost (SIL Open Font License). The table summarizes results computed from those inputs.
