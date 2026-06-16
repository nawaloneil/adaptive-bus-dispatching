# Adaptive Bus Dispatching Simulation

A discrete-time transit simulation testing whether a simple, real-time control rule can outperform a traditional fixed bus schedule under variable passenger demand — without any complex optimization or machine learning. Built for CEE 4800 (Engineering Smart Cities) at Cornell University.

## The problem

Most bus systems run on fixed schedules: buses leave every *N* minutes regardless of how many people are actually waiting. That works in steady conditions but breaks down at rush hour — queues build, buses overflow, and riders get left behind. This project asks a focused question: **can a system that watches its own queues in real time and adjusts how often it dispatches do meaningfully better than a fixed schedule?**

## Results

Across a 300-minute simulated service day on a five-stop corridor (2,215 passengers, identical demand applied to both strategies for a fair comparison):

| Metric | Fixed schedule | Adaptive schedule | Change |
|---|---|---|---|
| Average wait time | 25.8 min | 7.0 min | **−73%** |
| Maximum queue length | 778 | 134 | **−83%** |
| Service level | 64.9% | 98.9% | **+34 pts** |
| Left-behind events | 12,256 | 1,684 | **−86%** |
| Passengers served | 1,437 | 2,191 | **+52%** |
| Average bus occupancy | 0.71 | 0.47 | −0.24 |

![Total queue length over time, fixed vs adaptive](figures/03_queue_fixed_vs_adaptive.png)

Under the fixed schedule the queue grows without bound once peak demand hits; the adaptive schedule keeps it bounded by shortening headways exactly when the queue spikes.

![Summary performance](figures/08_summary_metrics.png)

The lower occupancy is the deliberate tradeoff, not a failure: the adaptive system runs more buses during peaks, so each bus is less crowded but far more people reach their destination on time.

## How it works

**Demand model.** Passenger arrivals at each stop follow a time-varying Poisson process:

`λᵢ(t) = αᵢ · g(t) · (1 + εᵢ,t)`

where `αᵢ` is the baseline arrival rate at stop *i*, `g(t)` is a time-of-day multiplier (1.0 off-peak, 2.5 at peak, 1.5 shoulder), and `εᵢ,t` adds stochastic noise. This produces a realistic rush-hour surge rather than uniform demand.

**Control strategies.**
- *Fixed (baseline):* dispatch every 10 minutes, open-loop — ignores the state of the system.
- *Adaptive (closed-loop):* headway is set by the total live queue across all stops — 15 min when light (<25 waiting), 10 min in normal conditions (25–50), 5 min when heavy (>50).

**Simulation.** Discrete time, 1-minute steps over a 300-minute horizon; five stops, 10-minute inter-stop travel, 50-passenger capacity. Each step generates arrivals, updates queues, advances buses, boards passengers up to capacity, and logs wait time, queue length, occupancy, left-behind events, and service level.

**Sensitivity analysis.** Every result was stress-tested across five parameters — total demand (0.6–1.6×), peak intensity, demand variability, bus capacity, and the queue thresholds themselves. The adaptive advantage is largest under medium-to-high, strongly peaked, or noisy demand; under light demand a fixed schedule is already adequate, and the thresholds need deliberate calibration (set them too high and the system reacts too late).

## Development notes

A few corrections during development materially changed the realism of the model and are worth recording:

- **Buses are now retired at the final stop.** An earlier version kept completed buses in the active fleet, so the active-bus count appeared to grow without bound. Buses are now removed once they reach the last stop, so the count reflects only buses currently on the route.
- **Occupancy is reported as a ratio (0–1), not a raw count,** which makes utilization comparable across the two strategies and explains why the better-performing adaptive system shows *lower* occupancy.
- **Dispatch histories are logged for both strategies,** confirming the fixed schedule holds a constant 10-minute headway while the adaptive schedule varies its headway with demand.

## Repository structure

```
.
├── README.md
├── simulation.py             # core model + fixed/adaptive comparison; writes figures + summary_metrics.csv
├── sensitivity.py            # five-parameter sensitivity sweeps
├── CEE_4800_Project.ipynb    # original notebook (with inline outputs)
├── report.pdf                # full written report
├── requirements.txt
└── figures/                  # generated plots
```

## Running it

```bash
pip install -r requirements.txt
python simulation.py     # main fixed-vs-adaptive comparison
python sensitivity.py    # parameter sweeps
```

Both scripts use a fixed random seed (`seed = 1`), so the numbers above reproduce exactly.

## Tech stack

Python · NumPy (stochastic demand + numerics) · pandas (summary tables) · Matplotlib (plots)

## Authors

Catherine Orders and Nawal O'Neil — CEE 4800: Engineering Smart Cities, Cornell University (Spring 2026).
