# Anti-Poaching Monte Carlo Simulation

## Overview
A Monte Carlo simulation for anti-poaching operations in Etosha National Park. Pure Python — no UI framework.

## Architecture
- **main.py** - All simulation logic with hardcoded variables at the top. Run directly with `python main.py`.
- **app.py** - Previous Streamlit UI version (kept for reference, not used by workflow)
- **road_segments.json** - Road network data
- **attached_assets/grid_data_(1)_1772920568425.csv** - Grid data with poaching risk scores
- **mapwithkey.png** - Etosha National Park map

## Configuration (variables at top of main.py)
- `N_POACHERS` — number of poachers per simulation (default 50)
- `SIM_HOURS` — simulation window in hours (default 24)
- `N_SIMULATIONS` — number of Monte Carlo runs (default 100)
- `RANGERS_PER_CAMP` — dict mapping camp names to ranger counts (default 90 each)
- `RUN_OPTIMIZATION` — set True to find optimal ranger distribution before running
- `OPT_STEP_COARSE/FINE` — optimization grid step sizes
- `OPT_SIMS_COARSE/FINE` — simulations per optimization test

## Key Parameters
- Park: 68 x 170 miles, 22 rows (A-V) x 35 columns
- Ranger speed: 30 mph (road) / 6 mph (off-road)
- Poacher speed: 10 mph (from nearest border)
- 5 Ranger camps: L2 (Row 12, Col 2), K6 (Row 11, Col 6), P20 (Row 16, Col 20), M27 (Row 13, Col 27), H33 (Row 8, Col 33)
- Total rangers: 270

## Road Network
Roads defined as waypoint segments in road_segments.json (falls back to DEFAULT_ROAD_WAYPOINTS).
Rangers use 3-leg routing: walk to road, drive, walk to target (or direct walk if faster).

## Dependencies
- pandas, numpy

## Running
```
python main.py
```
