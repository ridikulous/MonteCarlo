import pandas as pd
import numpy as np
import math
import os
import json

PARK_WIDTH = 68
PARK_HEIGHT = 170
GRID_ROWS = 22
GRID_COLS = 35
CELL_WIDTH = PARK_WIDTH / GRID_COLS
CELL_HEIGHT = PARK_HEIGHT / GRID_ROWS
RANGER_SPEED_MPH = 30
RANGER_WALK_MPH = 6
POACHER_SPEED_MPH = 10
TOTAL_RANGERS = 270
ROW_LETTERS = [chr(ord('A') + i) for i in range(GRID_ROWS)]

CAMP_CELLS = {
    "Camp L2": (12, 2),
    "Camp K6": (11, 6),
    "Camp P20": (16, 20),
    "Camp M27": (13, 27),
    "Camp E30": (5, 30),
    "Camp H33": (8, 33),
}

N_POACHERS = 50
SIM_HOURS = 24
N_SIMULATIONS = 100
RANGERS_PER_CAMP = {
    "Camp L2": 45,
    "Camp K6": 45,
    "Camp P20": 45,
    "Camp M27": 45,
    "Camp E30": 45,
    "Camp H33": 45,
}
RUN_OPTIMIZATION = False
OPT_STEP_COARSE = 30
OPT_STEP_FINE = 5
OPT_SIMS_COARSE = 20
OPT_SIMS_FINE = 50

ROAD_FILE = "road_segments.json"




def cell_to_xy(row, col):
    x = (col - 0.5) * CELL_WIDTH
    y = PARK_HEIGHT - (row - 0.5) * CELL_HEIGHT
    return x, y


def distance_miles(x1, y1, x2, y2):
    return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


def nearest_border_point(px, py):
    candidates = [
        (px, 0),
        (px, PARK_HEIGHT),
        (0, py),
        (PARK_WIDTH, py),
    ]
    best = None
    best_dist = float("inf")
    for bx, by in candidates:
        d = distance_miles(px, py, bx, by)
        if d < best_dist:
            best_dist = d
            best = (bx, by)
    return best, best_dist


def load_road_waypoints():
    if os.path.exists(ROAD_FILE):
        with open(ROAD_FILE, "r") as f:
            data = json.load(f)
        return [[(r, c) for r, c in seg] for seg in data]
    return


def cells_on_segment(r1, c1, r2, c2):
    cells = set()
    dr = r2 - r1
    dc = c2 - c1
    steps = max(abs(dr), abs(dc))
    if steps == 0:
        return {(r1, c1)}
    for s in range(steps + 1):
        t = s / steps
        r = round(r1 + dr * t)
        c = round(c1 + dc * t)
        cells.add((r, c))
    return cells


def build_road_map(df, road_waypoints=None):
    if road_waypoints is None:
        road_waypoints = load_road_waypoints()

    valid_cells = set()
    for _, row in df.iterrows():
        valid_cells.add((int(row["Row"]), int(row["Col"])))

    road_cells = set()
    for segment in road_waypoints:
        for i in range(len(segment) - 1):
            r1, c1 = segment[i]
            r2, c2 = segment[i + 1]
            for cell in cells_on_segment(r1, c1, r2, c2):
                if cell in valid_cells:
                    road_cells.add(cell)

    road_xy = [cell_to_xy(r, c) for r, c in road_cells]
    return road_cells, road_xy


def ranger_travel_time(camp_x, camp_y, target_x, target_y, target_on_road, road_xy_array):
    direct_time = distance_miles(camp_x, camp_y, target_x, target_y) / RANGER_WALK_MPH

    if len(road_xy_array) == 0:
        return direct_time

    dists_camp_to_road = np.sqrt(
        (road_xy_array[:, 0] - camp_x) ** 2 + (road_xy_array[:, 1] - camp_y) ** 2
    )
    camp_road_idx = np.argmin(dists_camp_to_road)
    camp_road_x, camp_road_y = road_xy_array[camp_road_idx]
    camp_walk_dist = dists_camp_to_road[camp_road_idx]

    if target_on_road:
        road_drive_dist = distance_miles(camp_road_x, camp_road_y, target_x, target_y)
        road_time = camp_walk_dist / RANGER_WALK_MPH + road_drive_dist / RANGER_SPEED_MPH
    else:
        dists_target_to_road = np.sqrt(
            (road_xy_array[:, 0] - target_x) ** 2 + (road_xy_array[:, 1] - target_y) ** 2
        )
        target_road_idx = np.argmin(dists_target_to_road)
        target_road_x, target_road_y = road_xy_array[target_road_idx]
        target_walk_dist = dists_target_to_road[target_road_idx]

        road_drive_dist = distance_miles(camp_road_x, camp_road_y, target_road_x, target_road_y)
        road_time = (camp_walk_dist / RANGER_WALK_MPH +
                     road_drive_dist / RANGER_SPEED_MPH +
                     target_walk_dist / RANGER_WALK_MPH)

    return min(direct_time, road_time)


def fast_interception_rate(valid_cells, probs, camp_positions, rangers_per_camp, sim_hours, n_poachers, n_simulations, road_cells, road_xy_array, rng_seed=None):
    rng = np.random.default_rng(seed=rng_seed)
    total_caught = 0
    total_events = 0

    for _ in range(n_simulations):
        ranger_available_at = {
            camp_name: [0.0] * rangers_per_camp[camp_name]
            for camp_name in camp_positions
        }

        border_arrivals = sorted(rng.uniform(0, sim_hours, size=n_poachers))
        indices = rng.choice(len(valid_cells), size=n_poachers, p=probs)

        for i in range(n_poachers):
            p_row, p_col, _ = valid_cells[indices[i]]
            px, py = cell_to_xy(p_row, p_col)
            border_time = border_arrivals[i]
            on_road = (p_row, p_col) in road_cells

            _, border_dist = nearest_border_point(px, py)
            poacher_travel_time = border_dist / POACHER_SPEED_MPH

            poach_duration = rng.uniform(0.5, max(1.0, sim_hours - border_time - poacher_travel_time))
            total_window = poacher_travel_time + poach_duration

            best_resp = float("inf")
            best_camp = None
            best_ri = None

            for camp_name, (cx, cy) in camp_positions.items():
                if rangers_per_camp[camp_name] == 0:
                    continue
                travel = ranger_travel_time(cx, cy, px, py, on_road, road_xy_array)
                for ri, avail in enumerate(ranger_available_at[camp_name]):
                    resp = max(0, avail - border_time) + travel
                    if resp < best_resp:
                        best_resp = resp
                        best_camp = camp_name
                        best_ri = ri

            if best_resp <= total_window and best_camp is not None:
                total_caught += 1
                cx, cy = camp_positions[best_camp]
                return_travel = ranger_travel_time(cx, cy, px, py, on_road, road_xy_array)
                ranger_available_at[best_camp][best_ri] = border_time + best_resp + return_travel

            total_events += 1

    return total_caught / total_events if total_events > 0 else 0


def run_simulation(df, n_poachers, rangers_per_camp, sim_hours, n_simulations, road_cells, road_xy_array):
    valid_cells = [(int(r["Row"]), int(r["Col"]), r["Overall Score"]) for _, r in df.iterrows()]
    scores = np.array([c[2] for c in valid_cells])
    probs = scores / scores.sum()

    camp_positions = {name: cell_to_xy(r, c) for name, (r, c) in CAMP_CELLS.items()}

    all_results = []

    for sim in range(n_simulations):
        rng = np.random.default_rng(seed=None)
        intercepted = 0
        not_intercepted = 0
        events = []

        ranger_available_at = {
            camp_name: [0.0] * rangers_per_camp[camp_name]
            for camp_name in camp_positions
        }

        border_arrival_times = sorted(rng.uniform(0, sim_hours, size=n_poachers))
        poacher_indices = rng.choice(len(valid_cells), size=n_poachers, p=probs)

        for i in range(n_poachers):
            idx = poacher_indices[i]
            p_row, p_col, p_score = valid_cells[idx]
            px, py = cell_to_xy(p_row, p_col)
            border_time = border_arrival_times[i]
            on_road = (p_row, p_col) in road_cells

            border_pt, border_dist = nearest_border_point(px, py)
            poacher_travel_time = border_dist / POACHER_SPEED_MPH

            poach_duration = rng.uniform(0.5, max(1.0, sim_hours - border_time - poacher_travel_time))
            total_window = poacher_travel_time + poach_duration

            best_response_time = float("inf")
            best_camp = None
            best_ranger_idx = None

            for camp_name, (cx, cy) in camp_positions.items():
                n_rangers = rangers_per_camp[camp_name]
                if n_rangers == 0:
                    continue
                travel_time = ranger_travel_time(cx, cy, px, py, on_road, road_xy_array)

                for ri, avail_time in enumerate(ranger_available_at[camp_name]):
                    wait_time = max(0, avail_time - border_time)
                    total_response = wait_time + travel_time
                    if total_response < best_response_time:
                        best_response_time = total_response
                        best_camp = camp_name
                        best_ranger_idx = ri

            caught = best_response_time <= total_window and best_camp is not None

            if caught and best_camp is not None:
                intercepted += 1
                cx, cy = camp_positions[best_camp]
                return_travel = ranger_travel_time(cx, cy, px, py, on_road, road_xy_array)
                return_time = border_time + best_response_time + return_travel
                ranger_available_at[best_camp][best_ranger_idx] = return_time
            else:
                not_intercepted += 1

            events.append({
                "sim": sim + 1,
                "poacher_row": p_row,
                "poacher_col": p_col,
                "poacher_cell": f"{ROW_LETTERS[p_row - 1]}{p_col}",
                "poacher_x": px,
                "poacher_y": py,
                "on_road": on_road,
                "border_entry_x": round(border_pt[0], 1),
                "border_entry_y": round(border_pt[1], 1),
                "border_dist_mi": round(border_dist, 1),
                "risk_score": p_score,
                "border_arrival_hrs": round(border_time, 2),
                "poacher_travel_hrs": round(poacher_travel_time, 2),
                "poach_duration_hrs": round(poach_duration, 2),
                "total_window_hrs": round(total_window, 2),
                "closest_camp": best_camp if best_camp else "None",
                "response_time_hrs": round(best_response_time, 2) if best_response_time < float("inf") else None,
                "intercepted": caught,
            })

        all_results.append({
            "sim": sim + 1,
            "intercepted": intercepted,
            "not_intercepted": not_intercepted,
            "interception_rate": intercepted / n_poachers if n_poachers > 0 else 0,
            "events": events,
        })

    return all_results


def _generate_distributions(n_camps, total, step):
    if n_camps == 1:
        yield (total,)
        return
    for v in range(0, total + 1, step):
        for rest in _generate_distributions(n_camps - 1, total - v, step):
            yield (v,) + rest


def optimize_ranger_distribution(df, n_poachers, sim_hours, road_cells, road_xy_array, step_coarse=30, step_fine=5, sims_coarse=20, sims_fine=50):
    valid_cells = [(int(r["Row"]), int(r["Col"]), r["Overall Score"]) for _, r in df.iterrows()]
    scores = np.array([c[2] for c in valid_cells])
    probs = scores / scores.sum()
    camp_names = list(CAMP_CELLS.keys())
    n_camps = len(camp_names)
    camp_positions = {name: cell_to_xy(r, c) for name, (r, c) in CAMP_CELLS.items()}

    coarse_combos = list(_generate_distributions(n_camps, TOTAL_RANGERS, step_coarse))
    even_split = tuple(TOTAL_RANGERS // n_camps for _ in range(n_camps))
    remainder = TOTAL_RANGERS - sum(even_split)
    best_dist = tuple(even_split[i] + (1 if i < remainder else 0) for i in range(n_camps))
    best_rate = -1
    all_tested = []
    total_coarse = len(coarse_combos)

    print(f"Coarse search: {total_coarse} combinations across {n_camps} camps...")
    for idx, combo in enumerate(coarse_combos):
        rpc = {camp_names[i]: combo[i] for i in range(n_camps)}
        rate = fast_interception_rate(valid_cells, probs, camp_positions, rpc, sim_hours, n_poachers, sims_coarse, road_cells, road_xy_array, rng_seed=42)
        all_tested.append(combo + (rate,))
        if rate > best_rate:
            best_rate = rate
            best_dist = combo
        if (idx + 1) % 10 == 0:
            print(f"  [{idx+1}/{total_coarse}] Best rate so far: {best_rate:.1%}")

    fine_combos = []
    for combo in _generate_distributions(n_camps, TOTAL_RANGERS, step_fine):
        in_range = True
        for i in range(n_camps):
            if abs(combo[i] - best_dist[i]) > step_coarse:
                in_range = False
                break
        if in_range:
            fine_combos.append(combo)

    total_fine = len(fine_combos)
    print(f"Fine search: {total_fine} combinations around {best_dist}...")

    for idx, combo in enumerate(fine_combos):
        rpc = {camp_names[i]: combo[i] for i in range(n_camps)}
        rate = fast_interception_rate(valid_cells, probs, camp_positions, rpc, sim_hours, n_poachers, sims_fine, road_cells, road_xy_array, rng_seed=42)
        all_tested.append(combo + (rate,))
        if rate > best_rate:
            best_rate = rate
            best_dist = combo
        if (idx + 1) % 10 == 0:
            print(f"  [{idx+1}/{total_fine}] Best rate so far: {best_rate:.1%}")

    return best_dist, best_rate, all_tested


if __name__ == "__main__":
    print("=" * 60)
    print("Anti-Poaching Monte Carlo Simulation")
    print("Etosha National Park")
    print("=" * 60)
    print(f"Park: {PARK_WIDTH} x {PARK_HEIGHT} miles ({GRID_ROWS} x {GRID_COLS} grid)")
    print(f"Ranger speed: {RANGER_SPEED_MPH} mph (road) / {RANGER_WALK_MPH} mph (off-road)")
    print(f"Poacher speed: {POACHER_SPEED_MPH} mph (from border)")
    print(f"Total rangers: {TOTAL_RANGERS}")
    print()

    for camp, (r, c) in CAMP_CELLS.items():
        n = RANGERS_PER_CAMP[camp]
        print(f"  {camp}: Row {r}, Col {c} — {n} rangers")
    print()

    df = pd.read_csv("attached_assets/grid_data_(1)_1772920568425.csv")
    road_cells, road_xy = build_road_map(df)
    road_xy_array = np.array(road_xy) if road_xy else np.array([]).reshape(0, 2)
    print(f"Road cells: {len(road_cells)}")
    print()

    if RUN_OPTIMIZATION:
        print("=" * 60)
        print("OPTIMIZING RANGER DISTRIBUTION")
        print("=" * 60)
        best_dist, best_rate, all_tested = optimize_ranger_distribution(
            df, N_POACHERS, SIM_HOURS, road_cells, road_xy_array,
            OPT_STEP_COARSE, OPT_STEP_FINE, OPT_SIMS_COARSE, OPT_SIMS_FINE,
        )
        camp_names = list(CAMP_CELLS.keys())
        print()
        print(f"Optimal distribution:")
        for i, name in enumerate(camp_names):
            print(f"  {name}: {best_dist[i]} rangers")
        print(f"  Interception rate: {best_rate:.1%}")
        print(f"  Total distributions tested: {len(all_tested)}")
        print()

    print("=" * 60)
    print(f"RUNNING {N_SIMULATIONS} SIMULATIONS ({N_POACHERS} poachers, {SIM_HOURS}h window)")
    print("=" * 60)

    results = run_simulation(df, N_POACHERS, RANGERS_PER_CAMP, SIM_HOURS, N_SIMULATIONS, road_cells, road_xy_array)

    rates = [r["interception_rate"] for r in results]
    avg_rate = np.mean(rates)
    std_rate = np.std(rates)
    total_intercepted = sum(r["intercepted"] for r in results)
    total_poachers = sum(r["intercepted"] + r["not_intercepted"] for r in results)

    print()
    print("RESULTS")
    print("-" * 40)
    print(f"Avg interception rate: {avg_rate:.1%}")
    print(f"Std deviation:         {std_rate:.1%}")
    print(f"Total intercepted:     {total_intercepted}/{total_poachers}")
    print(f"Min rate:              {min(rates):.1%}")
    print(f"Max rate:              {max(rates):.1%}")
    print()

    for camp_name, (r, c) in CAMP_CELLS.items():
        cx, cy = cell_to_xy(r, c)
        n = RANGERS_PER_CAMP[camp_name]
        camp_events = [e for res in results for e in res["events"] if e["closest_camp"] == camp_name]
        camp_caught = sum(1 for e in camp_events if e["intercepted"])
        camp_total = len(camp_events)
        camp_rate = camp_caught / camp_total if camp_total > 0 else 0
        avg_resp = np.mean([e["response_time_hrs"] for e in camp_events if e["response_time_hrs"] is not None]) if camp_events else 0

        print(f"{camp_name} ({n} rangers)")
        print(f"  Events: {camp_total}  Intercepted: {camp_caught} ({camp_rate:.1%})")
        print(f"  Avg response time: {avg_resp:.2f} hrs")
        print()

    print("Last simulation events (first 10):")
    print("-" * 40)
    last_events = results[-1]["events"]
    for e in last_events[:10]:
        status = "CAUGHT" if e["intercepted"] else "MISSED"
        print(f"  {e['poacher_cell']} | {status} | camp={e['closest_camp']} | "
              f"response={e['response_time_hrs']}h | window={e['total_window_hrs']}h")
