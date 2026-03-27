import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import math
import os
import base64
from PIL import Image

PARK_WIDTH = 68
PARK_HEIGHT = 170
GRID_ROWS = 22
GRID_COLS = 35
CELL_WIDTH = PARK_WIDTH / GRID_COLS
CELL_HEIGHT = PARK_HEIGHT / GRID_ROWS
RANGER_SPEED_MPH = 30
RANGER_WALK_MPH = 6
POACHER_SPEED_MPH = 10
ROW_LETTERS = [chr(ord('A') + i) for i in range(GRID_ROWS)]

CAMP_CELLS = {
    "Camp L2": (12, 2),
    "Camp K6": (11, 6),
    "Camp P20": (16, 20),
    "Camp M27": (13, 27),
    "Camp E30": (5, 30),
    "Camp H33": (8, 33),
}


@st.cache_data
def load_grid_data():
    df = pd.read_csv("attached_assets/grid_data_(1)_1772920568425.csv")
    return df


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


TOTAL_RANGERS = 270


import json

ROAD_FILE = "road_segments.json"

DEFAULT_ROAD_WAYPOINTS = [
    [(22,1),(21,1),(20,2),(19,2),(18,2),(17,3),(16,3),(15,3),(14,3),(13,3)],
    [(13,3),(13,4),(12,4),(11,4),(11,3),(10,3),(10,4),(9,4),(9,5)],
    [(9,5),(10,5),(10,6),(10,7),(9,7),(9,8),(10,8)],
    [(13,4),(14,5),(15,5),(16,4),(17,4),(17,3)],
    [(14,5),(14,6),(13,7),(13,8),(12,8),(12,9)],
    [(10,7),(11,7),(12,8)],
    [(12,9),(13,10),(14,11),(14,12),(15,13),(15,14),(16,15),(16,16),(17,16)],
    [(17,16),(17,17),(18,18),(19,18),(20,18),(21,19)],
    [(17,17),(16,17),(16,18),(15,19),(15,20),(14,20)],
    [(14,20),(13,21),(13,22),(12,22),(12,23),(11,23),(11,24)],
    [(11,24),(10,25),(9,26),(9,27),(8,28),(7,29),(7,30),(6,31),(5,32),(5,33),(4,33),(4,34),(3,34),(3,35)],
    [(12,23),(12,24),(11,25),(11,26),(10,27),(10,28),(9,29),(9,30),(8,30)],
    [(17,16),(16,15),(15,14),(14,13),(13,13),(13,14),(12,15),(12,16),(11,17),(10,17)],
    [(10,17),(10,18),(9,19),(9,20),(8,21),(8,22),(7,23),(7,24),(6,25),(6,26),(5,27),(5,28)],
    [(5,28),(5,29),(4,30),(4,31),(4,32),(4,33)],
    [(9,5),(9,6),(10,6)],
    [(5,33),(5,34),(4,35)],
    [(3,35),(2,35)],
    [(5,28),(4,28),(3,28),(2,28),(2,27)],
    [(8,22),(8,23),(8,24),(7,25),(7,26)],
    [(13,8),(14,8),(14,9),(15,10),(15,11),(15,12),(15,13)],
]


def load_road_waypoints():
    if os.path.exists(ROAD_FILE):
        with open(ROAD_FILE, "r") as f:
            data = json.load(f)
        return [[(r, c) for r, c in seg] for seg in data]
    return DEFAULT_ROAD_WAYPOINTS


def save_road_segments(segments):
    data = [[(r, c) for r, c in seg] for seg in segments]
    with open(ROAD_FILE, "w") as f:
        json.dump(data, f, indent=2)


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


def _generate_distributions(n_camps, total, step):
    if n_camps == 1:
        yield (total,)
        return
    for v in range(0, total + 1, step):
        for rest in _generate_distributions(n_camps - 1, total - v, step):
            yield (v,) + rest


def optimize_ranger_distribution(df, n_poachers, sim_hours, road_cells, road_xy_array, step_coarse=30, step_fine=5, sims_coarse=20, sims_fine=50, progress_callback=None):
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

    for idx, combo in enumerate(coarse_combos):
        rpc = {camp_names[i]: combo[i] for i in range(n_camps)}
        rate = fast_interception_rate(valid_cells, probs, camp_positions, rpc, sim_hours, n_poachers, sims_coarse, road_cells, road_xy_array, rng_seed=42)
        all_tested.append(combo + (rate,))
        if rate > best_rate:
            best_rate = rate
            best_dist = combo
        if progress_callback and (idx + 1) % 10 == 0:
            progress_callback(idx + 1, total_coarse, "Coarse search", best_rate)

    fine_combos = []
    for combo in _generate_distributions(n_camps, TOTAL_RANGERS, step_fine):
        in_range = all(abs(combo[i] - best_dist[i]) <= step_coarse for i in range(n_camps))
        if in_range:
            fine_combos.append(combo)

    total_fine = len(fine_combos)

    for idx, combo in enumerate(fine_combos):
        rpc = {camp_names[i]: combo[i] for i in range(n_camps)}
        rate = fast_interception_rate(valid_cells, probs, camp_positions, rpc, sim_hours, n_poachers, sims_fine, road_cells, road_xy_array, rng_seed=42)
        all_tested.append(combo + (rate,))
        if rate > best_rate:
            best_rate = rate
            best_dist = combo
        if progress_callback and (idx + 1) % 10 == 0:
            progress_callback(idx + 1, total_fine, "Fine search", best_rate)

    if progress_callback:
        progress_callback(1, 1, "Complete", best_rate)

    return best_dist, best_rate, all_tested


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


def create_park_map(df, events, rangers_per_camp, road_cells=None):
    score_grid = np.full((GRID_ROWS + 1, GRID_COLS + 1), np.nan)
    for _, row in df.iterrows():
        r = int(row["Row"])
        c = int(row["Col"])
        score_grid[r][c] = row["Overall Score"]

    x_edges = np.linspace(0, PARK_WIDTH, GRID_COLS + 1)
    y_edges = np.linspace(0, PARK_HEIGHT, GRID_ROWS + 1)
    display_grid = score_grid[1:, 1:]
    display_grid_flipped = display_grid[::-1, :]

    fig = go.Figure()

    fig.add_trace(go.Heatmap(
        z=display_grid_flipped,
        x=x_edges,
        y=y_edges,
        colorscale=[
            [0, "#2ecc71"],
            [0.5, "#f1c40f"],
            [1, "#e74c3c"],
        ],
        colorbar=dict(title="Risk Score"),
        hovertemplate="X: %{x:.1f} mi<br>Y: %{y:.1f} mi<br>Score: %{z:.3f}<extra></extra>",
        zmin=0,
        zmax=1,
    ))

    if road_cells:
        road_waypoints = load_road_waypoints()
        road_x = []
        road_y = []
        for segment in road_waypoints:
            seg_x = []
            seg_y = []
            for r, c in segment:
                x, y = cell_to_xy(r, c)
                seg_x.append(x)
                seg_y.append(y)
            road_x.extend(seg_x + [None])
            road_y.extend(seg_y + [None])
        fig.add_trace(go.Scatter(
            x=road_x,
            y=road_y,
            mode="lines",
            line=dict(color="#D4A017", width=3),
            name="Roads",
            hoverinfo="skip",
        ))

    for camp_name, (r, c) in CAMP_CELLS.items():
        cx, cy = cell_to_xy(r, c)
        n = rangers_per_camp[camp_name]
        fig.add_trace(go.Scatter(
            x=[cx], y=[cy],
            mode="markers+text",
            marker=dict(size=16, color="#3498db", symbol="star", line=dict(width=2, color="white")),
            text=[f"{camp_name} ({n})"],
            textposition="top center",
            textfont=dict(size=10, color="#3498db"),
            name=camp_name,
            hovertemplate=f"{camp_name}<br>Rangers: {n}<br>X: {cx:.1f} mi<br>Y: {cy:.1f} mi<extra></extra>",
        ))

    if events:
        caught = [e for e in events if e["intercepted"]]
        missed = [e for e in events if not e["intercepted"]]

        for e in events:
            color = "#2ecc71" if e["intercepted"] else "#e74c3c"
            fig.add_trace(go.Scatter(
                x=[e["border_entry_x"], e["poacher_x"]],
                y=[e["border_entry_y"], e["poacher_y"]],
                mode="lines",
                line=dict(color=color, width=1, dash="dot"),
                opacity=0.3,
                showlegend=False,
                hoverinfo="skip",
            ))

        if caught:
            fig.add_trace(go.Scatter(
                x=[e["poacher_x"] for e in caught],
                y=[e["poacher_y"] for e in caught],
                mode="markers",
                marker=dict(size=8, color="#2ecc71", symbol="x", line=dict(width=1, color="white")),
                name="Intercepted",
                hovertemplate="Cell: %{customdata[0]}<br>Risk: %{customdata[1]:.3f}<br>Border dist: %{customdata[2]:.1f} mi<br>Response: %{customdata[3]:.2f} hrs<extra>Intercepted</extra>",
                customdata=[[e["poacher_cell"], e["risk_score"], e["border_dist_mi"], e["response_time_hrs"]] for e in caught],
            ))

        if missed:
            fig.add_trace(go.Scatter(
                x=[e["poacher_x"] for e in missed],
                y=[e["poacher_y"] for e in missed],
                mode="markers",
                marker=dict(size=8, color="#e74c3c", symbol="circle", line=dict(width=1, color="white")),
                name="Not Intercepted",
                hovertemplate="Cell: %{customdata[0]}<br>Risk: %{customdata[1]:.3f}<br>Border dist: %{customdata[2]:.1f} mi<br>Window: %{customdata[3]:.2f} hrs<extra>Missed</extra>",
                customdata=[[e["poacher_cell"], e["risk_score"], e["border_dist_mi"], e["total_window_hrs"]] for e in missed],
            ))

    fig.update_layout(
        title="Park Map - Poaching Risk & Simulation Results",
        xaxis_title="Width (miles)",
        yaxis_title="Height (miles)",
        width=700,
        height=900,
        yaxis=dict(scaleanchor=None),
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01, bgcolor="rgba(255,255,255,0.8)"),
    )

    return fig


def create_results_charts(all_results):
    rates = [r["interception_rate"] for r in all_results]

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Interception Rate Distribution", "Cumulative Average Rate"),
    )

    fig.add_trace(go.Histogram(
        x=rates,
        nbinsx=20,
        marker_color="#3498db",
        name="Frequency",
    ), row=1, col=1)

    cum_avg = np.cumsum(rates) / np.arange(1, len(rates) + 1)
    fig.add_trace(go.Scatter(
        x=list(range(1, len(rates) + 1)),
        y=cum_avg,
        mode="lines",
        line=dict(color="#e74c3c", width=2),
        name="Cumulative Avg",
    ), row=1, col=2)

    fig.update_xaxes(title_text="Interception Rate", row=1, col=1)
    fig.update_yaxes(title_text="Count", row=1, col=1)
    fig.update_xaxes(title_text="Simulation #", row=1, col=2)
    fig.update_yaxes(title_text="Avg Interception Rate", row=1, col=2)

    fig.update_layout(height=400, showlegend=False)

    return fig


def create_camp_breakdown(all_results):
    camp_counts = {}
    for r in all_results:
        for e in r["events"]:
            camp = e["closest_camp"]
            if camp not in camp_counts:
                camp_counts[camp] = {"intercepted": 0, "missed": 0}
            if e["intercepted"]:
                camp_counts[camp]["intercepted"] += 1
            else:
                camp_counts[camp]["missed"] += 1

    camps = sorted(camp_counts.keys())
    intercepted_vals = [camp_counts[c]["intercepted"] for c in camps]
    missed_vals = [camp_counts[c]["missed"] for c in camps]

    fig = go.Figure(data=[
        go.Bar(name="Intercepted", x=camps, y=intercepted_vals, marker_color="#2ecc71"),
        go.Bar(name="Missed", x=camps, y=missed_vals, marker_color="#e74c3c"),
    ])
    fig.update_layout(
        barmode="stack",
        title="Interceptions by Closest Camp",
        xaxis_title="Camp",
        yaxis_title="Count",
        height=400,
    )
    return fig


def create_simulation_animation(df, events, rangers_per_camp, road_cells, n_frames=120):
    score_grid = np.full((GRID_ROWS + 1, GRID_COLS + 1), np.nan)
    for _, row in df.iterrows():
        r_val = int(row["Row"])
        c_val = int(row["Col"])
        score_grid[r_val][c_val] = row["Overall Score"]

    x_edges = np.linspace(0, PARK_WIDTH, GRID_COLS + 1)
    y_edges = np.linspace(0, PARK_HEIGHT, GRID_ROWS + 1)
    display_grid = score_grid[1:, 1:][::-1, :]

    if not events:
        return None

    sim_hours = max(e["border_arrival_hrs"] + e["total_window_hrs"] for e in events)
    sim_hours = max(sim_hours, 1.0)

    camp_xy = {name: cell_to_xy(r, c) for name, (r, c) in CAMP_CELLS.items()}

    heatmap_trace = go.Heatmap(
        z=display_grid, x=x_edges, y=y_edges,
        colorscale=[[0, "#2ecc71"], [0.5, "#f1c40f"], [1, "#e74c3c"]],
        colorbar=dict(title="Risk"), zmin=0, zmax=1,
        hoverinfo="skip", showscale=True,
    )

    road_traces = []
    if road_cells:
        road_waypoints = load_road_waypoints()
        for segment in road_waypoints:
            seg_x, seg_y = [], []
            for r_val, c_val in segment:
                x, y = cell_to_xy(r_val, c_val)
                seg_x.append(x)
                seg_y.append(y)
            road_traces.append(go.Scatter(
                x=seg_x, y=seg_y, mode="lines",
                line=dict(color="#D4A017", width=2), showlegend=False, hoverinfo="skip",
            ))

    camp_traces = []
    for camp_name, (r_val, c_val) in CAMP_CELLS.items():
        cx, cy = cell_to_xy(r_val, c_val)
        n = rangers_per_camp.get(camp_name, 0)
        camp_traces.append(go.Scatter(
            x=[cx], y=[cy], mode="markers+text",
            marker=dict(size=14, color="#3498db", symbol="star", line=dict(width=2, color="white")),
            text=[f"{camp_name} ({n})"], textposition="top center",
            textfont=dict(size=9, color="#3498db"),
            showlegend=False, hoverinfo="skip",
        ))

    n_base = 1 + len(road_traces) + len(camp_traces)

    base_traces = [heatmap_trace] + road_traces + camp_traces

    def build_frame_traces(t):
        poacher_x, poacher_y, poacher_colors, poacher_symbols, poacher_sizes = [], [], [], [], []
        poacher_texts = []
        ranger_x, ranger_y = [], []
        trail_x, trail_y = [], []

        for e in events:
            t_enter = e["border_arrival_hrs"]
            t_travel_end = t_enter + e["poacher_travel_hrs"]
            t_done = t_enter + e["total_window_hrs"]
            t_catch = t_enter + e["response_time_hrs"] if e["intercepted"] and e["response_time_hrs"] is not None else None
            bx, by = e["border_entry_x"], e["border_entry_y"]
            tx, ty = e["poacher_x"], e["poacher_y"]

            if t < t_enter:
                continue

            caught_now = t_catch is not None and t >= t_catch
            escaped_now = not e["intercepted"] and t > t_done

            if caught_now:
                poacher_x.append(tx)
                poacher_y.append(ty)
                poacher_colors.append("#2ecc71")
                poacher_symbols.append("x")
                poacher_sizes.append(10)
                poacher_texts.append(f"CAUGHT at {e['poacher_cell']}")
                trail_x.extend([bx, tx, None])
                trail_y.extend([by, ty, None])
            elif escaped_now:
                poacher_x.append(tx)
                poacher_y.append(ty)
                poacher_colors.append("#e74c3c")
                poacher_symbols.append("circle")
                poacher_sizes.append(10)
                poacher_texts.append(f"ESCAPED from {e['poacher_cell']}")
                trail_x.extend([bx, tx, None])
                trail_y.extend([by, ty, None])
            elif t <= t_travel_end:
                frac = (t - t_enter) / max(0.001, e["poacher_travel_hrs"])
                px = bx + (tx - bx) * frac
                py = by + (ty - by) * frac
                poacher_x.append(px)
                poacher_y.append(py)
                poacher_colors.append("#ff9800")
                poacher_symbols.append("triangle-up")
                poacher_sizes.append(9)
                poacher_texts.append(f"Poacher → {e['poacher_cell']}")
                trail_x.extend([bx, px, None])
                trail_y.extend([by, py, None])
            else:
                poacher_x.append(tx)
                poacher_y.append(ty)
                poacher_colors.append("#ff5722")
                poacher_symbols.append("triangle-up")
                poacher_sizes.append(10)
                poacher_texts.append(f"Poaching at {e['poacher_cell']}")
                trail_x.extend([bx, tx, None])
                trail_y.extend([by, ty, None])

            if e["intercepted"] and e["closest_camp"] != "None" and e["response_time_hrs"] is not None:
                camp_name = e["closest_camp"]
                if camp_name in camp_xy:
                    cx, cy = camp_xy[camp_name]
                    resp = e["response_time_hrs"]
                    t_dispatch = t_enter
                    t_arrive = t_dispatch + resp

                    if t >= t_dispatch and t <= t_arrive + 0.01:
                        frac_r = min(1.0, (t - t_dispatch) / max(0.001, resp))
                        rx = cx + (tx - cx) * frac_r
                        ry = cy + (ty - cy) * frac_r
                        ranger_x.append(rx)
                        ranger_y.append(ry)

        poacher_trace = go.Scatter(
            x=poacher_x, y=poacher_y, mode="markers",
            marker=dict(size=poacher_sizes, color=poacher_colors, symbol=poacher_symbols,
                        line=dict(width=1, color="white")),
            text=poacher_texts, hoverinfo="text", showlegend=False,
        )
        ranger_trace = go.Scatter(
            x=ranger_x, y=ranger_y, mode="markers",
            marker=dict(size=8, color="#2196F3", symbol="diamond",
                        line=dict(width=1, color="white")),
            hoverinfo="skip", showlegend=False,
        )
        trail_trace = go.Scatter(
            x=trail_x, y=trail_y, mode="lines",
            line=dict(color="rgba(255,152,0,0.3)", width=1, dash="dot"),
            showlegend=False, hoverinfo="skip",
        )
        return [poacher_trace, ranger_trace, trail_trace]

    init_dynamic = build_frame_traces(0)
    all_traces = base_traces + init_dynamic

    frames = []
    for fi in range(n_frames + 1):
        t = (fi / n_frames) * sim_hours
        hrs = int(t)
        mins = int((t - hrs) * 60)
        frame_traces = build_frame_traces(t)
        frames.append(go.Frame(
            data=frame_traces,
            traces=list(range(n_base, n_base + 3)),
            name=f"f{fi}",
            layout=go.Layout(title_text=f"Simulation Replay — {hrs}h {mins:02d}m / {sim_hours:.1f}h"),
        ))

    fig = go.Figure(data=all_traces, frames=frames)

    frame_ms = max(50, int(60000 / n_frames))
    fig.update_layout(
        title=f"Simulation Replay — 0h 00m / {sim_hours:.1f}h",
        xaxis_title="Width (miles)", yaxis_title="Height (miles)",
        width=750, height=950,
        yaxis=dict(scaleanchor=None),
        updatemenus=[dict(
            type="buttons", showactive=False,
            x=0.0, y=1.07, xanchor="left", yanchor="top",
            buttons=[
                dict(label="▶ Play",
                     method="animate",
                     args=[None, dict(frame=dict(duration=frame_ms, redraw=True),
                                      fromcurrent=True, transition=dict(duration=0))]),
                dict(label="⏸ Pause",
                     method="animate",
                     args=[[None], dict(frame=dict(duration=0, redraw=False),
                                        mode="immediate", transition=dict(duration=0))]),
            ],
        )],
        sliders=[dict(
            active=0, yanchor="top", xanchor="left",
            currentvalue=dict(prefix="Time: ", visible=True, xanchor="center"),
            transition=dict(duration=0),
            x=0.0, y=0.0, len=1.0,
            steps=[dict(args=[[f"f{fi}"], dict(frame=dict(duration=0, redraw=True),
                                               mode="immediate", transition=dict(duration=0))],
                        label=f"{(fi/n_frames*sim_hours):.1f}h",
                        method="animate") for fi in range(0, n_frames + 1, max(1, n_frames // 20))],
        )],
    )
    return fig


MAP_IMAGE = "mapwithkey.png"


def canvas_to_grid(px_x, px_y, canvas_w, canvas_h):
    col = px_x / canvas_w * GRID_COLS + 0.5
    row = px_y / canvas_h * GRID_ROWS + 0.5
    return round(row), round(col)


def extract_road_segments_from_canvas(canvas_result, canvas_w, canvas_h, valid_cells):
    if canvas_result is None or canvas_result.json_data is None:
        return []
    objects = canvas_result.json_data.get("objects", [])
    segments = []
    for obj in objects:
        if obj.get("type") != "path":
            continue
        path_cmds = obj.get("path", [])
        if not path_cmds:
            continue
        left = obj.get("left", 0)
        top = obj.get("top", 0)
        sx = obj.get("scaleX", 1)
        sy = obj.get("scaleY", 1)
        points = []
        for cmd in path_cmds:
            if cmd[0] in ("M", "L"):
                px_x = left + cmd[1] * sx
                px_y = top + cmd[2] * sy
                r, c = canvas_to_grid(px_x, px_y, canvas_w, canvas_h)
                r = max(1, min(GRID_ROWS, r))
                c = max(1, min(GRID_COLS, c))
                if (r, c) in valid_cells:
                    if not points or (r, c) != points[-1]:
                        points.append((r, c))
            elif cmd[0] == "Q":
                px_x = left + cmd[3] * sx
                px_y = top + cmd[4] * sy
                r, c = canvas_to_grid(px_x, px_y, canvas_w, canvas_h)
                r = max(1, min(GRID_ROWS, r))
                c = max(1, min(GRID_COLS, c))
                if (r, c) in valid_cells:
                    if not points or (r, c) != points[-1]:
                        points.append((r, c))
        if len(points) >= 2:
            segments.append(points)
    return segments


st.set_page_config(page_title="Anti-Poaching Monte Carlo Simulation", layout="wide")
st.title("Anti-Poaching Monte Carlo Simulation")

df = load_grid_data()

sim_tab, editor_tab = st.tabs(["Simulation", "Road Editor"])

DRAWN_ROADS_FILE = "drawn_roads.json"

with editor_tab:
    import io as _io

    st.markdown("**Draw roads directly on the map.** Freehand trace the road lines you see. "
                "When done, click **Save Roads** below. Use **Clear Canvas** to redo.")

    valid_cells_set = set()
    for _, row in df.iterrows():
        valid_cells_set.add((int(row["Row"]), int(row["Col"])))

    bg_image_raw = Image.open(MAP_IMAGE).convert("RGB")
    CANVAS_W = 1024
    CANVAS_H = int(1024 * bg_image_raw.height / bg_image_raw.width)
    bg_resized = bg_image_raw.resize((CANVAS_W, CANVAS_H), Image.LANCZOS)
    buf = _io.BytesIO()
    bg_resized.save(buf, format="JPEG", quality=85)
    map_b64 = base64.b64encode(buf.getvalue()).decode()

    stroke_color = st.color_picker("Line color", "#FF0000", key="editor_color")
    stroke_width = st.slider("Line width", 1, 10, 4, key="editor_width")

    html_canvas = f"""
    <style>
      #viewport {{
        width:{CANVAS_W}px; height:{CANVAS_H}px; overflow:hidden;
        border:2px solid #555; position:relative; cursor:crosshair;
        margin-bottom:6px; background:#222;
      }}
      #scene {{
        position:absolute; top:0; left:0;
        transform-origin:0 0;
        width:{CANVAS_W}px; height:{CANVAS_H}px;
      }}
      #scene img {{
        position:absolute; top:0; left:0;
        width:{CANVAS_W}px; height:{CANVAS_H}px;
        pointer-events:none; user-select:none;
      }}
      #drawCanvas {{
        position:absolute; top:0; left:0;
      }}
      .toolbar {{
        display:flex; align-items:center; gap:6px; margin-bottom:8px; flex-wrap:wrap;
      }}
      .toolbar button {{
        padding:5px 14px; cursor:pointer; border:none; border-radius:4px;
        color:white; font-size:13px;
      }}
      #zoomLabel {{
        color:#ccc; font-size:13px; min-width:60px; text-align:center;
      }}
      #strokeCount {{
        color:#888; font-size:13px; margin-left:8px;
      }}
      .toolbar .red  {{ background:#e74c3c; }}
      .toolbar .orng {{ background:#f39c12; }}
      .toolbar .grn  {{ background:#2ecc71; font-weight:bold; }}
      .toolbar .blue {{ background:#3498db; }}
      .toolbar .gray {{ background:#7f8c8d; }}
    </style>

    <div class="toolbar">
      <button class="blue" id="zoomInBtn">Zoom +</button>
      <button class="blue" id="zoomOutBtn">Zoom −</button>
      <button class="gray" id="resetViewBtn">Reset View</button>
      <span id="zoomLabel">100%</span>
      <span style="color:#aaa;font-size:12px;">(Scroll to zoom · Ctrl+drag to pan)</span>
    </div>
    <div id="viewport">
      <div id="scene">
        <img src="data:image/jpeg;base64,{map_b64}" />
        <canvas id="drawCanvas" width="{CANVAS_W}" height="{CANVAS_H}"></canvas>
      </div>
    </div>
    <div class="toolbar">
      <button class="red" id="clearBtn">Clear Canvas</button>
      <button class="orng" id="undoBtn">Undo Last</button>
      <button class="grn" id="downloadBtn">Download Roads</button>
      <span id="strokeCount"></span>
    </div>
    <textarea id="pathData" style="display:none;"></textarea>

    <script>
    (function() {{
      const CW = {CANVAS_W}, CH = {CANVAS_H};
      const canvas = document.getElementById('drawCanvas');
      const ctx = canvas.getContext('2d');
      const viewport = document.getElementById('viewport');
      const scene = document.getElementById('scene');

      let zoom = 1, panX = 0, panY = 0;
      const MIN_ZOOM = 1, MAX_ZOOM = 8;
      let drawing = false, panning = false;
      let panStartX = 0, panStartY = 0, panStartPanX = 0, panStartPanY = 0;
      let allStrokes = [], currentStroke = [];

      function clampPan() {{
        const maxPanX = 0, maxPanY = 0;
        const minPanX = CW - CW * zoom;
        const minPanY = CH - CH * zoom;
        panX = Math.min(maxPanX, Math.max(minPanX, panX));
        panY = Math.min(maxPanY, Math.max(minPanY, panY));
      }}

      function applyTransform() {{
        scene.style.transform = 'translate(' + panX + 'px,' + panY + 'px) scale(' + zoom + ')';
        document.getElementById('zoomLabel').textContent = Math.round(zoom * 100) + '%';
      }}

      function screenToImage(clientX, clientY) {{
        const rect = viewport.getBoundingClientRect();
        const bw = viewport.clientLeft || 0;
        const bh = viewport.clientTop || 0;
        const vx = clientX - rect.left - bw;
        const vy = clientY - rect.top - bh;
        const ix = Math.max(0, Math.min(CW, (vx - panX) / zoom));
        const iy = Math.max(0, Math.min(CH, (vy - panY) / zoom));
        return [ix, iy];
      }}

      function redraw() {{
        ctx.clearRect(0, 0, CW, CH);
        for (const stroke of allStrokes) {{
          if (stroke.length < 2) continue;
          ctx.beginPath();
          ctx.strokeStyle = '{stroke_color}';
          ctx.lineWidth = {stroke_width} / zoom;
          ctx.lineCap = 'round';
          ctx.lineJoin = 'round';
          ctx.moveTo(stroke[0][0], stroke[0][1]);
          for (let i = 1; i < stroke.length; i++) ctx.lineTo(stroke[i][0], stroke[i][1]);
          ctx.stroke();
        }}
        if (currentStroke.length >= 2) {{
          ctx.beginPath();
          ctx.strokeStyle = '{stroke_color}';
          ctx.lineWidth = {stroke_width} / zoom;
          ctx.lineCap = 'round';
          ctx.lineJoin = 'round';
          ctx.moveTo(currentStroke[0][0], currentStroke[0][1]);
          for (let i = 1; i < currentStroke.length; i++) ctx.lineTo(currentStroke[i][0], currentStroke[i][1]);
          ctx.stroke();
        }}
        document.getElementById('strokeCount').textContent = allStrokes.length + ' strokes';
        document.getElementById('pathData').value = JSON.stringify(allStrokes);
      }}

      viewport.addEventListener('wheel', function(e) {{
        e.preventDefault();
        const rect = viewport.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;
        const oldZoom = zoom;
        const factor = e.deltaY < 0 ? 1.15 : 1/1.15;
        zoom = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, zoom * factor));
        panX = mx - (mx - panX) * (zoom / oldZoom);
        panY = my - (my - panY) * (zoom / oldZoom);
        clampPan();
        applyTransform();
        redraw();
      }}, {{passive: false}});

      viewport.addEventListener('mousedown', function(e) {{
        if (e.ctrlKey || e.metaKey || e.button === 1) {{
          panning = true;
          panStartX = e.clientX; panStartY = e.clientY;
          panStartPanX = panX; panStartPanY = panY;
          viewport.style.cursor = 'grabbing';
          e.preventDefault();
          return;
        }}
        if (e.button !== 0) return;
        drawing = true;
        const [ix, iy] = screenToImage(e.clientX, e.clientY);
        currentStroke = [[ix, iy]];
      }});

      viewport.addEventListener('mousemove', function(e) {{
        if (panning) {{
          panX = panStartPanX + (e.clientX - panStartX);
          panY = panStartPanY + (e.clientY - panStartY);
          clampPan();
          applyTransform();
          return;
        }}
        if (!drawing) return;
        const [ix, iy] = screenToImage(e.clientX, e.clientY);
        currentStroke.push([ix, iy]);
        redraw();
      }});

      function endDraw() {{
        if (panning) {{
          panning = false;
          viewport.style.cursor = 'crosshair';
          return;
        }}
        if (drawing && currentStroke.length >= 2) allStrokes.push(currentStroke);
        currentStroke = [];
        drawing = false;
        redraw();
      }}
      viewport.addEventListener('mouseup', endDraw);
      viewport.addEventListener('mouseleave', endDraw);

      document.getElementById('clearBtn').addEventListener('click', function() {{
        allStrokes = []; redraw();
      }});
      document.getElementById('undoBtn').addEventListener('click', function() {{
        allStrokes.pop(); redraw();
      }});
      document.getElementById('zoomInBtn').addEventListener('click', function() {{
        const cx = CW/2, cy = CH/2;
        const oldZoom = zoom;
        zoom = Math.min(MAX_ZOOM, zoom * 1.4);
        panX = cx - (cx - panX) * (zoom / oldZoom);
        panY = cy - (cy - panY) * (zoom / oldZoom);
        clampPan(); applyTransform(); redraw();
      }});
      document.getElementById('zoomOutBtn').addEventListener('click', function() {{
        const cx = CW/2, cy = CH/2;
        const oldZoom = zoom;
        zoom = Math.max(MIN_ZOOM, zoom / 1.4);
        panX = cx - (cx - panX) * (zoom / oldZoom);
        panY = cy - (cy - panY) * (zoom / oldZoom);
        clampPan(); applyTransform(); redraw();
      }});
      document.getElementById('resetViewBtn').addEventListener('click', function() {{
        zoom = 1; panX = 0; panY = 0;
        applyTransform(); redraw();
      }});
      document.getElementById('downloadBtn').addEventListener('click', function() {{
        if (allStrokes.length === 0) {{ alert('Draw some roads first!'); return; }}
        const blob = new Blob([JSON.stringify(allStrokes)], {{type: 'application/json'}});
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url; a.download = 'drawn_roads.json'; a.click();
        URL.revokeObjectURL(url);
      }});

      applyTransform();
      redraw();
    }})();
    </script>
    """
    st.components.v1.html(html_canvas, height=CANVAS_H + 100, width=CANVAS_W + 20)

    st.markdown("---")
    st.markdown("**Step 1:** Draw roads on the map above. **Step 2:** Click the **Download Roads** button "
                "on the canvas. **Step 3:** Upload the downloaded file below.")

    uploaded_roads = st.file_uploader("Upload drawn roads file", type=["json"], key="road_upload")

    btn_col1, btn_col2 = st.columns(2)
    save_btn = btn_col1.button("Save Uploaded Roads", type="primary")
    clear_btn = btn_col2.button("Clear All Saved Roads")

    if save_btn and uploaded_roads is not None:
        try:
            raw_strokes = json.loads(uploaded_roads.read().decode())
            new_segments = []
            for stroke in raw_strokes:
                points = []
                for px_x, px_y in stroke:
                    col_val = px_x / CANVAS_W * GRID_COLS + 0.5
                    row_val = px_y / CANVAS_H * GRID_ROWS + 0.5
                    r = max(1, min(GRID_ROWS, round(row_val)))
                    c = max(1, min(GRID_COLS, round(col_val)))
                    if (r, c) in valid_cells_set:
                        if not points or (r, c) != points[-1]:
                            points.append((r, c))
                if len(points) >= 2:
                    new_segments.append(points)
            if new_segments:
                save_road_segments(new_segments)
                st.success(f"Saved {len(new_segments)} road segments ({sum(len(s) for s in new_segments)} waypoints).")
                st.rerun()
            else:
                st.warning("No valid road segments found in the file.")
        except (json.JSONDecodeError, Exception) as e:
            st.error(f"Error reading file: {e}")
    elif save_btn:
        st.warning("Upload a drawn roads file first.")

    if clear_btn:
        save_road_segments([])
        st.success("All saved roads cleared.")
        st.rerun()

    current = load_road_waypoints()
    if current:
        st.info(f"**{len(current)} road segments** saved with {sum(len(s) for s in current)} total waypoints")

with sim_tab:
    st.markdown(f"**Park dimensions:** {PARK_WIDTH} x {PARK_HEIGHT} miles | **Ranger speed:** {RANGER_SPEED_MPH} mph (road) / {RANGER_WALK_MPH} mph (off-road) | **Poacher speed:** {POACHER_SPEED_MPH} mph (from border)")

    road_waypoints = load_road_waypoints()
    road_cells, road_xy = build_road_map(df, road_waypoints)
    road_xy_array = np.array(road_xy) if road_xy else np.array([]).reshape(0, 2)

with st.sidebar:
    st.header("Simulation Parameters")

    st.subheader("Number of Simulations")
    n_simulations = st.slider("Simulations to run", 10, 1000, 100, step=10)

    st.subheader("Poachers per Simulation")
    n_poachers = st.slider("Random poacher entries", 1, 100, 20)

    st.subheader("Simulation Window (hours)")
    sim_hours = st.slider("Max time poachers remain", 1.0, 24.0, 8.0, step=0.5)

    st.subheader("Rangers per Camp")
    st.markdown(f"*{TOTAL_RANGERS} rangers total to distribute*")

    optimize_button = st.button("Optimize Distribution", type="secondary")

    camp_names = list(CAMP_CELLS.keys())
    n_camps = len(camp_names)
    default_per_camp = TOTAL_RANGERS // n_camps

    if "optimal_dist" in st.session_state:
        opt = st.session_state["optimal_dist"]
        defaults = {camp_names[i]: opt[i] for i in range(n_camps)}
    else:
        defaults = {name: default_per_camp for name in camp_names}

    rangers_per_camp = {}
    for name, (r, c) in CAMP_CELLS.items():
        val = st.number_input(f"{name} (Row {r}, Col {c})", min_value=0, max_value=TOTAL_RANGERS, value=defaults.get(name, default_per_camp))
        rangers_per_camp[name] = val

    total_assigned = sum(rangers_per_camp.values())
    if total_assigned > TOTAL_RANGERS:
        st.warning(f"You have assigned {total_assigned} rangers, which exceeds the {TOTAL_RANGERS} available.")
    elif total_assigned < TOTAL_RANGERS:
        st.info(f"{TOTAL_RANGERS - total_assigned} rangers unassigned out of {TOTAL_RANGERS}.")

    run_button = st.button("Run Simulation", type="primary")

if optimize_button:
    opt_progress_bar = st.progress(0, text="Starting optimization...")
    opt_status_text = st.empty()

    def opt_progress_callback(current, total, phase, best_rate_so_far):
        if phase == "Complete":
            opt_progress_bar.progress(1.0, text="Optimization complete!")
            opt_status_text.text("")
        elif phase == "Coarse search":
            pct = current / total * 0.6
            opt_progress_bar.progress(min(pct, 0.59), text=f"Phase 1: Coarse search ({current}/{total} distributions tested)")
            opt_status_text.text(f"Best rate so far: {best_rate_so_far:.1%}")
        elif phase == "Fine search":
            pct = 0.6 + (current / total * 0.4)
            opt_progress_bar.progress(min(pct, 0.99), text=f"Phase 2: Fine search ({current}/{total} distributions tested)")
            opt_status_text.text(f"Best rate so far: {best_rate_so_far:.1%}")

    best_dist, best_rate, all_tested = optimize_ranger_distribution(
        df, n_poachers, sim_hours, road_cells, road_xy_array,
        progress_callback=opt_progress_callback
    )
    opt_progress_bar.empty()
    opt_status_text.empty()
    st.session_state["optimal_dist"] = best_dist
    st.session_state["optimal_rate"] = best_rate
    st.session_state["optimization_data"] = all_tested
    st.rerun()

if run_button:
    with st.spinner("Running Monte Carlo simulation..."):
        results = run_simulation(df, n_poachers, rangers_per_camp, sim_hours, n_simulations, road_cells, road_xy_array)
    st.session_state["results"] = results
    st.session_state["rangers_per_camp"] = rangers_per_camp

with sim_tab:
    if "optimal_dist" in st.session_state and "results" not in st.session_state:
        opt = st.session_state["optimal_dist"]
        opt_rate = st.session_state["optimal_rate"]
        camp_names = list(CAMP_CELLS.keys())
        n_camps = len(camp_names)

        st.success(f"Optimal distribution found with {opt_rate:.1%} interception rate")
        opt_cols = st.columns(n_camps)
        for i in range(n_camps):
            opt_cols[i].metric(camp_names[i], f"{opt[i]} rangers")

        if "optimization_data" in st.session_state:
            opt_data = st.session_state["optimization_data"]
            col_names = camp_names + ["Interception Rate"]
            opt_df = pd.DataFrame(opt_data, columns=col_names)
            opt_df = opt_df.sort_values("Interception Rate", ascending=False)

            st.subheader("Top 10 Distributions")
            top10 = opt_df.head(10).reset_index(drop=True)
            top10.index = top10.index + 1
            top10["Interception Rate"] = top10["Interception Rate"].apply(lambda x: f"{x:.1%}")
            st.dataframe(top10, use_container_width=True)

        st.markdown("*Click 'Run Simulation' to run a full simulation with these or your custom values.*")

    if "results" in st.session_state:
        results = st.session_state["results"]
        rpc = st.session_state["rangers_per_camp"]

        rates = [r["interception_rate"] for r in results]
        avg_rate = np.mean(rates)
        std_rate = np.std(rates)
        total_intercepted = sum(r["intercepted"] for r in results)
        total_poachers = sum(r["intercepted"] + r["not_intercepted"] for r in results)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Avg Interception Rate", f"{avg_rate:.1%}")
        col2.metric("Std Deviation", f"{std_rate:.1%}")
        col3.metric("Total Intercepted", f"{total_intercepted}/{total_poachers}")
        col4.metric("Total Rangers", sum(rpc.values()))

        map_col, chart_col = st.columns([1, 1])

        with map_col:
            last_events = results[-1]["events"]
            fig_map = create_park_map(df, last_events, rpc, road_cells)
            st.plotly_chart(fig_map, width="stretch")

        with chart_col:
            fig_results = create_results_charts(results)
            st.plotly_chart(fig_results, width="stretch")

            fig_camps = create_camp_breakdown(results)
            st.plotly_chart(fig_camps, width="stretch")

        st.divider()
        st.subheader("Detailed Statistics")

        n_camps = len(CAMP_CELLS)
        stat_cols = st.columns(min(n_camps, 5))
        for i, (camp_name, (r, c)) in enumerate(CAMP_CELLS.items()):
            cx, cy = cell_to_xy(r, c)
            n = rpc[camp_name]
            camp_events = [e for res in results for e in res["events"] if e["closest_camp"] == camp_name]
            camp_caught = sum(1 for e in camp_events if e["intercepted"])
            camp_total = len(camp_events)
            camp_rate = camp_caught / camp_total if camp_total > 0 else 0

            avg_resp = np.mean([e["response_time_hrs"] for e in camp_events if e["response_time_hrs"] is not None]) if camp_events else 0
            max_dist = max(
                [distance_miles(cx, cy, e["poacher_x"], e["poacher_y"]) for e in camp_events], default=0
            )

            with stat_cols[i % len(stat_cols)]:
                st.markdown(f"**{camp_name}** ({n} rangers)")
                st.markdown(f"- Position: Row {r}, Col {c}")
                st.markdown(f"- Responsible for: {camp_total} poacher events")
                st.markdown(f"- Intercepted: {camp_caught} ({camp_rate:.1%})")
                st.markdown(f"- Avg response time: {avg_resp:.2f} hrs")
                st.markdown(f"- Max distance to event: {max_dist:.1f} mi")

        st.divider()
        st.subheader("Simulation Replay")
        st.markdown("Watch one simulation play out in real time. Press **Play** to start the animation.")
        last_events = results[-1]["events"]
        fig_anim = create_simulation_animation(df, last_events, rpc, road_cells)
        if fig_anim:
            st.plotly_chart(fig_anim, use_container_width=True)
        else:
            st.info("No events to animate.")

        with st.expander("View Last Simulation Events"):
            event_df = pd.DataFrame(results[-1]["events"])
            drop_cols = [c for c in ["sim", "poacher_x", "poacher_y"] if c in event_df.columns]
            event_df = event_df.drop(columns=drop_cols)
            st.dataframe(event_df, width="stretch")

    else:
        st.info("Configure parameters in the sidebar and click 'Run Simulation' to begin.")

        fig_map = create_park_map(df, [], {name: 5 for name in CAMP_CELLS}, road_cells)
        st.plotly_chart(fig_map, width="stretch")
