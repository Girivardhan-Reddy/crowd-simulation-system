import random
import heapq
import datetime
import sqlite3
import numpy as np
from collections import deque, Counter

# --- Prediction Logic ---
def predict_next_purchase(items_bought):
    if not items_bought:
        return "General Items" 
    
    counts = Counter(items_bought)
    if "Groceries" in counts and "Dairy Products" not in counts:
        return "Dairy Products"
    if "Dairy Products" in counts and "Groceries" not in counts:
        return "Groceries"
    if "Vegetables" in counts and "Fruits" not in counts:
        return "Fruits"
    if "Fruits" in counts and "Vegetables" not in counts:
        return "Vegetables"
    if "Stationery" in counts:
        return "General Items"
    
    all_cats = ["Groceries", "Dairy Products", "Vegetables", "Fruits", "Stationery"]
    remaining = [c for c in all_cats if c not in counts]
    return random.choice(remaining) if remaining else "New Arrivals"

# --- A* Pathfinding ---
def heuristic(a, b): 
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def get_neighbors(x, y, layout, w, h):
    for dx, dy in [(1,0), (-1,0), (0,1), (0,-1)]:
        nx, ny = x + dx, y + dy
        if 0 <= nx < w and 0 <= ny < h:
            val = layout[ny][nx]
            if val not in [1, 5, 6, 7, 8, 9]:  # Not a shelf
                yield (nx, ny)

def astar(start, goal, layout):
    SHELF_IDS = [1, 5, 6, 7, 8, 9]
    w, h = len(layout[0]), len(layout)
    open_heap = []
    heapq.heappush(open_heap, (0, start))
    came_from = {}
    g_score = {start: 0}
    open_set_hash = {start}

    while open_heap:
        current_f, current = heapq.heappop(open_heap)
        open_set_hash.remove(current)
        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.reverse()
            return path
        for neighbor in get_neighbors(current[0], current[1], layout, w, h):
            tentative_g = g_score[current] + 1
            if tentative_g < g_score.get(neighbor, float('inf')):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score = tentative_g + heuristic(neighbor, goal)
                if neighbor not in open_set_hash:
                    heapq.heappush(open_heap, (f_score, neighbor))
                    open_set_hash.add(neighbor)
    return []

# --- Helper Functions ---
def find_cells(layout, val_list):
    cells = []
    if not isinstance(val_list, list): 
        val_list = [val_list]
    h, w = len(layout), len(layout[0])
    for y in range(h):
        for x in range(w):
            if layout[y][x] in val_list: 
                cells.append((x,y))
    return cells

def get_shelf_targets_with_types(layout):
    SHELF_IDS = [1, 5, 6, 7, 8, 9]
    PRODUCT_MAP = {
        1: "General Items",
        5: "Groceries",
        6: "Dairy Products",
        7: "Vegetables",
        8: "Fruits",
        9: "Stationery"
    }
    
    h, w = len(layout), len(layout[0])
    targets = []
    seen_locs = set()
    
    for y in range(h):
        for x in range(w):
            val = layout[y][x]
            if val in SHELF_IDS: 
                product_name = PRODUCT_MAP.get(val, "Unknown")
                for dx, dy in [(1,0),(-1,0),(0,1),(0,-1)]:
                    nx, ny = x+dx, y+dy
                    if 0<=nx<w and 0<=ny<h and layout[ny][nx] not in SHELF_IDS:
                        if (nx,ny) not in seen_locs:
                            targets.append({'loc': (nx,ny), 'product': product_name, 'shelf_val': val})
                            seen_locs.add((nx,ny))
    return targets

# --- Shopper Logic ---
class Shopper:
    def __init__(self, sid, spawn_step, entry_point, layout_ref):
        self.id = sid
        self.layout = layout_ref
        self.x, self.y = entry_point
        self.entry_point = entry_point
        self.state = 'SHOPPING'
        
        rand_val = random.random()
        if rand_val < 0.2: 
            self.behavior_type = "Fast"
            self.speed = 0.9
        elif rand_val < 0.6: 
            self.behavior_type = "Medium"
            self.speed = 0.7
        elif rand_val < 0.8: 
            self.behavior_type = "Browser"
            self.speed = 0.5
        else: 
            self.behavior_type = "Slow"
            self.speed = 0.4

        self.shopping_targets = self._generate_shopping_list()
        self.purchased_items = []
        self.prediction = ""
        
        self.path = []
        self.target_cashier = None
        self.target_exit = None
        
        self.spawn_step = spawn_step
        self.exit_step = None
        self.queue_entry_step = None
        self.checkout_duration = random.randint(5, 15)
        self.checkout_timer = 0
        self.pause_timer = 0 
        self.time_waiting_congestion = 0
        self.time_in_queue = 0

    def _generate_shopping_list(self):
        targets = get_shelf_targets_with_types(self.layout)
        if not targets: return []
        count = random.randint(1, 4)
        if self.behavior_type == "Fast": count = 1
        if self.behavior_type == "Browser": count = 6 
        if len(targets) <= count:
            return targets
        return random.sample(targets, count)

    def decide_next_move(self, current_step, cash_queues, exits, cash_points, occupancy_map):
        if self.pause_timer > 0:
            self.pause_timer -= 1
            return 

        if self.state == 'SHOPPING':
            if not self.path:
                if self.shopping_targets:
                    goal_obj = self.shopping_targets[0]
                    goal_loc = goal_obj['loc']
                    if (self.x, self.y) == goal_loc:
                        self.purchased_items.append(goal_obj['product'])
                        self.shopping_targets.pop(0)
                        self.pause_timer = random.randint(5, 12) 
                        return 
                    self.path = astar((self.x, self.y), goal_loc, self.layout)
                    if not self.path: 
                        self.shopping_targets.pop(0)
                else:
                    self.state = 'TO_CASHIER'
                    self.target_cashier = self._pick_best_cashier(cash_queues, cash_points)
                    if self.target_cashier:
                        self.path = astar((self.x, self.y), self.target_cashier, self.layout)
                    else:
                        self.state = 'TO_EXIT'

            if self.path:
                self._move_step(occupancy_map)
                if self.shopping_targets:
                    if (self.x, self.y) == self.shopping_targets[0]['loc']:
                        self.purchased_items.append(self.shopping_targets[0]['product'])
                        self.shopping_targets.pop(0)
                        self.path = []
                        self.pause_timer = random.randint(5, 12)

        elif self.state == 'TO_CASHIER':
            if not self.path and (self.x, self.y) != self.target_cashier:
                self.path = astar((self.x, self.y), self.target_cashier, self.layout)
            if (self.x, self.y) == self.target_cashier:
                self.state = 'QUEUED'
                self.queue_entry_step = current_step
                return 'JOIN_QUEUE'
            if self.path:
                self._move_step(occupancy_map)

        elif self.state == 'QUEUED':
            self.time_in_queue += 1 

        elif self.state == 'TO_EXIT':
            if not self.target_exit:
                self.target_exit = min(exits, key=lambda e: heuristic((self.x, self.y), e))
                self.path = astar((self.x, self.y), self.target_exit, self.layout)
            if (self.x, self.y) == self.target_exit:
                self.state = 'DONE'
                self.exit_step = current_step
            elif self.path:
                self._move_step(occupancy_map)

    def _move_step(self, occupancy_map):
        if random.random() > self.speed: return
        if not self.path: return
        next_cell = self.path[0]
        if occupancy_map[next_cell[1]][next_cell[0]] >= 1:
            if random.random() < 0.5: 
                self.time_waiting_congestion += 1
                return 
        self.x, self.y = next_cell
        self.path.pop(0)

    def _pick_best_cashier(self, queues, points):
        if not points: return None
        best_p = None
        best_score = float('inf')
        for p in points:
            dist = heuristic((self.x, self.y), p)
            q_len = len(queues[p])
            score = dist + (q_len * 5)
            if score < best_score:
                best_score = score
                best_p = p
        return best_p

# --- Simulation Engine ---
def run_simulation(layout_grid, num_shoppers, max_steps):
    SHELF_IDS = [1, 5, 6, 7, 8, 9]
    DB_NAME = "retail_sim.db"
    
    h, w = len(layout_grid), len(layout_grid[0])
    entries = find_cells(layout_grid, 2)
    exits = find_cells(layout_grid, 3)
    cash_points = find_cells(layout_grid, 4)
    if not entries: entries = [(0,0)]
    if not exits: exits = [(w-1, h-1)]
    if not cash_points: cash_points = [exits[0]]

    cash_queues = {pt: deque() for pt in cash_points}
    active_shoppers = []
    completed_shoppers = []
    
    spawn_duration = int(max_steps * 0.7)
    arrivals = []
    current_time = 0
    avg_interarrival = spawn_duration / num_shoppers
    for _ in range(num_shoppers):
        interval = int(random.expovariate(1.0 / avg_interarrival))
        current_time += max(1, interval)
        if current_time < spawn_duration: 
            arrivals.append(current_time)
        else: 
            arrivals.append(random.randint(0, spawn_duration))
    arrivals.sort()
    
    heat_map = np.zeros((h, w), dtype=np.int32)
    occupancy = np.zeros((h, w), dtype=np.int32)
    history = []
    queue_over_time = []
    next_id = 1
    
    for step in range(max_steps):
        while arrivals and arrivals[0] == step:
            arrivals.pop(0)
            entry = random.choice(entries)
            s = Shopper(next_id, step, entry, layout_grid)
            active_shoppers.append(s)
            next_id += 1

        occupancy.fill(0)
        for s in active_shoppers:
            occupancy[s.y][s.x] += 1
            if s.state != 'DONE': 
                heat_map[s.y][s.x] += 1

        for c_pos, queue in cash_queues.items():
            if not queue: continue
            shopper_id = queue[0]
            shopper = next((x for x in active_shoppers if x.id == shopper_id), None)
            if shopper:
                shopper.checkout_timer += 1
                if shopper.checkout_timer >= shopper.checkout_duration:
                    queue.popleft()
                    shopper.state = 'TO_EXIT'
            else:
                queue.popleft()

        for s in list(active_shoppers):
            if s.state == 'DONE':
                active_shoppers.remove(s)
                completed_shoppers.append(s)
                continue
            action = s.decide_next_move(step, cash_queues, exits, cash_points, occupancy)
            if action == 'JOIN_QUEUE': 
                cash_queues[s.target_cashier].append(s.id)

        total_q = sum(len(q) for q in cash_queues.values())
        queue_over_time.append(total_q)
        frame_data = [{"id": s.id, "x": s.x, "y": s.y, "state": s.state} for s in active_shoppers]
        history.append(frame_data)

    all_agents = active_shoppers + completed_shoppers
    total_times = []
    queue_times = []
    congestion_events = 0
    all_sold_items = []
    agent_reports = []
    
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    run_id = int(datetime.datetime.now().timestamp())

    for s in all_agents:
        end = s.exit_step if s.exit_step else max_steps
        dur = end - s.spawn_step
        total_times.append(dur)
        queue_times.append(s.time_in_queue)
        congestion_events += s.time_waiting_congestion
        all_sold_items.extend(s.purchased_items)
        s.prediction = predict_next_purchase(s.purchased_items)
        
        items_str = ", ".join(s.purchased_items)
        c.execute("INSERT INTO shoppers_history VALUES (?, ?, ?, ?, ?)", 
                  (run_id, s.id, items_str, s.prediction, dur))
        
        agent_reports.append({
            "id": s.id, "type": s.behavior_type, 
            "entry": s.spawn_step, "exit": end, 
            "total_time": dur, "queue_time": s.time_in_queue,
            "items_bought": s.purchased_items,
            "prediction": s.prediction
        })
    
    conn.commit()
    conn.close()

    product_counts = Counter(all_sold_items)
    total_sales = sum(product_counts.values())
    product_stats = []
    for prod, count in product_counts.most_common():
        pct = (count / total_sales * 100) if total_sales > 0 else 0
        product_stats.append({"name": prod, "count": count, "pct": pct})

    metrics = {
        "avg_time": float(np.mean(total_times)) if total_times else 0,
        "avg_queue": float(np.mean(queue_times)) if queue_times else 0,
        "total_congestion": congestion_events,
        "shoppers_served": len(completed_shoppers),
        "queue_over_time": queue_over_time,
        "product_stats": product_stats,
        "total_sales": total_sales,
        "raw_sales_counter": dict(product_counts)
    }
    
    idx = np.unravel_index(np.argmax(heat_map), heat_map.shape)
    metrics["peak_congestion"] = (int(idx[1]), int(idx[0]))
    
    return {
        "heatmap": heat_map.tolist(),
        "history": history,
        "metrics": metrics,
        "agents": agent_reports,
        "layout": layout_grid 
    }

# --- OPTIMIZATION LOGIC ---
def check_connectivity(layout):
    SHELF_IDS = [1, 5, 6, 7, 8, 9]
    h, w = len(layout), len(layout[0])
    entries = find_cells(layout, 2)
    start = entries[0] if entries else (0,0)
    queue = deque([start])
    visited = {start}
    found_cash = False
    found_exit = False
    
    while queue:
        x, y = queue.popleft()
        val = layout[y][x]
        if val == 4: found_cash = True
        if val == 3: found_exit = True
        if found_cash and found_exit: return True
        for dx, dy in [(1,0), (-1,0), (0,1), (0,-1)]:
            nx, ny = x+dx, y+dy
            if 0 <= nx < w and 0 <= ny < h and (nx, ny) not in visited:
                nval = layout[ny][nx]
                if nval not in SHELF_IDS:
                    visited.add((nx, ny))
                    queue.append((nx, ny))
    return found_cash and found_exit

def optimize_layout(layout):
    SHELF_IDS = [1, 5, 6, 7, 8, 9]
    res = run_simulation(layout, 40, 300)
    heat = np.array(res["heatmap"])
    if heat.max() == 0: 
        return layout, {"loc": (0,0), "action": "None", "target": None}
    
    idx = np.unravel_index(np.argmax(heat), heat.shape)
    hy, hx = int(idx[0]), int(idx[1])
    h, w = len(layout), len(layout[0])
    
    # Find nearest valid shelf to remove (not just any cell)
    best_cand = None
    min_d = 999
    
    for y in range(h):
        for x in range(w):
            if layout[y][x] in SHELF_IDS:  # Only consider actual shelves
                d = abs(x-hx) + abs(y-hy)
                if d < min_d:
                    min_d = d
                    best_cand = (x,y)
    
    new_l = [r[:] for r in layout]
    if best_cand and min_d <= 3:  # Reasonable distance
        new_l[best_cand[1]][best_cand[0]] = 0 
        return new_l, {"loc": (hx, hy), "action": "Remove Shelf", "target": best_cand, "valid_shelf": True}
    else:
        return layout, {"loc": (hx, hy), "action": "Widen Aisle / Add Decals", "target": None, "valid_shelf": False}

# --- AI Suggestion Logic with Shelf Validation ---
def generate_ai_suggestions(metrics, peak_location, layout_grid):
    """Generate AI suggestions with proper shelf validation"""
    SHELF_IDS = [1, 5, 6, 7, 8, 9]
    PRODUCT_MAP = {
        1: "General Items",
        5: "Groceries",
        6: "Dairy Products",
        7: "Vegetables",
        8: "Fruits",
        9: "Stationery"
    }
    
    suggestions = []
    
    if not peak_location or metrics['total_congestion'] <= 5:
        return suggestions
    
    h, w = len(layout_grid), len(layout_grid[0])
    x, y = peak_location
    
    # 1. Check if coordinates are within bounds
    if x < 0 or x >= w or y < 0 or y >= h:
        return suggestions
    
    # 2. Check adjacent cells for valid shelves
    adjacent_cells = [(x-1, y), (x+1, y), (x, y-1), (x, y+1)]
    valid_shelves = []
    
    for cx, cy in adjacent_cells:
        if 0 <= cx < w and 0 <= cy < h:
            cell_value = layout_grid[cy][cx]
            if cell_value in SHELF_IDS:
                valid_shelves.append((cx, cy, PRODUCT_MAP.get(cell_value, "Unknown")))
    
    if valid_shelves:
        # Find the nearest shelf (could be first found or calculate distance)
        for shelf_x, shelf_y, shelf_name in valid_shelves:
            suggestions.append({
                "type": "congestion",
                "text": f"High congestion at ({x},{y}). Remove {shelf_name} shelf at ({shelf_x},{shelf_y}) to improve flow."
            })
            break  # Just suggest the first valid shelf
    else:
        # No valid shelf found nearby
        suggestions.append({
            "type": "congestion",
            "text": f"High congestion detected at ({x},{y}). No removable shelf found nearby. Consider widening aisle or adding signage."
        })
    
    # 3. Add queue suggestions if needed
    if metrics['avg_queue'] > 20:
        suggestions.append({
            "type": "critical",
            "text": "Critical: Average queue time > 20 steps. Open a second cashier immediately."
        })
    elif metrics['avg_queue'] > 10:
        suggestions.append({
            "type": "congestion",
            "text": "Queue warning: Wait times are rising. Consider adding a self-checkout kiosk."
        })
    
    # 4. Add sales suggestions
    if metrics['product_stats']:
        top_product = metrics['product_stats'][0]
        suggestions.append({
            "type": "sales",
            "text": f"Top seller: {top_product['name']} ({top_product['pct']:.1f}% of sales). Ensure stock is high."
        })
    
    return suggestions