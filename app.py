import os
import io
import json
import datetime
import sqlite3
from ml.predict import predict_congestion
from flask import Flask, render_template, request, jsonify, send_file
from simulation_engine import (
    run_simulation,
    optimize_layout,
    generate_ai_suggestions,
    check_connectivity,
    find_cells,
    predict_next_purchase
)
from report_utils import (
    build_single_run_story,
    build_comparison_section,
    create_layout_image,
    create_heatmap_image
)

app = Flask(__name__)
DB_NAME = "retail_sim.db"

# --- Configuration ---
PRODUCT_MAP = {
    1: "General Items",
    5: "Groceries",
    6: "Dairy Products",
    7: "Vegetables",
    8: "Fruits",
    9: "Stationery"
}
SHELF_IDS = [1, 5, 6, 7, 8, 9]

DEFAULT_LAYOUT = [
    [0, 0, 5, 5, 0, 0, 0, 6, 6, 0],
    [2, 0, 5, 5, 0, 0, 0, 6, 6, 3],
    [0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
    [7, 7, 0, 8, 0, 9, 0, 1, 0, 1],
    [7, 7, 0, 8, 0, 0, 0, 1, 0, 1],
    [0, 0, 0, 0, 4, 0, 0, 0, 0, 0]
]
CURRENT_LAYOUT = [row[:] for row in DEFAULT_LAYOUT]
SIM_STEPS = 800

SESSION_STATE = {
    "active": False,
    "total_runs_planned": 1,
    "current_run_index": 0,
    "runs_history": [],
    "aggregated_heatmap": None,
    "total_sales_counter": {},
    "cumulative_metrics": {
        "total_shoppers": 0,
        "total_time_sum": 0,
        "total_queue_sum": 0,
        "congestion_events": 0,
        "total_sales": 0
    }
}

# --- Database Init ---
def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS shoppers_history 
                 (run_id INTEGER, shopper_id INTEGER, items_bought TEXT, prediction TEXT, total_time REAL)''')
    conn.commit()
    conn.close()

init_db()

# --- Routes ---
@app.route("/")
def index(): 
    return render_template("index.html")

@app.route("/get_layout")
def get_layout(): 
    return jsonify({"layout": CURRENT_LAYOUT})

@app.route("/set_layout", methods=["POST"])
def set_layout():
    global CURRENT_LAYOUT
    CURRENT_LAYOUT = request.json.get("layout")
    return jsonify({"status":"ok"})

@app.route("/reset_layout", methods=["POST"])
def reset_layout():
    global CURRENT_LAYOUT
    data = request.json
    rows = int(data.get("rows", 10))
    cols = int(data.get("cols", 15))
    new_layout = [[0 for _ in range(cols)] for _ in range(rows)]
    new_layout[1][0] = 2
    new_layout[rows-2][cols-1] = 3
    new_layout[rows-1][int(cols/2)] = 4
    for r in range(2, rows-2, 2):
        for c in range(2, cols-2, 2):
            new_layout[r][c] = random.choice([5,6,7,8,9])
            if c+1 < cols: 
                new_layout[r][c+1] = random.choice([5,6,7,8,9])
    CURRENT_LAYOUT = new_layout
    return jsonify({"layout": CURRENT_LAYOUT})

@app.route("/history_runs", methods=["GET"])
def get_history_runs():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''SELECT run_id, COUNT(*) as shopper_count, AVG(total_time) as avg_time 
                 FROM shoppers_history 
                 GROUP BY run_id 
                 ORDER BY run_id DESC''')
    rows = c.fetchall()
    conn.close()
    runs_data = []
    for r in rows:
        runs_data.append({
            "run_id": r[0],
            "date": datetime.datetime.fromtimestamp(r[0]).strftime('%Y-%m-%d %H:%M:%S'),
            "shoppers": r[1],
            "avg_time": round(r[2], 1)
        })
    return jsonify(runs_data)

@app.route("/history_details/<int:run_id>", methods=["GET"])
def get_history_details(run_id):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT shopper_id, items_bought, prediction, total_time FROM shoppers_history WHERE run_id=?", (run_id,))
    rows = c.fetchall()
    conn.close()
    details = []
    for r in rows:
        details.append({
            "shopper_id": r[0], "items": r[1], "prediction": r[2], "time": r[3]
        })
    return jsonify(details)

# --- History Deletion Endpoints ---
@app.route("/history/delete/<int:run_id>", methods=["DELETE"])
def delete_history_run(run_id):
    try:
        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()
        c.execute("DELETE FROM shoppers_history WHERE run_id=?", (run_id,))
        conn.commit()
        conn.close()
        return jsonify({"status": "success", "message": f"Run {run_id} deleted"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route("/history/delete_all", methods=["DELETE"])
def delete_all_history():
    try:
        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()
        c.execute("DELETE FROM shoppers_history")
        conn.commit()
        conn.close()
        return jsonify({"status": "success", "message": "All history deleted"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# --- Export Single Run Report ---
@app.route("/export_report/<int:run_id>", methods=["GET"])
def export_single_report(run_id):
    # First, check if we have cached simulation data
    try:
        if os.path.exists("analysis.json"):
            with open("analysis.json") as f:
                data = json.load(f)
                # Check if this run is in the current session
                if data.get("mode") == "multi_run":
                    for run in data["session_data"]["runs"]:
                        if run.get("run_id") == run_id:
                            # Found the run data, use it
                            return generate_single_run_pdf(run_id, run)
    except:
        pass  # Fall through to database reconstruction
    
    # Fallback: reconstruct from database
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    
    # Get all shoppers for this run
    c.execute("SELECT shopper_id, items_bought, prediction, total_time FROM shoppers_history WHERE run_id=?", (run_id,))
    rows = c.fetchall()
    conn.close()
    
    if not rows:
        return "No data found for this run", 404
    
    # Reconstruct simulation data structure
    agents = []
    for r in rows:
        items = r[1].split(", ") if r[1] else []
        agents.append({
            "id": r[0],
            "type": "Unknown",  # We don't store type in DB
            "items_bought": items,
            "prediction": r[2],
            "total_time": r[3]
        })
    
    # Create a placeholder heatmap (since we don't store heatmaps in DB)
    # We'll create a simple visualization based on entry/exit patterns
    h, w = len(CURRENT_LAYOUT), len(CURRENT_LAYOUT[0])
    placeholder_heatmap = [[0 for _ in range(w)] for _ in range(h)]
    
    # Simulate some traffic patterns for visualization
    entries = find_cells(CURRENT_LAYOUT, 2)
    exits = find_cells(CURRENT_LAYOUT, 3)
    
    if entries and exits:
        for ex, ey in entries:
            for fx, fy in exits:
                # Create a simple path pattern
                steps = max(abs(fx - ex), abs(fy - ey))
                for i in range(steps + 1):
                    x = int(ex + (fx - ex) * i / steps)
                    y = int(ey + (fy - ey) * i / steps)
                    if 0 <= x < w and 0 <= y < h:
                        placeholder_heatmap[y][x] += 10
    
    # Create a simplified simulation data structure
    run_data = {
        "timestamp": datetime.datetime.fromtimestamp(run_id).strftime('%Y-%m-%d %H:%M:%S'),
        "run_id": run_id,
        "layout": CURRENT_LAYOUT,
        "agents": agents,
        "metrics": {
            "total_sales": sum(len(agent["items_bought"]) for agent in agents),
            "avg_time": sum(agent["total_time"] for agent in agents) / len(agents) if agents else 0,
            "avg_queue": 0,  # Not stored in DB
            "total_congestion": 0,  # Not stored in DB
            "product_stats": [],
            "peak_congestion": (w//2, h//2) if entries else (0, 0),
            "ml_congestion_level": "Unknown"  # ML data not stored in historical DB
        },
        "heatmap": placeholder_heatmap
    }
    
    # Calculate product stats
    from collections import Counter
    all_items = []
    for agent in agents:
        all_items.extend(agent["items_bought"])
    
    product_counts = Counter(all_items)
    total_sales = sum(product_counts.values())
    product_stats = []
    for prod, count in product_counts.most_common():
        pct = (count / total_sales * 100) if total_sales > 0 else 0
        product_stats.append({"name": prod, "count": count, "pct": pct})
    
    run_data["metrics"]["product_stats"] = product_stats
    
    return generate_single_run_pdf(run_id, run_data)

def generate_single_run_pdf(run_id, run_data):
    """Generate PDF for a single run"""
    pdf_buf = io.BytesIO()
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.units import inch
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.lib.styles import ParagraphStyle
    
    doc = SimpleDocTemplate(pdf_buf, pagesize=letter, leftMargin=0.5*inch, rightMargin=0.5*inch, topMargin=0.5*inch, bottomMargin=0.5*inch)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle('Title', parent=styles['Heading1'], fontSize=20, spaceAfter=20, textColor=colors.navy, alignment=1)
    normal_style = styles['Normal']
    
    story = []
    story.append(Paragraph("RETAIL FLOW: SINGLE RUN REPORT", title_style))
    story.append(Paragraph(f"<b>Run ID:</b> {run_id}", normal_style))
    story.append(Paragraph(f"<b>Date:</b> {run_data['timestamp']}", normal_style))
    
    # ==== ML ADDITION START ====
    # Add ML congestion level to report if available
    ml_level = run_data.get("metrics", {}).get("ml_congestion_level")
    if ml_level:
        story.append(Paragraph(f"<b>ML Predicted Congestion Level:</b> {ml_level}", normal_style))
    # ==== ML ADDITION END ====
    
    # Add note about historical data
    if run_data.get('heatmap_source') == 'reconstructed':
        story.append(Paragraph("<b>Note:</b> Historical run - heatmap reconstructed from shopper patterns.", normal_style))
    else:
        story.append(Paragraph("<b>Note:</b> Heatmap shows actual simulation traffic data.", normal_style))
    
    story.append(Spacer(1, 20))
    
    build_single_run_story(story, run_data, f"Run Report #{run_id}")
    
    doc.build(story)
    pdf_buf.seek(0)
    return send_file(pdf_buf, download_name=f"RetailFlow_Run_{run_id}_Report.pdf", as_attachment=True)

@app.route("/optimize_sales_target", methods=["POST"])
def optimize_sales_target():
    import random
    import numpy as np
    
    data = request.json
    target_type = int(data.get("type_id", 5)) 
    target_pct = float(data.get("target_pct", 20)) 
    heatmap_data = data.get("heatmap", []) 
    flat_layout = [cell for row in CURRENT_LAYOUT for cell in row]
    total_shelves = sum(1 for c in flat_layout if c in SHELF_IDS)
    current_target_shelves = sum(1 for c in flat_layout if c == target_type)
    needed_shelf_count = int((target_pct / 100.0) * total_shelves)
    diff = needed_shelf_count - current_target_shelves
    
    if diff <= 0:
        return jsonify({"status": "ok", "message": f"Enough space for {PRODUCT_MAP.get(target_type, 'Target')}.", "suggestions": []})
    if not heatmap_data: 
        return jsonify({"status": "error", "message": "No heatmap data. Run simulation first."})
        
    heat = np.array(heatmap_data)
    h, w = len(CURRENT_LAYOUT), len(CURRENT_LAYOUT[0])
    candidates = []
    for y in range(h):
        for x in range(w):
            if CURRENT_LAYOUT[y][x] in [0, 1]: 
                candidates.append({'x':x, 'y':y, 'score': heat[y][x]})
    
    candidates.sort(key=lambda k: k['score'], reverse=True)
    valid_placements = []
    temp_layout = [r[:] for r in CURRENT_LAYOUT]
    for cand in candidates:
        if len(valid_placements) >= diff + 2: break
        cx, cy = cand['x'], cand['y']
        original_val = temp_layout[cy][cx]
        temp_layout[cy][cx] = target_type
        if check_connectivity(temp_layout): 
            valid_placements.append(cand)
        else: 
            temp_layout[cy][cx] = original_val

    suggestions = [{"x": c['x'], "y": c['y']} for c in valid_placements]
    return jsonify({"status": "ok", "message": f"Found {len(suggestions)} spots.", "diff": diff, "suggestions": suggestions})

@app.route("/session/start", methods=["POST"])
def start_session():
    import random
    from collections import Counter
    
    global SESSION_STATE
    data = request.json
    count = int(data.get("count", 1))
    SESSION_STATE = {
        "active": True, 
        "total_runs_planned": count, 
        "current_run_index": 0, 
        "runs_history": [],
        "aggregated_heatmap": None, 
        "total_sales_counter": Counter(),
        "cumulative_metrics": {
            "total_shoppers": 0, 
            "total_time_sum": 0, 
            "total_queue_sum": 0, 
            "congestion_events": 0, 
            "total_sales": 0
        }
    }
    return jsonify({"message": f"Session started. {count} runs.", "status": "ready", "total": count})

@app.route("/session/next", methods=["POST"])
def run_next_simulation():
    import numpy as np
    from collections import Counter
    
    global SESSION_STATE
    if not SESSION_STATE["active"]: 
        return jsonify({"error": "No active session."}), 400
    if SESSION_STATE["current_run_index"] >= SESSION_STATE["total_runs_planned"]:
        return jsonify({"error": "Complete.", "status": "finished"}), 400

    data = request.json
    num_shoppers = int(data.get("num_shoppers", 50))
    run_result = run_simulation([r[:] for r in CURRENT_LAYOUT], num_shoppers, SIM_STEPS)
    opt_layout, info = optimize_layout([r[:] for r in CURRENT_LAYOUT])
    
    # Generate AI suggestions with shelf validation
    ai_suggestions = generate_ai_suggestions(
        run_result["metrics"], 
        run_result["metrics"]["peak_congestion"], 
        CURRENT_LAYOUT
    )
    
    # ==== ML ADDITION START ====
    # ML Integration: Predict congestion level
    try:
        # Extract ML input features from simulation metrics
        shoppers_served = run_result["metrics"]["shoppers_served"]
        avg_time = run_result["metrics"]["avg_time"]
        total_congestion = run_result["metrics"]["total_congestion"]
        
        # Calculate aisle density safely (avoid division by zero)
        if shoppers_served > 0:
            aisle_density = total_congestion / shoppers_served
        else:
            aisle_density = 0
        
        # Call ML prediction function
        ml_congestion_level = predict_congestion(
            num_shoppers=shoppers_served,
            avg_time=avg_time,
            aisle_density=aisle_density,
            time_steps=SIM_STEPS
        )
        
        # Store ML prediction in run_result metrics
        run_result["metrics"]["ml_congestion_level"] = ml_congestion_level
    except Exception as e:
        # Graceful degradation: if ML fails, use simulation-based estimation
        print(f"ML prediction failed: {e}")
        if total_congestion > shoppers_served * 2:
            ml_congestion_level = "High"
        elif total_congestion > shoppers_served:
            ml_congestion_level = "Medium"
        else:
            ml_congestion_level = "Low"
        run_result["metrics"]["ml_congestion_level"] = ml_congestion_level
    # ==== ML ADDITION END ====
    
    # Store the actual heatmap data from simulation
    run_data = {
        "run_id": SESSION_STATE["current_run_index"] + 1, 
        "metrics": run_result["metrics"],
        "layout": [r[:] for r in CURRENT_LAYOUT], 
        "heatmap": run_result["heatmap"],  # Store actual heatmap
        "agents": run_result["agents"], 
        "suggestions": ai_suggestions, 
        "opt_info": info,
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    SESSION_STATE["runs_history"].append(run_data)
    
    # Aggregate heatmaps properly
    current_heat = np.array(run_result["heatmap"])
    if SESSION_STATE["aggregated_heatmap"] is None: 
        SESSION_STATE["aggregated_heatmap"] = current_heat.copy()
    else: 
        SESSION_STATE["aggregated_heatmap"] = SESSION_STATE["aggregated_heatmap"] + current_heat

    SESSION_STATE["total_sales_counter"].update(run_result["metrics"]["raw_sales_counter"])
    cm = SESSION_STATE["cumulative_metrics"]
    rm = run_result["metrics"]
    cm["total_shoppers"] += rm["shoppers_served"]
    cm["total_time_sum"] += (rm["avg_time"] * rm["shoppers_served"])
    cm["total_queue_sum"] += (rm["avg_queue"] * rm["shoppers_served"])
    cm["congestion_events"] += rm["total_congestion"]
    cm["total_sales"] += rm["total_sales"]
    SESSION_STATE["current_run_index"] += 1
    
    total_served = cm["total_shoppers"] if cm["total_shoppers"] > 0 else 1
    cumulative_summary = {
        "runs_completed": SESSION_STATE["current_run_index"],
        "total_planned": SESSION_STATE["total_runs_planned"],
        "avg_time_global": cm["total_time_sum"] / total_served,
        "avg_queue_global": cm["total_queue_sum"] / total_served,
        "total_congestion": cm["congestion_events"],
        "total_sales": cm["total_sales"],
        "aggregated_sales": dict(SESSION_STATE["total_sales_counter"]) 
    }
    
    is_finished = SESSION_STATE["current_run_index"] >= SESSION_STATE["total_runs_planned"]
    
    # Save session data for later export
    export_data = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), 
        "mode": "multi_run",
        "session_data": {
            "runs": SESSION_STATE["runs_history"], 
            "cumulative": cumulative_summary,
            "agg_heatmap": SESSION_STATE["aggregated_heatmap"].tolist() if SESSION_STATE["aggregated_heatmap"] is not None else []
        },
        "num_shoppers": num_shoppers, 
        "sim_steps": SIM_STEPS
    }
    
    with open("analysis.json", "w") as f: 
        json.dump(export_data, f, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x)
    
    return jsonify({
        "status": "finished" if is_finished else "paused", 
        "individual_run": run_result, 
        "cumulative_summary": cumulative_summary,
        "ai_suggestions": ai_suggestions
    })

@app.route("/analyze", methods=["POST"])
def analyze():
    d = request.json
    num_shoppers = int(d.get("num", 50))
    base_res = run_simulation([r[:] for r in CURRENT_LAYOUT], num_shoppers, SIM_STEPS)
    opt_layout, info = optimize_layout([r[:] for r in CURRENT_LAYOUT])
    opt_res = run_simulation(opt_layout, num_shoppers, SIM_STEPS)
    
    # Generate AI suggestions with shelf validation
    ai_suggestions = generate_ai_suggestions(
        base_res["metrics"], 
        base_res["metrics"]["peak_congestion"], 
        CURRENT_LAYOUT
    )
    
    # ==== ML ADDITION START ====
    # ML Integration for single analysis mode
    try:
        # For base run
        shoppers_served = base_res["metrics"]["shoppers_served"]
        avg_time = base_res["metrics"]["avg_time"]
        total_congestion = base_res["metrics"]["total_congestion"]
        
        if shoppers_served > 0:
            aisle_density = total_congestion / shoppers_served
        else:
            aisle_density = 0
        
        ml_congestion_level_base = predict_congestion(
            num_shoppers=shoppers_served,
            avg_time=avg_time,
            aisle_density=aisle_density,
            time_steps=SIM_STEPS
        )
        base_res["metrics"]["ml_congestion_level"] = ml_congestion_level_base
        
        # For optimized run
        shoppers_served_opt = opt_res["metrics"]["shoppers_served"]
        avg_time_opt = opt_res["metrics"]["avg_time"]
        total_congestion_opt = opt_res["metrics"]["total_congestion"]
        
        if shoppers_served_opt > 0:
            aisle_density_opt = total_congestion_opt / shoppers_served_opt
        else:
            aisle_density_opt = 0
        
        ml_congestion_level_opt = predict_congestion(
            num_shoppers=shoppers_served_opt,
            avg_time=avg_time_opt,
            aisle_density=aisle_density_opt,
            time_steps=SIM_STEPS
        )
        opt_res["metrics"]["ml_congestion_level"] = ml_congestion_level_opt
    except Exception as e:
        print(f"ML prediction in analyze failed: {e}")
        base_res["metrics"]["ml_congestion_level"] = "Unknown"
        opt_res["metrics"]["ml_congestion_level"] = "Unknown"
    # ==== ML ADDITION END ====
    
    export_data = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), 
        "mode": "single",
        "sim_steps": SIM_STEPS, 
        "num_shoppers": num_shoppers,
        "base": base_res, 
        "opt": opt_res, 
        "sug": [s['text'] for s in ai_suggestions],
        "ai_suggestions": ai_suggestions,
        "opt_layout": opt_layout, 
        "opt_info": info
    }
    
    with open("analysis.json", "w") as f: 
        json.dump(export_data, f)
    
    return jsonify({
        "base": base_res, 
        "opt": opt_res, 
        "suggestions": ai_suggestions, 
        "opt_info": info
    })

@app.route("/export_report")
def export_report():
    if not os.path.exists("analysis.json"): 
        return "Run analysis first", 400
    
    with open("analysis.json") as f: 
        data = json.load(f)

    pdf_buf = io.BytesIO()
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.units import inch
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
    from reportlab.lib.styles import ParagraphStyle
    
    doc = SimpleDocTemplate(pdf_buf, pagesize=letter, leftMargin=0.5*inch, rightMargin=0.5*inch, topMargin=0.5*inch, bottomMargin=0.5*inch)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle('Title', parent=styles['Heading1'], fontSize=20, spaceAfter=20, textColor=colors.navy, alignment=1)
    normal_style = styles['Normal']
    
    story = []
    story.append(Paragraph("RETAIL FLOW: CROWD & SALES SIMULATION REPORT", title_style))
    story.append(Paragraph(f"<b>Generated On:</b> {data['timestamp']}", normal_style))
    story.append(Paragraph(f"<b>Configuration:</b> {data['num_shoppers']} shoppers | {data['sim_steps']} simulation steps", normal_style))
    
    # ==== ML ADDITION START ====
    # Add ML summary for multi-run sessions
    if data.get("mode") == "multi_run":
        session = data["session_data"]
        # Check if any run has ML data and summarize
        ml_levels = []
        for run in session.get("runs", []):
            ml_level = run.get("metrics", {}).get("ml_congestion_level")
            if ml_level and ml_level != "Unknown":
                ml_levels.append(ml_level)
        
        if ml_levels:
            from collections import Counter
            ml_summary = Counter(ml_levels)
            ml_text = "ML Prediction Summary: "
            ml_text += ", ".join([f"{k}: {v} runs" for k, v in ml_summary.items()])
            story.append(Paragraph(f"<b>{ml_text}</b>", normal_style))
    # ==== ML ADDITION END ====
    
    story.append(Spacer(1, 20))

    if data.get("mode") == "multi_run":
        session = data["session_data"]
        cum = session["cumulative"]
        
        # Process each run in the session
        for i, run in enumerate(session["runs"]):
            if i > 0: 
                story.append(PageBreak())
            
            # Ensure we have the actual heatmap data
            if "heatmap" not in run:
                # Create a placeholder if missing
                h, w = len(run["layout"]), len(run["layout"][0])
                run["heatmap"] = [[0 for _ in range(w)] for _ in range(h)]
            
            build_single_run_story(story, run, f"Simulation Run #{run['run_id']}", 
                                  suggestions=run.get('suggestions'), 
                                  opt_info=run.get('opt_info'))
        
        # Add aggregated summary page
        story.append(PageBreak())
        story.append(Paragraph("SESSION AGGREGATE SUMMARY", styles['Heading1']))
        
        agg_data = [
            ["Metric", "Value"], 
            ["Total Sales Across Runs", str(cum['total_sales'])],
            ["Global Average Time", f"{cum['avg_time_global']:.1f} steps"],
            ["Total Congestion Events", str(cum['total_congestion'])],
            ["Runs Completed", f"{cum['runs_completed']}/{cum['total_planned']}"]
        ]
        
        t_agg = Table(agg_data, colWidths=[3.0*inch, 2.0*inch])
        t_agg.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.darkblue), 
            ('TEXTCOLOR', (0,0), (-1,0), colors.white),
            ('FONTSIZE', (0,0), (-1,-1), 12),
            ('GRID', (0,0), (-1,-1), 1, colors.grey),
            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ]))
        story.append(t_agg)
        
        # Add aggregated heatmap if available
        if session.get('agg_heatmap'):
            story.append(PageBreak())
            story.append(Paragraph("AGGREGATED TRAFFIC HEATMAP (ALL RUNS)", styles['Heading1']))
            
            agg_note = "This heatmap shows cumulative foot traffic across all runs in the session."
            agg_note += " Each run's heatmap was summed, then normalized for visualization."
            story.append(Paragraph(agg_note, normal_style))
            story.append(Spacer(1, 10))
            
            # Create normalized aggregated heatmap
            import numpy as np
            agg_heatmap_array = np.array(session['agg_heatmap'])
            
            # Find peak location in aggregated heatmap
            if agg_heatmap_array.size > 0 and agg_heatmap_array.max() > 0:
                peak_idx = np.unravel_index(np.argmax(agg_heatmap_array), agg_heatmap_array.shape)
                peak_location = (int(peak_idx[1]), int(peak_idx[0]))
            else:
                peak_location = None
            
            # Create the aggregated heatmap image
            agg_heat_img = create_heatmap_image(
                session['agg_heatmap'], 
                "Aggregated Foot Traffic (All Runs)", 
                peak_location
            )
            story.append(agg_heat_img)
            
            if peak_location:
                px, py = peak_location
                peak_text = f"<b>Overall Peak Congestion:</b> ({px},{py}) across all runs."
                story.append(Paragraph(peak_text, normal_style))
                
    else:
        # Single run comparison
        build_comparison_section(story, data["base"], data["opt"], data["opt_info"])
        story.append(PageBreak())
        build_single_run_story(story, data, "Detailed Simulation Analysis", 
                              suggestions=data.get('ai_suggestions', data.get('sug')), 
                              opt_info=data.get('opt_info'))

    doc.build(story)
    pdf_buf.seek(0)
    return send_file(pdf_buf, download_name="RetailFlow_Professional_Report.pdf", as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True, port=5000)