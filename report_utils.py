import io
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as PDFImage, PageBreak

# --- FIXED HEATMAP GENERATOR WITH PROPER NORMALIZATION ---
def create_heatmap_image(heatmap_data, title, peak_location=None):
    """Create heatmap image with proper normalization - FIXED VERSION"""
    plt.figure(figsize=(5, 4))
    
    # Convert to numpy array
    heat_data = np.array(heatmap_data, dtype=float)
    
    # Check if we have valid data
    if heat_data.size == 0 or heat_data.max() == 0:
        # Create empty heatmap with note
        h, w = heat_data.shape if heat_data.size > 0 else (10, 10)
        empty_data = np.zeros((h, w))
        im = plt.imshow(empty_data, cmap='inferno', vmin=0, vmax=1)
        plt.title(f"{title} (No Traffic)", fontsize=12, pad=10)
    else:
        # Normalize the data for visualization (0 to 1)
        max_val = heat_data.max()
        if max_val > 0:
            normalized_data = heat_data / max_val
        else:
            normalized_data = heat_data
        
        # Plot with fixed vmin/vmax for consistent coloring
        im = plt.imshow(normalized_data, cmap='inferno', vmin=0, vmax=1, interpolation='nearest')
        plt.title(title, fontsize=12, pad=10)
        
        # Add colorbar with percentage scale
        cbar = plt.colorbar(im, fraction=0.046, pad=0.04)
        cbar.set_label('Relative Traffic (0 = none, 1 = peak)', fontsize=9)
    
    # Add grid lines and coordinate labels
    h, w = heat_data.shape
    plt.xticks(np.arange(-0.5, w, 1), [])
    plt.yticks(np.arange(-0.5, h, 1), [])
    plt.grid(color='white', linestyle='-', linewidth=0.5, alpha=0.3)
    
    # Add coordinate labels on axes if grid is reasonable size
    if w <= 20:
        plt.xticks(range(w), range(w), fontsize=8)
        plt.xlabel('X Coordinate', fontsize=9)
    if h <= 20:
        plt.yticks(range(h), range(h), fontsize=8)
        plt.ylabel('Y Coordinate', fontsize=9)
    
    # Mark peak congestion location if provided
    if peak_location and heat_data.size > 0 and heat_data.max() > 0:
        px, py = peak_location
        if 0 <= px < w and 0 <= py < h:
            # Draw a circle at peak location
            plt.scatter(px, py, s=100, facecolors='none', edgecolors='cyan', linewidths=2, marker='o')
            # Add text annotation
            plt.text(px, py, f'Peak\n({px},{py})', 
                    ha='center', va='center', 
                    fontsize=8, color='cyan', weight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='black', alpha=0.7))
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=150)
    plt.close()
    buf.seek(0)
    return PDFImage(buf, width=3.3*inch, height=2.5*inch)

def create_layout_image(grid, title):
    """Create layout image with coordinate overlays"""
    color_list = [
        '#f1f5f9', '#64748b', '#22c55e', '#ef4444', '#f59e0b', 
        '#3b82f6', '#06b6d4', '#15803d', '#ec4899', '#a855f7' 
    ]
    cmap = ListedColormap(color_list)
    bounds = list(range(11))
    norm = BoundaryNorm(bounds, cmap.N)

    plt.figure(figsize=(5, 4))
    plt.imshow(grid, cmap=cmap, norm=norm)
    h, w = len(grid), len(grid[0])
    
    # Add grid lines
    plt.xticks(np.arange(-.5, w, 1), [])
    plt.yticks(np.arange(-.5, h, 1), [])
    plt.grid(color='white', linestyle='-', linewidth=0.5)
    
    # Add coordinate labels
    plt.xticks(range(w), range(w), fontsize=8)
    plt.yticks(range(h), range(h), fontsize=8)
    plt.xlabel('X Coordinate (0 → right)', fontsize=9)
    plt.ylabel('Y Coordinate (0 → down)', fontsize=9)
    
    plt.title(title, fontsize=12, pad=10)
    
    # Add coordinate text annotations for special cells
    for y in range(h):
        for x in range(w):
            val = grid[y][x]
            if val in [2, 3, 4]:  # Entry, Exit, Cashier
                label = {2: 'IN', 3: 'OUT', 4: 'CASH'}[val]
                plt.text(x, y, f'{label}\n({x},{y})', 
                        ha='center', va='center', 
                        fontsize=7, color='black',
                        bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.7))
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=150)
    plt.close()
    buf.seek(0)
    return PDFImage(buf, width=3.3*inch, height=2.5*inch)

def build_comparison_section(story, base_data, opt_data, info):
    styles = getSampleStyleSheet()
    h2_style = ParagraphStyle('H2', parent=styles['Heading2'], fontSize=14, textColor=colors.darkblue, spaceBefore=15, spaceAfter=10)
    normal_style = styles['Normal']
    
    story.append(Paragraph("1. Layout Optimization: Before vs After", h2_style))
    
    if info.get('valid_shelf', False):
        loc_x, loc_y = info['loc']
        target_x, target_y = info['target']
        story.append(Paragraph(f"<b>Optimization Goal:</b> Address congestion at zone ({loc_x},{loc_y}). Remove shelf at ({target_x},{target_y}).", normal_style))
    else:
        loc_x, loc_y = info['loc']
        story.append(Paragraph(f"<b>Optimization Goal:</b> Address congestion at zone ({loc_x},{loc_y}). {info['action']}.", normal_style))
    
    story.append(Spacer(1, 10))

    img_before = create_layout_image(base_data['layout'], "Original Layout")
    img_after = create_layout_image(opt_data['layout'], "Optimized Layout")
    
    t_layout = Table([[img_before, img_after]], colWidths=[3.6 * inch, 3.6 * inch])
    t_layout.setStyle(TableStyle([('ALIGN', (0,0), (-1,-1), 'CENTER'), ('LEFTPADDING', (0,0), (-1,-1), 0), ('RIGHTPADDING', (0,0), (-1,-1), 0)]))
    story.append(t_layout)
    story.append(Spacer(1, 15))

    story.append(Paragraph("2. Traffic Heatmap Comparison", h2_style))
    story.append(Paragraph("<b>Note:</b> Heatmaps normalized per run for visual clarity (0 = no traffic, 1 = peak traffic).", normal_style))
    story.append(Spacer(1, 5))
    
    # Get peak congestion locations
    base_peak = base_data['metrics'].get('peak_congestion', None)
    opt_peak = opt_data['metrics'].get('peak_congestion', None)
    
    heat_before = create_heatmap_image(base_data['heatmap'], "Original Foot Traffic", base_peak)
    heat_after = create_heatmap_image(opt_data['heatmap'], "Optimized Foot Traffic", opt_peak)
    
    t_heat = Table([[heat_before, heat_after]], colWidths=[3.6 * inch, 3.6 * inch])
    t_heat.setStyle(TableStyle([('ALIGN', (0,0), (-1,-1), 'CENTER'), ('LEFTPADDING', (0,0), (-1,-1), 0), ('RIGHTPADDING', (0,0), (-1,-1), 0)]))
    story.append(t_heat)
    story.append(Spacer(1, 15))

    story.append(Paragraph("3. Optimization Impact Metrics", h2_style))
    m_base = base_data['metrics']
    m_opt = opt_data['metrics']
    
    time_diff = m_opt['avg_time'] - m_base['avg_time']
    cong_diff = m_opt['total_congestion'] - m_base['total_congestion']

    comparison_table = [
        ["Metric", "Baseline (Before)", "Optimized (After)", "Improvement"],
        ["Avg Time in Store", f"{m_base['avg_time']:.1f} steps", f"{m_opt['avg_time']:.1f} steps", f"{abs(time_diff):.1f} saved" if time_diff < 0 else "N/A"],
        ["Congestion Events", str(m_base['total_congestion']), str(m_opt['total_congestion']), f"{abs(cong_diff)} fewer" if cong_diff < 0 else "N/A"],
        ["Avg Queue Wait", f"{m_base['avg_queue']:.1f} steps", f"{m_opt['avg_queue']:.1f} steps", "-"],
        ["Total Sales Volume", str(m_base['total_sales']), str(m_opt['total_sales']), "-"]
    ]

    t = Table(comparison_table, colWidths=[1.8*inch, 1.5*inch, 1.5*inch, 1.5*inch])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.darkcyan),
        ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
        ('GRID', (0,0), (-1,-1), 0.5, colors.grey),
        ('FONTSIZE', (0,0), (-1,-1), 10),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('TOPPADDING', (0,0), (-1,-1), 6),
    ]))
    story.append(t)
    story.append(Spacer(1, 20))

def build_single_run_story(story, run_data, run_title, suggestions=None, opt_info=None):
    from collections import Counter
    
    styles = getSampleStyleSheet()
    h2_style = ParagraphStyle('H2', parent=styles['Heading2'], fontSize=15, spaceBefore=15, spaceAfter=8, textColor=colors.darkblue)
    normal_style = styles['Normal']
    
    if 'base' in run_data:
        grid = run_data['base']['layout']
        p_stats = run_data['base']['metrics']['product_stats']
        heatmap = run_data['base']['heatmap']
        bm = run_data['base']['metrics']
        agents_source = run_data['base']['agents']
    else:
        grid = run_data['layout']
        p_stats = run_data['metrics']['product_stats']
        heatmap = run_data['heatmap']
        bm = run_data['metrics']
        agents_source = run_data['agents']

    story.append(Paragraph(run_title, h2_style))
    
    # Helper function for find_cells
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
    
    # Coordinate System Explanation
    h, w = len(grid), len(grid[0])
    story.append(Paragraph(f"<b>Grid Configuration:</b> {w} columns × {h} rows (zero‑based coordinates)", normal_style))
    story.append(Paragraph("<b>Coordinate System:</b> (0,0) is top‑left; x increases to the right, y increases downward.", normal_style))
    
    # Key Points Coordinates
    entries = find_cells(grid, 2)
    exits = find_cells(grid, 3)
    cash_points = find_cells(grid, 4)
    
    if entries:
        entry_str = ", ".join([f"({x},{y})" for (x,y) in entries])
        story.append(Paragraph(f"<b>Entry Points:</b> {entry_str}", normal_style))
    if exits:
        exit_str = ", ".join([f"({x},{y})" for (x,y) in exits])
        story.append(Paragraph(f"<b>Exit Points:</b> {exit_str}", normal_style))
    if cash_points:
        cash_str = ", ".join([f"({x},{y})" for (x,y) in cash_points])
        story.append(Paragraph(f"<b>Cashier Points:</b> {cash_str}", normal_style))
    
    story.append(Spacer(1, 10))
    story.append(create_layout_image(grid, "Store Layout & Products"))
    story.append(Spacer(1, 15))

    story.append(Paragraph("Product Sales Analysis", h2_style))
    sales_data = [["Rank", "Product Category", "Units Sold", "Share (%)"]]
    for i, p in enumerate(p_stats):
        sales_data.append([str(i+1), p['name'], str(p['count']), f"{p['pct']:.1f}%"])
        
    t_sales = Table(sales_data, colWidths=[0.6*inch, 2.5*inch, 1.2*inch, 1.2*inch])
    t_sales.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.darkcyan),
        ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('GRID', (0,0), (-1,-1), 1, colors.grey),
        ('FONTSIZE', (0,0), (-1,-1), 10),
    ]))
    story.append(t_sales)
    story.append(Spacer(1, 10))
    
    if p_stats:
        story.append(Paragraph(f"<b>Insight:</b> The highest selling category is {p_stats[0]['name']}.", normal_style))

    story.append(Paragraph("Simulation Traffic Analysis", h2_style))
    
    # Add heatmap normalization note
    heatmap_array = np.array(heatmap)
    max_traffic = heatmap_array.max()
    if max_traffic > 0:
        story.append(Paragraph(f"<b>Heatmap Note:</b> Colors normalized to peak traffic ({max_traffic} steps). Darker colors = higher congestion.", normal_style))
        story.append(Paragraph("<b>Visual Scale:</b> 0.0 (no traffic) → 1.0 (peak traffic at highlighted location).", normal_style))
    else:
        story.append(Paragraph("<b>Heatmap Note:</b> No significant foot traffic recorded in this simulation.", normal_style))
    
    story.append(Spacer(1, 5))
    
    # Create heatmap with peak congestion marked
    peak_location = bm.get('peak_congestion')
    story.append(create_heatmap_image(heatmap, "Traffic Heatmap", peak_location))
    story.append(Spacer(1, 12))

    # Peak Congestion Coordinate
    if peak_location:
        pc_x, pc_y = peak_location
        story.append(Paragraph(f"<b>Peak Congestion Location:</b> ({pc_x},{pc_y})", normal_style))
        story.append(Spacer(1, 5))

    met_data = [
        ["Metric", "Value", "Notes"],
        ["Total Items Sold", str(bm['total_sales']), "Total volume of sales"],
        ["Avg Time in Store", f"{bm['avg_time']:.1f} steps", "Lower is generally better"],
        ["Avg Queue Time", f"{bm['avg_queue']:.1f} steps", "Time spent waiting for cashier"],
        ["Congestion Events", str(bm['total_congestion']), "Occurrences of path blocking"],
    ]
    t_met = Table(met_data, colWidths=[1.8*inch, 1.2*inch, 2.5*inch])
    t_met.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.lightblue),
        ('GRID', (0,0), (-1,-1), 0.5, colors.grey),
        ('FONTSIZE', (0,0), (-1,-1), 10),
        ('ALIGN', (0,0), (1,-1), 'CENTER'),
    ]))
    story.append(t_met)
    
    story.append(Paragraph("5. Layout Optimization", h2_style))
    local_opt = opt_info if opt_info else (run_data.get('opt_info'))
    if local_opt:
        loc_x, loc_y = local_opt['loc']
        if local_opt.get('valid_shelf', False) and local_opt.get('target'):
            target_x, target_y = local_opt['target']
            story.append(Paragraph(f"• Identified High Congestion at Zone ({loc_x},{loc_y}).", normal_style))
            story.append(Paragraph(f"• Suggestion: {local_opt['action']} at ({target_x},{target_y}) to improve flow.", normal_style))
        else:
            story.append(Paragraph(f"• Identified High Congestion at Zone ({loc_x},{loc_y}).", normal_style))
            story.append(Paragraph(f"• Suggestion: {local_opt['action']}. No removable shelf found nearby.", normal_style))
    else:
        story.append(Paragraph("• No critical congestion zones requiring layout changes identified.", normal_style))

    story.append(Paragraph("6. Recommendations", h2_style))
    final_suggestions = []
    if suggestions:
        if len(suggestions) > 0 and isinstance(suggestions[0], dict):
            final_suggestions = [s['text'] for s in suggestions]
        else:
            final_suggestions = suggestions
    elif 'sug' in run_data:
        final_suggestions = run_data['sug']
    
    if not final_suggestions:
        story.append(Paragraph("• Monitor traffic during peak hours.", normal_style))
    else:
        for s in final_suggestions:
            story.append(Paragraph(f"• {s}", normal_style))

    story.append(Spacer(1, 15))
    story.append(Paragraph("7. Appendix: Shopper Data Log", h2_style))
    
    agent_data = [["ID", "Type", "Time", "Items Purchased", "Predicted Next"]]
    
    for a in agents_source:  # Show all shoppers, no limit
        items_str = ", ".join(a['items_bought'])
        if not items_str: items_str = "(Browsing Only)"
        pred = a.get('prediction', 'N/A')
        agent_data.append([str(a['id']), a['type'], f"{a['total_time']}s", items_str, pred])
    
    # Create table with all data
    t_agent = Table(agent_data, colWidths=[0.5*inch, 0.8*inch, 0.7*inch, 3.0*inch, 1.5*inch])
    t_agent.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.lightgrey),
        ('GRID', (0,0), (-1,-1), 0.25, colors.black),
        ('FONTSIZE', (0,0), (-1,-1), 8),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
    ]))
    story.append(t_agent)