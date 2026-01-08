"""
Visualisasi dan Analisis Hasil Pertandingan
============================================
Script untuk membuat grafik dan analisis statistik untuk skripsi
"""

import json
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

def load_results(json_file: str) -> list:
    """Load hasil pertandingan dari JSON"""
    with open(json_file, 'r', encoding='utf-8') as f:
        return json.load(f)

def load_statistics(stats_file: str) -> dict:
    """Load statistik dari JSON"""
    with open(stats_file, 'r', encoding='utf-8') as f:
        return json.load(f)

def create_win_rate_chart(stats: dict, output_dir: str = "charts"):
    """Buat pie chart win rate"""
    Path(output_dir).mkdir(exist_ok=True)
    
    labels = [stats['model_a_name'], stats['model_b_name'], 'Draw']
    sizes = [stats['model_a_wins'], stats['model_b_wins'], stats['draws']]
    colors = ['#2E86AB', '#E94F37', '#A3A380']
    explode = (0.05, 0.05, 0)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.pie(sizes, explode=explode, labels=labels, colors=colors, autopct='%1.1f%%',
           shadow=True, startangle=90, textprops={'fontsize': 12})
    ax.axis('equal')
    
    plt.title(f'Hasil Pertandingan: {stats["model_a_name"]} vs {stats["model_b_name"]}\n'
              f'Total {stats["total_games"]} Games', fontsize=14, fontweight='bold')
    
    output_file = Path(output_dir) / 'win_rate_pie_chart.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Pie chart disimpan: {output_file}")
    return output_file

def create_bar_chart_comparison(stats: dict, output_dir: str = "charts"):
    """Buat bar chart perbandingan"""
    Path(output_dir).mkdir(exist_ok=True)
    
    categories = ['Menang', 'Kalah', 'Seri']
    model_a_values = [stats['model_a_wins'], stats['model_b_wins'], stats['draws']]
    model_b_values = [stats['model_b_wins'], stats['model_a_wins'], stats['draws']]
    
    x = np.arange(len(categories))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, model_a_values, width, label=stats['model_a_name'], color='#2E86AB')
    bars2 = ax.bar(x + width/2, model_b_values, width, label=stats['model_b_name'], color='#E94F37')
    
    ax.set_ylabel('Jumlah Game', fontsize=12)
    ax.set_title('Perbandingan Hasil Pertandingan', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=11)
    ax.legend(fontsize=11)
    ax.set_ylim(0, max(model_a_values + model_b_values) + 1)
    
    # Tambahkan label nilai di atas bar
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{int(height)}',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, 3),
                   textcoords="offset points",
                   ha='center', va='bottom', fontsize=11)
    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f'{int(height)}',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, 3),
                   textcoords="offset points",
                   ha='center', va='bottom', fontsize=11)
    
    output_file = Path(output_dir) / 'comparison_bar_chart.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Bar chart disimpan: {output_file}")
    return output_file

def create_game_length_chart(results: list, output_dir: str = "charts"):
    """Buat chart panjang game"""
    Path(output_dir).mkdir(exist_ok=True)
    
    game_numbers = [r['game_number'] for r in results]
    total_moves = [r['total_moves'] for r in results]
    colors = ['#2E86AB' if r['result'] == '1-0' else '#E94F37' if r['result'] == '0-1' else '#A3A380' 
              for r in results]
    
    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(game_numbers, total_moves, color=colors)
    
    ax.set_xlabel('Nomor Game', fontsize=12)
    ax.set_ylabel('Jumlah Langkah', fontsize=12)
    ax.set_title('Panjang Setiap Game (Jumlah Langkah)', fontsize=14, fontweight='bold')
    ax.set_xticks(game_numbers)
    
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#2E86AB', label='Putih Menang (1-0)'),
        Patch(facecolor='#E94F37', label='Hitam Menang (0-1)'),
        Patch(facecolor='#A3A380', label='Seri (1/2-1/2)')
    ]
    ax.legend(handles=legend_elements, loc='upper right')
    
    # Tambahkan rata-rata
    avg_moves = np.mean(total_moves)
    ax.axhline(y=avg_moves, color='black', linestyle='--', linewidth=2, label=f'Rata-rata: {avg_moves:.1f}')
    ax.text(len(game_numbers) + 0.5, avg_moves, f'Avg: {avg_moves:.1f}', fontsize=10, va='center')
    
    output_file = Path(output_dir) / 'game_length_chart.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Game length chart disimpan: {output_file}")
    return output_file

def create_time_analysis_chart(results: list, output_dir: str = "charts"):
    """Buat chart analisis waktu"""
    Path(output_dir).mkdir(exist_ok=True)
    
    game_numbers = [r['game_number'] for r in results]
    white_times = [r['white_avg_time_per_move'] for r in results]
    black_times = [r['black_avg_time_per_move'] for r in results]
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(game_numbers))
    width = 0.35
    
    ax.bar(x - width/2, white_times, width, label='Putih', color='#F5F5F5', edgecolor='black')
    ax.bar(x + width/2, black_times, width, label='Hitam', color='#333333')
    
    ax.set_xlabel('Nomor Game', fontsize=12)
    ax.set_ylabel('Waktu Rata-rata per Langkah (detik)', fontsize=12)
    ax.set_title('Perbandingan Waktu Berpikir per Game', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(game_numbers)
    ax.legend()
    
    output_file = Path(output_dir) / 'time_analysis_chart.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Time analysis chart disimpan: {output_file}")
    return output_file

def create_termination_chart(results: list, output_dir: str = "charts"):
    """Buat chart penyebab game berakhir"""
    Path(output_dir).mkdir(exist_ok=True)
    
    terminations = [r['termination'] for r in results]
    termination_counts = {}
    for t in terminations:
        termination_counts[t] = termination_counts.get(t, 0) + 1
    
    labels = list(termination_counts.keys())
    values = list(termination_counts.values())
    
    # Translate labels
    label_translation = {
        'checkmate': 'Skakmat',
        'stalemate': 'Stalemate',
        'insufficient_material': 'Material Tidak Cukup',
        'fifty_moves_rule': 'Aturan 50 Langkah',
        'threefold_repetition': 'Pengulangan 3x'
    }
    labels = [label_translation.get(l, l) for l in labels]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))
    bars = ax.barh(labels, values, color=colors)
    
    ax.set_xlabel('Jumlah Game', fontsize=12)
    ax.set_title('Penyebab Game Berakhir', fontsize=14, fontweight='bold')
    
    # Tambahkan nilai
    for bar, value in zip(bars, values):
        ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
                str(value), va='center', fontsize=11)
    
    output_file = Path(output_dir) / 'termination_chart.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Termination chart disimpan: {output_file}")
    return output_file

def generate_latex_table(stats: dict, results: list) -> str:
    """Generate tabel LaTeX untuk skripsi"""
    latex = r"""
\begin{table}[h]
\centering
\caption{Hasil Simulasi Pertandingan Catur AI vs AI}
\label{tab:hasil_pertandingan}
\begin{tabular}{|l|c|c|}
\hline
\textbf{Metrik} & \textbf{""" + stats['model_a_name'] + r"""} & \textbf{""" + stats['model_b_name'] + r"""} \\
\hline
Jumlah Kemenangan & """ + str(stats['model_a_wins']) + r""" & """ + str(stats['model_b_wins']) + r""" \\
Win Rate (\%) & """ + f"{stats['model_a_win_rate']:.1f}" + r""" & """ + f"{stats['model_b_win_rate']:.1f}" + r""" \\
Avg. Waktu per Langkah (s) & """ + f"{stats['model_a_avg_time_per_move']:.3f}" + r""" & """ + f"{stats['model_b_avg_time_per_move']:.3f}" + r""" \\
\hline
\multicolumn{3}{|l|}{Total Games: """ + str(stats['total_games']) + r"""} \\
\multicolumn{3}{|l|}{Jumlah Seri: """ + str(stats['draws']) + r""" (""" + f"{stats['draw_rate']:.1f}" + r"""\%)} \\
\multicolumn{3}{|l|}{Rata-rata Panjang Game: """ + f"{stats['avg_game_length']:.1f}" + r""" langkah} \\
\hline
\end{tabular}
\end{table}
"""
    return latex

def create_full_report(results_file: str, stats_file: str, output_dir: str = "charts"):
    """Buat semua chart dan laporan"""
    results = load_results(results_file)
    stats = load_statistics(stats_file)
    
    print("\n" + "="*50)
    print("   MEMBUAT VISUALISASI DAN LAPORAN")
    print("="*50 + "\n")
    
    # Buat semua chart
    create_win_rate_chart(stats, output_dir)
    create_bar_chart_comparison(stats, output_dir)
    create_game_length_chart(results, output_dir)
    create_time_analysis_chart(results, output_dir)
    create_termination_chart(results, output_dir)
    
    # Generate LaTeX table
    latex_table = generate_latex_table(stats, results)
    latex_file = Path(output_dir) / 'latex_table.tex'
    with open(latex_file, 'w', encoding='utf-8') as f:
        f.write(latex_table)
    print(f"LaTeX table disimpan: {latex_file}")
    
    # Buat summary CSV
    df = pd.DataFrame(results)
    csv_file = Path(output_dir) / 'results_summary.csv'
    df.to_csv(csv_file, index=False)
    print(f"CSV summary disimpan: {csv_file}")
    
    print("\n✅ Semua visualisasi berhasil dibuat!")

if __name__ == "__main__":
    # Contoh penggunaan - sesuaikan nama file
    import glob
    
    results_dir = Path("results")
    
    # Cari file terbaru
    results_files = list(results_dir.glob("match_results_*.json"))
    stats_files = list(results_dir.glob("statistics_*.json"))
    
    if results_files and stats_files:
        latest_results = max(results_files, key=lambda x: x.stat().st_mtime)
        latest_stats = max(stats_files, key=lambda x: x.stat().st_mtime)
        
        print(f"Menggunakan file:")
        print(f"  Results: {latest_results}")
        print(f"  Stats: {latest_stats}")
        
        create_full_report(str(latest_results), str(latest_stats))
    else:
        print("File hasil tidak ditemukan. Jalankan main.py terlebih dahulu.")
