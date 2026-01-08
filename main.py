"""
Chess AI vs AI - Simulasi Pertandingan untuk Skripsi
=====================================================
Program untuk membandingkan performa dua model AI catur
Simulasi 10 pertandingan dengan pencatatan statistik lengkap
"""

import chess
import chess.engine
import time
import json
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Optional
import statistics

@dataclass
class GameResult:
    """Menyimpan hasil satu pertandingan"""
    game_number: int
    white_player: str
    black_player: str
    result: str  # "1-0", "0-1", "1/2-1/2"
    winner: Optional[str]
    total_moves: int
    white_time_total: float
    black_time_total: float
    white_avg_time_per_move: float
    black_avg_time_per_move: float
    termination: str  # checkmate, stalemate, insufficient_material, etc.
    pgn: str

@dataclass
class MatchStatistics:
    """Statistik keseluruhan pertandingan"""
    total_games: int
    model_a_wins: int
    model_b_wins: int
    draws: int
    model_a_win_rate: float
    model_b_win_rate: float
    draw_rate: float
    avg_game_length: float
    model_a_avg_time_per_move: float
    model_b_avg_time_per_move: float
    model_a_name: str
    model_b_name: str

class ChessAIPlayer:
    """Wrapper untuk chess engine"""
    
    def __init__(self, engine_path: str, name: str, skill_level: int = 20, 
                 think_time: float = 0.5, depth: Optional[int] = None):
        """
        Initialize AI player
        
        Args:
            engine_path: Path ke executable engine (misal stockfish.exe)
            name: Nama untuk identifikasi
            skill_level: Level skill 0-20 (untuk Stockfish)
            think_time: Waktu berpikir per langkah (detik)
            depth: Kedalaman pencarian (opsional, override think_time)
        """
        self.engine_path = engine_path
        self.name = name
        self.skill_level = skill_level
        self.think_time = think_time
        self.depth = depth
        self.engine = None
        
    def start(self):
        """Start the chess engine"""
        self.engine = chess.engine.SimpleEngine.popen_uci(self.engine_path)
        # Set skill level jika engine mendukung (Stockfish)
        try:
            self.engine.configure({"Skill Level": self.skill_level})
        except:
            pass  # Engine tidak mendukung skill level
            
    def stop(self):
        """Stop the chess engine"""
        if self.engine:
            self.engine.quit()
            self.engine = None
            
    def get_move(self, board: chess.Board) -> tuple:
        """
        Dapatkan langkah terbaik dari engine
        
        Returns:
            tuple: (move, time_taken)
        """
        start_time = time.time()
        
        if self.depth:
            result = self.engine.play(board, chess.engine.Limit(depth=self.depth))
        else:
            result = self.engine.play(board, chess.engine.Limit(time=self.think_time))
            
        time_taken = time.time() - start_time
        return result.move, time_taken

class ChessMatch:
    """Mengelola pertandingan antara dua AI"""
    
    def __init__(self, model_a: ChessAIPlayer, model_b: ChessAIPlayer):
        self.model_a = model_a
        self.model_b = model_b
        self.results: List[GameResult] = []
        
    def play_game(self, game_number: int, white_is_model_a: bool = True) -> GameResult:
        """
        Mainkan satu game
        
        Args:
            game_number: Nomor game
            white_is_model_a: True jika Model A main putih
        """
        board = chess.Board()
        
        if white_is_model_a:
            white_player = self.model_a
            black_player = self.model_b
        else:
            white_player = self.model_b
            black_player = self.model_a
            
        white_times = []
        black_times = []
        moves_san = []
        
        print(f"\n{'='*50}")
        print(f"Game {game_number}: {white_player.name} (Putih) vs {black_player.name} (Hitam)")
        print(f"{'='*50}")
        
        move_count = 0
        while not board.is_game_over():
            move_count += 1
            
            if board.turn == chess.WHITE:
                move, time_taken = white_player.get_move(board)
                white_times.append(time_taken)
            else:
                move, time_taken = black_player.get_move(board)
                black_times.append(time_taken)
            
            san_move = board.san(move)
            moves_san.append(san_move)
            board.push(move)
            
            # Print progress setiap 10 langkah
            if move_count % 20 == 0:
                print(f"  Langkah ke-{move_count}...")
        
        # Tentukan hasil
        result = board.result()
        termination = self._get_termination_reason(board)
        
        if result == "1-0":
            winner = white_player.name
        elif result == "0-1":
            winner = black_player.name
        else:
            winner = None
            
        # Generate PGN
        pgn = self._generate_pgn(white_player.name, black_player.name, 
                                  result, moves_san, game_number)
        
        game_result = GameResult(
            game_number=game_number,
            white_player=white_player.name,
            black_player=black_player.name,
            result=result,
            winner=winner,
            total_moves=len(moves_san),
            white_time_total=sum(white_times),
            black_time_total=sum(black_times),
            white_avg_time_per_move=statistics.mean(white_times) if white_times else 0,
            black_avg_time_per_move=statistics.mean(black_times) if black_times else 0,
            termination=termination,
            pgn=pgn
        )
        
        print(f"\nHasil: {result} ({termination})")
        print(f"Total langkah: {len(moves_san)}")
        print(f"Pemenang: {winner if winner else 'Seri'}")
        
        return game_result
    
    def _get_termination_reason(self, board: chess.Board) -> str:
        """Dapatkan alasan game berakhir"""
        if board.is_checkmate():
            return "checkmate"
        elif board.is_stalemate():
            return "stalemate"
        elif board.is_insufficient_material():
            return "insufficient_material"
        elif board.is_fifty_moves():
            return "fifty_moves_rule"
        elif board.is_repetition():
            return "threefold_repetition"
        else:
            return "unknown"
    
    def _generate_pgn(self, white: str, black: str, result: str, 
                      moves: List[str], game_num: int) -> str:
        """Generate PGN string"""
        pgn_lines = [
            f'[Event "AI vs AI Match - Game {game_num}"]',
            f'[Date "{datetime.now().strftime("%Y.%m.%d")}"]',
            f'[White "{white}"]',
            f'[Black "{black}"]',
            f'[Result "{result}"]',
            ""
        ]
        
        # Format moves
        move_text = ""
        for i, move in enumerate(moves):
            if i % 2 == 0:
                move_text += f"{i//2 + 1}. {move} "
            else:
                move_text += f"{move} "
        move_text += result
        
        pgn_lines.append(move_text)
        return "\n".join(pgn_lines)
    
    def run_simulation(self, num_games: int = 10) -> MatchStatistics:
        """
        Jalankan simulasi pertandingan
        
        Args:
            num_games: Jumlah game yang dimainkan
        """
        print("\n" + "="*60)
        print("   SIMULASI PERTANDINGAN CATUR AI vs AI")
        print(f"   {self.model_a.name} vs {self.model_b.name}")
        print(f"   Total Games: {num_games}")
        print("="*60)
        
        # Start engines
        print("\nMemulai engines...")
        self.model_a.start()
        self.model_b.start()
        
        try:
            for game_num in range(1, num_games + 1):
                # Bergantian warna: ganjil = A putih, genap = B putih
                white_is_model_a = (game_num % 2 == 1)
                result = self.play_game(game_num, white_is_model_a)
                self.results.append(result)
                
        finally:
            # Stop engines
            print("\nMenghentikan engines...")
            self.model_a.stop()
            self.model_b.stop()
        
        # Hitung statistik
        stats = self._calculate_statistics()
        return stats
    
    def _calculate_statistics(self) -> MatchStatistics:
        """Hitung statistik keseluruhan"""
        model_a_wins = 0
        model_b_wins = 0
        draws = 0
        total_moves = []
        model_a_times = []
        model_b_times = []
        
        for result in self.results:
            total_moves.append(result.total_moves)
            
            if result.winner == self.model_a.name:
                model_a_wins += 1
            elif result.winner == self.model_b.name:
                model_b_wins += 1
            else:
                draws += 1
            
            # Kumpulkan waktu berdasarkan siapa yang main
            if result.white_player == self.model_a.name:
                model_a_times.append(result.white_avg_time_per_move)
                model_b_times.append(result.black_avg_time_per_move)
            else:
                model_a_times.append(result.black_avg_time_per_move)
                model_b_times.append(result.white_avg_time_per_move)
        
        total_games = len(self.results)
        
        return MatchStatistics(
            total_games=total_games,
            model_a_wins=model_a_wins,
            model_b_wins=model_b_wins,
            draws=draws,
            model_a_win_rate=(model_a_wins / total_games) * 100,
            model_b_win_rate=(model_b_wins / total_games) * 100,
            draw_rate=(draws / total_games) * 100,
            avg_game_length=statistics.mean(total_moves),
            model_a_avg_time_per_move=statistics.mean(model_a_times),
            model_b_avg_time_per_move=statistics.mean(model_b_times),
            model_a_name=self.model_a.name,
            model_b_name=self.model_b.name
        )
    
    def save_results(self, output_dir: str = "results"):
        """Simpan hasil ke file"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Simpan hasil detail (JSON)
        results_file = output_path / f"match_results_{timestamp}.json"
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump([asdict(r) for r in self.results], f, indent=2, ensure_ascii=False)
        
        # Simpan semua PGN
        pgn_file = output_path / f"all_games_{timestamp}.pgn"
        with open(pgn_file, 'w', encoding='utf-8') as f:
            for result in self.results:
                f.write(result.pgn + "\n\n")
        
        print(f"\nHasil disimpan ke:")
        print(f"  - {results_file}")
        print(f"  - {pgn_file}")
        
        return results_file, pgn_file

def print_final_report(stats: MatchStatistics):
    """Cetak laporan akhir"""
    print("\n" + "="*60)
    print("   LAPORAN HASIL PERTANDINGAN")
    print("="*60)
    print(f"\n{stats.model_a_name} vs {stats.model_b_name}")
    print(f"Total Games: {stats.total_games}")
    print("-"*40)
    print(f"\nHASIL:")
    print(f"  {stats.model_a_name}: {stats.model_a_wins} kemenangan ({stats.model_a_win_rate:.1f}%)")
    print(f"  {stats.model_b_name}: {stats.model_b_wins} kemenangan ({stats.model_b_win_rate:.1f}%)")
    print(f"  Seri: {stats.draws} ({stats.draw_rate:.1f}%)")
    print(f"\nSTATISTIK TAMBAHAN:")
    print(f"  Rata-rata panjang game: {stats.avg_game_length:.1f} langkah")
    print(f"  Waktu rata-rata per langkah:")
    print(f"    - {stats.model_a_name}: {stats.model_a_avg_time_per_move:.3f} detik")
    print(f"    - {stats.model_b_name}: {stats.model_b_avg_time_per_move:.3f} detik")
    print("="*60)

def main():
    """Main function"""
    # ============================================================
    # KONFIGURASI - SESUAIKAN PATH STOCKFISH ANDA
    # ============================================================
    
    # Download Stockfish dari: https://stockfishchess.org/download/
    # Setelah download, extract dan masukkan path ke stockfish.exe
    
    STOCKFISH_PATH = "stockfish/stockfish/stockfish-windows-x86-64-avx2.exe"
    
    # Konfigurasi Model A (Skill Level Tinggi)
    model_a = ChessAIPlayer(
        engine_path=STOCKFISH_PATH,
        name="Model_A_Strong",
        skill_level=20,        # Maximum skill (0-20)
        think_time=1.0,        # 1 detik per langkah
        depth=None             # Gunakan waktu, bukan depth
    )
    
    # Konfigurasi Model B (Skill Level Lebih Rendah)
    model_b = ChessAIPlayer(
        engine_path=STOCKFISH_PATH,
        name="Model_B_Medium",
        skill_level=10,        # Medium skill
        think_time=0.5,        # 0.5 detik per langkah
        depth=None
    )
    
    # Alternatif: Bandingkan berdasarkan depth
    # model_a = ChessAIPlayer(STOCKFISH_PATH, "Model_A_Depth15", depth=15)
    # model_b = ChessAIPlayer(STOCKFISH_PATH, "Model_B_Depth10", depth=10)
    
    # ============================================================
    # JALANKAN SIMULASI
    # ============================================================
    
    match = ChessMatch(model_a, model_b)
    
    # Jalankan 10 pertandingan
    stats = match.run_simulation(num_games=10)
    
    # Cetak laporan
    print_final_report(stats)
    
    # Simpan hasil
    match.save_results("results")
    
    # Simpan statistik
    stats_file = Path("results") / f"statistics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(asdict(stats), f, indent=2, ensure_ascii=False)
    print(f"  - {stats_file}")

if __name__ == "__main__":
    main()
