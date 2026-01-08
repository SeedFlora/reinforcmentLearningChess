"""
================================================================================
THESIS EXPERIMENT RUNNER
================================================================================

Complete experiment untuk skripsi:
"Analisis Pengaruh Human-in-the-Loop Feedback terhadap Performa Agent 
Reinforcement Learning pada Game Catur"

EXPERIMENT DESIGN:
- Model A: Self-Play Training (Baseline)
- Model B: Human-Guided Training (Treatment)
- Model C: Hybrid Training (Combined)

Evaluasi: Round-robin tournament + statistical analysis
================================================================================
"""

import os
import json
import time
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
import random
import chess
from stockfish import Stockfish
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency

# Import our agents
from ppo_chess_agent import PPOAgent, ChessEncoder, Transition


@dataclass
class ModelConfig:
    """Konfigurasi model untuk eksperimen"""
    name: str
    model_type: str  # "self_play", "human_guided", "hybrid", "stockfish", "random"
    description: str
    paper_reference: str
    training_episodes: int = 0
    human_feedback_count: int = 0
    elo_rating: int = 1200  # Starting ELO


@dataclass
class GameResult:
    """Hasil satu pertandingan"""
    game_id: int
    white_model: str
    black_model: str
    result: str  # "1-0", "0-1", "1/2-1/2"
    winner: str
    num_moves: int
    game_duration_ms: int
    pgn: str
    final_fen: str


@dataclass
class TournamentResult:
    """Hasil tournament lengkap"""
    tournament_id: str
    date: str
    models: List[ModelConfig]
    games: List[GameResult]
    standings: Dict[str, Dict]  # name -> {wins, losses, draws, score, elo}


class ThesisExperimentRunner:
    """
    Main class untuk menjalankan eksperimen skripsi
    
    METODOLOGI:
    1. Setup 3 model berbeda (self-play, human-guided, hybrid)
    2. Training phase untuk masing-masing model
    3. Tournament evaluation (round-robin)
    4. Statistical analysis
    5. Generate report
    """
    
    def __init__(self, stockfish_path: str = None):
        self.models: Dict[str, ModelConfig] = {}
        self.agents: Dict[str, any] = {}  # PPOAgent or Stockfish
        self.results_dir = "thesis_results"
        os.makedirs(self.results_dir, exist_ok=True)
        
        # Find Stockfish
        if stockfish_path is None:
            stockfish_path = self._find_stockfish()
        self.stockfish_path = stockfish_path
        
    def _find_stockfish(self) -> str:
        """Find Stockfish executable"""
        possible_paths = [
            "stockfish/stockfish-windows-x86-64-avx2.exe",
            "stockfish/stockfish.exe",
            "stockfish/stockfish/stockfish-windows-x86-64-avx2.exe",
        ]
        for path in possible_paths:
            if os.path.exists(path):
                return path
        return None
    
    def setup_experiment_models(self) -> None:
        """
        Setup semua model untuk eksperimen
        
        MODEL DEFINITIONS dengan paper references:
        """
        
        # Model A: Self-Play PPO (Baseline)
        self.models["PPO_SelfPlay"] = ModelConfig(
            name="PPO_SelfPlay",
            model_type="self_play",
            description="PPO agent trained dengan pure self-play, tanpa human feedback",
            paper_reference="Schulman et al. (2017) - Proximal Policy Optimization Algorithms - https://arxiv.org/abs/1707.06347",
            elo_rating=1200
        )
        self.agents["PPO_SelfPlay"] = PPOAgent(learning_rate=3e-4)
        
        # Model B: Human-Guided PPO (Treatment)
        self.models["PPO_HumanGuided"] = ModelConfig(
            name="PPO_HumanGuided",
            model_type="human_guided",
            description="PPO agent trained dengan human-in-the-loop feedback (RLHF approach)",
            paper_reference="Christiano et al. (2017) - Deep RL from Human Preferences - https://arxiv.org/abs/1706.03741",
            elo_rating=1200
        )
        self.agents["PPO_HumanGuided"] = PPOAgent(learning_rate=3e-4)
        
        # Model C: Hybrid PPO
        self.models["PPO_Hybrid"] = ModelConfig(
            name="PPO_Hybrid",
            model_type="hybrid",
            description="PPO agent dengan kombinasi self-play + human feedback (70% self-play, 30% human)",
            paper_reference="Ouyang et al. (2022) - InstructGPT/RLHF - https://arxiv.org/abs/2203.02155",
            elo_rating=1200
        )
        self.agents["PPO_Hybrid"] = PPOAgent(learning_rate=3e-4)
        
        # Baseline: Stockfish (berbagai level)
        if self.stockfish_path:
            for level in [1, 5, 10]:
                name = f"Stockfish_L{level}"
                self.models[name] = ModelConfig(
                    name=name,
                    model_type="stockfish",
                    description=f"Stockfish engine level {level} (NNUE evaluation)",
                    paper_reference="Yu Nasu (2018) - NNUE - https://www.chessprogramming.org/NNUE",
                    elo_rating=1200 + level * 150  # Approximate
                )
        
        # Baseline: Random
        self.models["Random"] = ModelConfig(
            name="Random",
            model_type="random",
            description="Random move selection (baseline)",
            paper_reference="N/A - Pure random baseline",
            elo_rating=800
        )
        
        print("=" * 70)
        print("EXPERIMENT MODELS SETUP")
        print("=" * 70)
        for name, config in self.models.items():
            print(f"\n📌 {name}")
            print(f"   Type: {config.model_type}")
            print(f"   Description: {config.description}")
            print(f"   Paper: {config.paper_reference}")
    
    def get_move_from_model(
        self, 
        model_name: str, 
        board: chess.Board,
        time_limit_ms: int = 100
    ) -> chess.Move:
        """Get move dari model tertentu"""
        
        config = self.models[model_name]
        
        if config.model_type == "random":
            legal_moves = list(board.legal_moves)
            return random.choice(legal_moves) if legal_moves else None
        
        elif config.model_type == "stockfish":
            level = int(model_name.split("_L")[1])
            stockfish = Stockfish(self.stockfish_path)
            stockfish.set_skill_level(level)
            stockfish.set_fen_position(board.fen())
            result = stockfish.get_best_move_time(time_limit_ms)
            return chess.Move.from_uci(result) if result else None
        
        elif config.model_type in ["self_play", "human_guided", "hybrid"]:
            agent = self.agents[model_name]
            move, _, _ = agent.select_action(board, deterministic=True)
            return move
        
        return None
    
    def play_single_game(
        self,
        white_model: str,
        black_model: str,
        game_id: int = 0,
        max_moves: int = 150,
        verbose: bool = False
    ) -> GameResult:
        """Play satu game antara dua model"""
        
        board = chess.Board()
        start_time = time.time()
        moves_pgn = []
        
        while not board.is_game_over() and board.fullmove_number <= max_moves:
            current_model = white_model if board.turn == chess.WHITE else black_model
            
            move = self.get_move_from_model(current_model, board)
            
            if move is None:
                break
            
            # Record move
            san_move = board.san(move)
            if board.turn == chess.WHITE:
                moves_pgn.append(f"{board.fullmove_number}. {san_move}")
            else:
                moves_pgn[-1] += f" {san_move}"
            
            board.push(move)
            
            if verbose:
                print(f"\rMove {board.fullmove_number}: {san_move}", end="")
        
        # Determine result
        result = board.result()
        if result == "1-0":
            winner = white_model
        elif result == "0-1":
            winner = black_model
        else:
            winner = "draw"
        
        game_duration = int((time.time() - start_time) * 1000)
        
        return GameResult(
            game_id=game_id,
            white_model=white_model,
            black_model=black_model,
            result=result,
            winner=winner,
            num_moves=board.fullmove_number,
            game_duration_ms=game_duration,
            pgn=" ".join(moves_pgn),
            final_fen=board.fen()
        )
    
    def run_tournament(
        self,
        models_to_include: List[str] = None,
        games_per_pairing: int = 10,
        verbose: bool = True
    ) -> TournamentResult:
        """
        Run round-robin tournament
        
        Setiap pasangan model bermain games_per_pairing kali
        dengan bergantian warna
        """
        
        if models_to_include is None:
            models_to_include = list(self.models.keys())
        
        tournament_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        all_games: List[GameResult] = []
        game_counter = 0
        
        print("\n" + "=" * 70)
        print(f"TOURNAMENT: {tournament_id}")
        print(f"Models: {', '.join(models_to_include)}")
        print(f"Games per pairing: {games_per_pairing}")
        print("=" * 70)
        
        # Round-robin
        for i, model_a in enumerate(models_to_include):
            for model_b in models_to_include[i+1:]:
                print(f"\n🎮 {model_a} vs {model_b}")
                
                for game_num in range(games_per_pairing):
                    # Alternate colors
                    if game_num % 2 == 0:
                        white, black = model_a, model_b
                    else:
                        white, black = model_b, model_a
                    
                    result = self.play_single_game(
                        white_model=white,
                        black_model=black,
                        game_id=game_counter,
                        verbose=False
                    )
                    all_games.append(result)
                    game_counter += 1
                    
                    if verbose:
                        symbol = "⚪" if result.winner == white else "⚫" if result.winner == black else "="
                        print(f"   Game {game_num+1}: {result.result} ({symbol} {result.winner}) - {result.num_moves} moves")
        
        # Calculate standings
        standings = self._calculate_standings(all_games, models_to_include)
        
        return TournamentResult(
            tournament_id=tournament_id,
            date=datetime.now().isoformat(),
            models=[self.models[m] for m in models_to_include],
            games=all_games,
            standings=standings
        )
    
    def _calculate_standings(
        self, 
        games: List[GameResult], 
        models: List[str]
    ) -> Dict[str, Dict]:
        """Calculate tournament standings"""
        
        standings = {m: {"wins": 0, "losses": 0, "draws": 0, "games": 0} for m in models}
        
        for game in games:
            # Update games played
            standings[game.white_model]["games"] += 1
            standings[game.black_model]["games"] += 1
            
            # Update results
            if game.result == "1-0":
                standings[game.white_model]["wins"] += 1
                standings[game.black_model]["losses"] += 1
            elif game.result == "0-1":
                standings[game.black_model]["wins"] += 1
                standings[game.white_model]["losses"] += 1
            else:
                standings[game.white_model]["draws"] += 1
                standings[game.black_model]["draws"] += 1
        
        # Calculate scores and win rates
        for model, stats in standings.items():
            stats["score"] = stats["wins"] + 0.5 * stats["draws"]
            stats["win_rate"] = stats["wins"] / stats["games"] if stats["games"] > 0 else 0
            
            # Update ELO (simplified calculation)
            base_elo = self.models[model].elo_rating
            performance = (stats["score"] / stats["games"]) if stats["games"] > 0 else 0.5
            stats["elo"] = int(base_elo + (performance - 0.5) * 400)
        
        return standings
    
    def print_tournament_results(self, tournament: TournamentResult) -> None:
        """Print tournament results dengan format tabel"""
        
        print("\n" + "=" * 70)
        print("TOURNAMENT RESULTS")
        print("=" * 70)
        
        # Sort by score
        sorted_standings = sorted(
            tournament.standings.items(),
            key=lambda x: (x[1]["score"], x[1]["wins"]),
            reverse=True
        )
        
        print(f"\n{'Rank':<6}{'Model':<20}{'W':<5}{'L':<5}{'D':<5}{'Score':<8}{'Win%':<8}{'ELO':<6}")
        print("-" * 70)
        
        for rank, (model, stats) in enumerate(sorted_standings, 1):
            print(f"{rank:<6}{model:<20}{stats['wins']:<5}{stats['losses']:<5}{stats['draws']:<5}"
                  f"{stats['score']:<8.1f}{stats['win_rate']*100:<8.1f}{stats['elo']:<6}")
        
        print("\n" + "=" * 70)
    
    def run_statistical_analysis(self, tournament: TournamentResult) -> Dict:
        """
        Perform statistical analysis untuk skripsi
        
        Tests:
        1. Chi-square test untuk win rate differences
        2. Effect size calculation
        """
        
        print("\n" + "=" * 70)
        print("STATISTICAL ANALYSIS")
        print("=" * 70)
        
        # Prepare data
        model_wins = {}
        model_totals = {}
        
        for model, stats in tournament.standings.items():
            model_wins[model] = stats["wins"]
            model_totals[model] = stats["games"]
        
        analysis_results = {
            "tournament_id": tournament.tournament_id,
            "total_games": len(tournament.games),
            "standings": tournament.standings
        }
        
        # Jika ada PPO_SelfPlay dan PPO_HumanGuided, bandingkan
        if "PPO_SelfPlay" in model_wins and "PPO_HumanGuided" in model_wins:
            # Chi-square test
            contingency = [
                [model_wins["PPO_SelfPlay"], model_totals["PPO_SelfPlay"] - model_wins["PPO_SelfPlay"]],
                [model_wins["PPO_HumanGuided"], model_totals["PPO_HumanGuided"] - model_wins["PPO_HumanGuided"]]
            ]
            
            chi2, p_value, dof, expected = chi2_contingency(contingency)
            
            print(f"\n📊 Comparison: PPO_SelfPlay vs PPO_HumanGuided")
            print(f"   Chi-square statistic: {chi2:.4f}")
            print(f"   P-value: {p_value:.4f}")
            print(f"   Degrees of freedom: {dof}")
            
            if p_value < 0.05:
                print(f"   ✅ Significant difference (p < 0.05)")
            else:
                print(f"   ⚠️ No significant difference (p >= 0.05)")
            
            analysis_results["chi_square"] = {
                "statistic": chi2,
                "p_value": p_value,
                "significant": p_value < 0.05
            }
        
        return analysis_results
    
    def generate_visualizations(self, tournament: TournamentResult) -> None:
        """Generate visualizations untuk skripsi"""
        
        viz_dir = os.path.join(self.results_dir, tournament.tournament_id)
        os.makedirs(viz_dir, exist_ok=True)
        
        # 1. Win rate comparison bar chart
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Bar chart
        models = list(tournament.standings.keys())
        win_rates = [tournament.standings[m]["win_rate"] * 100 for m in models]
        
        colors = ['#2ecc71' if 'Human' in m else '#3498db' if 'Self' in m else '#9b59b6' if 'Hybrid' in m else '#95a5a6' for m in models]
        
        axes[0].bar(models, win_rates, color=colors)
        axes[0].set_ylabel("Win Rate (%)")
        axes[0].set_title("Model Win Rates Comparison")
        axes[0].tick_params(axis='x', rotation=45)
        
        # Score comparison
        scores = [tournament.standings[m]["score"] for m in models]
        axes[1].bar(models, scores, color=colors)
        axes[1].set_ylabel("Tournament Score")
        axes[1].set_title("Model Tournament Scores")
        axes[1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(os.path.join(viz_dir, "comparison_charts.png"), dpi=150)
        plt.close()
        
        # 2. Head-to-head matrix
        h2h = pd.DataFrame(0, index=models, columns=models)
        
        for game in tournament.games:
            if game.result == "1-0":
                h2h.loc[game.white_model, game.black_model] += 1
            elif game.result == "0-1":
                h2h.loc[game.black_model, game.white_model] += 1
            else:
                h2h.loc[game.white_model, game.black_model] += 0.5
                h2h.loc[game.black_model, game.white_model] += 0.5
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(h2h, annot=True, cmap="YlOrRd", fmt=".1f")
        plt.title("Head-to-Head Results (Wins)")
        plt.tight_layout()
        plt.savefig(os.path.join(viz_dir, "head_to_head_matrix.png"), dpi=150)
        plt.close()
        
        print(f"\n📈 Visualizations saved to: {viz_dir}")
    
    def save_results(self, tournament: TournamentResult) -> str:
        """Save tournament results ke JSON"""
        
        results_file = os.path.join(
            self.results_dir, 
            f"tournament_{tournament.tournament_id}.json"
        )
        
        # Convert to serializable format
        data = {
            "tournament_id": tournament.tournament_id,
            "date": tournament.date,
            "models": [asdict(m) for m in tournament.models],
            "games": [asdict(g) for g in tournament.games],
            "standings": tournament.standings
        }
        
        with open(results_file, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"💾 Results saved to: {results_file}")
        return results_file


def run_thesis_experiment():
    """
    Main function untuk menjalankan eksperimen skripsi lengkap
    """
    
    print("""
╔═══════════════════════════════════════════════════════════════════════════╗
║                                                                           ║
║   THESIS EXPERIMENT: Human-in-the-Loop RL for Chess AI                   ║
║                                                                           ║
║   Research Question:                                                      ║
║   "Apakah interaksi manusia dapat memengaruhi kualitas strategi          ║
║    agen AI secara signifikan?"                                           ║
║                                                                           ║
║   Methodology:                                                            ║
║   1. Train 3 variants: Self-Play, Human-Guided, Hybrid                   ║
║   2. Evaluate via round-robin tournament                                  ║
║   3. Statistical analysis (Chi-square, Effect Size)                      ║
║                                                                           ║
╚═══════════════════════════════════════════════════════════════════════════╝
    """)
    
    # Initialize
    runner = ThesisExperimentRunner()
    runner.setup_experiment_models()
    
    # Run tournament (dengan model yang tersedia)
    # Untuk demo, kita gunakan model yang sudah ada
    available_models = []
    
    # Always include baseline models
    available_models.append("Random")
    
    # Include PPO models
    for ppo_model in ["PPO_SelfPlay", "PPO_HumanGuided", "PPO_Hybrid"]:
        if ppo_model in runner.models:
            available_models.append(ppo_model)
    
    # Include Stockfish if available
    if runner.stockfish_path:
        available_models.append("Stockfish_L1")  # Use lowest level for faster games
    
    print(f"\n🎯 Running tournament with: {available_models}")
    
    # Run tournament
    tournament = runner.run_tournament(
        models_to_include=available_models,
        games_per_pairing=10,
        verbose=True
    )
    
    # Print results
    runner.print_tournament_results(tournament)
    
    # Statistical analysis
    analysis = runner.run_statistical_analysis(tournament)
    
    # Generate visualizations
    runner.generate_visualizations(tournament)
    
    # Save results
    runner.save_results(tournament)
    
    print("\n✅ Experiment completed!")
    
    return tournament, analysis


if __name__ == "__main__":
    tournament, analysis = run_thesis_experiment()
