"""
================================================================================
CHESS AI VS AI - STREAMLIT VISUALIZER
================================================================================

Aplikasi Streamlit untuk visualisasi pertandingan catur AI vs AI
Untuk keperluan skripsi: Human-in-the-Loop Reinforcement Learning

================================================================================
"""

import streamlit as st
import chess
import chess.svg
import time
import random
import os
import json
from datetime import datetime
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Try to import stockfish (optional - for local use)
try:
    from stockfish import Stockfish
    STOCKFISH_AVAILABLE = True
except ImportError:
    STOCKFISH_AVAILABLE = False
    Stockfish = None

# Import our agents
try:
    from ppo_chess_agent import PPOAgent, ChessEncoder
    PPO_AVAILABLE = True
except ImportError:
    PPOAgent = None
    PPO_AVAILABLE = False

# Page config
st.set_page_config(
    page_title="Chess AI vs AI - Thesis Research",
    page_icon="♟️",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        color: #1E88E5;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .model-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .win-text { color: #4CAF50; font-weight: bold; }
    .loss-text { color: #f44336; font-weight: bold; }
    .draw-text { color: #FF9800; font-weight: bold; }
    .stProgress > div > div > div > div {
        background-color: #1E88E5;
    }
</style>
""", unsafe_allow_html=True)


# Simple AI Engines (no external dependencies)
class SimpleMinimaxEngine:
    """Simple Minimax with alpha-beta pruning for chess"""
    
    PIECE_VALUES = {
        chess.PAWN: 100,
        chess.KNIGHT: 320,
        chess.BISHOP: 330,
        chess.ROOK: 500,
        chess.QUEEN: 900,
        chess.KING: 20000
    }
    
    def __init__(self, depth: int = 2):
        self.depth = depth
    
    def evaluate_board(self, board: chess.Board) -> int:
        """Evaluate board position"""
        if board.is_checkmate():
            return -20000 if board.turn else 20000
        if board.is_stalemate() or board.is_insufficient_material():
            return 0
        
        score = 0
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece:
                value = self.PIECE_VALUES.get(piece.piece_type, 0)
                if piece.color == chess.WHITE:
                    score += value
                else:
                    score -= value
        
        return score
    
    def minimax(self, board: chess.Board, depth: int, alpha: int, beta: int, maximizing: bool) -> int:
        """Minimax with alpha-beta pruning"""
        if depth == 0 or board.is_game_over():
            return self.evaluate_board(board)
        
        if maximizing:
            max_eval = float('-inf')
            for move in board.legal_moves:
                board.push(move)
                eval_score = self.minimax(board, depth - 1, alpha, beta, False)
                board.pop()
                max_eval = max(max_eval, eval_score)
                alpha = max(alpha, eval_score)
                if beta <= alpha:
                    break
            return max_eval
        else:
            min_eval = float('inf')
            for move in board.legal_moves:
                board.push(move)
                eval_score = self.minimax(board, depth - 1, alpha, beta, True)
                board.pop()
                min_eval = min(min_eval, eval_score)
                beta = min(beta, eval_score)
                if beta <= alpha:
                    break
            return min_eval
    
    def get_best_move(self, board: chess.Board) -> chess.Move:
        """Get best move using minimax"""
        best_move = None
        best_value = float('-inf') if board.turn else float('inf')
        
        for move in board.legal_moves:
            board.push(move)
            value = self.minimax(board, self.depth - 1, float('-inf'), float('inf'), not board.turn)
            board.pop()
            
            if board.turn:  # White maximizes
                if value > best_value:
                    best_value = value
                    best_move = move
            else:  # Black minimizes
                if value < best_value:
                    best_value = value
                    best_move = move
        
        return best_move if best_move else random.choice(list(board.legal_moves))


class ChessVisualizer:
    """Main class untuk visualisasi catur"""
    
    def __init__(self):
        self.stockfish_path = self._find_stockfish()
        self.models = self._setup_models()
        
    def _find_stockfish(self) -> str:
        """Find Stockfish executable"""
        if not STOCKFISH_AVAILABLE:
            return None
        possible_paths = [
            "stockfish/stockfish-windows-x86-64-avx2.exe",
            "stockfish/stockfish.exe",
            "/usr/games/stockfish",  # Linux
            "/usr/local/bin/stockfish",  # Mac
        ]
        for path in possible_paths:
            if os.path.exists(path):
                return path
        return None
    
    def _setup_models(self) -> dict:
        """Setup available models"""
        models = {
            "Random": {
                "type": "random",
                "description": "Random move selection (baseline)",
                "elo": 800
            },
            "Minimax Depth 1": {
                "type": "minimax",
                "depth": 1,
                "description": "Simple Minimax - Depth 1 (beginner)",
                "elo": 1000
            },
            "Minimax Depth 2": {
                "type": "minimax",
                "depth": 2,
                "description": "Simple Minimax - Depth 2 (intermediate)",
                "elo": 1200
            },
            "Minimax Depth 3": {
                "type": "minimax",
                "depth": 3,
                "description": "Simple Minimax - Depth 3 (advanced)",
                "elo": 1400
            }
        }
        
        if self.stockfish_path and STOCKFISH_AVAILABLE:
            for level in [1, 3, 5, 8, 10, 15, 20]:
                models[f"Stockfish Level {level}"] = {
                    "type": "stockfish",
                    "level": level,
                    "description": f"Stockfish NNUE - Skill Level {level}",
                    "elo": 1000 + level * 100
                }
        
        if PPO_AVAILABLE and PPOAgent:
            models["PPO Agent (Untrained)"] = {
                "type": "ppo",
                "description": "PPO Neural Network Agent",
                "elo": 1000
            }
        
        return models
    
    def get_move(self, model_name: str, board: chess.Board, time_limit: int = 100) -> chess.Move:
        """Get move from specified model"""
        model_info = self.models.get(model_name, {})
        model_type = model_info.get("type", "random")
        
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return None
        
        if model_type == "random":
            return random.choice(legal_moves)
        
        elif model_type == "minimax":
            depth = model_info.get("depth", 2)
            engine = SimpleMinimaxEngine(depth=depth)
            return engine.get_best_move(board)
        
        elif model_type == "stockfish" and self.stockfish_path and STOCKFISH_AVAILABLE:
            level = model_info.get("level", 1)
            stockfish = Stockfish(self.stockfish_path)
            stockfish.set_skill_level(level)
            stockfish.set_fen_position(board.fen())
            result = stockfish.get_best_move_time(time_limit)
            if result:
                return chess.Move.from_uci(result)
            return random.choice(legal_moves)
        
        elif model_type == "ppo" and PPO_AVAILABLE and PPOAgent:
            agent = PPOAgent()
            move, _, _ = agent.select_action(board, deterministic=True)
            return move if move else random.choice(legal_moves)
        
        return random.choice(legal_moves)


def render_board_svg(board: chess.Board, last_move: chess.Move = None, size: int = 400) -> str:
    """Render chess board as SVG"""
    kwargs = {"size": size}
    if last_move:
        kwargs["lastmove"] = last_move
        kwargs["check"] = board.king(board.turn) if board.is_check() else None
    
    return chess.svg.board(board, **kwargs)


def main():
    """Main Streamlit app"""
    
    # Header
    st.markdown('<div class="main-header">♟️ Chess AI vs AI Simulator</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Thesis Research: Human-in-the-Loop Reinforcement Learning</div>', unsafe_allow_html=True)
    
    # Initialize visualizer
    viz = ChessVisualizer()
    
    # Sidebar - Model Selection
    st.sidebar.header("⚙️ Game Settings")
    
    model_names = list(viz.models.keys())
    
    white_model = st.sidebar.selectbox(
        "⬜ White Player (Model A)",
        model_names,
        index=model_names.index("Stockfish Level 1") if "Stockfish Level 1" in model_names else 0
    )
    
    black_model = st.sidebar.selectbox(
        "⬛ Black Player (Model B)", 
        model_names,
        index=model_names.index("Stockfish Level 5") if "Stockfish Level 5" in model_names else 0
    )
    
    st.sidebar.markdown("---")
    
    # Game settings
    time_limit = st.sidebar.slider("⏱️ Time per move (ms)", 50, 1000, 100)
    animation_speed = st.sidebar.slider("🎬 Animation speed (seconds)", 0.1, 2.0, 0.5)
    max_moves = st.sidebar.slider("📊 Max moves", 50, 300, 150)
    
    st.sidebar.markdown("---")
    
    # Model info
    st.sidebar.header("📚 Model Information")
    
    st.sidebar.markdown(f"""
    **{white_model}**
    - {viz.models[white_model]['description']}
    - Estimated ELO: ~{viz.models[white_model]['elo']}
    
    **{black_model}**
    - {viz.models[black_model]['description']}
    - Estimated ELO: ~{viz.models[black_model]['elo']}
    """)
    
    # Main area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("🎮 Chess Board")
        board_placeholder = st.empty()
        status_placeholder = st.empty()
        
    with col2:
        st.subheader("📋 Game Info")
        info_placeholder = st.empty()
        moves_placeholder = st.empty()
    
    # Initialize session state
    if 'board' not in st.session_state:
        st.session_state.board = chess.Board()
        st.session_state.moves = []
        st.session_state.game_running = False
        st.session_state.results = {"white_wins": 0, "black_wins": 0, "draws": 0}
    
    # Display current board
    board_placeholder.markdown(
        render_board_svg(st.session_state.board, size=450),
        unsafe_allow_html=True
    )
    
    # Control buttons
    col_btn1, col_btn2, col_btn3, col_btn4 = st.columns(4)
    
    with col_btn1:
        start_game = st.button("▶️ Start Game", use_container_width=True)
    
    with col_btn2:
        reset_game = st.button("🔄 Reset", use_container_width=True)
    
    with col_btn3:
        run_tournament = st.button("🏆 Run 10 Games", use_container_width=True)
    
    with col_btn4:
        if st.button("📊 Show Stats", use_container_width=True):
            st.session_state.show_stats = True
    
    # Reset game
    if reset_game:
        st.session_state.board = chess.Board()
        st.session_state.moves = []
        st.rerun()
    
    # Start single game
    if start_game:
        st.session_state.board = chess.Board()
        st.session_state.moves = []
        board = st.session_state.board
        
        progress_bar = st.progress(0)
        
        move_count = 0
        while not board.is_game_over() and move_count < max_moves:
            # Get current player
            current_model = white_model if board.turn == chess.WHITE else black_model
            current_color = "White" if board.turn == chess.WHITE else "Black"
            
            # Get move
            move = viz.get_move(current_model, board, time_limit)
            
            if move is None:
                break
            
            # Record move
            san_move = board.san(move)
            st.session_state.moves.append(san_move)
            
            # Make move
            board.push(move)
            move_count += 1
            
            # Update display
            board_placeholder.markdown(
                render_board_svg(board, last_move=move, size=450),
                unsafe_allow_html=True
            )
            
            status_placeholder.info(f"Move {move_count}: {current_color} ({current_model}) plays **{san_move}**")
            
            # Update moves list
            moves_text = ""
            for i in range(0, len(st.session_state.moves), 2):
                move_num = i // 2 + 1
                white_move = st.session_state.moves[i]
                black_move = st.session_state.moves[i + 1] if i + 1 < len(st.session_state.moves) else ""
                moves_text += f"{move_num}. {white_move} {black_move}\n"
            
            moves_placeholder.text_area("Moves", moves_text, height=300)
            
            # Update progress
            progress_bar.progress(min(move_count / max_moves, 1.0))
            
            # Animation delay
            time.sleep(animation_speed)
        
        # Game result
        result = board.result()
        if result == "1-0":
            status_placeholder.success(f"🏆 **{white_model} (White) WINS!**")
            st.session_state.results["white_wins"] += 1
        elif result == "0-1":
            status_placeholder.error(f"🏆 **{black_model} (Black) WINS!**")
            st.session_state.results["black_wins"] += 1
        else:
            status_placeholder.warning(f"🤝 **DRAW** ({result})")
            st.session_state.results["draws"] += 1
        
        progress_bar.progress(1.0)
    
    # Run tournament
    if run_tournament:
        st.subheader("🏆 Tournament: 10 Games")
        
        results = []
        tournament_progress = st.progress(0)
        tournament_status = st.empty()
        
        for game_num in range(10):
            board = chess.Board()
            
            # Alternate colors
            if game_num % 2 == 0:
                w_model, b_model = white_model, black_model
            else:
                w_model, b_model = black_model, white_model
            
            tournament_status.info(f"Game {game_num + 1}/10: {w_model} vs {b_model}")
            
            move_count = 0
            while not board.is_game_over() and move_count < max_moves:
                current_model = w_model if board.turn == chess.WHITE else b_model
                move = viz.get_move(current_model, board, time_limit)
                
                if move is None:
                    break
                
                board.push(move)
                move_count += 1
            
            result = board.result()
            results.append({
                "game": game_num + 1,
                "white": w_model,
                "black": b_model,
                "result": result,
                "moves": move_count,
                "winner": w_model if result == "1-0" else (b_model if result == "0-1" else "Draw")
            })
            
            tournament_progress.progress((game_num + 1) / 10)
        
        tournament_status.success("Tournament completed!")
        
        # Display results
        df = pd.DataFrame(results)
        st.dataframe(df, use_container_width=True)
        
        # Calculate stats
        model_a_wins = sum(1 for r in results if r["winner"] == white_model)
        model_b_wins = sum(1 for r in results if r["winner"] == black_model)
        draws = sum(1 for r in results if r["winner"] == "Draw")
        
        # Visualizations
        col_v1, col_v2 = st.columns(2)
        
        with col_v1:
            # Pie chart
            fig_pie = px.pie(
                values=[model_a_wins, model_b_wins, draws],
                names=[white_model, black_model, "Draw"],
                title="Tournament Results",
                color_discrete_sequence=['#4CAF50', '#f44336', '#FF9800']
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col_v2:
            # Bar chart
            fig_bar = go.Figure(data=[
                go.Bar(name='Wins', x=[white_model, black_model], y=[model_a_wins, model_b_wins], marker_color='#4CAF50'),
                go.Bar(name='Losses', x=[white_model, black_model], y=[model_b_wins, model_a_wins], marker_color='#f44336'),
            ])
            fig_bar.update_layout(barmode='group', title='Performance Comparison')
            st.plotly_chart(fig_bar, use_container_width=True)
        
        # Summary statistics
        st.markdown(f"""
        ### 📊 Summary
        
        | Metric | {white_model} | {black_model} |
        |--------|---------------|---------------|
        | Wins | {model_a_wins} | {model_b_wins} |
        | Losses | {model_b_wins} | {model_a_wins} |
        | Draws | {draws} | {draws} |
        | Win Rate | {model_a_wins/10*100:.1f}% | {model_b_wins/10*100:.1f}% |
        | Score | {model_a_wins + draws*0.5}/10 | {model_b_wins + draws*0.5}/10 |
        """)
    
    # Info section
    st.markdown("---")
    st.markdown("""
    ### 📚 Tentang Penelitian Ini
    
    **Judul Skripsi:** Analisis Pengaruh Human-in-the-Loop Feedback terhadap Performa Agent Reinforcement Learning pada Game Catur
    
    **Model yang Digunakan:**
    - **Stockfish NNUE** - Engine catur terkuat dengan neural network evaluation (Yu Nasu, 2018)
    - **PPO Agent** - Proximal Policy Optimization (Schulman et al., 2017)
    - **Random Baseline** - Random move selection untuk baseline comparison
    
    **Paper References:**
    - PPO: https://arxiv.org/abs/1707.06347
    - RLHF: https://arxiv.org/abs/1706.03741
    - AlphaZero: https://arxiv.org/abs/1712.01815
    """)


if __name__ == "__main__":
    main()
