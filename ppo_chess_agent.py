"""
================================================================================
PPO CHESS AGENT - Implementasi untuk Skripsi
================================================================================

Implementasi Proximal Policy Optimization untuk Chess Environment
Referensi: Schulman et al. (2017) - "Proximal Policy Optimization Algorithms"
Paper: https://arxiv.org/abs/1707.06347

================================================================================
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from collections import deque
import chess
import random


# ============================================================================
# NEURAL NETWORK ARCHITECTURE
# ============================================================================

class ChessEncoder:
    """
    Encode chess board state ke tensor untuk neural network
    
    Encoding scheme (mirip AlphaZero):
    - 12 planes untuk pieces (6 piece types × 2 colors)
    - 1 plane untuk current player
    - Total: 13 × 8 × 8 = 832 features
    """
    
    PIECE_PLANES = {
        chess.PAWN: 0,
        chess.KNIGHT: 1,
        chess.BISHOP: 2,
        chess.ROOK: 3,
        chess.QUEEN: 4,
        chess.KING: 5
    }
    
    @staticmethod
    def encode_board(board: chess.Board) -> np.ndarray:
        """Convert chess.Board ke numpy array"""
        
        # 12 planes for pieces + 1 for turn
        planes = np.zeros((13, 8, 8), dtype=np.float32)
        
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece:
                row = square // 8
                col = square % 8
                
                plane_idx = ChessEncoder.PIECE_PLANES[piece.piece_type]
                if piece.color == chess.BLACK:
                    plane_idx += 6
                    
                planes[plane_idx, row, col] = 1.0
        
        # Turn plane (1 if white to move)
        if board.turn == chess.WHITE:
            planes[12, :, :] = 1.0
            
        return planes
    
    @staticmethod
    def get_action_space_size() -> int:
        """
        Action space untuk catur
        Simplified: 64 * 64 = 4096 possible from-to moves
        (Tidak termasuk promotions untuk simplicity)
        """
        return 64 * 64
    
    @staticmethod
    def move_to_action(move: chess.Move) -> int:
        """Convert chess.Move ke action index"""
        return move.from_square * 64 + move.to_square
    
    @staticmethod
    def action_to_move(action: int, board: chess.Board) -> Optional[chess.Move]:
        """Convert action index ke chess.Move, validate legal"""
        from_sq = action // 64
        to_sq = action % 64
        
        # Check all legal moves for this from-to pair
        for move in board.legal_moves:
            if move.from_square == from_sq and move.to_square == to_sq:
                return move
        return None


class PolicyValueNetwork(nn.Module):
    """
    Combined Policy-Value Network untuk PPO
    
    Architecture:
    - Convolutional layers untuk spatial features
    - Separate heads untuk policy dan value
    
    Referensi architecture: AlphaZero (Silver et al., 2017)
    """
    
    def __init__(
        self,
        input_channels: int = 13,
        num_actions: int = 4096,
        hidden_dim: int = 256
    ):
        super().__init__()
        
        # Convolutional backbone
        self.conv_layers = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )
        
        # Flatten: 128 * 8 * 8 = 8192
        self.flatten_dim = 128 * 8 * 8
        
        # Policy head
        self.policy_head = nn.Sequential(
            nn.Linear(self.flatten_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions)
        )
        
        # Value head
        self.value_head = nn.Sequential(
            nn.Linear(self.flatten_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Tanh()  # Value between -1 and 1
        )
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass
        
        Returns:
            policy_logits: (batch, num_actions)
            value: (batch, 1)
        """
        # Conv layers
        features = self.conv_layers(x)
        features = features.view(-1, self.flatten_dim)
        
        # Heads
        policy_logits = self.policy_head(features)
        value = self.value_head(features)
        
        return policy_logits, value


# ============================================================================
# PPO AGENT
# ============================================================================

@dataclass
class Transition:
    """Single transition untuk experience buffer"""
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool
    log_prob: float
    value: float


class PPOAgent:
    """
    Proximal Policy Optimization Agent
    
    Paper: "Proximal Policy Optimization Algorithms" (Schulman et al., 2017)
    https://arxiv.org/abs/1707.06347
    
    Key components:
    1. Clipped surrogate objective
    2. Value function loss
    3. Entropy bonus untuk exploration
    """
    
    def __init__(
        self,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.device = device
        
        # Network
        self.network = PolicyValueNetwork().to(device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=learning_rate)
        
        # Buffer
        self.buffer: List[Transition] = []
        
        # Training stats
        self.training_step = 0
        
    def select_action(
        self, 
        board: chess.Board,
        deterministic: bool = False
    ) -> Tuple[chess.Move, float, float]:
        """
        Select action menggunakan policy network
        
        Returns:
            move: Selected chess move
            log_prob: Log probability of action
            value: State value estimate
        """
        # Encode state
        state = ChessEncoder.encode_board(board)
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            policy_logits, value = self.network(state_tensor)
        
        # Mask illegal moves
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return None, 0.0, value.item()
        
        legal_actions = [ChessEncoder.move_to_action(m) for m in legal_moves]
        
        # Create masked probability distribution
        mask = torch.full((4096,), float('-inf'), device=self.device)
        mask[legal_actions] = 0
        masked_logits = policy_logits.squeeze(0) + mask
        
        probs = torch.softmax(masked_logits, dim=-1)
        dist = Categorical(probs)
        
        if deterministic:
            action = torch.argmax(probs).item()
        else:
            action = dist.sample().item()
        
        log_prob = dist.log_prob(torch.tensor(action, device=self.device)).item()
        
        # Convert back to move
        move = ChessEncoder.action_to_move(action, board)
        
        # Fallback jika conversion gagal
        if move is None:
            move = random.choice(legal_moves)
            action = ChessEncoder.move_to_action(move)
            log_prob = dist.log_prob(torch.tensor(action, device=self.device)).item()
        
        return move, log_prob, value.item()
    
    def store_transition(self, transition: Transition):
        """Store transition ke buffer"""
        self.buffer.append(transition)
    
    def compute_gae(
        self,
        rewards: List[float],
        values: List[float],
        dones: List[bool]
    ) -> Tuple[List[float], List[float]]:
        """
        Compute Generalized Advantage Estimation (GAE)
        
        Paper: "High-Dimensional Continuous Control Using Generalized Advantage Estimation"
        Schulman et al. (2016) - https://arxiv.org/abs/1506.02438
        """
        advantages = []
        returns = []
        gae = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0
            else:
                next_value = values[t + 1]
            
            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            
            advantages.insert(0, gae)
            returns.insert(0, gae + values[t])
        
        return advantages, returns
    
    def update(self, epochs: int = 4, batch_size: int = 64) -> Dict[str, float]:
        """
        PPO update step
        
        Returns:
            Dictionary dengan training metrics
        """
        if len(self.buffer) < batch_size:
            return {}
        
        # Extract data from buffer
        states = np.array([t.state for t in self.buffer])
        actions = np.array([t.action for t in self.buffer])
        old_log_probs = np.array([t.log_prob for t in self.buffer])
        rewards = [t.reward for t in self.buffer]
        values = [t.value for t in self.buffer]
        dones = [t.done for t in self.buffer]
        
        # Compute GAE
        advantages, returns = self.compute_gae(rewards, values, dones)
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        old_log_probs = torch.FloatTensor(old_log_probs).to(self.device)
        advantages = torch.FloatTensor(advantages).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Training metrics
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        num_updates = 0
        
        # PPO epochs
        for _ in range(epochs):
            # Mini-batch updates
            indices = np.random.permutation(len(self.buffer))
            
            for start in range(0, len(self.buffer), batch_size):
                end = start + batch_size
                batch_indices = indices[start:end]
                
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                
                # Forward pass
                policy_logits, values = self.network(batch_states)
                
                # Policy loss
                probs = torch.softmax(policy_logits, dim=-1)
                dist = Categorical(probs)
                log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy().mean()
                
                # PPO clipped objective
                ratio = torch.exp(log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss
                value_loss = nn.MSELoss()(values.squeeze(), batch_returns)
                
                # Total loss
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
                
                # Backprop
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                self.optimizer.step()
                
                # Accumulate metrics
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.item()
                num_updates += 1
        
        # Clear buffer
        self.buffer = []
        self.training_step += 1
        
        return {
            "policy_loss": total_policy_loss / num_updates,
            "value_loss": total_value_loss / num_updates,
            "entropy": total_entropy / num_updates
        }
    
    def save(self, path: str):
        """Save model checkpoint"""
        torch.save({
            'network_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'training_step': self.training_step
        }, path)
    
    def load(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.network.load_state_dict(checkpoint['network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.training_step = checkpoint['training_step']


# ============================================================================
# HUMAN FEEDBACK INTERFACE
# ============================================================================

class HumanFeedbackCollector:
    """
    Kelas untuk mengumpulkan feedback dari manusia
    
    Jenis feedback yang didukung:
    1. Move correction - koreksi move yang dipilih agent
    2. Preference - pilih trajectory mana yang lebih baik
    3. Reward shaping - modifikasi reward berdasarkan feedback
    
    Referensi: 
    - "Deep Reinforcement Learning from Human Preferences" (Christiano et al., 2017)
    - "Training language models to follow instructions with human feedback" (Ouyang et al., 2022)
    """
    
    def __init__(self):
        self.feedback_history: List[Dict] = []
        
    def collect_move_feedback(
        self,
        board: chess.Board,
        agent_move: chess.Move,
        human_suggested_move: Optional[chess.Move] = None
    ) -> Dict:
        """
        Collect feedback untuk single move
        
        Returns:
            Feedback dictionary
        """
        feedback = {
            "type": "move_correction",
            "board_fen": board.fen(),
            "agent_move": agent_move.uci(),
            "human_move": human_suggested_move.uci() if human_suggested_move else None,
            "is_corrected": human_suggested_move is not None and agent_move != human_suggested_move
        }
        
        self.feedback_history.append(feedback)
        return feedback
    
    def collect_preference_feedback(
        self,
        trajectory_a: List[Tuple[str, str]],  # List of (fen, move) tuples
        trajectory_b: List[Tuple[str, str]],
        preference: int  # -1 = A better, 0 = equal, 1 = B better
    ) -> Dict:
        """
        Collect trajectory preference dari human
        
        Ini adalah metode yang digunakan di RLHF!
        """
        feedback = {
            "type": "preference",
            "trajectory_a": trajectory_a,
            "trajectory_b": trajectory_b,
            "preference": preference  # -1, 0, or 1
        }
        
        self.feedback_history.append(feedback)
        return feedback
    
    def compute_feedback_reward(
        self,
        board: chess.Board,
        move: chess.Move,
        base_reward: float
    ) -> float:
        """
        Modifikasi reward berdasarkan accumulated feedback
        
        Ide: Jika move mirip dengan yang pernah dikoreksi human, 
        berikan bonus/penalty
        """
        bonus = 0.0
        
        for feedback in self.feedback_history:
            if feedback["type"] == "move_correction" and feedback["is_corrected"]:
                # Jika posisi mirip dan move sama dengan human suggestion, +bonus
                if feedback["human_move"] == move.uci():
                    bonus += 0.1
                # Jika move sama dengan yang pernah dikoreksi, -penalty
                elif feedback["agent_move"] == move.uci():
                    bonus -= 0.05
        
        return base_reward + bonus


# ============================================================================
# TRAINING LOOP
# ============================================================================

def train_self_play(
    agent: PPOAgent,
    num_episodes: int = 1000,
    eval_frequency: int = 100,
    save_path: str = "checkpoints/"
) -> List[Dict]:
    """
    Training loop dengan pure self-play
    
    Agent bermain melawan dirinya sendiri
    """
    import os
    os.makedirs(save_path, exist_ok=True)
    
    history = []
    
    for episode in range(num_episodes):
        board = chess.Board()
        episode_reward = 0
        
        while not board.is_game_over() and board.fullmove_number < 100:
            # Select move
            move, log_prob, value = agent.select_action(board)
            
            if move is None:
                break
            
            # Store state
            state = ChessEncoder.encode_board(board)
            
            # Make move
            board.push(move)
            
            # Compute reward
            if board.is_game_over():
                result = board.result()
                if result == "1-0":
                    reward = 1.0 if board.turn == chess.BLACK else -1.0
                elif result == "0-1":
                    reward = -1.0 if board.turn == chess.BLACK else 1.0
                else:
                    reward = 0.0
            else:
                reward = 0.0  # No intermediate rewards
            
            episode_reward += reward
            
            # Store transition
            next_state = ChessEncoder.encode_board(board)
            transition = Transition(
                state=state,
                action=ChessEncoder.move_to_action(move),
                reward=reward,
                next_state=next_state,
                done=board.is_game_over(),
                log_prob=log_prob,
                value=value
            )
            agent.store_transition(transition)
        
        # Update agent
        if len(agent.buffer) >= 64:
            metrics = agent.update()
            
            history.append({
                "episode": episode,
                "reward": episode_reward,
                **metrics
            })
        
        # Periodic evaluation & save
        if episode % eval_frequency == 0:
            print(f"Episode {episode}, Reward: {episode_reward:.2f}")
            agent.save(f"{save_path}/checkpoint_{episode}.pt")
    
    return history


def train_with_human_feedback(
    agent: PPOAgent,
    feedback_collector: HumanFeedbackCollector,
    num_episodes: int = 1000,
    feedback_frequency: int = 50
) -> List[Dict]:
    """
    Training loop dengan human-in-the-loop
    
    Setiap feedback_frequency episodes, minta feedback dari human
    """
    history = []
    
    for episode in range(num_episodes):
        board = chess.Board()
        trajectory = []
        
        while not board.is_game_over() and board.fullmove_number < 100:
            state = ChessEncoder.encode_board(board)
            move, log_prob, value = agent.select_action(board)
            
            if move is None:
                break
            
            trajectory.append((board.fen(), move.uci()))
            
            # Base reward
            board.push(move)
            base_reward = 0.0
            
            if board.is_game_over():
                result = board.result()
                if result == "1-0":
                    base_reward = 1.0 if board.turn == chess.BLACK else -1.0
                elif result == "0-1":
                    base_reward = -1.0 if board.turn == chess.BLACK else 1.0
            
            # Modify reward dengan human feedback
            reward = feedback_collector.compute_feedback_reward(
                board, move, base_reward
            )
            
            # Store transition
            next_state = ChessEncoder.encode_board(board)
            transition = Transition(
                state=state,
                action=ChessEncoder.move_to_action(move),
                reward=reward,
                next_state=next_state,
                done=board.is_game_over(),
                log_prob=log_prob,
                value=value
            )
            agent.store_transition(transition)
        
        # Update
        if len(agent.buffer) >= 64:
            metrics = agent.update()
            history.append({"episode": episode, **metrics})
        
        # Collect human feedback periodically
        # (Dalam implementasi nyata, ini akan membuka UI)
        if episode % feedback_frequency == 0 and episode > 0:
            print(f"Episode {episode}: Requesting human feedback...")
            # Simulate feedback collection
            # Di implementasi nyata: buka Gradio/Streamlit UI
    
    return history


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("""
    ╔═══════════════════════════════════════════════════════════════╗
    ║  PPO Chess Agent - For Thesis Research                       ║
    ╠═══════════════════════════════════════════════════════════════╣
    ║                                                               ║
    ║  Algorithm: Proximal Policy Optimization (PPO)               ║
    ║  Paper: Schulman et al. (2017)                               ║
    ║  Link: https://arxiv.org/abs/1707.06347                      ║
    ║                                                               ║
    ║  Features:                                                    ║
    ║  • Self-play training                                         ║
    ║  • Human-in-the-loop feedback                                ║
    ║  • GAE for advantage estimation                               ║
    ║  • Clipped surrogate objective                                ║
    ║                                                               ║
    ╚═══════════════════════════════════════════════════════════════╝
    """)
    
    # Demo
    agent = PPOAgent()
    print(f"Device: {agent.device}")
    print(f"Network parameters: {sum(p.numel() for p in agent.network.parameters()):,}")
    
    # Test single game
    board = chess.Board()
    print(f"\nInitial position:")
    print(board)
    
    move, log_prob, value = agent.select_action(board)
    print(f"\nAgent selected: {move}")
    print(f"Log prob: {log_prob:.4f}")
    print(f"Value estimate: {value:.4f}")
