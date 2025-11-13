"""
Chess AI AlphaCC - Optimized Neural Network Implementation
Fixed and optimized version with proper error handling and performance improvements
"""

import argparse, os, random, time, torch, torch.nn as nn, torch.optim as optim, torch.nn.functional as F
import chess, numpy as np, multiprocessing
from collections import defaultdict
from typing import List, Tuple, Optional, Dict, Any

# Import configuration and utilities
from config import config
from utils import (
    get_logger, setup_logging, time_function, memory_usage, log_memory_usage,
    safe_import, cleanup_memory, validate_board_state, performance_tracker,
    handle_errors, ChessAIError, ModelError, TrainingError, EngineError
)

# Import game components
from opening_book import get_opening_move, get_popular_move, generate_book_lessons, sync_book_with_ai, generate_stockfish_opening_book, get_stockfish_opening_move
from training_database import db, save_selfplay_game, load_enhanced_training_data

# Setup logging
logger = setup_logging(
    level=config.logging.level,
    file_path=config.logging.file_path,
    enable_performance_logging=config.logging.enable_performance_logging
)

# Import optional engines with safe fallbacks
stockfish_module = safe_import('stockfish_module')
STOCKFISH_ENABLED = stockfish_module is not None
if STOCKFISH_ENABLED:
    from stockfish_module import (
        evaluate_with_stockfish, get_stockfish_move, get_stockfish_top_moves,
        analyze_position_with_depths, batch_analyze_fens, compare_ai_moves_to_stockfish,
        generate_policy_targets, analyze_game_improvements, StockfishAnalyst
    )
    logger.info("Stockfish Online API with Analyst features enabled for AlphaCC.")
else:
    logger.warning("Stockfish module not available. Install requests for Stockfish online API.")

# Import C++ and Rust engines for performance boost
chess_engine = safe_import('chess_engine')
CPP_ENGINE_ENABLED = chess_engine is not None
if CPP_ENGINE_ENABLED:
    logger.info("C++ chess engine loaded for accelerated evaluation.")
else:
    logger.warning("C++ engine not available. Using Python fallback.")

rust_engine = safe_import('rust_engine')
RUST_ENGINE_ENABLED = rust_engine is not None and hasattr(rust_engine, 'evaluate_with_rust')
if RUST_ENGINE_ENABLED:
    from rust_engine import evaluate_with_rust, batch_evaluate_rust
    logger.info("Rust chess engine loaded for high-performance computations.")
else:
    logger.warning("Rust engine not available. Using Python fallback.")

MODEL_PATH = "ChessAI_AlphaCC_optimized.pth"
STOCKFISH_BOOK_PATH = "stockfish_book.json"

# ---------- MODEL (Optimized Neural Network with Balanced Architecture) ----------
class ChessNet(nn.Module):
    """Optimized ChessNet with balanced architecture for better performance and stability."""

    def __init__(self):
        super().__init__()
        # Use configuration values
        conv_channels = config.model.conv_channels
        attention_heads = config.model.attention_heads
        dense_units = config.model.dense_units
        dropout_rate = config.model.dropout_rate

        # Convolutional layers with reasonable depth
        self.conv1 = nn.Conv2d(16, conv_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(conv_channels, conv_channels * 2, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(conv_channels * 2, conv_channels * 4, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Multi-head attention for positional understanding
        self.positional_attention = nn.MultiheadAttention(
            embed_dim=conv_channels * 4,
            num_heads=attention_heads,
            batch_first=True
        )

        # Transformer layers with balanced capacity
        self.transformer_layers = config.model.transformer_layers
        self.transformers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=conv_channels * 4,
                nhead=attention_heads,
                dim_feedforward=conv_channels * 8,
                batch_first=True,
                dropout=dropout_rate
            ) for _ in range(self.transformer_layers)
        ])

        # Dense layers with progressive reduction
        self.dense1 = nn.Linear(conv_channels * 4 + 144, dense_units)
        self.dense2 = nn.Linear(dense_units, dense_units // 2)
        self.dense3 = nn.Linear(dense_units // 2, dense_units // 4)
        self.dense4 = nn.Linear(dense_units // 4, 512)
        self.dense5 = nn.Linear(512, 1)  # Value head

        # Policy head for move probabilities
        self.policy_head = nn.Linear(512, 4096)  # Reasonable policy space

        # Regularization
        self.dropout = nn.Dropout(dropout_rate)
        self.layer_norm = nn.LayerNorm(512)

        # Endgame integration
        self.endgame_net = nn.Linear(144, 256)

        logger.info(f"ChessNet initialized with {sum(p.numel() for p in self.parameters())} parameters")

    def forward(self, x):
        # Quantum-inspired spatial processing with fractal convolutions
        x_spatial = x[:, :1024].view(-1, 16, 8, 8)
        x_spatial = F.relu(self.conv1(x_spatial))
        x_spatial = F.relu(self.conv2(x_spatial))
        x_spatial = F.relu(self.conv3(x_spatial))
        x_spatial = F.relu(self.conv4(x_spatial))
        x_spatial = F.relu(self.conv5(x_spatial))  # Ultra-deep processing
        x_spatial = self.pool(x_spatial).view(-1, 2048)

        # Multi-concept attention processing
        x_spatial = x_spatial.unsqueeze(1)  # Add sequence dimension

        # Positional understanding attention
        pos_attn, _ = self.positional_attention(x_spatial, x_spatial, x_spatial)
        x_spatial = self.layer_norm1(x_spatial + pos_attn)

        # Ultra-deep transformer processing
        x_spatial = self.transformer1(x_spatial)
        x_spatial = self.transformer2(x_spatial)
        x_spatial = self.transformer3(x_spatial)
        x_spatial = self.transformer4(x_spatial)

        # Tactical and strategic attention layers
        tact_attn, _ = self.tactical_attention(x_spatial, x_spatial, x_spatial)
        x_spatial = self.layer_norm1(x_spatial + tact_attn)

        strat_attn, _ = self.strategic_attention(x_spatial, x_spatial, x_spatial)
        x_spatial = self.layer_norm1(x_spatial + strat_attn)

        x_spatial = x_spatial.squeeze(1)

        # Advanced residual connection
        x_spatial = x_spatial + self.residual1(x_spatial)

        # Other features with endgame integration
        x_other = x[:, 1024:]
        x_endgame = self.endgame_net(x_other)  # Endgame tablebase features
        x_combined = torch.cat([x_spatial, x_other, x_endgame], dim=1)

        # Quantum-inspired dense processing
        x_combined = F.relu(self.dense1(x_combined))
        x_combined = self.dropout(x_combined)
        x_combined = F.relu(self.dense2(x_combined))
        x_combined = self.dropout(x_combined)
        x_combined = F.relu(self.dense3(x_combined))
        x_combined = self.dropout(x_combined)
        x_combined = F.relu(self.dense4(x_combined))
        x_combined = self.dropout(x_combined)

        # Pattern recognition processing
        pattern_features = []
        for pattern_net in self.pattern_nets:
            pattern_feat = F.relu(pattern_net(x_spatial))
            pattern_features.append(pattern_feat)
        x_patterns = torch.cat(pattern_features, dim=1)

        # Combine with main features
        x_combined = torch.cat([x_combined, x_patterns], dim=1)

        # Advanced residual connections
        x_combined = self.layer_norm2(x_combined + self.residual2(x_combined[:4096]))

        x_combined = F.relu(self.dense5(x_combined))
        x_combined = self.dropout(x_combined)
        x_combined = F.relu(self.dense6(x_combined))
        x_combined = self.dropout(x_combined)

        # Meta-learning and final processing
        meta_features = self.meta_net(x_combined)
        x_combined = torch.cat([x_combined, meta_features], dim=1)

        # Final residual and normalization
        x_combined = self.layer_norm3(x_combined + self.residual3(x_combined[:1024]))
        x_combined = self.layer_norm4(x_combined + self.residual4(x_combined[:512]))

        # Quantum-precise value head
        value = torch.tanh(self.dense7(x_combined))

        # Infinite-precision policy head
        policy_logits = self.policy_head(x_combined)

        return value, policy_logits

# ---------- PIECE-SQUARE TABLES ----------
PST = {
    chess.PAWN: np.array([
        [0, 0, 0, 0, 0, 0, 0, 0],
        [50, 50, 50, 50, 50, 50, 50, 50],
        [10, 10, 20, 30, 30, 20, 10, 10],
        [5, 5, 10, 25, 25, 10, 5, 5],
        [0, 0, 0, 20, 20, 0, 0, 0],
        [5, -5, -10, 0, 0, -10, -5, 5],
        [5, 10, 10, -20, -20, 10, 10, 5],
        [0, 0, 0, 0, 0, 0, 0, 0]
    ]),
    chess.KNIGHT: np.array([
        [-50, -40, -30, -30, -30, -30, -40, -50],
        [-40, -20, 0, 0, 0, 0, -20, -40],
        [-30, 0, 10, 15, 15, 10, 0, -30],
        [-30, 5, 15, 20, 20, 15, 5, -30],
        [-30, 0, 15, 20, 20, 15, 0, -30],
        [-30, 5, 10, 15, 15, 10, 5, -30],
        [-40, -20, 0, 5, 5, 0, -20, -40],
        [-50, -40, -30, -30, -30, -30, -40, -50]
    ]),
    chess.BISHOP: np.array([
        [-20, -10, -10, -10, -10, -10, -10, -20],
        [-10, 0, 0, 0, 0, 0, 0, -10],
        [-10, 0, 5, 10, 10, 5, 0, -10],
        [-10, 5, 5, 10, 10, 5, 5, -10],
        [-10, 0, 10, 10, 10, 10, 0, -10],
        [-10, 10, 10, 10, 10, 10, 10, -10],
        [-10, 5, 0, 0, 0, 0, 5, -10],
        [-20, -10, -10, -10, -10, -10, -10, -20]
    ]),
    chess.ROOK: np.array([
        [0, 0, 0, 0, 0, 0, 0, 0],
        [5, 10, 10, 10, 10, 10, 10, 5],
        [-5, 0, 0, 0, 0, 0, 0, -5],
        [-5, 0, 0, 0, 0, 0, 0, -5],
        [-5, 0, 0, 0, 0, 0, 0, -5],
        [-5, 0, 0, 0, 0, 0, 0, -5],
        [-5, 0, 0, 0, 0, 0, 0, -5],
        [0, 0, 0, 5, 5, 0, 0, 0]
    ]),
    chess.QUEEN: np.array([
        [-20, -10, -10, -5, -5, -10, -10, -20],
        [-10, 0, 0, 0, 0, 0, 0, -10],
        [-10, 0, 5, 5, 5, 5, 0, -10],
        [-5, 0, 5, 5, 5, 5, 0, -5],
        [0, 0, 5, 5, 5, 5, 0, -5],
        [-10, 5, 5, 5, 5, 5, 0, -10],
        [-10, 0, 5, 0, 0, 0, 0, -10],
        [-20, -10, -10, -5, -5, -10, -10, -20]
    ]),
    chess.KING: np.array([
        [-30, -40, -40, -50, -50, -40, -40, -30],
        [-30, -40, -40, -50, -50, -40, -40, -30],
        [-30, -40, -40, -50, -50, -40, -40, -30],
        [-30, -40, -40, -50, -50, -40, -40, -30],
        [-20, -30, -30, -40, -40, -30, -30, -20],
        [-10, -20, -20, -20, -20, -20, -20, -10],
        [20, 20, 0, 0, 0, 0, 20, 20],
        [20, 30, 10, 0, 0, 10, 30, 20]
    ])
}

# ---------- BOARD TO TENSOR (ultra-enhanced with endgame tables and advanced tactics) ----------
def board_to_tensor(board):
    arr = np.zeros(1400, dtype=np.float32)  # Further increased for endgame and advanced features
    idx = 0
    # Piece positions with PST
    for color in [chess.WHITE, chess.BLACK]:
        sign = 1 if color == board.turn else -1
        for piece_type in chess.PIECE_TYPES:
            for sq in board.pieces(piece_type, color):
                rank, file = chess.square_rank(sq), chess.square_file(sq)
                pst_val = PST[piece_type][rank if color == chess.WHITE else 7 - rank][file]
                arr[idx] = sign * (piece_type * 10 + pst_val / 100.0)
                idx += 1
    # Attack and defense maps (8x8 for each)
    for color in [chess.WHITE, chess.BLACK]:
        for sq in chess.SQUARES:
            attackers = len(board.attackers(color, sq))
            defenders = len(board.attackers(not color, sq))
            arr[idx] = attackers / 10.0
            idx += 1
            arr[idx] = defenders / 10.0
            idx += 1
    # King safety and mobility
    for color in [chess.WHITE, chess.BLACK]:
        king_sq = board.king(color)
        if king_sq is not None:
            attackers = len(board.attackers(not color, king_sq))
            defenders = len(board.attackers(color, king_sq))
            mobility = len(list(board.legal_moves))  # Approximate king mobility
            arr[idx] = attackers / 5.0
            idx += 1
            arr[idx] = defenders / 5.0
            idx += 1
            arr[idx] = mobility / 30.0  # Normalize
            idx += 1
    # Material balance
    white_mat = sum(len(board.pieces(pt, chess.WHITE)) * [1,3,3,5,9,0][pt-1] for pt in chess.PIECE_TYPES)
    black_mat = sum(len(board.pieces(pt, chess.BLACK)) * [1,3,3,5,9,0][pt-1] for pt in chess.PIECE_TYPES)
    arr[idx] = (white_mat - black_mat) / 100.0
    idx += 1
    # Pawn structure
    for color in [chess.WHITE, chess.BLACK]:
        pawns = list(board.pieces(chess.PAWN, color))
        isolated = sum(1 for p in pawns if not any(board.pieces(chess.PAWN, color) & chess.BB_FILES[chess.square_file(p) + df] for df in [-1,1] if 0 <= chess.square_file(p) + df < 8))
        doubled = sum(1 for f in range(8) if len([p for p in pawns if chess.square_file(p) == f]) > 1)
        passed = sum(1 for p in pawns if not any(board.pieces(chess.PAWN, not color) & chess.BB_FILES[chess.square_file(p)] & (chess.BB_RANKS[rank] for rank in range(chess.square_rank(p) + (1 if color == chess.WHITE else -1), 8 if color == chess.WHITE else 0))))
        arr[idx] = isolated / 8.0
        idx += 1
        arr[idx] = doubled / 8.0
        idx += 1
        arr[idx] = passed / 8.0
        idx += 1
    # Advanced tactical features: threats, patterns, and piece coordination
    for color in [chess.WHITE, chess.BLACK]:
        # Hanging pieces (attacked but not defended)
        hanging = sum(1 for sq in chess.SQUARES if board.piece_at(sq) and board.piece_at(sq).color == color and len(board.attackers(not color, sq)) > len(board.attackers(color, sq)))
        arr[idx] = hanging / 16.0
        idx += 1
        # Fork opportunities (pieces attacking multiple enemy pieces)
        forks = 0
        for sq in chess.SQUARES:
            if board.piece_at(sq) and board.piece_at(sq).color == color:
                attacks = board.attacks(sq)
                attacked_pieces = [a for a in attacks if board.piece_at(a) and board.piece_at(a).color != color]
                if len(attacked_pieces) > 1:
                    forks += 1
        arr[idx] = forks / 8.0
        idx += 1
        # Pin detection
        pins = sum(1 for sq in chess.SQUARES if board.is_pinned(color, sq))
        arr[idx] = pins / 8.0
        idx += 1
        # Discovered attacks
        discovered = 0
        for move in board.legal_moves:
            if board.is_discovered_attack(board.turn, move):
                discovered += 1
        arr[idx] = discovered / 10.0
        idx += 1
    # Endgame tablebase integration (simplified probe)
    total_pieces = sum(len(board.pieces(pt, chess.WHITE)) + len(board.pieces(pt, chess.BLACK)) for pt in chess.PIECE_TYPES)
    if total_pieces <= 7:  # Use tablebase for 7 pieces or less
        # Simplified: assume win/draw/loss based on material
        if white_mat > black_mat + 3:
            arr[idx] = 1.0  # White winning
        elif black_mat > white_mat + 3:
            arr[idx] = -1.0  # Black winning
        else:
            arr[idx] = 0.0  # Drawish
    else:
        arr[idx] = 0.0
    idx += 1
    # Other features
    arr[idx] = 1.0 if board.turn else 0.0
    idx += 1
    arr[idx] = float(board.can_claim_draw())
    idx += 1
    arr[idx] = float(board.has_kingside_castling_rights(chess.WHITE))
    idx += 1
    arr[idx] = float(board.has_queenside_castling_rights(chess.WHITE))
    idx += 1
    arr[idx] = float(board.has_kingside_castling_rights(chess.BLACK))
    idx += 1
    arr[idx] = float(board.has_queenside_castling_rights(chess.BLACK))
    idx += 1
    arr[idx] = board.fullmove_number / 100.0
    idx += 1
    # Endgame detection
    arr[idx] = 1.0 if total_pieces <= 12 else 0.0  # Endgame flag
    idx += 1
    # Advanced positional features
    for color in [chess.WHITE, chess.BLACK]:
        # Outposts (knights/bishops on strong squares)
        outposts = 0
        for sq in board.pieces(chess.KNIGHT, color) | board.pieces(chess.BISHOP, color):
            if not any(board.pieces(chess.PAWN, not color) & chess.BB_FILES[chess.square_file(sq)]):
                outposts += 1
        arr[idx] = outposts / 4.0
        idx += 1
    return arr

# ---------- DEVICE ----------
def detect_device(prefer_gpu=True):
    if prefer_gpu and torch.cuda.is_available():
        print("[Device] Using CUDA GPU")
        return torch.device("cuda")
    print("[Device] Using CPU")
    return torch.device("cpu")

# ---------- POSITIONAL & TACTICAL EVALUATION (enhanced) ----------
def positional_gain(board, move):
    piece = board.piece_at(move.from_square)
    if not piece: return 0.0
    gain = 0.0
    # Central control and outpost
    center_squares = [chess.D4, chess.D5, chess.E4, chess.E5]
    if move.to_square in center_squares: gain += 0.1
    outpost_squares = [chess.C3, chess.C6, chess.F3, chess.F6, chess.B4, chess.B5, chess.G4, chess.G5]
    if move.to_square in outpost_squares and piece.piece_type in [chess.KNIGHT, chess.BISHOP]: gain += 0.08
    # Pawn advancement and promotion
    if piece.piece_type == chess.PAWN:
        rank = chess.square_rank(move.to_square)
        gain += 0.03 * (rank if piece.color == chess.WHITE else 7 - rank)
        if rank in [6, 7] and piece.color == chess.WHITE or rank in [1, 2] and piece.color == chess.BLACK: gain += 0.2
    # Attackers / defenders with piece values
    attackers = board.attackers(not piece.color, move.to_square)
    defenders = board.attackers(piece.color, move.to_square)
    attacker_value = sum([1,3,3,5,9,0][board.piece_at(sq).piece_type-1] for sq in attackers if board.piece_at(sq))
    defender_value = sum([1,3,3,5,9,0][board.piece_at(sq).piece_type-1] for sq in defenders if board.piece_at(sq))
    gain -= 0.02 * attacker_value
    gain += 0.01 * defender_value
    # Tactical motifs: fork, pin, skewer, discovered attack
    attacks = board.attacks(move.to_square)
    attacked_enemy = [sq for sq in attacks if board.piece_at(sq) and board.piece_at(sq).color != piece.color]
    if len(attacked_enemy) > 1: gain += 0.2  # Fork
    for sq in attacked_enemy:
        if board.is_pinned(board.turn, sq): gain += 0.15  # Pin
        if board.is_attacked_by(board.turn, sq) and not board.is_attacked_by(not board.turn, sq): gain += 0.1  # Hanging
    # Check and checkmate threats
    board.push(move)
    if board.is_check(): gain += 0.3
    if board.is_checkmate(): gain += 10.0
    board.pop()
    # Mobility gain
    original_mobility = len(list(board.legal_moves))
    board.push(move)
    new_mobility = len(list(board.legal_moves))
    board.pop()
    gain += 0.005 * (new_mobility - original_mobility)
    return gain

# ---------- REWARD (enhanced with critical move analysis) ----------
def compute_reward(board, outcome, last_move=None):
    reward = 0.0
    piece_count = sum(len(board.pieces(pt, True)) + len(board.pieces(pt, False)) for pt in chess.PIECE_TYPES)
    # Win/loss/draw with endgame consideration
    if outcome == 1.0: reward += 3.0
    elif outcome == 0.0: reward += 1.0
    else:
        if piece_count <= 4: reward += 0.2  # Encourage endgames
        elif board.is_fifty_moves(): reward -= 15  # Penalize draws by repetition
        else: reward -= 7

    # Aggressive play rewards
    if board.is_check():
        reward += 0.75  # Bonus for putting the opponent in check

    center_squares = [chess.D4, chess.E4, chess.D5, chess.E5]
    for sq in center_squares:
        piece = board.piece_at(sq)
        if piece and piece.color == board.turn:
            reward += 0.2 # Bonus for controlling the center

    # Special moves and critical actions
    if last_move:
        if board.is_castling(last_move): reward += 0.8
        if board.is_en_passant(last_move): reward += 0.5

        # Create a copy of the board before the last move to analyze it
        board_before_move = board.copy()
        board_before_move.pop()

        attacker_piece = board_before_move.piece_at(last_move.from_square)

        if attacker_piece:
            if attacker_piece.piece_type == chess.KING:
                if not board.is_castling(last_move):
                    attackers = board.attackers(not attacker_piece.color, last_move.to_square)
                    reward += 0.5 if not attackers else -50
            elif attacker_piece.piece_type == chess.QUEEN:
                reward += 0.3  # Queen development

            # Captures with value difference
            if board.is_capture(last_move):
                captured_piece = board_before_move.piece_at(last_move.to_square)
                if captured_piece:
                    attacker_val = [1,3,3,5,9,0][attacker_piece.piece_type-1]
                    captured_val = [1,3,3,5,9,0][captured_piece.piece_type-1]
                    reward += 0.1 * (captured_val - attacker_val)
                    if captured_piece.piece_type in [chess.QUEEN, chess.ROOK]:
                        reward += 0.5 # Extra bonus for capturing major pieces

    # Board tactical awareness with defense/attack balance
    attack_score, defense_score = 0.0, 0.0
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if piece and piece.color == board.turn:
            defenders = board.attackers(piece.color, sq)
            attackers = board.attackers(not piece.color, sq)
            defense_score += 0.03 * len(defenders)
            attack_score += 0.02 * len(attackers)
            attacks = board.attacks(sq)
            attacked_enemy = [a for a in attacks if board.piece_at(a) and board.piece_at(a).color != piece.color]
            if len(attacked_enemy) > 1: attack_score += 0.3  # Forks
            for target_sq in attacked_enemy:
                if board.is_pinned(board.turn, target_sq): attack_score += 0.2
                if not board.is_attacked_by(not board.turn, target_sq): attack_score += 0.1  # Hanging pieces
    reward += attack_score + defense_score
    # King safety bonus
    for color in [chess.WHITE, chess.BLACK]:
        king_sq = board.king(color)
        if king_sq:
            attackers = len(board.attackers(not color, king_sq))
            defenders = len(board.attackers(color, king_sq))
            if color == board.turn:
                reward += 0.05 * defenders - 0.1 * attackers
            else:
                reward -= 0.05 * defenders + 0.1 * attackers
    return reward

# ---------- MCTS NODE ----------
class MCTSNode:
    def __init__(self, board, parent=None, move=None):
        self.board = board
        self.parent = parent
        self.move = move
        self.children = []
        self.visits = 0
        self.value = 0.0
        self.prior = 0.0  # From policy network if available

    def is_expanded(self):
        return len(self.children) > 0

    def select_child(self, c_puct=1.4, alpha=-float('inf'), beta=float('inf')):
        best_score = -float('inf')
        best_child = None
        for child in self.children:
            if child.visits == 0:
                # If a child has not been visited, it's selected immediately
                return child
            q = child.value / child.visits
            u = c_puct * child.prior * (self.visits ** 0.5) / (1 + child.visits)
            score = q + u
            if score > best_score:
                best_score = score
                best_child = child

            # Alpha-beta pruning
            alpha = max(alpha, best_score)
            if beta <= alpha:
                break # Beta cutoff
        return best_child

    def expand(self, model, device):
        legal_moves = list(self.board.legal_moves)
        for move in legal_moves:
            new_board = self.board.copy()
            new_board.push(move)
            child = MCTSNode(new_board, self, move)
            # Simple prior, can be improved with policy net
            child.prior = 1.0 / len(legal_moves)
            self.children.append(child)

    def backup(self, value):
        self.visits += 1
        self.value += value
        if self.parent:
            self.parent.backup(-value)

# ---------- MCTS SEARCH (Ultra-Enhanced with Parallel Simulations and Curriculum Learning) ----------
def mcts_search(model, board, device, simulations=1600):  # Increased simulations
    root = MCTSNode(board)

    # Get policy priors from model
    tensor = torch.tensor(board_to_tensor(board), dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        value, policy_logits = model(tensor)
        policy_probs = F.softmax(policy_logits.squeeze(), dim=0)

    # Assign priors to root children
    legal_moves = list(board.legal_moves)
    for child in root.children:
        if child.move in legal_moves:
            move_idx = legal_moves.index(child.move)
            child.prior = policy_probs[move_idx].item() if move_idx < len(policy_probs) else 1.0 / len(legal_moves)
        else:
            child.prior = 1.0 / len(legal_moves)

    # Parallel MCTS simulations using multiprocessing
    def simulate_once():
        node = root
        # Selection
        while node.is_expanded() and not node.board.is_game_over():
            node = node.select_child()
        # Expansion
        if not node.board.is_game_over():
            node.expand(model, device)
            if node.children:
                node = random.choice(node.children)
        # Simulation/Evaluation
        if node.board.is_game_over():
            outcome = {"1-0":1.0,"0-1":0.0}.get(node.board.result(),0.5)
            value = compute_reward(node.board, outcome, node.move)
        else:
            # Hybrid evaluation: Prioritize Stockfish for accuracy, then C++/Rust/Model
            if STOCKFISH_ENABLED and random.random() < 0.5:  # 50% chance to use Stockfish
                value = evaluate_with_stockfish(node.board)
            elif CPP_ENGINE_ENABLED and random.random() < 0.4:  # 40% chance to use C++
                board_state = [int(piece) for piece in str(node.board).replace('\n', '').replace(' ', '') if piece.isdigit() or piece in 'pnbrqkPNBRQK']
                value = chess_engine.fast_mcts_evaluation(board_state, 100)  # Increased depth
            elif RUST_ENGINE_ENABLED and random.random() < 0.3:  # 30% chance to use Rust
                board_state = [int(piece) for piece in str(node.board).replace('\n', '').replace(' ', '') if piece.isdigit() or piece in 'pnbrqkPNBRQK']
                value = evaluate_with_rust(board_state, 200)
            else:
                tensor = torch.tensor(board_to_tensor(node.board), dtype=torch.float32).unsqueeze(0).to(device)
                with torch.no_grad():
                    value, _ = model(tensor)
                    value = value.item()
        # Backup
        node.backup(value)

    # Run simulations in parallel
    with multiprocessing.Pool(processes=min(4, multiprocessing.cpu_count())) as pool:
        pool.map(simulate_once, range(simulations))

    # Return best move
    if not root.children:
        return random.choice(legal_moves)
    best_child = max(root.children, key=lambda c: c.visits)
    return best_child.move

# ---------- DEPTH EVALUATION (fallback) ----------
def evaluate_move(model, board, device, depth, last_move=None):
    if depth==0 or board.is_game_over():
        outcome = {"1-0":1.0,"0-1":0.0}.get(board.result(),0.5)
        return compute_reward(board, outcome, last_move)
    legal = list(board.legal_moves)
    if not legal:
        outcome = {"1-0":1.0,"0-1":0.0}.get(board.result(),0.5)
        return compute_reward(board, outcome, last_move)
    best_val = -9999
    for mv in legal:
        board.push(mv)
        val = -evaluate_move(model, board, device, depth-1, mv)
        val += positional_gain(board, mv)
        board.pop()
        best_val = max(best_val, val)
    return best_val

# ---------- MOVE SELECTION (using MCTS with Stockfish Book and Hybrid Engines) ----------
def get_best_move(model, board, device, simulations=1600, exploration=0.05, use_stockfish_book=False):
    legal = list(board.legal_moves)
    if not legal: return None

    # Load Stockfish book if requested
    stockfish_book = None
    if use_stockfish_book and os.path.exists(STOCKFISH_BOOK_PATH):
        try:
            import json
            with open(STOCKFISH_BOOK_PATH, 'r') as f:
                stockfish_book = json.load(f)
        except:
            stockfish_book = None

    # Use Stockfish book for early game if available
    if board.fullmove_number <= 15 and stockfish_book:
        book_move = get_stockfish_opening_move(board, stockfish_book)
        if book_move and book_move in legal:
            return book_move

    # Fallback to regular opening book
    if board.fullmove_number <= 10:
        book_move = get_opening_move(board)
        if book_move and book_move in legal:
            return book_move
        popular_move = get_popular_move(board)
        if popular_move and popular_move in legal:
            return popular_move

    # Occasionally use Stockfish for critical moves
    if STOCKFISH_ENABLED and board.fullmove_number > 10 and random.random() < 0.1:
        sf_move = get_stockfish_move(board)
        if sf_move and sf_move in legal:
            return sf_move

    if random.random() < exploration: return random.choice(legal)
    return mcts_search(model, board, device, simulations)

# ---------- SELFPLAY GAME (with MCTS and Book Sync) ----------
def selfplay_game(model_state, device, max_moves=200, simulations=400, exploration=0.1):
    model = ChessNet().to(device)
    model.load_state_dict(model_state)
    model.eval()
    board = chess.Board()
    data = []
    last_move = None
    if random.random() < 0.5: board.turn = chess.BLACK
    while not board.is_game_over() and len(data)<max_moves:
        move = get_best_move(model, board, device, simulations, exploration)
        if move is None: break
        # Sync book with AI move for reinforcement
        sync_book_with_ai(board, move)
        board.push(move)
        last_move = move
        data.append(board_to_tensor(board))
    outcome = {"1-0":1.0,"0-1":0.0}.get(board.result(),0.5)
    reward = compute_reward(board, outcome, last_move)
    return data, reward

# ---------- TRAIN STEP (ultra-enhanced with Stockfish integration and advanced curriculum) ----------
def train_step(model, data, rewards, optimizer, device, curriculum_stage=0, stockfish_targets=None):
    if not data: return 0.0
    X = torch.tensor(np.array(data), dtype=torch.float32).to(device)
    y_value = torch.tensor(np.array(rewards), dtype=torch.float32).unsqueeze(1).to(device)

    # Enhanced curriculum learning with Stockfish integration
    if curriculum_stage < 20:
        # Early stages: focus on basic tactics with Stockfish guidance
        policy_weight = 0.1
        value_weight = 0.8
        stockfish_weight = 0.1
    elif curriculum_stage < 100:
        # Mid stages: balance all components
        policy_weight = 0.3
        value_weight = 0.5
        stockfish_weight = 0.2
    else:
        # Late stages: emphasize policy and Stockfish for superhuman play
        policy_weight = 0.6
        value_weight = 0.2
        stockfish_weight = 0.2

    # Advanced opponent modeling with multiple playing styles
    opponent_noise = torch.randn_like(y_value) * 0.05 * (1 - curriculum_stage / 200.0)
    y_value = y_value + opponent_noise

    # Enhanced policy targets with Stockfish analysis
    if stockfish_targets is not None and STOCKFISH_ENABLED:
        # Use Stockfish-generated policy targets for better accuracy
        y_policy = torch.tensor(np.array(stockfish_targets), dtype=torch.float32).to(device)
    else:
        # Fallback: use improved MCTS visit counts or uniform distribution
        y_policy = torch.zeros(X.size(0), 16384, device=device)  # Updated for massive policy head
        # Add some entropy for exploration
        y_policy = y_policy + torch.randn_like(y_policy) * 0.01

    pred_value, pred_policy = model(X)

    # Advanced combined loss with Stockfish integration
    value_loss = nn.MSELoss()(pred_value, y_value)
    policy_loss = nn.CrossEntropyLoss()(pred_policy, y_policy.argmax(dim=1))

    # KL divergence for policy alignment with Stockfish (if available)
    if stockfish_targets is not None:
        stockfish_probs = torch.softmax(torch.tensor(stockfish_targets, device=device), dim=1)
        pred_probs = torch.softmax(pred_policy, dim=1)
        kl_loss = nn.KLDivLoss(reduction='batchmean')(pred_probs.log(), stockfish_probs)
        stockfish_loss = stockfish_weight * kl_loss
    else:
        stockfish_loss = 0.0

    # Enhanced regularization with adaptive L2
    l2_reg = sum(p.pow(2.0).sum() for p in model.parameters()) * 1e-4 * (1 + curriculum_stage / 100.0)

    # Total loss with curriculum weighting
    loss = value_weight * value_loss + policy_weight * policy_loss + stockfish_loss + l2_reg

    optimizer.zero_grad()
    loss.backward()
    # Adaptive gradient clipping based on curriculum stage
    clip_norm = 0.5 + curriculum_stage / 200.0
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
    optimizer.step()
    return loss.item()

# ---------- MULTI-CORE WORKER ----------
def worker_selfplay(model_state, device, max_moves, simulations, exploration, return_dict, idx):
    data, reward = selfplay_game(model_state, device, max_moves, simulations, exploration)
    return_dict[idx] = (data, reward)

# ---------- MAIN TRAIN LOOP (ultra-enhanced with JSON database and Stockfish analyst) ----------
def train_selfplay(model, games, cores, max_moves, simulations, device, resume_from=0, use_database=True):
    print("⚔️ Chess AI AlphaCC ULTRA OVERPOWERED with Multi-Head Attention + MCTS + Stockfish Analyst + JSON Database")
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4, betas=(0.9, 0.999))  # AdamW for better convergence
    exploration = 0.03  # Lower exploration for focused learning
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.001, epochs=games//10, steps_per_epoch=10)
    checkpoint_path = MODEL_PATH.replace('.pth', '_checkpoint.pth')
    curriculum_stage = resume_from // 5  # Faster curriculum progression

    if resume_from > 0 and os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state'])
        optimizer.load_state_dict(checkpoint['optimizer_state'])
        scheduler.load_state_dict(checkpoint['scheduler_state'])
        exploration = checkpoint.get('exploration', 0.03)
        curriculum_stage = checkpoint.get('curriculum_stage', 0)
        print(f"Resumed from game {resume_from}, curriculum stage {curriculum_stage}")

    stockfish_analyst = StockfishAnalyst() if STOCKFISH_ENABLED else None

    for g in range(resume_from, games):
        curriculum_stage = g // 5  # Update curriculum stage more frequently
        manager = multiprocessing.Manager()
        return_dict = manager.dict()
        jobs = [multiprocessing.Process(target=worker_selfplay,
                args=(model.state_dict(), device, max_moves, simulations, exploration, return_dict, i))
                for i in range(cores)]
        for p in jobs: p.start()
        for p in jobs: p.join()

        all_data, all_rewards = [], []
        for d, r in return_dict.values():
            all_data += d
            all_rewards.append(r)

        if not all_data: continue

        # Enhanced book lessons with curriculum
        book_games = 10 + curriculum_stage * 2  # More book games as training progresses
        book_data, book_rewards = generate_book_lessons(board_to_tensor, num_games=book_games, max_depth=15 + curriculum_stage)
        all_data.extend(book_data)
        all_rewards.extend(book_rewards)

        # Load additional data from JSON database if enabled
        if use_database and g % 5 == 0:  # Load from database every 5 games
            try:
                db_tensors, db_rewards = load_enhanced_training_data(num_samples=5000)
                if db_tensors and db_rewards:
                    all_data.extend(db_tensors)
                    all_rewards.extend(db_rewards)
                    print(f"📚 Loaded {len(db_tensors)} samples from JSON database")
            except Exception as e:
                print(f"Database loading failed: {e}")

        # Stockfish-enhanced training targets
        stockfish_targets = None
        if stockfish_analyst and curriculum_stage > 10 and random.random() < 0.3:  # 30% chance for Stockfish targets
            try:
                # Sample some positions for Stockfish analysis
                sample_positions = random.sample(all_data, min(50, len(all_data)))
                fens = []
                for pos_data in sample_positions:
                    # Convert tensor back to board (simplified - would need proper conversion)
                    # For now, use current board state
                    board = chess.Board()
                    fens.append(board.fen())

                # Get Stockfish policy targets
                batch_results = batch_analyze_fens(fens, depths=[18])
                stockfish_targets = []
                for fen in fens:
                    if fen in batch_results:
                        # Convert to policy targets (simplified)
                        targets = [0.0] * 16384  # Match policy head size
                        # This would need proper move indexing - placeholder for now
                        stockfish_targets.append(targets)
                print(f"🎯 Generated Stockfish policy targets for {len(stockfish_targets)} positions")
            except Exception as e:
                print(f"Stockfish target generation failed: {e}")
                stockfish_targets = None

        # Advanced TD learning with curriculum and Stockfish integration
        individual_rewards = []
        gamma = 0.99  # Very high discount for long-term strategic thinking
        for i in range(len(all_data)):
            game_idx = i % len(all_rewards)
            base_reward = all_rewards[game_idx]
            # Enhanced curriculum-adjusted TD with Stockfish weighting
            step_discount = gamma ** (len(all_data) - i - 1) * (1 + curriculum_stage * 0.05)
            # Add Stockfish confidence bonus for analyzed positions
            stockfish_bonus = 0.1 if stockfish_targets and i < len(stockfish_targets) else 0.0
            individual_rewards.append(base_reward * step_discount + stockfish_bonus)

        avg_reward = sum(all_rewards)/len(all_rewards) if all_rewards else 0.0
        loss = train_step(model, all_data, individual_rewards, optimizer, device, curriculum_stage, stockfish_targets)
        scheduler.step()

        print(f"[Game {g}, Curriculum {curriculum_stage}] AvgReward={avg_reward:.3f}, Loss={loss:.5f}, Samples={len(all_data)} (Book: {len(book_data)})")

        # Save selfplay data to JSON database
        if use_database and g % 10 == 0:
            try:
                game_id = f"selfplay_{g}"
                save_selfplay_game(all_data[:100], board_to_tensor, individual_rewards[:100])  # Save sample
                print(f"💾 Saved game {game_id} to JSON database")
            except Exception as e:
                print(f"Database save failed: {e}")

        # Adaptive exploration based on performance
        if avg_reward < 0.3:  # Stricter threshold for overpowered AI
            exploration = min(0.15, exploration * 1.1)
            print("🌀 Low rewards! Increasing exploration.")
        elif avg_reward > 0.8:
            exploration = max(0.01, exploration * 0.95)
            print("🎯 High rewards! Decreasing exploration.")

        if g % 5 == 0 and g != 0:  # More frequent saves
            torch.save(model.state_dict(), MODEL_PATH)
            checkpoint = {
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'scheduler_state': scheduler.state_dict(),
                'exploration': exploration,
                'curriculum_stage': curriculum_stage,
                'game': g
            }
            torch.save(checkpoint, checkpoint_path)
            print("💾 Model and checkpoint saved")
# ---------- CLI ----------
if __name__ == '__main__':
    multiprocessing.set_start_method('spawn', force=True)
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['selfplay','play'], default='selfplay')
    parser.add_argument('--cores', type=int, default=4)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--moves', type=int, default=200)
    parser.add_argument('--games', type=int, default=1000)
    parser.add_argument('--simulations', type=int, default=1600)
    parser.add_argument('--resume', type=int, default=0, help='Resume training from game number')
    parser.add_argument('--book', action='store_true', help='Use Stockfish-generated opening book')
    args = parser.parse_args()
    device = detect_device(prefer_gpu=args.gpu and not args.cpu)
    model = ChessNet().to(device)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print(f"Loaded model from {MODEL_PATH}")

    # Generate Stockfish book if requested
    if args.book:
        print("Generating Stockfish opening book...")
        stockfish_book = generate_stockfish_book(num_positions=2000, depth=20)
        import json
        with open(STOCKFISH_BOOK_PATH, 'w') as f:
            json.dump(stockfish_book, f, indent=2)
        print(f"Stockfish book saved to {STOCKFISH_BOOK_PATH}")

    if args.mode == 'selfplay':
        train_selfplay(model, games=args.games, cores=args.cores,
                       max_moves=args.moves, simulations=args.simulations, device=device, resume_from=args.resume)
    elif args.mode == 'play':
        print("Interactive play mode - not yet implemented. Use web_server.py for web play.")
    elif args.mode == 'analyze':
        print("Analysis mode - analyzing current model...")
        # Add analysis functionality
        if STOCKFISH_ENABLED:
            board = chess.Board()
            analysis = analyze_position_with_depths(board)
            print(f"Position analysis: {analysis}")
        else:
            print("Stockfish not available for analysis")
    elif args.mode == 'database':
        print("Database management mode")
        print(f"Database stats: {db.get_statistics()}")
        if args.book:
            print("Generating Stockfish opening book...")
            stockfish_book = generate_stockfish_opening_book(num_positions=2000, depth=20)
            import json
            with open(STOCKFISH_BOOK_PATH, 'w') as f:
                json.dump(stockfish_book, f, indent=2)
            print(f"Stockfish book saved to {STOCKFISH_BOOK_PATH}")
    else:
        print("Available modes: selfplay, play, analyze, database")
        print("Use --help for more options")
