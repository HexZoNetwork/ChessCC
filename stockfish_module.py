"""
Stockfish Online API Integration Module for Chess AI AlphaCC
Provides access to Stockfish online engine for evaluation and move suggestions.
"""

import chess
import random
import requests
import json

STOCKFISH_API_URL = "https://stockfish.online/api/s/v2.php"

class StockfishOnlineEvaluator:
    def __init__(self, depth=12):
        self.depth = depth

    def _query_api(self, fen, mode="eval"):
        """Query the Stockfish online API."""
        params = {
            "fen": fen,
            "depth": self.depth
        }
        try:
            response = requests.get(STOCKFISH_API_URL, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            return data
        except (requests.RequestException, json.JSONDecodeError) as e:
            print(f"Stockfish API error: {e}")
            return None

    def evaluate_position(self, board):
        """Evaluate the current board position using Stockfish online."""
        data = self._query_api(board.fen(), "eval")
        if data and "evaluation" in data:
            eval_value = data["evaluation"]
            if isinstance(eval_value, int):
                # Centipawn evaluation, normalize to [-1, 1]
                return eval_value / 10000.0
            elif isinstance(eval_value, str) and eval_value.startswith("#"):
                # Mate in X moves
                mate_in = int(eval_value[1:])
                sign = 1 if mate_in > 0 else -1
                return sign * (1.0 - 0.1 * abs(mate_in))
        return 0.0

    def get_best_move(self, board):
        """Get the best move from Stockfish online."""
        data = self._query_api(board.fen(), "bestmove")
        if data and "bestmove" in data:
            return chess.Move.from_uci(data["bestmove"])
        return None

    def get_top_moves(self, board, num_moves=3):
        """Get top N moves from Stockfish online."""
        data = self._query_api(board.fen(), "topmoves")
        if data and "topmoves" in data:
            moves = []
            for move_data in data["topmoves"][:num_moves]:
                if "move" in move_data:
                    moves.append(chess.Move.from_uci(move_data["move"]))
            return moves
        return []

# Fallback if API not available
def dummy_evaluate(board):
    """Dummy evaluation for when Stockfish API is not available."""
    return random.uniform(-0.5, 0.5)

def dummy_best_move(board):
    """Dummy best move."""
    legal = list(board.legal_moves)
    return random.choice(legal) if legal else None

# Global evaluator
stockfish_eval = StockfishOnlineEvaluator()

def evaluate_with_stockfish(board):
    """Evaluate board using Stockfish online or fallback."""
    try:
        return stockfish_eval.evaluate_position(board)
    except:
        return dummy_evaluate(board)

def get_stockfish_move(board):
    """Get move from Stockfish online or fallback."""
    try:
        return stockfish_eval.get_best_move(board)
    except:
        return dummy_best_move(board)
