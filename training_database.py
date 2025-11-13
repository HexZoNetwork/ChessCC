"""
JSON Training Database for Chess AI AlphaCC
Handles storage and retrieval of training data with Stockfish analysis
Supports fast loading, querying, and integration with a training pipeline
"""
import chess.pgn
import json
import os
import chess
import numpy as np
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from stockfish_module import evaluate_with_stockfish, get_stockfish_move, StockfishOnlineEvaluator
import hashlib

# Database configuration
DB_DIR = "training_db"
DB_FILE = os.path.join(DB_DIR, "chess_training_data.json")
METADATA_FILE = os.path.join(DB_DIR, "metadata.json")
STOCKFISH_ANALYSIS_FILE = os.path.join(DB_DIR, "stockfish_analysis.json")

# Ensure directory exists
os.makedirs(DB_DIR, exist_ok=True)

class TrainingDatabase:
    def __init__(self, max_positions_per_game: int = 100, analysis_depth: int = 18):
        self.max_positions_per_game = max_positions_per_game
        self.analysis_depth = analysis_depth
        self.stockfish = StockfishOnlineEvaluator(depth=analysis_depth)
        self.data: List[Dict] = []
        self.metadata: Dict = {}
        self._load_metadata()
        self._load_data()

    def _load_metadata(self):
        """Load database metadata."""
        if os.path.exists(METADATA_FILE):
            with open(METADATA_FILE, 'r') as f:
                self.metadata = json.load(f)
        else:
            self.metadata = {
                "total_games": 0,
                "total_positions": 0,
                "last_updated": datetime.now().isoformat(),
                "stockfish_depth": self.analysis_depth,
                "features": ["fen", "board_tensor", "move", "reward", "stockfish_eval", "stockfish_top_moves", "game_id", "move_number"]
            }
            self._save_metadata()

    def _save_metadata(self):
        """Save database metadata."""
        self.metadata["last_updated"] = datetime.now().isoformat()
        with open(METADATA_FILE, 'w') as f:
            json.dump(self.metadata, f, indent=2)

    def _load_data(self):
        """Load training data from JSON."""
        if os.path.exists(DB_FILE):
            with open(DB_FILE, 'r') as f:
                self.data = json.load(f)
            self.metadata["total_positions"] = len(self.data)
        else:
            self.data = []

    def _save_data(self):
        """Save training data to JSON."""
        with open(DB_FILE, 'w') as f:
            json.dump(self.data, f, indent=1)  # Compact save for performance
        self.metadata["total_positions"] = len(self.data)
        self._save_metadata()

    def save_game_data(
        self,
        game_id: str,
        positions: List[Dict],
        board_to_tensor_func,
        rewards: List[float],
        analyze_with_stockfish: bool = True
    ) -> bool:
        """
        Save a complete game to the database with optional Stockfish analysis.

        Args:
            game_id: Unique identifier for the game
            positions: List of board states (FEN or dict)
            board_to_tensor_func: Function to convert board to tensor
            rewards: List of rewards for each position
            analyze_with_stockfish: Whether to run Stockfish analysis
        """
        if len(positions) != len(rewards):
            raise ValueError("Positions and rewards must have the same length")

        game_data = []
        for i, (pos, reward) in enumerate(zip(positions, rewards)):
            if isinstance(pos, chess.Board):
                fen = pos.fen()
                tensor = board_to_tensor_func(pos)
            else:
                fen = pos.get("fen", "")
                tensor = np.array(pos.get("tensor", [0.0] * 1400))  # Default tensor size

            entry = {
                "fen": fen,
                "board_tensor": tensor.tolist(),  # Convert to list for JSON
                "reward": float(reward),
                "game_id": game_id,
                "move_number": i + 1,
                "timestamp": datetime.now().isoformat(),
                "stockfish_eval": None,
                "stockfish_top_moves": None,
                "depth": self.analysis_depth if analyze_with_stockfish else 0
            }

            # Run Stockfish analysis if requested
            if analyze_with_stockfish:
                try:
                    board = chess.Board(fen)
                    sf_eval = evaluate_with_stockfish(board)
                    sf_top_moves = get_stockfish_move(board, top_moves=3)
                    entry["stockfish_eval"] = float(sf_eval)
                    entry["stockfish_top_moves"] = [move.uci() for move in sf_top_moves] if sf_top_moves else None
                except Exception as e:
                    print(f"Stockfish analysis failed for position {i}: {e}")
                    entry["stockfish_eval"] = 0.0
                    entry["stockfish_top_moves"] = None

            game_data.append(entry)

        # Add to database (limit per game)
        self.data.extend(game_data[:self.max_positions_per_game])
        self.metadata["total_games"] += 1
        self._save_data()
        return True

    def import_pgn_file(self, pgn_file: str, board_to_tensor_func):
        """
        Import a PGN file into the training database.

        Args:
            pgn_file: Path to the PGN file
            board_to_tensor_func: Function to convert board to tensor
        """
        with open(pgn_file) as pgn:
            while True:
                game = chess.pgn.read_game(pgn)
                if game is None:
                    break

                game_id = game.headers.get("Event", "") + "_" + game.headers.get("Date", "")
                board = game.board()
                positions = []
                for move in game.mainline_moves():
                    board.push(move)
                    positions.append(board.copy())

                # For simplicity, assign a reward of 1.0 for a win, 0.5 for a draw, and 0.0 for a loss
                result = game.headers.get("Result")
                if result == "1-0":
                    rewards = [1.0] * len(positions)
                elif result == "0-1":
                    rewards = [0.0] * len(positions)
                else:
                    rewards = [0.5] * len(positions)

                self.save_game_data(game_id, positions, board_to_tensor_func, rewards)
    def load_training_data(
        self,
        num_samples: Optional[int] = None,
        filter_by_reward: Optional[Tuple[float, float]] = None,
        include_stockfish_analysis: bool = True
    ) -> Tuple[List[np.ndarray], List[float]]:
        """
        Load training data for model training.

        Args:
            num_samples: Maximum number of samples to load
            filter_by_reward: Tuple (min_reward, max_reward) to filter
            include_stockfish_analysis: Only load positions with Stockfish data

        Returns:
            tensors: List of board tensors
            rewards: Corresponding rewards (enhanced with Stockfish if available)
        """
        if not self.data:
            return [], []

        filtered_data = self.data.copy()

        # Apply filters
        if include_stockfish_analysis:
            filtered_data = [d for d in filtered_data if d["stockfish_eval"] is not None]

        if filter_by_reward:
            min_r, max_r = filter_by_reward
            filtered_data = [d for d in filtered_data if min_r <= d["reward"] <= max_r]

        if num_samples:
            filtered_data = filtered_data[:num_samples]

        tensors = [np.array(d["board_tensor"]) for d in filtered_data]
        rewards = []

        for d in filtered_data:
            # Combine AI reward with Stockfish evaluation for a better training signal
            ai_reward = d["reward"]
            sf_eval = d["stockfish_eval"] or 0.0
            combined_reward = (ai_reward + sf_eval * 0.7) / 2.0  # Weighted combination
            rewards.append(combined_reward)

        return tensors, rewards

    def query_positions(
        self,
        fen_pattern: str = "",
        game_id: Optional[str] = None,
        min_reward: float = -float('inf'),
        max_reward: float = float('inf')
    ) -> List[Dict]:
        """
        Query positions from the database.

        Args:
            fen_pattern: Partial FEN to match
            game_id: Specific game ID
            min_reward, max_reward: Reward range

        Returns:
            List of matching position dictionaries
        """
        results = []
        for entry in self.data:
            if game_id and entry["game_id"] != game_id:
                continue
            if not (min_reward <= entry["reward"] <= max_reward):
                continue
            if fen_pattern and fen_pattern not in entry["fen"]:
                continue
            results.append(entry)
        return results

    def analyze_batch_with_stockfish(
        self,
        fens: List[str],
        depth: int = 20,
        batch_size: int = 10
    ) -> Dict[str, Dict]:
        """
        Analyze a batch of FEN positions with Stockfish.

        Args:
            fens: List of FEN strings
            depth: Stockfish analysis depth
            batch_size: Process in batches to avoid API limits

        Returns:
            Dictionary of FEN -> analysis results
        """
        results = {}
        self.stockfish.depth = depth

        for i in range(0, len(fens), batch_size):
            batch = fens[i:i + batch_size]
            for fen in batch:
                try:
                    board = chess.Board(fen)
                    eval_score = evaluate_with_stockfish(board)
                    top_moves = get_stockfish_move(board, top_moves=3)

                    results[fen] = {
                        "evaluation": float(eval_score),
                        "top_moves": [move.uci() for move in top_moves] if top_moves else None,
                        "depth": depth,
                        "analyzed_at": datetime.now().isoformat()
                    }

                    # Update existing entries in the database
                    for entry in self.data:
                        if entry["fen"] == fen and entry["stockfish_eval"] is None:
                            entry["stockfish_eval"] = float(eval_score)
                            entry["stockfish_top_moves"] = [move.uci() for move in top_moves] if top_moves else None
                            entry["depth"] = depth

                except Exception as e:
                    print(f"Analysis failed for {fen}: {e}")
                    results[fen] = {"error": str(e)}

            # Save updated data after each batch
            self._save_data()

        # Save analysis results separately
        analysis_file = STOCKFISH_ANALYSIS_FILE
        if os.path.exists(analysis_file):
            with open(analysis_file, 'r') as f:
                existing = json.load(f)
            existing.update(results)
            results = existing
        with open(analysis_file, 'w') as f:
            json.dump(results, f, indent=2)

        return results

    def generate_training_set_from_games(
        self,
        num_games: int = 100,
        positions_per_game: int = 50,
        stockfish_analysis: bool = True
    ) -> Tuple[List[np.ndarray], List[float]]:
        """
        Generate a balanced training set from stored games.

        Args:
            num_games: Number of games to sample from
            positions_per_game: Positions to sample per game
            stockfish_analysis: Include Stockfish-enhanced rewards

        Returns:
            tensors, enhanced_rewards
        """
        if self.metadata["total_games"] == 0:
            print("No games in database. Run selfplay first.")
            return [], []

        # Sample games
        game_ids = list(set(d["game_id"] for d in self.data))
        sampled_games = random.sample(game_ids, min(num_games, len(game_ids)))

        all_tensors = []
        all_rewards = []

        for game_id in sampled_games:
            game_positions = [d for d in self.data if d["game_id"] == game_id]
            sampled_positions = random.sample(game_positions, min(positions_per_game, len(game_positions)))

            for pos in sampled_positions:
                all_tensors.append(np.array(pos["board_tensor"]))

                # Enhanced reward calculation
                ai_reward = pos["reward"]
                sf_eval = pos["stockfish_eval"] or 0.0
                move_number = pos["move_number"]

                # Curriculum: higher weight on critical positions
                curriculum_weight = 1.0 + (move_number / 50.0) * 0.5  # Increase weight for later moves

                enhanced_reward = ai_reward * curriculum_weight + sf_eval * 0.3
                all_rewards.append(enhanced_reward)

        return all_tensors, all_rewards

    def clear_database(self):
        """Clear all training data."""
        self.data = []
        self.metadata["total_games"] = 0
        self.metadata["total_positions"] = 0
        if os.path.exists(DB_FILE):
            os.remove(DB_FILE)
        if os.path.exists(STOCKFISH_ANALYSIS_FILE):
            os.remove(STOCKFISH_ANALYSIS_FILE)
        self._save_metadata()
        print("Database cleared.")

    def get_statistics(self) -> Dict:
        """Get database statistics."""
        games_per_id = {}
        rewards_by_game = defaultdict(list)

        for entry in self.data:
            game_id = entry["game_id"]
            games_per_id[game_id] = games_per_id.get(game_id, 0) + 1
            rewards_by_game[game_id].append(entry["reward"])

        stats = {
            "total_positions": len(self.data),
            "total_games": self.metadata["total_games"],
            "avg_positions_per_game": len(self.data) / self.metadata["total_games"] if self.metadata["total_games"] > 0 else 0,
            "positions_with_stockfish": sum(1 for d in self.data if d["stockfish_eval"] is not None),
            "avg_reward": np.mean([d["reward"] for d in self.data]) if self.data else 0,
            "games_distribution": {k: v for k, v in games_per_id.items() if v > 0},
            "reward_variance": np.var([d["reward"] for d in self.data]) if self.data else 0
        }

        return stats

    def export_to_json(self, output_file: str = "exported_training_data.json"):
        """Export database to JSON file."""
        export_data = {
            "metadata": self.metadata,
            "positions": self.data
        }
        with open(output_file, 'w') as f:
            json.dump(export_data, f, indent=2)
        print(f"Exported {len(self.data)} positions to {output_file}")

# Global database instance
db = TrainingDatabase()

# Utility functions for easy integration
def save_selfplay_game(game_data, board_to_tensor, rewards):
    """Convenience function to save selfplay game data."""
    return db.save_game_data("selfplay_" + hashlib.md5(str(game_data).encode()).hexdigest()[:8],
                            game_data, board_to_tensor, rewards)

def load_enhanced_training_data(num_samples=10000):
    """Load enhanced training data with Stockfish analysis."""
    return db.load_training_data(num_samples=num_samples, include_stockfish_analysis=True)

if __name__ == "__main__":
    # Example usage
    print("Chess Training Database Initialized")
    print(f"Database path: {DB_DIR}")
    print(f"Current stats: {db.get_statistics()}")

    # Example: Generate sample data (for testing)
    # Note: This requires a board_to_tensor function from main.py
    pass
