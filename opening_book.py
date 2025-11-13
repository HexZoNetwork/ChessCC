"""
Opening Book Library for Chess AI AlphaCC
Contains popular openings, gambits, and common moves.
Enhanced with Stockfish integration for dynamic book generation.
"""

import chess
import random
import argparse
from stockfish_module import get_stockfish_move, evaluate_with_stockfish

# Opening book as a dictionary: FEN -> list of (move_uci, weight)
OPENING_BOOK = {
    # Starting position
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1": [
        ("e2e4", 0.4), ("d2d4", 0.3), ("g1f3", 0.15), ("c2c4", 0.1), ("b1c3", 0.05)
    ],
    # After e4
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1": [
        ("e7e5", 0.35), ("c7c5", 0.25), ("e7e6", 0.2), ("c7c6", 0.1), ("g8f6", 0.1)
    ],
    # Sicilian Defense
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6 0 2": [
        ("g1f3", 0.4), ("b1c3", 0.3), ("c2c3", 0.2), ("d2d4", 0.1)
    ],
    # King's Gambit (gambit example)
    "rnbqkbnr/pppp1ppp/8/4p3/4PP2/8/PPPP2PP/RNBQKBNR b KQkq f3 0 2": [
        ("d7d6", 0.3), ("g8f6", 0.25), ("f8c5", 0.2), ("d8h4", 0.15), ("b8c6", 0.1)
    ],
    # Queen's Gambit
    "rnbqkbnr/ppp1pppp/8/3p4/2PP4/8/PP2PPPP/RNBQKBNR b KQkq d3 0 2": [
        ("d5c4", 0.4), ("g8f6", 0.3), ("c7c6", 0.2), ("e7e6", 0.1)
    ],
    # Add more entries as needed...
}

# Gambits dictionary: opening name -> list of moves
GAMBIT_BOOK = {
    "King's Gambit": ["e2e4", "e7e5", "f2f4"],
    "Queen's Gambit": ["d2d4", "d7d5", "c2c4"],
    "Benoni Gambit": ["d2d4", "g8f6", "c2c4", "c7c5", "d4d5", "b7b5"],
    # Add more gambits...
}

def get_opening_move(board, book=OPENING_BOOK):
    """Get a move from the opening book based on current FEN."""
    fen = board.fen()
    if fen in book:
        moves = book[fen]
        # Weighted random selection
        total_weight = sum(w for _, w in moves)
        r = random.uniform(0, total_weight)
        cumulative = 0
        for move_uci, weight in moves:
            cumulative += weight
            if r <= cumulative:
                return chess.Move.from_uci(move_uci)
    return None

def is_gambit(board, gambit_name):
    """Check if the current position matches a gambit."""
    if gambit_name not in GAMBIT_BOOK:
        return False
    # Simple check: if the last few moves match the gambit
    # For simplicity, check if board has the gambit moves in history
    gambit_moves = [chess.Move.from_uci(m) for m in GAMBIT_BOOK[gambit_name]]
    board_copy = chess.Board()
    for move in gambit_moves:
        if move in board.legal_moves:
            board_copy.push(move)
        else:
            return False
    return True

def get_popular_move(board):
    """Fallback to popular moves if no book match."""
    # Simple heuristics for popular moves
    if board.fullmove_number <= 10:
        center_moves = [m for m in board.legal_moves if m.to_square in [chess.E4, chess.E5, chess.D4, chess.D5]]
        if center_moves:
            return random.choice(center_moves)
        # Develop knights/bishops
        develop_moves = [m for m in board.legal_moves if board.piece_at(m.from_square).piece_type in [chess.KNIGHT, chess.BISHOP]]
        if develop_moves:
            return random.choice(develop_moves)
    return None

# Lesson Module: Generate training data from book
def generate_book_lessons(board_to_tensor_func, num_games=100, max_depth=10):
    """Generate training data from opening book for lesson module."""
    data = []
    rewards = []
    for _ in range(num_games):
        board = chess.Board()
        game_data = []
        while not board.is_game_over() and board.fullmove_number <= max_depth:
            move = get_opening_move(board)
            if not move:
                move = get_popular_move(board)
            if not move:
                break
            board.push(move)
            game_data.append(board_to_tensor_func(board))
        # Assign reward based on book quality (simulate good opening)
        reward = 1.0 if len(game_data) >= max_depth // 2 else 0.5
        rewards.extend([reward] * len(game_data))
        data.extend(game_data)
    return data, rewards

# Sync with AI: During gameplay, reinforce book moves
def sync_book_with_ai(board, ai_move, book=OPENING_BOOK):
    """Update book weights based on AI performance (simple reinforcement)."""
    fen = board.fen()
    if fen in book:
        # If AI chose a book move, slightly increase its weight
        ai_uci = ai_move.uci()
        for i, (move_uci, weight) in enumerate(book[fen]):
            if move_uci == ai_uci:
                book[fen][i] = (move_uci, min(1.0, weight + 0.01))  # Small boost
                break
    # Optionally, add new positions if not in book
    # For now, keep it simple

# Load from file if exists (optional)
def load_book_from_file(filepath):
    """Load opening book from a text file: FEN|move_uci,weight;move_uci,weight"""
    book = {}
    try:
        with open(filepath, 'r') as f:
            for line in f:
                if '|' in line:
                    fen, moves_str = line.strip().split('|')
                    moves = []
                    for m in moves_str.split(';'):
                        if ',' in m:
                            uci, w = m.split(',')
                            moves.append((uci, float(w)))
                    book[fen] = moves
    except FileNotFoundError:
        pass
    return book

# Example: load_book_from_file("opening_book.txt")

# Stockfish-enhanced opening and gambit book generation
def generate_stockfish_opening_book(num_positions=5000, depth=25, max_moves_per_pos=8, include_gambits=True):
    """Generate comprehensive opening book using Stockfish for move evaluation and selection."""
    print("Generating Stockfish-enhanced opening and gambit book...")
    book = {}
    board = chess.Board()

    # Define key opening lines and gambits to explore deeply
    opening_lines = [
        [],  # Starting position
        ["e2e4"], ["d2d4"], ["g1f3"], ["c2c4"], ["b1c3"],  # Basic first moves
        ["e2e4", "e7e5"], ["e2e4", "c7c5"], ["e2e4", "e7e6"], ["e2e4", "g8f6"],  # Common responses
        ["d2d4", "d7d5"], ["d2d4", "g8f6"], ["d2d4", "d7d6"],
        ["e2e4", "e7e5", "f2f4"],  # King's Gambit
        ["d2d4", "d7d5", "c2c4"],  # Queen's Gambit
        ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6"],  # Sicilian Najdorf
        ["d2d4", "g8f6", "c2c4", "c7c5", "d4d5", "b7b5"],  # Benoni Gambit
    ]

    if include_gambits:
        gambit_lines = [
            ["e2e4", "e7e5", "f2f4"],  # King's Gambit
            ["d2d4", "d7d5", "c2c4"],  # Queen's Gambit
            ["d2d4", "g8f6", "c2c4", "c7c5", "d4d5", "b7b5"],  # Benoni Gambit
            ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"],  # Italian Game
            ["e2e4", "e7e5", "g1f3", "b8c6", "b1c3", "g8f6", "f1c4", "f8c5", "c3d5"],  # Scotch Gambit
        ]
        opening_lines.extend(gambit_lines)

    def explore_position(board, depth_left, book, visited, is_gambit=False):
        fen = board.fen()
        if depth_left == 0 or board.is_game_over() or fen in visited:
            return
        visited.add(fen)

        # Get top moves from Stockfish with higher depth for accuracy
        try:
            from stockfish_module import StockfishOnlineEvaluator
            evaluator = StockfishOnlineEvaluator(depth=min(depth, 15))  # Higher depth for openings
            top_moves = evaluator.get_top_moves(board, max_moves_per_pos)
        except Exception as e:
            print(f"Stockfish error: {e}")
            # Fallback to random legal moves
            legal_moves = list(board.legal_moves)
            top_moves = random.sample(legal_moves, min(max_moves_per_pos, len(legal_moves)))

        if not top_moves:
            return

        # Evaluate each move and assign weights based on Stockfish evaluation
        move_weights = []
        for move in top_moves:
            board.push(move)
            try:
                eval_score = evaluate_with_stockfish(board)
                # Convert evaluation to weight (higher eval = higher weight)
                # Boost gambit moves slightly for aggression
                weight = max(0.05, 0.5 + eval_score + (0.1 if is_gambit else 0))
            except:
                weight = 0.5  # Default weight
            board.pop()
            move_weights.append((move.uci(), weight))

        # Normalize weights to sum to 1
        total_weight = sum(w for _, w in move_weights)
        normalized_moves = [(uci, w / total_weight) for uci, w in move_weights]

        book[fen] = normalized_moves

        # Recursively explore with priority on main lines
        explore_moves = top_moves[:4] if board.fullmove_number <= 6 else top_moves[:2]  # Deeper exploration early
        for move in explore_moves:
            board.push(move)
            explore_position(board, depth_left - 1, book, visited, is_gambit)
            board.pop()

    visited = set()

    # Explore starting position and key lines
    explore_position(board, depth, book, visited, False)

    # Explore specific opening lines deeply
    for line in opening_lines:
        temp_board = chess.Board()
        for move_uci in line:
            move = chess.Move.from_uci(move_uci)
            if move in temp_board.legal_moves:
                temp_board.push(move)
            else:
                break
        is_gambit_line = any("f4" in m or "b5" in m or "d5" in m for m in line)  # Simple gambit detection
        explore_position(temp_board, depth - len(line), book, visited, is_gambit_line)

    print(f"Generated comprehensive book with {len(book)} positions")
    return book

def get_stockfish_opening_move(board, stockfish_book=None):
    """Get move from Stockfish-generated book."""
    if stockfish_book and board.fen() in stockfish_book:
        moves = stockfish_book[board.fen()]
        # Weighted random selection
        total_weight = sum(w for _, w in moves)
        r = random.uniform(0, total_weight)
        cumulative = 0
        for move_uci, weight in moves:
            cumulative += weight
            if r <= cumulative:
                return chess.Move.from_uci(move_uci)
    return None

# CLI for book generation
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Stockfish-enhanced opening book")
    parser.add_argument("--book", action="store_true", help="Generate book using Stockfish")
    parser.add_argument("--positions", type=int, default=1000, help="Number of positions to generate")
    parser.add_argument("--depth", type=int, default=15, help="Search depth for book generation")
    parser.add_argument("--output", type=str, default="stockfish_book.json", help="Output file for book")

    args = parser.parse_args()

    if args.book:
        book = generate_stockfish_opening_book(args.positions, args.depth)
        import json
        with open(args.output, 'w') as f:
            json.dump(book, f, indent=2)
        print(f"Book saved to {args.output}")
    else:
        print("Use --book to generate Stockfish book")
