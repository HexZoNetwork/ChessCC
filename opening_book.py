"""
Opening Book Library for Chess AI AlphaCC
Contains popular openings, gambits, and common moves.
Enhanced with Stockfish integration for dynamic book generation.
"""

import chess
import random
import argparse
from stockfish_module import get_stockfish_move, evaluate_with_stockfish
import json, os

# Path to the dynamic opening book
OPENING_BOOK_PATH = "opening_book.json"

def load_opening_book():
    """Load the opening book from a JSON file."""
    if os.path.exists(OPENING_BOOK_PATH):
        with open(OPENING_BOOK_PATH, 'r') as f:
            return json.load(f)
    return {}

def save_opening_book(book):
    """Save the opening book to a JSON file."""
    with open(OPENING_BOOK_PATH, 'w') as f:
        json.dump(book, f, indent=2)

# Load the book on startup
OPENING_BOOK = load_opening_book()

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
        if total_weight > 0:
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

def populate_book_with_stockfish(book, board, depth=15):
    """Analyzes a single position with Stockfish and adds the best moves to the book."""
    fen = board.fen()
    if fen in book:
        return  # Skip if the position is already in the book

    try:
        # Get the top 5 moves from Stockfish
        top_moves = get_stockfish_move(board, depth=depth, top_moves=5)
        if top_moves:
            # Assign weights based on rank (higher is better)
            weighted_moves = []
            for i, move in enumerate(top_moves):
                weight = 1.0 / (i + 1)
                weighted_moves.append((move.uci(), weight))
            book[fen] = weighted_moves
    except Exception as e:
        print(f"An error occurred while populating the book: {e}")


def generate_stockfish_opening_book(num_positions=10000, depth=15):
    """Generate a comprehensive opening book using Stockfish."""
    book = load_opening_book()
    board = chess.Board()

    # Use a breadth-first search approach to explore opening lines
    positions_to_explore = {board.fen(): board.copy()}

    while len(book) < num_positions and positions_to_explore:
        fen, current_board = positions_to_explore.popitem()

        # Add the current position to the book
        populate_book_with_stockfish(book, current_board, depth)

        # Explore the next level of moves
        if fen in book:
            for move_uci, _ in book[fen]:
                next_board = current_board.copy()
                next_board.push_uci(move_uci)
                if next_board.fen() not in book:
                    positions_to_explore[next_board.fen()] = next_board

    save_opening_book(book)
    print(f"Generated a book with {len(book)} positions.")
    return book

def get_stockfish_opening_move(board, stockfish_book=None):
    """Get move from Stockfish-generated book."""
    if stockfish_book and board.fen() in stockfish_book:
        moves = stockfish_book[board.fen()]
        # Weighted random selection
        total_weight = sum(w for _, w in moves)
        if total_weight > 0:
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
    parser.add_argument("--generate-book", action="store_true", help="Generate book using Stockfish")
    parser.add_argument("--positions", type=int, default=10000, help="Number of positions to generate")
    parser.add_argument("--depth", type=int, default=15, help="Search depth for book generation")

    args = parser.parse_args()

    if args.generate_book:
        generate_stockfish_opening_book(args.positions, args.depth)
    else:
        print("Use --generate-book to generate Stockfish book")
