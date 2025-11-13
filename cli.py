#!/usr/bin/env python3
"""
Enhanced CLI Interface for Chess AI AlphaCC
Provides comprehensive command-line tools for training, analysis, and gameplay
"""

import argparse
import chess
import torch
import os
import json
import time
from datetime import datetime
from main import ChessNet, board_to_tensor, get_best_move, detect_device, MODEL_PATH
from training_database import db, load_enhanced_training_data
from stockfish_module import (
    evaluate_with_stockfish, get_stockfish_move, analyze_position_with_depths,
    compare_ai_moves_to_stockfish, analyze_game_improvements, StockfishAnalyst
)
from opening_book import get_opening_move, generate_stockfish_opening_book, STOCKFISH_BOOK_PATH

class ChessCLI:
    def __init__(self):
        self.model = None
        self.device = None
        self.stockfish_analyst = None
        self._load_model()

    def _load_model(self):
        """Load the trained model."""
        self.device = detect_device()
        self.model = ChessNet().to(self.device)
        if os.path.exists(MODEL_PATH):
            self.model.load_state_dict(torch.load(MODEL_PATH, map_location=self.device))
            self.model.eval()
            print(f"✅ Loaded model from {MODEL_PATH}")
        else:
            print("⚠️  Model file not found. Using untrained model.")

        # Initialize Stockfish analyst
        try:
            self.stockfish_analyst = StockfishAnalyst()
            print("✅ Stockfish analyst initialized")
        except:
            print("⚠️  Stockfish analyst not available")

    def play_interactive(self, ai_color=chess.BLACK, simulations=800):
        """Interactive gameplay against the AI."""
        board = chess.Board()
        print("🎯 Chess AI AlphaCC - Interactive Play")
        print("Commands: move (e.g., e2e4), undo, analyze, quit")
        print(f"You play as {'White' if ai_color == chess.BLACK else 'Black'}")
        print()

        while not board.is_game_over():
            print(board)
            print()

            if board.turn == ai_color:
                print("🤖 AI is thinking...")
                start_time = time.time()
                move = get_best_move(self.model, board, self.device, simulations=simulations)
                thinking_time = time.time() - start_time

                if move:
                    print(f"🤖 AI plays {move.uci()} (in {thinking_time:.3f}s)")
                    board.push(move)
                else:
                    print("❌ AI couldn't find a move")
                    break
            else:
                while True:
                    try:
                        cmd = input("Your move: ").strip().lower()

                        if cmd == 'quit':
                            return
                        elif cmd == 'undo' and len(board.move_stack) >= 2:
                            board.pop()
                            board.pop()
                            print("Undid last two moves")
                            break
                        elif cmd == 'analyze':
                            self.analyze_position(board)
                            continue
                        elif cmd == 'help':
                            print("Commands: move (e.g., e2e4), undo, analyze, quit, help")
                            continue

                        move = chess.Move.from_uci(cmd)
                        if move in board.legal_moves:
                            board.push(move)
                            break
                        else:
                            print("❌ Illegal move. Try again.")
                    except Exception as e:
                        print(f"❌ Invalid input: {e}")

        print("🏁 Game Over!")
        print(f"Result: {board.result()}")

    def analyze_position(self, board=None, fen=None, depth=18):
        """Analyze a chess position in detail."""
        if fen:
            board = chess.Board(fen)
        elif not board:
            board = chess.Board()

        print(f"📊 Analyzing position:")
        print(board)
        print()

        # AI evaluation
        tensor = torch.tensor(board_to_tensor(board), dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            value, policy = self.model(tensor)
        ai_eval = value.item()
        print(f"🤖 AI evaluation: {ai_eval:.3f}")

        # Stockfish analysis
        if self.stockfish_analyst:
            print("🎣 Stockfish Analysis:")
            analysis = analyze_position_with_depths(board, depths=[12, 18, depth])
            for key, data in analysis.items():
                print(f"  {key}: {data['evaluation']:.3f} (depth {data['depth']}, {data['time_limit']}s)")

            # Best moves comparison
            ai_move = get_best_move(self.model, board, self.device, simulations=400)
            sf_move = get_stockfish_move(board)

            print(f"
🤖 AI best move: {ai_move.uci() if ai_move else 'None'}")
            print(f"🎣 Stockfish best move: {sf_move.uci() if sf_move else 'None'}")

            if ai_move and sf_move:
                comparison = compare_ai_moves_to_stockfish(board, [ai_move])
                if str(ai_move.uci()) in comparison:
                    quality = comparison[ai_move.uci()]['quality_score']
                    print(f"
📊 AI move quality: {quality:.3f}")
        else:
            print("⚠️  Stockfish analysis not available")

    def analyze_game(self, pgn_file=None, moves_list=None):
        """Analyze a complete game."""
        if pgn_file:
            # Load from PGN file
            with open(pgn_file, 'r') as f:
                pgn = f.read()
            # Parse PGN (simplified)
            moves = []
            for line in pgn.split('\n'):
                if line.startswith('1.'):
                    moves_str = line.split('1.')[-1]
                    moves = [m.strip() for m in moves_str.replace('.', '').split() if m.strip()]
                    break
        elif moves_list:
            moves = moves_list
        else:
            print("❌ Provide either PGN file or moves list")
            return

        print(f"📈 Analyzing game with {len(moves)} moves...")

        if self.stockfish_analyst:
            analysis = analyze_game_improvements(moves, chess.WHITE)  # Analyze white's play
            total_mistakes = sum(data.get('mistake_severity', 0) for data in analysis.values())

            print(f"
📉 Total mistake severity: {total_mistakes:.1f}")
            print("Top mistakes:")
            sorted_mistakes = sorted(
                [(k, v) for k, v in analysis.items() if v.get('mistake_severity', 0) > 0],
                key=lambda x: x[1]['mistake_severity'],
                reverse=True
            )[:5]

            for move_num, data in sorted_mistakes:
                print(f"  Move {move_num}: {data['actual_move']} (should play {data.get('best_move', 'unknown')})")
                print(f"    Severity: {data.get('mistake_severity', 0):.3f}")
        else:
            print("⚠️  Game analysis requires Stockfish")

    def train_info(self):
        """Display training information and statistics."""
        print("📊 Training Information")
        print("=" * 50)

        # Model info
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Model: ChessNet (Ultra Complex)")
        print(f"Parameters: {total_params:,} total, {trainable_params:,} trainable")

        # Database stats
        db_stats = db.get_statistics()
        print("
📚 Training Database:")
        print(f"  Total positions: {db_stats['total_positions']:,}")
        print(f"  Total games: {db_stats['total_games']}")
        print(f"  Avg positions/game: {db_stats['avg_positions_per_game']:.1f}")
        print(f"  Avg reward: {db_stats['avg_reward']:.3f}")
        print(f"  Positions with Stockfish: {db_stats['positions_with_stockfish']:,}")

        # Model file info
        if os.path.exists(MODEL_PATH):
            mod_time = datetime.fromtimestamp(os.path.getmtime(MODEL_PATH))
            file_size = os.path.getsize(MODEL_PATH) / (1024 * 1024)  # MB
            print("
💾 Model File:")
            print(f"  Last modified: {mod_time.strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"  File size: {file_size:.1f} MB")
        else:
            print("
💾 Model File: Not found")

    def benchmark(self, positions=100, simulations=400):
        """Benchmark AI performance."""
        print(f"🏁 Benchmarking AI performance ({positions} positions, {simulations} simulations)...")

        test_positions = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",  # Starting
            "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 0 1",  # Italian Game
            "rnbqkbnr/ppp2ppp/3p4/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 0 1",  # Ruy Lopez
            "rnbqkb1r/pppp1ppp/5n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 0 1",  # Berlin Defense
        ]

        total_time = 0
        total_moves = 0
        total_quality_score = 0

        for i, fen in enumerate(test_positions * (positions // len(test_positions) + 1))[:positions]:
            board = chess.Board(fen)
            if board.is_game_over():
                continue

            start_time = time.time()
            ai_move = get_best_move(self.model, board, self.device, simulations=simulations)
            elapsed = time.time() - start_time

            total_time += elapsed
            total_moves += 1

            if self.stockfish_analyst:
                sf_move = get_stockfish_move(board)
                if ai_move and sf_move:
                    comparison = compare_ai_moves_to_stockfish(board, [ai_move])
                    if str(ai_move.uci()) in comparison:
                        total_quality_score += comparison[ai_move.uci()]['quality_score']

            if (i + 1) % 10 == 0:
                print(f"  Processed {i + 1}/{positions} positions...")

        if total_moves > 0:
            avg_time = total_time / total_moves
            moves_per_second = 1 / avg_time
            avg_quality_score = total_quality_score / total_moves if self.stockfish_analyst else "N/A"
            print("
📈 Benchmark Results:")
            print(f"  Average time per move: {avg_time:.3f}s")
            print(f"  Moves per second: {moves_per_second:.1f}")
            if self.stockfish_analyst:
                print(f"  Average quality score: {avg_quality_score:.3f}")
        else:
            print("❌ No valid positions to benchmark")

    def run_tournament(self, players, num_games):
        """Run a tournament between different players."""
        print(f"🏆 Starting tournament with {len(players)} players for {num_games} games...")
        scores = {player: 0 for player in players}

        for i in range(num_games):
            for p1 in players:
                for p2 in players:
                    if p1 == p2:
                        continue

                    board = chess.Board()
                    while not board.is_game_over():
                        if board.turn == chess.WHITE:
                            move = self._get_player_move(p1, board)
                        else:
                            move = self._get_player_move(p2, board)

                        if move:
                            board.push(move)
                        else:
                            break

                    result = board.result()
                    if result == "1-0":
                        scores[p1] += 1
                    elif result == "0-1":
                        scores[p2] += 1
                    else:
                        scores[p1] += 0.5
                        scores[p2] += 0.5

        print("
🏁 Tournament Results:")
        for player, score in scores.items():
            print(f"  {player}: {score}")

    def _get_player_move(self, player, board):
        """Get a move from a player."""
        if player == "ai":
            return get_best_move(self.model, board, self.device, simulations=400)
        elif player.startswith("stockfish_"):
            depth = int(player.split("_")[1])
            return get_stockfish_move(board, depth=depth)
        return None

    def database_management(self, command, **kwargs):
        """Manage the training database."""
        if command == 'stats':
            stats = db.get_statistics()
            print("📊 Database Statistics:")
            for key, value in stats.items():
                if isinstance(value, float):
                    print(f"  {key}: {value:.3f}")
                else:
                    print(f"  {key}: {value}")

        elif command == 'clear':
            confirm = input("⚠️  This will clear all training data. Continue? (y/N): ")
            if confirm.lower() == 'y':
                db.clear_database()
                print("✅ Database cleared")
            else:
                print("❌ Operation cancelled")

        elif command == 'export':
            output_file = kwargs.get('output', 'exported_training_data.json')
            db.export_to_json(output_file)
            print(f"✅ Database exported to {output_file}")

        elif command == 'query':
            fen_pattern = kwargs.get('fen', '')
            game_id = kwargs.get('game_id')
            results = db.query_positions(fen_pattern=fen_pattern, game_id=game_id)
            print(f"🔍 Found {len(results)} matching positions")
            for i, result in enumerate(results[:5]):  # Show first 5
                print(f"  {i+1}. Game {result['game_id']}, Move {result['move_number']}: {result['fen'][:50]}...")

        elif command == 'analyze_batch':
            num_positions = kwargs.get('num', 100)
            positions = db.query_positions()[:num_positions]
            fens = [p['fen'] for p in positions]

            if self.stockfish_analyst and fens:
                print(f"🎣 Analyzing {len(fens)} positions with Stockfish...")
                results = self.stockfish_analyst.batch_analyze_positions(fens, depths=[15])
                analyzed_count = sum(1 for r in results.values() if 'error' not in r)
                print(f"✅ Analyzed {analyzed_count}/{len(fens)} positions")
            else:
                print("❌ Stockfish analyst not available or no positions found")

def main():
    parser = argparse.ArgumentParser(description="Chess AI AlphaCC - Enhanced CLI")
    parser.add_argument('command', choices=['play', 'analyze', 'game', 'train', 'benchmark', 'db', 'tournament'],
                       help='Command to execute')
    parser.add_argument('--fen', help='FEN string for analysis')
    parser.add_argument('--pgn', help='PGN file for game analysis')
    parser.add_argument('--moves', nargs='+', help='Moves list for game analysis')
    parser.add_argument('--simulations', type=int, default=800, help='MCTS simulations')
    parser.add_argument('--depth', type=int, default=18, help='Analysis depth')
    parser.add_argument('--positions', type=int, default=100, help='Number of positions for benchmark')
    parser.add_argument('--db-command', choices=['stats', 'clear', 'export', 'query', 'analyze_batch'],
                       help='Database management command')
    parser.add_argument('--db-output', help='Output file for database export')
    parser.add_argument('--db-fen', help='FEN pattern for database query')
    parser.add_argument('--db-game-id', help='Game ID for database query')
    parser.add_argument('--db-num', type=int, default=100, help='Number of positions for batch analysis')
    parser.add_argument('--tournament-players', nargs='+', default=['ai', 'stockfish_10'], help='Players for the tournament')
    parser.add_argument('--tournament-games', type=int, default=10, help='Number of games for the tournament')


    args = parser.parse_args()

    cli = ChessCLI()

    if args.command == 'play':
        ai_color = chess.BLACK if input("Play as White? (y/N): ").lower() != 'y' else chess.WHITE
        cli.play_interactive(ai_color, args.simulations)

    elif args.command == 'analyze':
        cli.analyze_position(fen=args.fen, depth=args.depth)

    elif args.command == 'game':
        if args.pgn:
            cli.analyze_game(pgn_file=args.pgn)
        elif args.moves:
            cli.analyze_game(moves_list=args.moves)
        else:
            print("❌ Provide --pgn file or --moves list")

    elif args.command == 'train':
        cli.train_info()

    elif args.command == 'benchmark':
        cli.benchmark(args.positions, args.simulations)

    elif args.command == 'db':
        if args.db_command:
            kwargs = {}
            if args.db_command == 'export':
                kwargs['output'] = args.db_output
            elif args.db_command == 'query':
                kwargs['fen'] = args.db_fen
                kwargs['game_id'] = args.db_game_id
            elif args.db_command == 'analyze_batch':
                kwargs['num'] = args.db_num

            cli.database_management(args.db_command, **kwargs)
        else:
            print("❌ Specify database command with --db-command")

    elif args.command == 'tournament':
        cli.run_tournament(args.tournament_players, args.tournament_games)


if __name__ == "__main__":
    main()
