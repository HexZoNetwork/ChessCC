"""
Web Server for Chess AI AlphaCC
Flask-based REST API with WebSocket support for real-time gameplay
"""

from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_socketio import SocketIO, emit
from flask_cors import CORS
import chess
import torch
import os
import json
import threading
from main import ChessNet, board_to_tensor, get_best_move, detect_device, MODEL_PATH
from translations import get_text, get_available_languages, get_language_names

# Import enhanced engines
try:
    import chess_engine
    CPP_AVAILABLE = True
except ImportError:
    CPP_AVAILABLE = False

try:
    from rust_engine import evaluate_with_rust
    RUST_AVAILABLE = True
except ImportError:
    RUST_AVAILABLE = False

app = Flask(__name__)
app.config['SECRET_KEY'] = 'chess_ai_alphacc_secret_key'
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*")

# Global game state
games = {}
model = None
device = None

def initialize_model():
    """Initialize the chess AI model."""
    global model, device
    device = detect_device(prefer_gpu=True)
    model = ChessNet().to(device)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
        print(f"Model loaded from {MODEL_PATH}")
    else:
        print("Warning: Model file not found. Using untrained model.")

@app.route('/')
def index():
    """Serve the main web interface."""
    return render_template('index.html')

@app.route('/api/new_game', methods=['POST'])
def new_game():
    """Create a new chess game."""
    data = request.json
    game_id = data.get('game_id', 'default')
    player_color = data.get('player_color', 'white')
    language = data.get('language', 'en')
    
    games[game_id] = {
        'board': chess.Board(),
        'player_color': player_color,
        'language': language,
        'history': []
    }
    
    return jsonify({
        'success': True,
        'game_id': game_id,
        'fen': games[game_id]['board'].fen(),
        'legal_moves': [move.uci() for move in games[game_id]['board'].legal_moves]
    })

@app.route('/api/make_move', methods=['POST'])
def make_move():
    """Make a move in the game."""
    data = request.json
    game_id = data.get('game_id', 'default')
    move_uci = data.get('move')
    
    if game_id not in games:
        return jsonify({'success': False, 'error': 'Game not found'}), 404
    
    game = games[game_id]
    board = game['board']
    
    try:
        move = chess.Move.from_uci(move_uci)
        if move in board.legal_moves:
            board.push(move)
            game['history'].append(move_uci)
            
            response = {
                'success': True,
                'fen': board.fen(),
                'legal_moves': [m.uci() for m in board.legal_moves],
                'game_over': board.is_game_over(),
                'result': board.result() if board.is_game_over() else None
            }
            
            return jsonify(response)
        else:
            return jsonify({'success': False, 'error': 'Illegal move'}), 400
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/ai_move', methods=['POST'])
def ai_move():
    """Get AI move for the current position with enhanced analysis."""
    data = request.json
    game_id = data.get('game_id', 'default')
    simulations = data.get('simulations', 800)  # Increased default
    analyze = data.get('analyze', False)  # New: request analysis

    if game_id not in games:
        return jsonify({'success': False, 'error': 'Game not found'}), 404

    game = games[game_id]
    board = game['board']

    if board.is_game_over():
        return jsonify({
            'success': False,
            'error': 'Game is already over',
            'result': board.result()
        })

    try:
        # Get AI move with higher precision
        move = get_best_move(model, board, device, simulations=simulations)
        if move:
            board.push(move)
            game['history'].append(move.uci())

            response = {
                'success': True,
                'move': move.uci(),
                'fen': board.fen(),
                'legal_moves': [m.uci() for m in board.legal_moves],
                'game_over': board.is_game_over(),
                'result': board.result() if board.is_game_over() else None
            }

            # Add analysis if requested
            if analyze and STOCKFISH_ENABLED:
                try:
                    from stockfish_module import analyze_position_with_depths, compare_ai_moves_to_stockfish
                    analysis = analyze_position_with_depths(board, depths=[12, 18])
                    comparison = compare_ai_moves_to_stockfish(board, [move])

                    response['analysis'] = {
                        'stockfish_eval': analysis.get('depth_18_time_2.0', {}).get('evaluation', 0),
                        'ai_quality': comparison.get(move.uci(), {}).get('quality_score', 0.5),
                        'best_moves': analysis.get('depth_18_time_2.0', {}).get('top_moves', [])[:3]
                    }
                except Exception as e:
                    print(f"Analysis failed: {e}")

            return jsonify(response)
        else:
            return jsonify({'success': False, 'error': 'No legal moves available'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/game_state/<game_id>', methods=['GET'])
def game_state(game_id):
    """Get current game state with enhanced information."""
    if game_id not in games:
        return jsonify({'success': False, 'error': 'Game not found'}), 404

    game = games[game_id]
    board = game['board']

    response = {
        'success': True,
        'fen': board.fen(),
        'legal_moves': [move.uci() for move in board.legal_moves],
        'history': game['history'],
        'game_over': board.is_game_over(),
        'result': board.result() if board.is_game_over() else None,
        'turn': 'white' if board.turn else 'black',
        'move_count': len(game['history']),
        'player_color': game['player_color']
    }

    # Add analysis for current position if Stockfish available
    if not board.is_game_over() and STOCKFISH_ENABLED:
        try:
            from stockfish_module import evaluate_with_stockfish, get_stockfish_move
            sf_eval = evaluate_with_stockfish(board)
            sf_move = get_stockfish_move(board)
            response['stockfish_eval'] = float(sf_eval)
            response['stockfish_best_move'] = sf_move.uci() if sf_move else None
        except Exception as e:
            print(f"Stockfish analysis failed: {e}")

    return jsonify(response)

@app.route('/api/languages', methods=['GET'])
def languages():
    """Get available languages."""
    return jsonify({
        'success': True,
        'languages': get_language_names()
    })

@app.route('/api/translate/<lang>/<key>', methods=['GET'])
def translate(lang, key):
    """Get translation for a specific key."""
    return jsonify({
        'success': True,
        'text': get_text(key, lang)
    })

# WebSocket events
@socketio.on('connect')
def handle_connect():
    """Handle client connection."""
    emit('connected', {'message': 'Connected to Chess AI AlphaCC server'})

@socketio.on('new_game')
def handle_new_game(data):
    """Handle new game via WebSocket."""
    game_id = data.get('game_id', 'default')
    player_color = data.get('player_color', 'white')
    language = data.get('language', 'en')
    
    games[game_id] = {
        'board': chess.Board(),
        'player_color': player_color,
        'language': language,
        'history': []
    }
    
    emit('game_created', {
        'game_id': game_id,
        'fen': games[game_id]['board'].fen(),
        'legal_moves': [move.uci() for move in games[game_id]['board'].legal_moves]
    })

@socketio.on('make_move')
def handle_make_move(data):
    """Handle move via WebSocket."""
    game_id = data.get('game_id', 'default')
    move_uci = data.get('move')
    
    if game_id not in games:
        emit('error', {'message': 'Game not found'})
        return
    
    game = games[game_id]
    board = game['board']
    
    try:
        move = chess.Move.from_uci(move_uci)
        if move in board.legal_moves:
            board.push(move)
            game['history'].append(move_uci)
            
            emit('move_made', {
                'move': move_uci,
                'fen': board.fen(),
                'legal_moves': [m.uci() for m in board.legal_moves],
                'game_over': board.is_game_over(),
                'result': board.result() if board.is_game_over() else None
            })
        else:
            emit('error', {'message': 'Illegal move'})
    except Exception as e:
        emit('error', {'message': str(e)})

@socketio.on('request_ai_move')
def handle_ai_move(data):
    """Handle AI move request via WebSocket."""
    game_id = data.get('game_id', 'default')
    simulations = data.get('simulations', 400)
    
    if game_id not in games:
        emit('error', {'message': 'Game not found'})
        return
    
    game = games[game_id]
    board = game['board']
    
    if board.is_game_over():
        emit('error', {'message': 'Game is already over', 'result': board.result()})
        return
    
    # Emit thinking status
    emit('ai_thinking', {'message': 'AI is calculating...'})
    
    try:
        # Get AI move in a separate thread to avoid blocking
        def calculate_move():
            move = get_best_move(model, board, device, simulations=simulations)
            if move:
                board.push(move)
                game['history'].append(move.uci())
                
                socketio.emit('ai_move_made', {
                    'move': move.uci(),
                    'fen': board.fen(),
                    'legal_moves': [m.uci() for m in board.legal_moves],
                    'game_over': board.is_game_over(),
                    'result': board.result() if board.is_game_over() else None
                }, room=request.sid)
            else:
                socketio.emit('error', {'message': 'No legal moves available'}, room=request.sid)
        
        thread = threading.Thread(target=calculate_move)
        thread.start()
    except Exception as e:
        emit('error', {'message': str(e)})

if __name__ == '__main__':
    print("Initializing Chess AI AlphaCC Web Server...")
    initialize_model()
    print("Server starting on http://localhost:5000")
    socketio.run(app, host='0.0.0.0', port=5000, debug=True)
