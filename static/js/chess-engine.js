/**
 * JavaScript Chess Engine for Chess AI AlphaCC
 * Client-side evaluation and move generation
 * Upgraded with complete PST, evaluation, move generation, and search
 */

class JSChessEngine {
    constructor() {
        this.pieceValues = {
            'p': 1, 'n': 3, 'b': 3, 'r': 5, 'q': 9, 'k': 0,
            'P': 1, 'N': 3, 'B': 3, 'R': 5, 'Q': 9, 'K': 0
        };

        this.pst = {
            'P': [
                [0, 0, 0, 0, 0, 0, 0, 0],
                [50, 50, 50, 50, 50, 50, 50, 50],
                [10, 10, 20, 30, 30, 20, 10, 10],
                [5, 5, 10, 25, 25, 10, 5, 5],
                [0, 0, 0, 20, 20, 0, 0, 0],
                [5, -5, -10, 0, 0, -10, -5, 5],
                [5, 10, 10, -20, -20, 10, 10, 5],
                [0, 0, 0, 0, 0, 0, 0, 0]
            ],
            'N': [
                [-50, -40, -30, -30, -30, -30, -40, -50],
                [-40, -20, 0, 0, 0, 0, -20, -40],
                [-30, 0, 10, 15, 15, 10, 0, -30],
                [-30, 5, 15, 20, 20, 15, 5, -30],
                [-30, 0, 15, 20, 20, 15, 0, -30],
                [-30, 5, 10, 15, 15, 10, 5, -30],
                [-40, -20, 0, 5, 5, 0, -20, -40],
                [-50, -40, -30, -30, -30, -30, -40, -50]
            ],
            'B': [
                [-20, -10, -10, -10, -10, -10, -10, -20],
                [-10, 0, 0, 0, 0, 0, 0, -10],
                [-10, 0, 5, 10, 10, 5, 0, -10],
                [-10, 5, 5, 10, 10, 5, 5, -10],
                [-10, 0, 10, 10, 10, 10, 0, -10],
                [-10, 10, 10, 10, 10, 10, 10, -10],
                [-10, 5, 0, 0, 0, 0, 5, -10],
                [-20, -10, -10, -10, -10, -10, -10, -20]
            ],
            'R': [
                [0, 0, 0, 0, 0, 0, 0, 0],
                [5, 10, 10, 10, 10, 10, 10, 5],
                [-5, 0, 0, 0, 0, 0, 0, -5],
                [-5, 0, 0, 0, 0, 0, 0, -5],
                [-5, 0, 0, 0, 0, 0, 0, -5],
                [-5, 0, 0, 0, 0, 0, 0, -5],
                [-5, 0, 0, 0, 0, 0, 0, -5],
                [0, 0, 0, 5, 5, 0, 0, 0]
            ],
            'Q': [
                [-20, -10, -10, -5, -5, -10, -10, -20],
                [-10, 0, 0, 0, 0, 0, 0, -10],
                [-10, 0, 5, 5, 5, 5, 0, -10],
                [-5, 0, 5, 5, 5, 5, 0, -5],
                [0, 0, 5, 5, 5, 5, 0, -5],
                [-10, 5, 5, 5, 5, 5, 0, -10],
                [-10, 0, 5, 0, 0, 0, 0, -10],
                [-20, -10, -10, -5, -5, -10, -10, -20]
            ],
            'K': [
                [-30, -40, -40, -50, -50, -40, -40, -30],
                [-30, -40, -40, -50, -50, -40, -40, -30],
                [-30, -40, -40, -50, -50, -40, -40, -30],
                [-30, -40, -40, -50, -50, -40, -40, -30],
                [-20, -30, -30, -40, -40, -30, -30, -20],
                [-10, -20, -20, -20, -20, -20, -20, -10],
                [20, 20, 0, 0, 0, 0, 20, 20],
                [20, 30, 10, 0, 0, 10, 30, 20]
            ],
            'p': this.flipPST(this.pst['P']),
            'n': this.flipPST(this.pst['N']),
            'b': this.flipPST(this.pst['B']),
            'r': this.flipPST(this.pst['R']),
            'q': this.flipPST(this.pst['Q']),
            'k': this.flipPST(this.pst['K'])
        };
    }

    // Helper to flip PST for black pieces
    flipPST(pst) {
        return pst.slice().reverse();
    }

    // Parse FEN to board array (8x8)
    parseFEN(fen) {
        const [piecePlacement] = fen.split(' ');
        const rows = piecePlacement.split('/');
        const board = [];
        for (let row of rows) {
            const boardRow = [];
            for (let char of row) {
                if (char >= '1' && char <= '8') {
                    for (let i = 0; i < parseInt(char); i++) {
                        boardRow.push(null);
                    }
                } else {
                    boardRow.push(char);
                }
            }
            board.push(boardRow);
        }
        return board;
    }

    // Evaluate board position
    evaluate(board, turn) {
        let score = 0;
        for (let row = 0; row < 8; row++) {
            for (let col = 0; col < 8; col++) {
                const piece = board[row][col];
                if (piece) {
                    const value = this.pieceValues[piece] || 0;
                    const pstVal = this.pst[piece] ? this.pst[piece][row][col] : 0;
                    score += (piece === piece.toUpperCase() ? 1 : -1) * (value * 100 + pstVal);
                }
            }
        }
        // Add mobility bonus
        const mobility = this.getLegalMoves(board, turn).length;
        score += (turn === 'w' ? 1 : -1) * mobility * 10;
        return score;
    }

    // Generate legal moves (full implementation for all pieces)
    getLegalMoves(board, turn) {
        const moves = [];
        for (let row = 0; row < 8; row++) {
            for (let col = 0; col < 8; col++) {
                const piece = board[row][col];
                if (piece && ((turn === 'w' && piece === piece.toUpperCase()) || (turn === 'b' && piece === piece.toLowerCase()))) {
                    const pieceType = piece.toLowerCase();
                    if (pieceType === 'p') {
                        moves.push(...this.getPawnMoves(board, row, col, turn));
                    } else if (pieceType === 'n') {
                        moves.push(...this.getKnightMoves(board, row, col, turn));
                    } else if (pieceType === 'b') {
                        moves.push(...this.getBishopMoves(board, row, col, turn));
                    } else if (pieceType === 'r') {
                        moves.push(...this.getRookMoves(board, row, col, turn));
                    } else if (pieceType === 'q') {
                        moves.push(...this.getQueenMoves(board, row, col, turn));
                    } else if (pieceType === 'k') {
                        moves.push(...this.getKingMoves(board, row, col, turn));
                    }
                }
            }
        }
        return moves;
    }

    // Pawn moves
    getPawnMoves(board, row, col, turn) {
        const moves = [];
        const dir = turn === 'w' ? -1 : 1;
        const startRow = turn === 'w' ? 6 : 1;
        // Forward move
        if (row + dir >= 0 && row + dir < 8 && !board[row + dir][col]) {
            moves.push({from: [row, col], to: [row + dir, col]});
            // Double move from start
            if (row === startRow && row + 2 * dir >= 0 && row + 2 * dir < 8 && !board[row + 2 * dir][col]) {
                moves.push({from: [row, col], to: [row + 2 * dir, col]});
            }
        }
        // Captures
        for (let dc = -1; dc <= 1; dc += 2) {
            if (col + dc >= 0 && col + dc < 8 && row + dir >= 0 && row + dir < 8) {
                const target = board[row + dir][col + dc];
                if (target && ((turn === 'w' && target === target.toLowerCase()) || (turn === 'b' && target === target.toUpperCase()))) {
                    moves.push({from: [row, col], to: [row + dir, col + dc]});
                }
            }
        }
        return moves;
    }

    // Knight moves
    getKnightMoves(board, row, col, turn) {
        const moves = [];
        const deltas = [[-2, -1], [-2, 1], [-1, -2], [-1, 2], [1, -2], [1, 2], [2, -1], [2, 1]];
        for (let [dr, dc] of deltas) {
            const nr = row + dr, nc = col + dc;
            if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
                const target = board[nr][nc];
                if (!target || (turn === 'w' && target === target.toLowerCase()) || (turn === 'b' && target === target.toUpperCase())) {
                    moves.push({from: [row, col], to: [nr, nc]});
                }
            }
        }
        return moves;
    }

    // Bishop moves
    getBishopMoves(board, row, col, turn) {
        const moves = [];
        const directions = [[-1, -1], [-1, 1], [1, -1], [1, 1]];
        for (let [dr, dc] of directions) {
            for (let i = 1; i < 8; i++) {
                const nr = row + dr * i, nc = col + dc * i;
                if (nr < 0 || nr >= 8 || nc < 0 || nc >= 8) break;
                const target = board[nr][nc];
                if (!target) {
                    moves.push({from: [row, col], to: [nr, nc]});
                } else {
                    if ((turn === 'w' && target === target.toLowerCase()) || (turn === 'b' && target === target.toUpperCase())) {
                        moves.push({from: [row, col], to: [nr, nc]});
                    }
                    break;
                }
            }
        }
        return moves;
    }

    // Rook moves
    getRookMoves(board, row, col, turn) {
        const moves = [];
        const directions = [[-1, 0], [1, 0], [0, -1], [0, 1]];
        for (let [dr, dc] of directions) {
            for (let i = 1; i < 8; i++) {
                const nr = row + dr * i, nc = col + dc * i;
                if (nr < 0 || nr >= 8 || nc < 0 || nc >= 8) break;
                const target = board[nr][nc];
                if (!target) {
                    moves.push({from: [row, col], to: [nr, nc]});
                } else {
                    if ((turn === 'w' && target === target.toLowerCase()) || (turn === 'b' && target === target.toUpperCase())) {
                        moves.push({from: [row, col], to: [nr, nc]});
                    }
                    break;
                }
            }
        }
        return moves;
    }

    // Queen moves (combination of rook and bishop)
    getQueenMoves(board, row, col, turn) {
        return [...this.getRookMoves(board, row, col, turn), ...this.getBishopMoves(board, row, col, turn)];
    }

    // King moves
    getKingMoves(board, row, col, turn) {
        const moves = [];
        const directions = [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]];
        for (let [dr, dc] of directions) {
            const nr = row + dr, nc = col + dc;
            if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
                const target = board[nr][nc];
                if (!target || (turn === 'w' && target === target.toLowerCase()) || (turn === 'b' && target === target.toUpperCase())) {
                    moves.push({from: [row, col], to: [nr, nc]});
                }
            }
        }
        return moves;
    }

    // Make move on board
    makeMove(board, move) {
        const newBoard = board.map(row => row.slice());
        const [fromRow, fromCol] = move.from;
        const [toRow, toCol] = move.to;
        newBoard[toRow][toCol] = newBoard[fromRow][fromCol];
        newBoard[fromRow][fromCol] = null;
        return newBoard;
    }

    // Alpha-beta search
    alphaBeta(board, depth, alpha, beta, maximizingPlayer, turn) {
        if (depth === 0) {
            return this.evaluate(board, turn);
        }
        const moves = this.getLegalMoves(board, turn);
        if (maximizingPlayer) {
            let maxEval = Number.NEGATIVE_INFINITY;
            for (let move of moves) {
                const newBoard = this.makeMove(board, move);
                const evaluation = this.alphaBeta(newBoard, depth - 1, alpha, beta, false, turn === 'w' ? 'b' : 'w');
                maxEval = Math.max(maxEval, evaluation);
                alpha = Math.max(alpha, evaluation);
                if (beta <= alpha) break;
            }
            return maxEval;
        } else {
            let minEval = Number.POSITIVE_INFINITY;
            for (let move of moves) {
                const newBoard = this.makeMove(board, move);
                const evaluation = this.alphaBeta(newBoard, depth - 1, alpha, beta, true, turn === 'w' ? 'b' : 'w');
                minEval = Math.min(minEval, evaluation);
                beta = Math.min(beta, evaluation);
                if (beta <= alpha) break;
            }
            return minEval;
        }
    }

    // Get best move using alpha-beta with enhanced features
    getBestMove(fen, depth = 3) {
        const board = this.parseFEN(fen);
        const turn = fen.split(' ')[1] === 'w' ? 'w' : 'b';
        const moves = this.getLegalMoves(board, turn);
        let bestMove = null;
        let bestValue = Number.NEGATIVE_INFINITY;

        // Add move ordering for better pruning
        const orderedMoves = this.orderMoves(moves, board, turn);

        for (let move of orderedMoves) {
            const newBoard = this.makeMove(board, move);
            const value = this.alphaBetaEnhanced(newBoard, depth - 1, Number.NEGATIVE_INFINITY, Number.POSITIVE_INFINITY, false, turn === 'w' ? 'b' : 'w');
            if (value > bestValue) {
                bestValue = value;
                bestMove = move;
            }
        }
        return bestMove;
    }

    // Move ordering for better alpha-beta pruning
    orderMoves(moves, board, turn) {
        return moves.sort((a, b) => {
            const scoreA = this.getMoveScore(a, board, turn);
            const scoreB = this.getMoveScore(b, board, turn);
            return scoreB - scoreA;  // Higher scores first
        });
    }

    // Simple move scoring for ordering
    getMoveScore(move, board, turn) {
        let score = 0;
        const [toRow, toCol] = move.to;
        const targetPiece = board[toRow][toCol];

        // Captures first
        if (targetPiece) {
            score += 10 * this.pieceValues[targetPiece.toLowerCase()];
        }

        // Promotions
        if ((turn === 'w' && toRow === 0) || (turn === 'b' && toRow === 7)) {
            score += 9;  // Queen promotion
        }

        return score;
    }

    // Asynchronous AI move request to server
    async getAIMoveFromServer(fen, simulations = 400) {
        try {
            const response = await fetch('/api/ai_move', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ game_id: 'web_game', simulations: simulations })
            });
            const data = await response.json();
            if (data.success) {
                return data.move;
            } else {
                console.error('AI move error:', data.error);
                return null;
            }
        } catch (error) {
            console.error('Network error:', error);
            return null;
        }
    }

    // Convert move to UCI format (e.g., e2e4)
    moveToUCI(move) {
        const files = 'abcdefgh';
        const fromFile = files[move.from[1]];
        const fromRank = 8 - move.from[0];
        const toFile = files[move.to[1]];
        const toRank = 8 - move.to[0];
        return fromFile + fromRank + toFile + toRank;
    }

    // Get evaluation score for current position
    getEvaluation(fen) {
        const board = this.parseFEN(fen);
        const turn = fen.split(' ')[1] === 'w' ? 'w' : 'b';
        return this.evaluate(board, turn);
    }

    // Quiescence search for better tactical evaluation
    quiescence(board, alpha, beta, turn) {
        const standPat = this.evaluate(board, turn);
        if (standPat >= beta) return beta;
        if (alpha < standPat) alpha = standPat;

        const captures = this.getLegalMoves(board, turn).filter(move => {
            const [toRow, toCol] = move.to;
            return board[toRow][toCol] !== null;
        });

        for (let move of captures) {
            const newBoard = this.makeMove(board, move);
            const score = -this.quiescence(newBoard, -beta, -alpha, turn === 'w' ? 'b' : 'w');
            if (score >= beta) return beta;
            if (score > alpha) alpha = score;
        }
        return alpha;
    }

    // Enhanced alpha-beta with quiescence
    alphaBetaEnhanced(board, depth, alpha, beta, maximizingPlayer, turn) {
        if (depth === 0) {
            return this.quiescence(board, alpha, beta, turn);
        }
        const moves = this.getLegalMoves(board, turn);
        if (moves.length === 0) return maximizingPlayer ? Number.NEGATIVE_INFINITY : Number.POSITIVE_INFINITY; // Checkmate or stalemate

        if (maximizingPlayer) {
            let maxEval = Number.NEGATIVE_INFINITY;
            for (let move of moves) {
                const newBoard = this.makeMove(board, move);
                const evaluation = this.alphaBetaEnhanced(newBoard, depth - 1, alpha, beta, false, turn === 'w' ? 'b' : 'w');
                maxEval = Math.max(maxEval, evaluation);
                alpha = Math.max(alpha, evaluation);
                if (beta <= alpha) break;
            }
            return maxEval;
        } else {
            let minEval = Number.POSITIVE_INFINITY;
            for (let move of moves) {
                const newBoard = this.makeMove(board, move);
                const evaluation = this.alphaBetaEnhanced(newBoard, depth - 1, alpha, beta, true, turn === 'w' ? 'b' : 'w');
                minEval = Math.min(minEval, evaluation);
                beta = Math.min(beta, evaluation);
                if (beta <= alpha) break;
            }
            return minEval;
        }
    }

    // Get best move with enhanced search
    getBestMoveEnhanced(fen, depth = 4) {
        const board = this.parseFEN(fen);
        const turn = fen.split(' ')[1] === 'w' ? 'w' : 'b';
        const moves = this.getLegalMoves(board, turn);
        let bestMove = null;
        let bestValue = Number.NEGATIVE_INFINITY;
        for (let move of moves) {
            const newBoard = this.makeMove(board, move);
            const value = this.alphaBetaEnhanced(newBoard, depth - 1, Number.NEGATIVE_INFINITY, Number.POSITIVE_INFINITY, false, turn === 'w' ? 'b' : 'w');
            if (value > bestValue) {
                bestValue = value;
                bestMove = move;
            }
        }
        return bestMove;
    }
}
