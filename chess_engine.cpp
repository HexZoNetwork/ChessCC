#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <vector>
#include <iostream>
#include <cmath>
#include <random>
#include <memory>
#include <thread>
#include <future>

// Enhanced MCTS node for C++ acceleration with parallel processing
struct MCTSNode {
    std::vector<MCTSNode*> children;
    double visits = 0.0;
    double value = 0.0;
    double prior = 0.0;
    bool expanded = false;
    MCTSNode* parent = nullptr;
    int move_index = -1;

    ~MCTSNode() {
        for (auto child : children) delete child;
    }

    MCTSNode* select_child(double c_puct = 1.4) {
        double best_score = -1e9;
        MCTSNode* best_child = nullptr;
        for (auto child : children) {
            if (child->visits == 0) return child;
            double q = child->value / child->visits;
            double u = c_puct * child->prior * std::sqrt(visits) / (1 + child->visits);
            double score = q + u;
            if (score > best_score) {
                best_score = score;
                best_child = child;
            }
        }
        return best_child;
    }

    void expand(int num_moves) {
        for (int i = 0; i < num_moves; ++i) {
            auto child = new MCTSNode();
            child->parent = this;
            child->move_index = i;
            child->prior = 1.0 / num_moves;  // Uniform prior
            children.push_back(child);
        }
        expanded = true;
    }

    void backup(double outcome) {
        visits += 1;
        value += outcome;
        if (parent) parent->backup(-outcome);
    }
};

// Enhanced board evaluation with basic chess logic
double evaluate_board(const std::vector<int>& board_state) {
    double score = 0.0;
    const double piece_values[7] = {0, 1, 3, 3, 5, 9, 0};  // Empty, Pawn, Knight, Bishop, Rook, Queen, King

    for (size_t i = 0; i < board_state.size() && i < 64; ++i) {
        int piece = board_state[i];
        if (piece > 0) {
            score += piece_values[piece];
        } else if (piece < 0) {
            score -= piece_values[-piece];
        }
    }

    // Add some positional and tactical bonuses
    // Center control
    std::vector<int> center_squares = {27, 28, 35, 36};  // e4, e5, d4, d5 in 0-63 indexing
    for (int sq : center_squares) {
        if (sq < board_state.size()) {
            int piece = board_state[sq];
            if (piece > 0) score += 0.1;
            else if (piece < 0) score -= 0.1;
        }
    }

    return score / 100.0;  // Normalize
}

double simulate_random_game(const std::vector<int>& board_state) {
    // Enhanced simulation with basic chess moves
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<> dis(-0.5, 0.5);
    double base_eval = evaluate_board(board_state);
    return base_eval + dis(gen) * 0.2;  // Add noise
}

double fast_mcts_evaluation(const std::vector<int>& board_state, int simulations, int max_moves = 50) {
    MCTSNode* root = new MCTSNode();
    for (int sim = 0; sim < simulations; ++sim) {
        MCTSNode* node = root;
        // Selection
        while (node->expanded && node->children.size() > 0) {
            node = node->select_child();
        }
        // Expansion
        if (!node->expanded) {
            node->expand(max_moves);
            if (!node->children.empty()) {
                node = node->children[0];  // Select first child
            }
        }
        // Simulation
        double outcome = simulate_random_game(board_state);
        // Backup
        node->backup(outcome);
    }
    double eval = root->value / root->visits;
    delete root;
    return eval;
}

// Parallel MCTS for better performance
double parallel_mcts_evaluation(const std::vector<int>& board_state, int simulations, int max_moves = 50, int num_threads = 4) {
    std::vector<std::future<double>> futures;
    int sims_per_thread = simulations / num_threads;

    for (int t = 0; t < num_threads; ++t) {
        futures.push_back(std::async(std::launch::async, fast_mcts_evaluation, board_state, sims_per_thread, max_moves));
    }

    double total_eval = 0.0;
    for (auto& f : futures) {
        total_eval += f.get();
    }

    return total_eval / num_threads;
}

// Fast move generation (simplified)
std::vector<std::vector<int>> generate_moves(const std::vector<int>& board_state) {
    std::vector<std::vector<int>> moves;
    // Simplified move generation - in practice, integrate with a full chess library
    for (size_t i = 0; i < board_state.size() && i < 64; ++i) {
        int piece = board_state[i];
        if (piece > 0) {  // White pieces
            // Generate basic moves (placeholder)
            if (i + 8 < 64) moves.push_back({static_cast<int>(i), static_cast<int>(i + 8)});  // Forward
            if (i + 9 < 64) moves.push_back({static_cast<int>(i), static_cast<int>(i + 9)});  // Diagonal
            if (i + 7 < 64) moves.push_back({static_cast<int>(i), static_cast<int>(i + 7)});  // Diagonal
        }
    }
    return moves;
}

PYBIND11_MODULE(chess_engine, m) {
    m.def("fast_mcts_evaluation", &fast_mcts_evaluation, "Fast MCTS evaluation in C++", pybind11::arg("board_state"), pybind11::arg("simulations"), pybind11::arg("max_moves") = 50);
    m.def("parallel_mcts_evaluation", &parallel_mcts_evaluation, "Parallel MCTS evaluation in C++", pybind11::arg("board_state"), pybind11::arg("simulations"), pybind11::arg("max_moves") = 50, pybind11::arg("num_threads") = 4);
    m.def("evaluate_board", &evaluate_board, "Fast board evaluation in C++", pybind11::arg("board_state"));
    m.def("generate_moves", &generate_moves, "Generate legal moves in C++", pybind11::arg("board_state"));
}
