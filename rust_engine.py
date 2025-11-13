"""
Rust Performance Module for Chess AI AlphaCC
Provides high-performance chess evaluation using Rust
"""

import subprocess
import sys
import os
from typing import List, Tuple

class RustChessEngine:
    """Interface to Rust chess engine for performance-critical operations."""

    def __init__(self):
        self.rust_binary = None
        self._initialize_rust()

    def _initialize_rust(self):
        """Initialize Rust binary if available."""
        try:
            # Try to import rust module if compiled
            import chess_engine_rust
            self.rust_binary = chess_engine_rust
            print("[Rust] Using compiled Rust chess engine")
        except ImportError:
            print("[Rust] Rust engine not compiled. Using fallback.")
            self.rust_binary = None

    def evaluate_position_rust(self, board_state: List[int], simulations: int = 1000) -> float:
        """Evaluate position using Rust implementation."""
        if self.rust_binary:
            try:
                return self.rust_binary.fast_evaluate(board_state, simulations)
            except Exception as e:
                print(f"[Rust] Error in evaluation: {e}")
                return self._fallback_evaluate(board_state, simulations)
        else:
            return self._fallback_evaluate(board_state, simulations)

    def _fallback_evaluate(self, board_state: List[int], simulations: int) -> float:
        """Fallback evaluation when Rust is not available."""
        # Simple material-based evaluation
        material_score = 0.0
        piece_values = [0, 1, 3, 3, 5, 9, 0]  # Empty, Pawn, Knight, Bishop, Rook, Queen, King

        for piece in board_state[:64]:  # First 64 squares
            if piece > 0:  # White pieces
                material_score += piece_values[piece]
            elif piece < 0:  # Black pieces
                material_score -= piece_values[-piece]

        # Add some randomness for simulation
        import random
        noise = random.uniform(-0.1, 0.1)
        return material_score / 100.0 + noise

    def batch_evaluate(self, board_states: List[List[int]], simulations: int = 1000) -> List[float]:
        """Batch evaluate multiple positions."""
        if self.rust_binary and hasattr(self.rust_binary, 'batch_evaluate'):
            try:
                return self.rust_binary.batch_evaluate(board_states, simulations)
            except Exception as e:
                print(f"[Rust] Error in batch evaluation: {e}")

        # Fallback to individual evaluations
        return [self.evaluate_position_rust(state, simulations) for state in board_states]

# Global Rust engine instance
rust_engine = RustChessEngine()

def evaluate_with_rust(board_state: List[int], simulations: int = 1000) -> float:
    """Convenience function to evaluate with Rust engine."""
    return rust_engine.evaluate_position_rust(board_state, simulations)

def batch_evaluate_rust(board_states: List[List[int]], simulations: int = 1000) -> List[float]:
    """Convenience function for batch evaluation."""
    return rust_engine.batch_evaluate(board_states, simulations)

# Setup script for compiling Rust code
RUST_SETUP_CODE = '''
// Cargo.toml content for chess_engine_rust
[package]
name = "chess_engine_rust"
version = "0.1.0"
edition = "2021"

[lib]
name = "chess_engine_rust"
crate-type = ["cdylib"]

[dependencies]
pyo3 = { version = "0.18", features = ["extension-module"] }
rand = "0.8"

// src/lib.rs content
use pyo3::prelude::*;
use pyo3::types::PyList;
use rand::Rng;

#[pyfunction]
fn fast_evaluate(board_state: Vec<i32>, simulations: usize) -> PyResult<f64> {
    // Simple evaluation for demonstration
    let mut score = 0.0;
    let piece_values = [0.0, 1.0, 3.0, 3.0, 5.0, 9.0, 0.0];

    for &piece in &board_state[..64] {
        if piece > 0 {
            score += piece_values[piece as usize];
        } else if piece < 0 {
            score -= piece_values[(-piece) as usize];
        }
    }

    // Add some noise for simulation
    let mut rng = rand::thread_rng();
    score += rng.gen_range(-0.1..0.1);

    Ok(score / 100.0)
}

#[pyfunction]
fn batch_evaluate(board_states: Vec<Vec<i32>>, simulations: usize) -> PyResult<Vec<f64>> {
    let mut results = Vec::new();
    for state in board_states {
        results.push(fast_evaluate(state, simulations)?);
    }
    Ok(results)
}

#[pymodule]
fn chess_engine_rust(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fast_evaluate, m)?)?;
    m.add_function(wrap_pyfunction!(batch_evaluate, m)?)?;
    Ok(())
}
'''

def setup_rust_engine():
    """Setup and compile Rust engine if Rust is available."""
    try:
        # Check if Rust is installed
        result = subprocess.run(['rustc', '--version'],
                              capture_output=True, text=True, timeout=10)
        if result.returncode != 0:
            print("[Rust] Rust compiler not found. Skipping Rust engine setup.")
            return False

        # Create Rust project directory
        rust_dir = os.path.join(os.path.dirname(__file__), 'chess_engine_rust')
        os.makedirs(rust_dir, exist_ok=True)

        # Create Cargo.toml
        cargo_toml = '''[package]
name = "chess_engine_rust"
version = "0.1.0"
edition = "2021"

[lib]
name = "chess_engine_rust"
crate-type = ["cdylib"]

[dependencies]
pyo3 = { version = "0.18", features = ["extension-module"] }
rand = "0.8"
'''

        with open(os.path.join(rust_dir, 'Cargo.toml'), 'w') as f:
            f.write(cargo_toml)

        # Create src directory
        src_dir = os.path.join(rust_dir, 'src')
        os.makedirs(src_dir, exist_ok=True)

        # Create lib.rs
        lib_rs = '''use pyo3::prelude::*;
use pyo3::types::PyList;
use rand::Rng;

#[pyfunction]
fn fast_evaluate(board_state: Vec<i32>, simulations: usize) -> PyResult<f64> {
    // Simple evaluation for demonstration
    let mut score = 0.0;
    let piece_values = [0.0, 1.0, 3.0, 3.0, 5.0, 9.0, 0.0];

    for &piece in &board_state[..64] {
        if piece > 0 {
            score += piece_values[piece as usize];
        } else if piece < 0 {
            score -= piece_values[(-piece) as usize];
        }
    }

    // Add some noise for simulation
    let mut rng = rand::thread_rng();
    score += rng.gen_range(-0.1..0.1);

    Ok(score / 100.0)
}

#[pyfunction]
fn batch_evaluate(board_states: Vec<Vec<i32>>, simulations: usize) -> PyResult<Vec<f64>> {
    let mut results = Vec::new();
    for state in board_states {
        results.push(fast_evaluate(state, simulations)?);
    }
    Ok(results)
}

#[pymodule]
fn chess_engine_rust(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fast_evaluate, m)?)?;
    m.add_function(wrap_pyfunction!(batch_evaluate, m)?)?;
    Ok(())
}
'''

        with open(os.path.join(src_dir, 'lib.rs'), 'w') as f:
            f.write(lib_rs)

        print("[Rust] Rust project created. Run 'cargo build --release' in chess_engine_rust/ to compile.")
        print("[Rust] Then install with 'pip install -e .' from the project root.")

        return True

    except Exception as e:
        print(f"[Rust] Error setting up Rust engine: {e}")
        return False

if __name__ == '__main__':
    setup_rust_engine()
