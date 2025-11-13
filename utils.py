"""
Common Utility Functions for Chess AI AlphaCC
Provides logging, error handling, performance monitoring, and helper functions
"""

import os
import sys
import time
import logging
import psutil
import functools
from typing import Any, Callable, Optional, Dict, List
from datetime import datetime
from contextlib import contextmanager
import torch
import gc

# Global logger instance
_logger = None

def setup_logging(
    level: str = 'INFO',
    file_path: str = 'logs/alphacc.log',
    max_file_size: int = 10 * 1024 * 1024,
    backup_count: int = 5,
    enable_performance_logging: bool = True
) -> logging.Logger:
    """
    Setup comprehensive logging for the application.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        file_path: Path to log file
        max_file_size: Maximum log file size in bytes
        backup_count: Number of backup files to keep
        enable_performance_logging: Whether to enable performance logging

    Returns:
        Configured logger instance
    """
    global _logger

    if _logger is not None:
        return _logger

    # Create logs directory
    os.makedirs(os.path.dirname(file_path), exist_ok=True)

    # Convert string level to logging level
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    # Create logger
    _logger = logging.getLogger('alphacc')
    _logger.setLevel(numeric_level)

    # Remove existing handlers
    for handler in _logger.handlers[:]:
        _logger.removeHandler(handler)

    # Create formatters
    file_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
    )
    console_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s'
    )

    # File handler with rotation
    from logging.handlers import RotatingFileHandler
    file_handler = RotatingFileHandler(
        file_path,
        maxBytes=max_file_size,
        backupCount=backup_count
    )
    file_handler.setLevel(numeric_level)
    file_handler.setFormatter(file_formatter)
    _logger.addHandler(file_handler)

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(console_formatter)
    _logger.addHandler(console_handler)

    # Performance logging if enabled
    if enable_performance_logging:
        perf_logger = logging.getLogger('alphacc.performance')
        perf_logger.setLevel(logging.INFO)

        perf_file_handler = RotatingFileHandler(
            file_path.replace('.log', '_perf.log'),
            maxBytes=max_file_size,
            backupCount=backup_count
        )
        perf_file_handler.setFormatter(file_formatter)
        perf_logger.addHandler(perf_file_handler)
        perf_logger.propagate = False

        # Add performance logger as child
        _logger.performance = perf_logger

    _logger.info(f"Logging initialized at level {level}")
    return _logger

def get_logger() -> logging.Logger:
    """Get the global logger instance."""
    global _logger
    if _logger is None:
        _logger = setup_logging()
    return _logger

@contextmanager
def time_function(operation_name: str = "operation"):
    """Context manager to time function execution."""
    logger = get_logger()
    start_time = time.time()
    try:
        yield
    finally:
        elapsed = time.time() - start_time
        logger.performance.info(".4f")

def time_function_decorator(func: Callable) -> Callable:
    """Decorator to time function execution."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with time_function(func.__name__):
            return func(*args, **kwargs)
    return wrapper

def memory_usage() -> Dict[str, float]:
    """Get current memory usage statistics."""
    process = psutil.Process(os.getpid())
    memory_info = process.memory_info()

    return {
        'rss': memory_info.rss / 1024 / 1024,  # MB
        'vms': memory_info.vms / 1024 / 1024,  # MB
        'percent': process.memory_percent(),
        'cpu_percent': process.cpu_percent(interval=0.1)
    }

def log_memory_usage(operation: str = ""):
    """Log current memory usage."""
    logger = get_logger()
    mem_info = memory_usage()

    message = ".1f"
    if operation:
        message = f"{operation} - {message}"

    logger.performance.info(message)

def safe_import(module_name: str, fallback: Any = None) -> Any:
    """
    Safely import a module with fallback.

    Args:
        module_name: Name of module to import
        fallback: Fallback value if import fails

    Returns:
        Imported module or fallback value
    """
    try:
        __import__(module_name)
        return sys.modules[module_name]
    except ImportError:
        get_logger().warning(f"Failed to import {module_name}, using fallback")
        return fallback

def cleanup_memory():
    """Force garbage collection and CUDA cache clearing."""
    logger = get_logger()

    # Python garbage collection
    collected = gc.collect()
    logger.debug(f"Garbage collected {collected} objects")

    # CUDA cache clearing if available
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        logger.debug("CUDA cache cleared")

def validate_board_state(board_state) -> bool:
    """Validate chess board state for common errors."""
    if not isinstance(board_state, (list, tuple, torch.Tensor)):
        return False

    if isinstance(board_state, torch.Tensor):
        board_state = board_state.tolist()

    # Check length (should be 1400 for the current implementation)
    if len(board_state) != 1400:
        get_logger().warning(f"Board state length {len(board_state)} != 1400")
        return False

    # Check for NaN or infinite values
    for i, val in enumerate(board_state):
        if not isinstance(val, (int, float)) or not (val == val):  # NaN check
            get_logger().warning(f"Invalid value at position {i}: {val}")
            return False

    return True

def format_time(seconds: float) -> str:
    """Format time duration in human-readable format."""
    if seconds < 60:
        return ".2f"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return ".2f"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return ".2f"

def safe_divide(a: float, b: float, default: float = 0.0) -> float:
    """Safe division that returns default value if divisor is zero."""
    try:
        return a / b if b != 0 else default
    except (ZeroDivisionError, TypeError):
        return default

def clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp value between min and max."""
    return max(min_val, min(max_val, value))

def exponential_moving_average(values: List[float], alpha: float = 0.1) -> List[float]:
    """Calculate exponential moving average of a list of values."""
    if not values:
        return []

    ema = [values[0]]
    for value in values[1:]:
        ema.append(alpha * value + (1 - alpha) * ema[-1])
    return ema

def calculate_elo_rating(current_elo: float, opponent_elo: float, score: float, k_factor: float = 32) -> float:
    """
    Calculate new ELO rating after a game.

    Args:
        current_elo: Current player's ELO rating
        opponent_elo: Opponent's ELO rating
        score: Game result (1.0 for win, 0.5 for draw, 0.0 for loss)
        k_factor: K-factor for rating calculation

    Returns:
        New ELO rating
    """
    expected_score = 1 / (1 + 10 ** ((opponent_elo - current_elo) / 400))
    return current_elo + k_factor * (score - expected_score)

class PerformanceTracker:
    """Real-time performance monitoring and statistics."""

    def __init__(self):
        self.start_time = time.time()
        self.operations = {}
        self.metrics = {
            'games_played': 0,
            'moves_evaluated': 0,
            'training_iterations': 0,
            'memory_peak': 0,
            'cpu_usage_avg': 0,
            'errors_count': 0
        }

    def start_operation(self, name: str):
        """Start timing an operation."""
        self.operations[name] = {
            'start_time': time.time(),
            'count': self.operations.get(name, {}).get('count', 0) + 1
        }

    def end_operation(self, name: str):
        """End timing an operation."""
        if name in self.operations:
            elapsed = time.time() - self.operations[name]['start_time']
            self.operations[name]['total_time'] = self.operations[name].get('total_time', 0) + elapsed
            self.operations[name]['avg_time'] = self.operations[name]['total_time'] / self.operations[name]['count']

    def update_metric(self, name: str, value: float):
        """Update a performance metric."""
        if name in self.metrics:
            if name.endswith('_peak'):
                self.metrics[name] = max(self.metrics[name], value)
            elif name.endswith('_avg'):
                # Simple moving average
                self.metrics[name] = (self.metrics[name] + value) / 2
            else:
                self.metrics[name] += value

    def get_stats(self) -> Dict[str, Any]:
        """Get current performance statistics."""
        current_time = time.time()
        uptime = current_time - self.start_time

        stats = {
            'uptime': uptime,
            'uptime_formatted': format_time(uptime),
            **self.metrics,
            'operations': self.operations.copy()
        }

        # Add memory info
        stats.update(memory_usage())

        return stats

    def log_stats(self):
        """Log current performance statistics."""
        logger = get_logger()
        stats = self.get_stats()

        logger.performance.info("=== Performance Stats ===")
        logger.performance.info(".1f")
        logger.performance.info(f"Games Played: {stats['games_played']}")
        logger.performance.info(f"Moves Evaluated: {stats['moves_evaluated']}")
        logger.performance.info(".1f")
        logger.performance.info(".1f")
        logger.performance.info(".1f")
        logger.performance.info(f"Errors: {stats['errors_count']}")

        for op_name, op_data in stats['operations'].items():
            if 'avg_time' in op_data:
                logger.performance.info(".4f")

# Global performance tracker
performance_tracker = PerformanceTracker()

def get_performance_stats() -> Dict[str, Any]:
    """Get global performance statistics."""
    return performance_tracker.get_stats()

def log_performance_stats():
    """Log global performance statistics."""
    performance_tracker.log_stats()

# Error handling utilities
class ChessAIError(Exception):
    """Base exception for Chess AI errors."""
    pass

class ModelError(ChessAIError):
    """Neural network model errors."""
    pass

class TrainingError(ChessAIError):
    """Training pipeline errors."""
    pass

class EngineError(ChessAIError):
    """Multi-engine integration errors."""
    pass

def handle_errors(func: Callable) -> Callable:
    """Decorator to handle and log errors gracefully."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            logger = get_logger()
            logger.error(f"Error in {func.__name__}: {e}", exc_info=True)
            performance_tracker.update_metric('errors_count', 1)

            # Re-raise ChessAI errors, wrap others
            if isinstance(e, ChessAIError):
                raise
            else:
                raise ChessAIError(f"Unexpected error in {func.__name__}: {e}") from e
    return wrapper

if __name__ == '__main__':
    # Test utilities
    logger = setup_logging()
    logger.info("Testing utility functions")

    # Test memory usage
    log_memory_usage("Initial state")

    # Test performance tracking
    performance_tracker.start_operation("test_operation")
    time.sleep(0.1)
    performance_tracker.end_operation("test_operation")

    performance_tracker.update_metric('games_played', 1)
    performance_tracker.update_metric('moves_evaluated', 100)

    log_performance_stats()

    logger.info("Utility functions test completed")
