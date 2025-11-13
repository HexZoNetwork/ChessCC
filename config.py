"""
Centralized Configuration Management for Chess AI AlphaCC
Manages all model parameters, training settings, and engine options
"""

import os
import json
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict

@dataclass
class ModelConfig:
    """Neural network architecture configuration."""
    conv_channels: int = 512  # Reduced from ultra-complex 256/512/1024/2048
    transformer_layers: int = 4  # Reduced from 4 layers
    attention_heads: int = 16  # Reduced from 32
    dense_units: int = 1024  # Reduced from 16384/8192/4096
    dropout_rate: float = 0.1  # Reduced from 0.2 for better training
    learning_rate: float = 0.0005  # More conservative learning rate
    weight_decay: float = 1e-4
    max_grad_norm: float = 1.0

@dataclass
class TrainingConfig:
    """Training pipeline configuration."""
    games_per_iteration: int = 100
    simulations_per_move: int = 800  # Reduced from 1600 for speed
    max_moves_per_game: int = 150  # Reduced from 200
    batch_size: int = 32
    epochs_per_iteration: int = 5
    exploration_rate: float = 0.05
    curriculum_stages: int = 10
    save_frequency: int = 5  # Save every 5 games
    use_database: bool = True
    use_stockfish: bool = True
    use_opening_book: bool = True

@dataclass
class EngineConfig:
    """Multi-engine configuration."""
    use_cpp_engine: bool = True
    use_rust_engine: bool = True
    use_stockfish: bool = True
    stockfish_depth: int = 15  # Reduced from 18 for speed
    cpp_threads: int = 4
    rust_simulations: int = 1000

@dataclass
class WebConfig:
    """Web server configuration."""
    host: str = '0.0.0.0'
    port: int = 5000
    debug: bool = False
    max_games: int = 100  # Limit concurrent games
    request_timeout: int = 30  # seconds
    enable_metrics: bool = True

@dataclass
class DatabaseConfig:
    """Training database configuration."""
    max_positions_per_game: int = 100
    batch_save_size: int = 50
    compression_enabled: bool = True
    cache_size: int = 1000  # positions to cache in memory

@dataclass
class LoggingConfig:
    """Logging configuration."""
    level: str = 'INFO'
    file_path: str = 'logs/alphacc.log'
    max_file_size: int = 10 * 1024 * 1024  # 10MB
    backup_count: int = 5
    enable_performance_logging: bool = True

class ConfigManager:
    """Centralized configuration manager."""

    def __init__(self, config_file: str = 'config.json'):
        self.config_file = config_file
        self.model = ModelConfig()
        self.training = TrainingConfig()
        self.engine = EngineConfig()
        self.web = WebConfig()
        self.database = DatabaseConfig()
        self.logging = LoggingConfig()

        # Create logs directory
        os.makedirs('logs', exist_ok=True)

        # Load existing configuration if available
        self.load_config()

    def load_config(self) -> bool:
        """Load configuration from JSON file."""
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r') as f:
                    data = json.load(f)

                # Update configurations from loaded data
                for key, value in data.get('model', {}).items():
                    if hasattr(self.model, key):
                        setattr(self.model, key, value)

                for key, value in data.get('training', {}).items():
                    if hasattr(self.training, key):
                        setattr(self.training, key, value)

                for key, value in data.get('engine', {}).items():
                    if hasattr(self.engine, key):
                        setattr(self.engine, key, value)

                for key, value in data.get('web', {}).items():
                    if hasattr(self.web, key):
                        setattr(self.web, key, value)

                for key, value in data.get('database', {}).items():
                    if hasattr(self.database, key):
                        setattr(self.database, key, value)

                for key, value in data.get('logging', {}).items():
                    if hasattr(self.logging, key):
                        setattr(self.logging, key, value)

                print(f"✅ Loaded configuration from {self.config_file}")
                return True
            except Exception as e:
                print(f"⚠️  Error loading config: {e}. Using defaults.")
                return False
        return False

    def save_config(self) -> bool:
        """Save current configuration to JSON file."""
        try:
            config_data = {
                'model': asdict(self.model),
                'training': asdict(self.training),
                'engine': asdict(self.engine),
                'web': asdict(self.web),
                'database': asdict(self.database),
                'logging': asdict(self.logging)
            }

            with open(self.config_file, 'w') as f:
                json.dump(config_data, f, indent=2)

            print(f"💾 Saved configuration to {self.config_file}")
            return True
        except Exception as e:
            print(f"❌ Error saving config: {e}")
            return False

    def validate_config(self) -> bool:
        """Validate configuration values."""
        errors = []

        # Model validation
        if self.model.conv_channels <= 0:
            errors.append("Model conv_channels must be positive")
        if self.model.attention_heads <= 0:
            errors.append("Model attention_heads must be positive")
        if not (0 < self.model.dropout_rate < 1):
            errors.append("Model dropout_rate must be between 0 and 1")

        # Training validation
        if self.training.games_per_iteration <= 0:
            errors.append("Training games_per_iteration must be positive")
        if self.training.simulations_per_move <= 0:
            errors.append("Training simulations_per_move must be positive")

        # Engine validation
        if self.engine.stockfish_depth <= 0:
            errors.append("Engine stockfish_depth must be positive")

        # Web validation
        if not (1024 <= self.web.port <= 65535):
            errors.append("Web port must be between 1024 and 65535")

        if errors:
            print("❌ Configuration validation errors:")
            for error in errors:
                print(f"  - {error}")
            return False

        print("✅ Configuration validation passed")
        return True

    def get(self, section: str, key: str, default: Any = None) -> Any:
        """Get configuration value by section and key."""
        section_obj = getattr(self, section, None)
        if section_obj and hasattr(section_obj, key):
            return getattr(section_obj, key)
        return default

    def set(self, section: str, key: str, value: Any) -> bool:
        """Set configuration value by section and key."""
        section_obj = getattr(self, section, None)
        if section_obj and hasattr(section_obj, key):
            setattr(section_obj, key, value)
            return True
        return False

    def reset_to_defaults(self):
        """Reset all configurations to default values."""
        self.model = ModelConfig()
        self.training = TrainingConfig()
        self.engine = EngineConfig()
        self.web = WebConfig()
        self.database = DatabaseConfig()
        self.logging = LoggingConfig()
        print("🔄 Reset configuration to defaults")

# Global configuration instance
config = ConfigManager()

def load_config() -> ConfigManager:
    """Convenience function to get global config instance."""
    return config

def save_config() -> bool:
    """Convenience function to save global config."""
    return config.save_config()

def validate_config() -> bool:
    """Convenience function to validate global config."""
    return config.validate_config()

if __name__ == '__main__':
    # Test configuration management
    cfg = ConfigManager()

    # Validate defaults
    if cfg.validate_config():
        print("Default configuration is valid")

    # Save configuration
    cfg.save_config()

    # Test loading
    cfg.load_config()
