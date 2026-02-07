"""Utility functions for Relational Reinforcement Learning project."""

import random
import numpy as np
import torch
import gymnasium as gym
from typing import Optional, Union, Dict, Any, Tuple
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # Set gymnasium seed
    gym.utils.seeding.np_random(seed)


def get_device() -> torch.device:
    """Get the best available device (CUDA > MPS > CPU).
    
    Returns:
        torch.device: The selected device
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"Using CUDA device: {torch.cuda.get_device_name()}")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("Using MPS device (Apple Silicon)")
    else:
        device = torch.device("cpu")
        logger.info("Using CPU device")
    
    return device


def ensure_tensor(
    data: Union[np.ndarray, torch.Tensor, float, int], 
    device: torch.device,
    dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Ensure data is a tensor on the specified device.
    
    Args:
        data: Input data to convert
        device: Target device
        dtype: Target dtype
        
    Returns:
        torch.Tensor: Tensor on specified device
    """
    if isinstance(data, np.ndarray):
        tensor = torch.from_numpy(data).to(dtype)
    elif isinstance(data, torch.Tensor):
        tensor = data.to(dtype)
    else:
        tensor = torch.tensor(data, dtype=dtype)
    
    return tensor.to(device)


def compute_graph_statistics(adjacency_matrix: np.ndarray) -> Dict[str, float]:
    """Compute various graph statistics.
    
    Args:
        adjacency_matrix: Adjacency matrix of the graph
        
    Returns:
        Dict containing graph statistics
    """
    import networkx as nx
    
    G = nx.from_numpy_array(adjacency_matrix)
    
    stats = {
        'num_nodes': G.number_of_nodes(),
        'num_edges': G.number_of_edges(),
        'density': nx.density(G),
        'avg_clustering': nx.average_clustering(G),
        'avg_shortest_path': 0.0,
        'diameter': 0.0,
        'assortativity': 0.0
    }
    
    try:
        if nx.is_connected(G):
            stats['avg_shortest_path'] = nx.average_shortest_path_length(G)
            stats['diameter'] = nx.diameter(G)
        else:
            # For disconnected graphs, compute for largest component
            largest_cc = max(nx.connected_components(G), key=len)
            subgraph = G.subgraph(largest_cc)
            stats['avg_shortest_path'] = nx.average_shortest_path_length(subgraph)
            stats['diameter'] = nx.diameter(subgraph)
    except (nx.NetworkXError, ZeroDivisionError):
        pass
    
    try:
        stats['assortativity'] = nx.degree_assortativity_coefficient(G)
    except (nx.NetworkXError, ZeroDivisionError):
        pass
    
    return stats


def normalize_rewards(rewards: np.ndarray, method: str = 'standard') -> np.ndarray:
    """Normalize rewards using specified method.
    
    Args:
        rewards: Array of rewards
        method: Normalization method ('standard', 'minmax', 'robust')
        
    Returns:
        Normalized rewards
    """
    if method == 'standard':
        return (rewards - np.mean(rewards)) / (np.std(rewards) + 1e-8)
    elif method == 'minmax':
        return (rewards - np.min(rewards)) / (np.max(rewards) - np.min(rewards) + 1e-8)
    elif method == 'robust':
        median = np.median(rewards)
        mad = np.median(np.abs(rewards - median))
        return (rewards - median) / (mad + 1e-8)
    else:
        raise ValueError(f"Unknown normalization method: {method}")


class EarlyStopping:
    """Early stopping utility to prevent overfitting."""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0, restore_best_weights: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_score = None
        self.counter = 0
        self.best_weights = None
        
    def __call__(self, score: float, model: torch.nn.Module) -> bool:
        """Check if training should stop.
        
        Args:
            score: Current validation score
            model: Model to potentially restore weights for
            
        Returns:
            True if training should stop
        """
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(model)
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                if self.restore_best_weights:
                    model.load_state_dict(self.best_weights)
                return True
        else:
            self.best_score = score
            self.counter = 0
            self.save_checkpoint(model)
        
        return False
    
    def save_checkpoint(self, model: torch.nn.Module) -> None:
        """Save model checkpoint."""
        if self.restore_best_weights:
            self.best_weights = model.state_dict().copy()


def create_graph_visualization(
    adjacency_matrix: np.ndarray, 
    node_features: Optional[np.ndarray] = None,
    title: str = "Graph Structure"
) -> None:
    """Create a visualization of the graph structure.
    
    Args:
        adjacency_matrix: Adjacency matrix
        node_features: Optional node features for coloring
        title: Plot title
    """
    import matplotlib.pyplot as plt
    import networkx as nx
    
    G = nx.from_numpy_array(adjacency_matrix)
    
    plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(G, k=1, iterations=50)
    
    if node_features is not None:
        # Use first feature dimension for node coloring
        node_colors = node_features[:, 0] if node_features.ndim > 1 else node_features
        nx.draw(G, pos, node_color=node_colors, cmap='viridis', 
                node_size=300, alpha=0.8, with_labels=True)
    else:
        nx.draw(G, pos, node_color='lightblue', node_size=300, 
                alpha=0.8, with_labels=True)
    
    plt.title(title)
    plt.tight_layout()
    plt.show()


def log_training_progress(
    episode: int,
    total_reward: float,
    loss: float,
    epsilon: float,
    graph_stats: Optional[Dict[str, float]] = None
) -> None:
    """Log training progress with optional graph statistics.
    
    Args:
        episode: Current episode number
        total_reward: Total reward for episode
        loss: Training loss
        epsilon: Current exploration rate
        graph_stats: Optional graph statistics
    """
    log_msg = f"Episode {episode:4d} | Reward: {total_reward:8.2f} | Loss: {loss:.4f} | Epsilon: {epsilon:.3f}"
    
    if graph_stats:
        log_msg += f" | Edges: {graph_stats['num_edges']:2d} | Density: {graph_stats['density']:.3f}"
    
    logger.info(log_msg)
