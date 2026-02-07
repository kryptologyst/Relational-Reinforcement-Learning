"""Relational Reinforcement Learning Environment."""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import networkx as nx
from typing import Dict, Any, Tuple, Optional, List
import matplotlib.pyplot as plt
from dataclasses import dataclass


@dataclass
class GraphConfig:
    """Configuration for graph environment."""
    num_nodes: int = 10
    edge_probability: float = 0.3
    node_feature_dim: int = 3
    max_steps: int = 100
    reward_type: str = "density"  # "density", "clustering", "connectivity"
    action_space_type: str = "edge_modification"  # "edge_modification", "node_selection"


class RelationalGraphEnv(gym.Env):
    """Relational Graph Environment for Reinforcement Learning.
    
    This environment simulates a graph structure where agents can modify edges
    between nodes. The goal is to learn relational patterns that lead to
    desirable graph properties.
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}
    
    def __init__(self, config: GraphConfig):
        super().__init__()
        
        self.config = config
        self.num_nodes = config.num_nodes
        self.node_feature_dim = config.node_feature_dim
        self.max_steps = config.max_steps
        self.reward_type = config.reward_type
        
        # Initialize graph
        self.graph = None
        self.node_features = None
        self.step_count = 0
        
        # Define action and observation spaces
        if config.action_space_type == "edge_modification":
            # Actions: 0=add_edge, 1=remove_edge, 2=no_op
            self.action_space = spaces.Discrete(3)
        else:
            # Actions: select node indices
            self.action_space = spaces.Discrete(self.num_nodes)
        
        # Observation space: node features + adjacency matrix
        obs_dim = self.num_nodes * self.node_feature_dim + self.num_nodes * self.num_nodes
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        
        # Initialize environment
        self.reset()
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment to initial state.
        
        Args:
            seed: Random seed
            options: Additional options
            
        Returns:
            Initial observation and info dict
        """
        super().reset(seed=seed)
        
        if seed is not None:
            np.random.seed(seed)
        
        # Generate random graph
        self.graph = nx.erdos_renyi_graph(
            self.num_nodes, 
            self.config.edge_probability,
            seed=seed
        )
        
        # Generate random node features
        self.node_features = np.random.randn(self.num_nodes, self.node_feature_dim)
        
        # Reset step counter
        self.step_count = 0
        
        # Get initial observation
        obs = self._get_observation()
        
        info = {
            "graph_stats": self._compute_graph_statistics(),
            "step_count": self.step_count
        }
        
        return obs, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one step in the environment.
        
        Args:
            action: Action to take
            
        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        self.step_count += 1
        
        # Execute action
        if self.config.action_space_type == "edge_modification":
            self._execute_edge_action(action)
        else:
            self._execute_node_action(action)
        
        # Get new observation
        obs = self._get_observation()
        
        # Compute reward
        reward = self._compute_reward()
        
        # Check termination conditions
        terminated = self._is_terminated()
        truncated = self.step_count >= self.max_steps
        
        # Info dict
        info = {
            "graph_stats": self._compute_graph_statistics(),
            "step_count": self.step_count,
            "action_taken": action,
            "reward_components": self._get_reward_components()
        }
        
        return obs, reward, terminated, truncated, info
    
    def _execute_edge_action(self, action: int) -> None:
        """Execute edge modification action."""
        if action == 0:  # Add edge
            # Find two random nodes that are not connected
            available_pairs = []
            for i in range(self.num_nodes):
                for j in range(i + 1, self.num_nodes):
                    if not self.graph.has_edge(i, j):
                        available_pairs.append((i, j))
            
            if available_pairs:
                node1, node2 = available_pairs[np.random.choice(len(available_pairs))]
                self.graph.add_edge(node1, node2)
        
        elif action == 1:  # Remove edge
            edges = list(self.graph.edges)
            if edges:
                edge = edges[np.random.choice(len(edges))]
                self.graph.remove_edge(*edge)
        
        # Action 2 is no-op
    
    def _execute_node_action(self, action: int) -> None:
        """Execute node selection action."""
        # Modify features of selected node
        if 0 <= action < self.num_nodes:
            # Add small random perturbation to node features
            perturbation = np.random.randn(self.node_feature_dim) * 0.1
            self.node_features[action] += perturbation
    
    def _get_observation(self) -> np.ndarray:
        """Get current observation."""
        # Flatten node features
        node_features_flat = self.node_features.flatten()
        
        # Get adjacency matrix
        adjacency_matrix = nx.adjacency_matrix(self.graph).toarray()
        adjacency_flat = adjacency_matrix.flatten()
        
        # Combine features and adjacency
        obs = np.concatenate([node_features_flat, adjacency_flat])
        
        return obs.astype(np.float32)
    
    def _compute_reward(self) -> float:
        """Compute reward based on graph properties."""
        stats = self._compute_graph_statistics()
        
        if self.reward_type == "density":
            # Reward based on graph density
            reward = stats["density"]
        elif self.reward_type == "clustering":
            # Reward based on clustering coefficient
            reward = stats["avg_clustering"]
        elif self.reward_type == "connectivity":
            # Reward based on connectivity (shortest path length)
            if stats["avg_shortest_path"] > 0:
                reward = 1.0 / stats["avg_shortest_path"]
            else:
                reward = 0.0
        else:
            reward = 0.0
        
        return float(reward)
    
    def _get_reward_components(self) -> Dict[str, float]:
        """Get detailed reward components."""
        stats = self._compute_graph_statistics()
        return {
            "density": stats["density"],
            "clustering": stats["avg_clustering"],
            "connectivity": 1.0 / max(stats["avg_shortest_path"], 1e-8),
            "num_edges": stats["num_edges"]
        }
    
    def _compute_graph_statistics(self) -> Dict[str, float]:
        """Compute various graph statistics."""
        stats = {
            "num_nodes": self.graph.number_of_nodes(),
            "num_edges": self.graph.number_of_edges(),
            "density": nx.density(self.graph),
            "avg_clustering": nx.average_clustering(self.graph),
            "avg_shortest_path": 0.0,
            "diameter": 0.0,
            "assortativity": 0.0
        }
        
        try:
            if nx.is_connected(self.graph):
                stats["avg_shortest_path"] = nx.average_shortest_path_length(self.graph)
                stats["diameter"] = nx.diameter(self.graph)
            else:
                # For disconnected graphs, compute for largest component
                largest_cc = max(nx.connected_components(self.graph), key=len)
                subgraph = self.graph.subgraph(largest_cc)
                if len(subgraph) > 1:
                    stats["avg_shortest_path"] = nx.average_shortest_path_length(subgraph)
                    stats["diameter"] = nx.diameter(subgraph)
        except (nx.NetworkXError, ZeroDivisionError):
            pass
        
        try:
            stats["assortativity"] = nx.degree_assortativity_coefficient(self.graph)
        except (nx.NetworkXError, ZeroDivisionError):
            pass
        
        return stats
    
    def _is_terminated(self) -> bool:
        """Check if episode should terminate."""
        # Terminate if graph becomes fully connected or disconnected
        stats = self._compute_graph_statistics()
        return stats["density"] >= 0.9 or stats["density"] <= 0.1
    
    def render(self, mode: str = "human") -> Optional[np.ndarray]:
        """Render the environment."""
        if mode == "human":
            self._render_human()
        elif mode == "rgb_array":
            return self._render_rgb_array()
        else:
            raise ValueError(f"Unsupported render mode: {mode}")
    
    def _render_human(self) -> None:
        """Render environment for human viewing."""
        plt.figure(figsize=(10, 8))
        
        # Create subplot for graph
        plt.subplot(2, 2, 1)
        pos = nx.spring_layout(self.graph, k=1, iterations=50)
        nx.draw(self.graph, pos, with_labels=True, node_color='lightblue', 
                node_size=500, font_size=10, font_weight='bold')
        plt.title(f"Graph Structure (Step {self.step_count})")
        
        # Node features heatmap
        plt.subplot(2, 2, 2)
        plt.imshow(self.node_features.T, cmap='viridis', aspect='auto')
        plt.colorbar()
        plt.title("Node Features")
        plt.xlabel("Node Index")
        plt.ylabel("Feature Dimension")
        
        # Graph statistics
        plt.subplot(2, 2, 3)
        stats = self._compute_graph_statistics()
        stat_names = list(stats.keys())
        stat_values = list(stats.values())
        plt.bar(stat_names, stat_values)
        plt.title("Graph Statistics")
        plt.xticks(rotation=45)
        
        # Adjacency matrix
        plt.subplot(2, 2, 4)
        adjacency_matrix = nx.adjacency_matrix(self.graph).toarray()
        plt.imshow(adjacency_matrix, cmap='Blues')
        plt.title("Adjacency Matrix")
        plt.xlabel("Node Index")
        plt.ylabel("Node Index")
        
        plt.tight_layout()
        plt.show()
    
    def _render_rgb_array(self) -> np.ndarray:
        """Render environment as RGB array."""
        fig, ax = plt.subplots(figsize=(8, 6))
        
        pos = nx.spring_layout(self.graph, k=1, iterations=50)
        nx.draw(self.graph, pos, ax=ax, with_labels=True, node_color='lightblue',
                node_size=300, font_size=8)
        
        ax.set_title(f"Graph Structure (Step {self.step_count})")
        
        # Convert to RGB array
        fig.canvas.draw()
        rgb_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        rgb_array = rgb_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        
        plt.close(fig)
        return rgb_array
    
    def get_graph_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get current graph data for PyTorch Geometric.
        
        Returns:
            Tuple of (node_features, adjacency_matrix)
        """
        adjacency_matrix = nx.adjacency_matrix(self.graph).toarray()
        return self.node_features, adjacency_matrix
    
    def close(self) -> None:
        """Close the environment."""
        plt.close('all')


class RelationalMultiAgentEnv(gym.Env):
    """Multi-agent relational environment where multiple agents interact with the graph."""
    
    def __init__(self, config: GraphConfig, num_agents: int = 2):
        super().__init__()
        
        self.config = config
        self.num_agents = num_agents
        self.num_nodes = config.num_nodes
        self.node_feature_dim = config.node_feature_dim
        self.max_steps = config.max_steps
        
        # Initialize graph
        self.graph = None
        self.node_features = None
        self.step_count = 0
        self.agent_positions = None
        
        # Action space: each agent can select a node
        self.action_space = spaces.Discrete(self.num_nodes)
        
        # Observation space: node features + adjacency + agent positions
        obs_dim = (self.num_nodes * self.node_feature_dim + 
                  self.num_nodes * self.num_nodes + 
                  self.num_agents)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        
        self.reset()
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the multi-agent environment."""
        super().reset(seed=seed)
        
        if seed is not None:
            np.random.seed(seed)
        
        # Generate random graph
        self.graph = nx.erdos_renyi_graph(
            self.num_nodes, 
            self.config.edge_probability,
            seed=seed
        )
        
        # Generate random node features
        self.node_features = np.random.randn(self.num_nodes, self.node_feature_dim)
        
        # Initialize agent positions
        self.agent_positions = np.random.choice(self.num_nodes, self.num_agents, replace=False)
        
        # Reset step counter
        self.step_count = 0
        
        obs = self._get_observation()
        info = {
            "graph_stats": self._compute_graph_statistics(),
            "agent_positions": self.agent_positions.copy(),
            "step_count": self.step_count
        }
        
        return obs, info
    
    def step(self, actions: List[int]) -> Tuple[np.ndarray, List[float], bool, bool, Dict[str, Any]]:
        """Execute actions for all agents."""
        self.step_count += 1
        
        # Execute actions for each agent
        rewards = []
        for agent_id, action in enumerate(actions):
            reward = self._execute_agent_action(agent_id, action)
            rewards.append(reward)
        
        obs = self._get_observation()
        terminated = self._is_terminated()
        truncated = self.step_count >= self.max_steps
        
        info = {
            "graph_stats": self._compute_graph_statistics(),
            "agent_positions": self.agent_positions.copy(),
            "step_count": self.step_count,
            "individual_rewards": rewards
        }
        
        return obs, rewards, terminated, truncated, info
    
    def _execute_agent_action(self, agent_id: int, action: int) -> float:
        """Execute action for a specific agent."""
        if 0 <= action < self.num_nodes:
            # Move agent to selected node
            self.agent_positions[agent_id] = action
            
            # Modify node features based on agent presence
            self.node_features[action] += np.random.randn(self.node_feature_dim) * 0.05
            
            # Reward based on node connectivity
            degree = self.graph.degree(action)
            reward = degree / (self.num_nodes - 1)  # Normalize by max possible degree
            
            return reward
        
        return 0.0
    
    def _get_observation(self) -> np.ndarray:
        """Get observation including agent positions."""
        # Node features
        node_features_flat = self.node_features.flatten()
        
        # Adjacency matrix
        adjacency_matrix = nx.adjacency_matrix(self.graph).toarray()
        adjacency_flat = adjacency_matrix.flatten()
        
        # Agent positions (one-hot encoded)
        agent_positions_flat = np.zeros(self.num_agents)
        for i, pos in enumerate(self.agent_positions):
            agent_positions_flat[i] = pos / (self.num_nodes - 1)  # Normalize
        
        obs = np.concatenate([node_features_flat, adjacency_flat, agent_positions_flat])
        return obs.astype(np.float32)
    
    def _compute_graph_statistics(self) -> Dict[str, float]:
        """Compute graph statistics."""
        stats = {
            "num_nodes": self.graph.number_of_nodes(),
            "num_edges": self.graph.number_of_edges(),
            "density": nx.density(self.graph),
            "avg_clustering": nx.average_clustering(self.graph)
        }
        return stats
    
    def _is_terminated(self) -> bool:
        """Check termination condition."""
        return self.step_count >= self.max_steps
    
    def get_graph_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get current graph data."""
        adjacency_matrix = nx.adjacency_matrix(self.graph).toarray()
        return self.node_features, adjacency_matrix
