"""Tests for Relational Reinforcement Learning components."""

import pytest
import numpy as np
import torch
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from envs import RelationalGraphEnv, GraphConfig
from algorithms import RelationalDQNAgent, RelationalRLConfig
from models import GraphPolicyNetwork, create_graph_data
from utils import set_seed, get_device, compute_graph_statistics


class TestEnvironment:
    """Test cases for the relational graph environment."""
    
    def test_env_creation(self):
        """Test environment creation and basic properties."""
        config = GraphConfig(num_nodes=5, edge_probability=0.3)
        env = RelationalGraphEnv(config)
        
        assert env.num_nodes == 5
        assert env.action_space.n == 3  # add_edge, remove_edge, no_op
        assert env.observation_space.shape[0] == 5 * 3 + 5 * 5  # node_features + adjacency
    
    def test_env_reset(self):
        """Test environment reset functionality."""
        config = GraphConfig(num_nodes=5)
        env = RelationalGraphEnv(config)
        
        obs, info = env.reset(seed=42)
        
        assert isinstance(obs, np.ndarray)
        assert obs.shape == env.observation_space.shape
        assert 'graph_stats' in info
        assert 'step_count' in info
    
    def test_env_step(self):
        """Test environment step functionality."""
        config = GraphConfig(num_nodes=5)
        env = RelationalGraphEnv(config)
        
        obs, info = env.reset(seed=42)
        
        # Test all actions
        for action in range(env.action_space.n):
            next_obs, reward, terminated, truncated, info = env.step(action)
            
            assert isinstance(next_obs, np.ndarray)
            assert isinstance(reward, float)
            assert isinstance(terminated, bool)
            assert isinstance(truncated, bool)
            assert isinstance(info, dict)
    
    def test_graph_statistics(self):
        """Test graph statistics computation."""
        config = GraphConfig(num_nodes=5)
        env = RelationalGraphEnv(config)
        
        obs, info = env.reset(seed=42)
        stats = info['graph_stats']
        
        assert 'num_nodes' in stats
        assert 'num_edges' in stats
        assert 'density' in stats
        assert 'avg_clustering' in stats
        assert stats['num_nodes'] == 5


class TestModels:
    """Test cases for graph neural network models."""
    
    def test_graph_policy_network(self):
        """Test graph policy network creation and forward pass."""
        device = get_device()
        
        policy_net = GraphPolicyNetwork(
            node_feature_dim=3,
            action_dim=2,
            hidden_dim=32,
            use_attention=False
        ).to(device)
        
        # Create dummy graph data
        node_features = np.random.randn(5, 3)
        adjacency_matrix = np.random.randint(0, 2, (5, 5))
        adjacency_matrix = adjacency_matrix + adjacency_matrix.T  # Make symmetric
        np.fill_diagonal(adjacency_matrix, 0)  # Remove self-loops
        
        graph_data = create_graph_data(node_features, adjacency_matrix, device)
        
        # Forward pass
        action_logits = policy_net(graph_data)
        
        assert action_logits.shape == (5, 2)  # 5 nodes, 2 actions
    
    def test_graph_q_network(self):
        """Test graph Q-network creation and forward pass."""
        device = get_device()
        
        q_net = GraphQNetwork(
            node_feature_dim=3,
            action_dim=2,
            hidden_dim=32
        ).to(device)
        
        # Create dummy graph data
        node_features = np.random.randn(5, 3)
        adjacency_matrix = np.random.randint(0, 2, (5, 5))
        adjacency_matrix = adjacency_matrix + adjacency_matrix.T
        np.fill_diagonal(adjacency_matrix, 0)
        
        graph_data = create_graph_data(node_features, adjacency_matrix, device)
        
        # Forward pass
        q_values = q_net(graph_data)
        
        assert q_values.shape == (5, 2)  # 5 nodes, 2 actions


class TestAlgorithms:
    """Test cases for RL algorithms."""
    
    def test_dqn_agent_creation(self):
        """Test DQN agent creation."""
        config = RelationalRLConfig()
        agent = RelationalDQNAgent(config, node_feature_dim=3, action_dim=2)
        
        assert agent.action_dim == 2
        assert agent.epsilon == config.epsilon_start
        assert len(agent.replay_buffer) == 0
    
    def test_dqn_action_selection(self):
        """Test DQN action selection."""
        config = RelationalRLConfig()
        agent = RelationalDQNAgent(config, node_feature_dim=3, action_dim=2)
        
        # Create dummy state and graph data
        state = np.random.randn(20)  # obs_dim = 5*3 + 5*5 = 40, but we'll use 20 for simplicity
        node_features = np.random.randn(5, 3)
        adjacency_matrix = np.random.randint(0, 2, (5, 5))
        adjacency_matrix = adjacency_matrix + adjacency_matrix.T
        np.fill_diagonal(adjacency_matrix, 0)
        graph_data = (node_features, adjacency_matrix)
        
        action = agent.select_action(state, graph_data, training=True)
        
        assert 0 <= action < 2
    
    def test_dqn_experience_storage(self):
        """Test DQN experience storage."""
        config = RelationalRLConfig()
        agent = RelationalDQNAgent(config, node_feature_dim=3, action_dim=2)
        
        # Store experience
        state = np.random.randn(20)
        action = 1
        reward = 0.5
        next_state = np.random.randn(20)
        done = False
        graph_data = (np.random.randn(5, 3), np.random.randint(0, 2, (5, 5)))
        next_graph_data = (np.random.randn(5, 3), np.random.randint(0, 2, (5, 5)))
        
        agent.store_experience(state, action, reward, next_state, done, graph_data, next_graph_data)
        
        assert len(agent.replay_buffer) == 1


class TestUtils:
    """Test cases for utility functions."""
    
    def test_set_seed(self):
        """Test random seed setting."""
        set_seed(42)
        
        # Test numpy
        np.random.seed(42)
        val1 = np.random.randn()
        
        set_seed(42)
        val2 = np.random.randn()
        
        assert val1 == val2
    
    def test_get_device(self):
        """Test device detection."""
        device = get_device()
        
        assert isinstance(device, torch.device)
        assert device.type in ['cpu', 'cuda', 'mps']
    
    def test_compute_graph_statistics(self):
        """Test graph statistics computation."""
        # Create a simple graph
        adjacency_matrix = np.array([
            [0, 1, 0, 1],
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [1, 0, 1, 0]
        ])
        
        stats = compute_graph_statistics(adjacency_matrix)
        
        assert 'num_nodes' in stats
        assert 'num_edges' in stats
        assert 'density' in stats
        assert stats['num_nodes'] == 4
        assert stats['num_edges'] == 4


class TestIntegration:
    """Integration tests."""
    
    def test_training_loop(self):
        """Test basic training loop."""
        config = GraphConfig(num_nodes=5, max_steps=10)
        env = RelationalGraphEnv(config)
        
        agent_config = RelationalRLConfig(batch_size=4)
        agent = RelationalDQNAgent(agent_config, node_feature_dim=3, action_dim=3)
        
        # Short training loop
        for episode in range(5):
            obs, info = env.reset(seed=42 + episode)
            done = False
            step_count = 0
            
            graph_data = env.get_graph_data()
            
            while not done and step_count < 5:  # Limit steps for testing
                action = agent.select_action(obs, graph_data, training=True)
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                next_graph_data = env.get_graph_data()
                agent.store_experience(obs, action, reward, next_obs, done, graph_data, next_graph_data)
                
                obs = next_obs
                graph_data = next_graph_data
                step_count += 1
            
            # Train if we have enough experiences
            if len(agent.replay_buffer) >= agent_config.batch_size:
                loss = agent.train()
                assert loss is not None
                assert isinstance(loss, float)


if __name__ == "__main__":
    pytest.main([__file__])
