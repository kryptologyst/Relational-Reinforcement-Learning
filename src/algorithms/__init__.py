"""Relational Reinforcement Learning Algorithms."""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from collections import deque
import random
from dataclasses import dataclass

from ..models import GraphPolicyNetwork, GraphQNetwork, create_graph_data
from ..utils import get_device, ensure_tensor, compute_graph_statistics


@dataclass
class RelationalRLConfig:
    """Configuration for Relational RL algorithms."""
    learning_rate: float = 0.001
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay: int = 1000
    buffer_size: int = 10000
    batch_size: int = 32
    target_update_freq: int = 100
    hidden_dim: int = 64
    num_layers: int = 3
    dropout: float = 0.1
    use_attention: bool = False
    device: Optional[torch.device] = None


class RelationalReplayBuffer:
    """Replay buffer for storing relational experiences."""
    
    def __init__(self, capacity: int, device: torch.device):
        self.capacity = capacity
        self.device = device
        self.buffer = deque(maxlen=capacity)
    
    def push(
        self, 
        state: np.ndarray, 
        action: int, 
        reward: float, 
        next_state: np.ndarray, 
        done: bool,
        graph_data: Tuple[np.ndarray, np.ndarray],
        next_graph_data: Tuple[np.ndarray, np.ndarray]
    ) -> None:
        """Add experience to buffer."""
        experience = {
            'state': state,
            'action': action,
            'reward': reward,
            'next_state': next_state,
            'done': done,
            'graph_data': graph_data,
            'next_graph_data': next_graph_data
        }
        self.buffer.append(experience)
    
    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        """Sample batch of experiences."""
        batch = random.sample(self.buffer, batch_size)
        
        states = torch.stack([ensure_tensor(exp['state'], self.device) for exp in batch])
        actions = torch.tensor([exp['action'] for exp in batch], device=self.device)
        rewards = torch.tensor([exp['reward'] for exp in batch], device=self.device, dtype=torch.float32)
        next_states = torch.stack([ensure_tensor(exp['next_state'], self.device) for exp in batch])
        dones = torch.tensor([exp['done'] for exp in batch], device=self.device, dtype=torch.bool)
        
        return {
            'states': states,
            'actions': actions,
            'rewards': rewards,
            'next_states': next_states,
            'dones': dones,
            'graph_data': [exp['graph_data'] for exp in batch],
            'next_graph_data': [exp['next_graph_data'] for exp in batch]
        }
    
    def __len__(self) -> int:
        return len(self.buffer)


class RelationalDQNAgent:
    """Relational Deep Q-Network agent."""
    
    def __init__(self, config: RelationalRLConfig, node_feature_dim: int, action_dim: int):
        self.config = config
        self.device = config.device or get_device()
        self.node_feature_dim = node_feature_dim
        self.action_dim = action_dim
        
        # Networks
        self.q_network = GraphQNetwork(
            node_feature_dim=node_feature_dim,
            action_dim=action_dim,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            dropout=config.dropout,
            use_attention=config.use_attention
        ).to(self.device)
        
        self.target_network = GraphQNetwork(
            node_feature_dim=node_feature_dim,
            action_dim=action_dim,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            dropout=config.dropout,
            use_attention=config.use_attention
        ).to(self.device)
        
        # Copy weights to target network
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=config.learning_rate)
        
        # Replay buffer
        self.replay_buffer = RelationalReplayBuffer(config.buffer_size, self.device)
        
        # Training parameters
        self.epsilon = config.epsilon_start
        self.epsilon_end = config.epsilon_end
        self.epsilon_decay = config.epsilon_decay
        self.gamma = config.gamma
        self.batch_size = config.batch_size
        self.target_update_freq = config.target_update_freq
        
        # Training statistics
        self.training_step = 0
        self.losses = []
        
    def select_action(self, state: np.ndarray, graph_data: Tuple[np.ndarray, np.ndarray], training: bool = True) -> int:
        """Select action using epsilon-greedy policy."""
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        
        with torch.no_grad():
            node_features, adjacency_matrix = graph_data
            graph_data_tensor = create_graph_data(node_features, adjacency_matrix, self.device)
            
            q_values = self.q_network(graph_data_tensor)
            # Take action with highest Q-value (assuming single node action)
            action = torch.argmax(q_values[0]).item()
            
        return action
    
    def store_experience(
        self, 
        state: np.ndarray, 
        action: int, 
        reward: float, 
        next_state: np.ndarray, 
        done: bool,
        graph_data: Tuple[np.ndarray, np.ndarray],
        next_graph_data: Tuple[np.ndarray, np.ndarray]
    ) -> None:
        """Store experience in replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done, graph_data, next_graph_data)
    
    def train(self) -> Optional[float]:
        """Train the agent on a batch of experiences."""
        if len(self.replay_buffer) < self.batch_size:
            return None
        
        # Sample batch
        batch = self.replay_buffer.sample(self.batch_size)
        
        # Compute Q-values for current states
        current_q_values = []
        for i in range(self.batch_size):
            node_features, adjacency_matrix = batch['graph_data'][i]
            graph_data = create_graph_data(node_features, adjacency_matrix, self.device)
            q_values = self.q_network(graph_data)
            current_q_values.append(q_values[0][batch['actions'][i]])
        
        current_q_values = torch.stack(current_q_values)
        
        # Compute target Q-values
        with torch.no_grad():
            next_q_values = []
            for i in range(self.batch_size):
                node_features, adjacency_matrix = batch['next_graph_data'][i]
                graph_data = create_graph_data(node_features, adjacency_matrix, self.device)
                q_values = self.target_network(graph_data)
                next_q_values.append(torch.max(q_values[0]))
            
            next_q_values = torch.stack(next_q_values)
            target_q_values = batch['rewards'] + self.gamma * next_q_values * (~batch['dones'])
        
        # Compute loss
        loss = F.mse_loss(current_q_values, target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update target network
        self.training_step += 1
        if self.training_step % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon - (self.epsilon_start - self.epsilon_end) / self.epsilon_decay)
        
        # Store loss
        self.losses.append(loss.item())
        
        return loss.item()
    
    def get_training_stats(self) -> Dict[str, Any]:
        """Get training statistics."""
        return {
            'epsilon': self.epsilon,
            'training_step': self.training_step,
            'buffer_size': len(self.replay_buffer),
            'avg_loss': np.mean(self.losses[-100:]) if self.losses else 0.0
        }


class RelationalPolicyGradientAgent:
    """Relational Policy Gradient agent using REINFORCE."""
    
    def __init__(self, config: RelationalRLConfig, node_feature_dim: int, action_dim: int):
        self.config = config
        self.device = config.device or get_device()
        self.node_feature_dim = node_feature_dim
        self.action_dim = action_dim
        
        # Policy network
        self.policy_network = GraphPolicyNetwork(
            node_feature_dim=node_feature_dim,
            action_dim=action_dim,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            dropout=config.dropout,
            use_attention=config.use_attention
        ).to(self.device)
        
        # Optimizer
        self.optimizer = optim.Adam(self.policy_network.parameters(), lr=config.learning_rate)
        
        # Training parameters
        self.gamma = config.gamma
        
        # Episode storage
        self.episode_states = []
        self.episode_actions = []
        self.episode_rewards = []
        self.episode_graph_data = []
        
    def select_action(self, state: np.ndarray, graph_data: Tuple[np.ndarray, np.ndarray]) -> int:
        """Select action using policy network."""
        node_features, adjacency_matrix = graph_data
        graph_data_tensor = create_graph_data(node_features, adjacency_matrix, self.device)
        
        with torch.no_grad():
            action_logits = self.policy_network(graph_data_tensor)
            action_probs = F.softmax(action_logits[0], dim=-1)
            action = torch.multinomial(action_probs, 1).item()
        
        return action
    
    def store_experience(
        self, 
        state: np.ndarray, 
        action: int, 
        reward: float, 
        graph_data: Tuple[np.ndarray, np.ndarray]
    ) -> None:
        """Store experience for current episode."""
        self.episode_states.append(state)
        self.episode_actions.append(action)
        self.episode_rewards.append(reward)
        self.episode_graph_data.append(graph_data)
    
    def train(self) -> float:
        """Train the policy network using REINFORCE."""
        if not self.episode_states:
            return 0.0
        
        # Compute discounted returns
        returns = []
        discounted_return = 0
        for reward in reversed(self.episode_rewards):
            discounted_return = reward + self.gamma * discounted_return
            returns.insert(0, discounted_return)
        
        # Normalize returns
        returns = torch.tensor(returns, device=self.device, dtype=torch.float32)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        
        # Compute policy loss
        policy_loss = 0.0
        for i, (state, action, return_val, graph_data) in enumerate(
            zip(self.episode_states, self.episode_actions, returns, self.episode_graph_data)
        ):
            node_features, adjacency_matrix = graph_data
            graph_data_tensor = create_graph_data(node_features, adjacency_matrix, self.device)
            
            action_logits = self.policy_network(graph_data_tensor)
            action_probs = F.softmax(action_logits[0], dim=-1)
            
            # Compute log probability of selected action
            log_prob = torch.log(action_probs[action] + 1e-8)
            
            # REINFORCE loss
            policy_loss += -log_prob * return_val
        
        # Average loss
        policy_loss = policy_loss / len(self.episode_states)
        
        # Optimize
        self.optimizer.zero_grad()
        policy_loss.backward()
        self.optimizer.step()
        
        # Clear episode data
        self.episode_states.clear()
        self.episode_actions.clear()
        self.episode_rewards.clear()
        self.episode_graph_data.clear()
        
        return policy_loss.item()


class RelationalActorCriticAgent:
    """Relational Actor-Critic agent."""
    
    def __init__(self, config: RelationalRLConfig, node_feature_dim: int, action_dim: int):
        self.config = config
        self.device = config.device or get_device()
        self.node_feature_dim = node_feature_dim
        self.action_dim = action_dim
        
        # Actor (policy) network
        self.actor = GraphPolicyNetwork(
            node_feature_dim=node_feature_dim,
            action_dim=action_dim,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            dropout=config.dropout,
            use_attention=config.use_attention
        ).to(self.device)
        
        # Critic (value) network
        self.critic = GraphQNetwork(
            node_feature_dim=node_feature_dim,
            action_dim=1,  # Single value output
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            dropout=config.dropout,
            use_attention=config.use_attention
        ).to(self.device)
        
        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=config.learning_rate)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=config.learning_rate)
        
        # Training parameters
        self.gamma = config.gamma
        
        # Episode storage
        self.episode_data = []
        
    def select_action(self, state: np.ndarray, graph_data: Tuple[np.ndarray, np.ndarray]) -> Tuple[int, float]:
        """Select action and get value estimate."""
        node_features, adjacency_matrix = graph_data
        graph_data_tensor = create_graph_data(node_features, adjacency_matrix, self.device)
        
        with torch.no_grad():
            # Get action from actor
            action_logits = self.actor(graph_data_tensor)
            action_probs = F.softmax(action_logits[0], dim=-1)
            action = torch.multinomial(action_probs, 1).item()
            
            # Get value from critic
            value = self.critic(graph_data_tensor)[0, 0].item()
        
        return action, value
    
    def store_experience(
        self, 
        state: np.ndarray, 
        action: int, 
        reward: float, 
        next_state: np.ndarray, 
        done: bool,
        graph_data: Tuple[np.ndarray, np.ndarray],
        next_graph_data: Tuple[np.ndarray, np.ndarray],
        value: float
    ) -> None:
        """Store experience for current episode."""
        self.episode_data.append({
            'state': state,
            'action': action,
            'reward': reward,
            'next_state': next_state,
            'done': done,
            'graph_data': graph_data,
            'next_graph_data': next_graph_data,
            'value': value
        })
    
    def train(self) -> Tuple[float, float]:
        """Train both actor and critic networks."""
        if len(self.episode_data) < 2:
            return 0.0, 0.0
        
        # Compute advantages and returns
        values = [data['value'] for data in self.episode_data]
        rewards = [data['reward'] for data in self.episode_data]
        
        # Compute returns
        returns = []
        discounted_return = 0
        for reward in reversed(rewards):
            discounted_return = reward + self.gamma * discounted_return
            returns.insert(0, discounted_return)
        
        # Compute advantages
        advantages = [ret - val for ret, val in zip(returns, values)]
        
        # Convert to tensors
        returns = torch.tensor(returns, device=self.device, dtype=torch.float32)
        advantages = torch.tensor(advantages, device=self.device, dtype=torch.float32)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Train critic
        critic_loss = 0.0
        for i, data in enumerate(self.episode_data):
            node_features, adjacency_matrix = data['graph_data']
            graph_data_tensor = create_graph_data(node_features, adjacency_matrix, self.device)
            
            value_pred = self.critic(graph_data_tensor)[0, 0]
            critic_loss += F.mse_loss(value_pred, returns[i])
        
        critic_loss = critic_loss / len(self.episode_data)
        
        # Train actor
        actor_loss = 0.0
        for i, data in enumerate(self.episode_data):
            node_features, adjacency_matrix = data['graph_data']
            graph_data_tensor = create_graph_data(node_features, adjacency_matrix, self.device)
            
            action_logits = self.actor(graph_data_tensor)
            action_probs = F.softmax(action_logits[0], dim=-1)
            
            log_prob = torch.log(action_probs[data['action']] + 1e-8)
            actor_loss += -log_prob * advantages[i]
        
        actor_loss = actor_loss / len(self.episode_data)
        
        # Optimize networks
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        # Clear episode data
        self.episode_data.clear()
        
        return actor_loss.item(), critic_loss.item()
