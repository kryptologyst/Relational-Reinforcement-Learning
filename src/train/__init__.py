"""Training and evaluation scripts for Relational Reinforcement Learning."""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any
import json
import os
from pathlib import Path
from tqdm import tqdm
import logging

from ..envs import RelationalGraphEnv, GraphConfig, RelationalMultiAgentEnv
from ..algorithms import (
    RelationalDQNAgent, 
    RelationalPolicyGradientAgent, 
    RelationalActorCriticAgent,
    RelationalRLConfig
)
from ..utils import set_seed, get_device, log_training_progress, compute_graph_statistics
from ..models import create_graph_data

logger = logging.getLogger(__name__)


class RelationalRLTrainer:
    """Trainer class for Relational RL agents."""
    
    def __init__(
        self,
        agent_type: str = "dqn",
        config: Optional[RelationalRLConfig] = None,
        env_config: Optional[GraphConfig] = None,
        seed: int = 42
    ):
        self.agent_type = agent_type
        self.config = config or RelationalRLConfig()
        self.env_config = env_config or GraphConfig()
        self.seed = seed
        
        # Set random seeds
        set_seed(seed)
        
        # Initialize environment
        self.env = RelationalGraphEnv(self.env_config)
        
        # Get environment dimensions
        obs_dim = self.env.observation_space.shape[0]
        action_dim = self.env.action_space.n
        
        # Initialize agent
        if agent_type == "dqn":
            self.agent = RelationalDQNAgent(self.config, self.env_config.node_feature_dim, action_dim)
        elif agent_type == "policy_gradient":
            self.agent = RelationalPolicyGradientAgent(self.config, self.env_config.node_feature_dim, action_dim)
        elif agent_type == "actor_critic":
            self.agent = RelationalActorCriticAgent(self.config, self.env_config.node_feature_dim, action_dim)
        else:
            raise ValueError(f"Unknown agent type: {agent_type}")
        
        # Training statistics
        self.training_stats = {
            'episode_rewards': [],
            'episode_lengths': [],
            'losses': [],
            'graph_statistics': [],
            'epsilon_values': []
        }
        
    def train(
        self, 
        num_episodes: int = 1000,
        eval_freq: int = 100,
        save_freq: int = 500,
        save_dir: str = "checkpoints"
    ) -> Dict[str, List[float]]:
        """Train the agent.
        
        Args:
            num_episodes: Number of training episodes
            eval_freq: Frequency of evaluation
            save_freq: Frequency of saving checkpoints
            save_dir: Directory to save checkpoints
            
        Returns:
            Training statistics
        """
        logger.info(f"Starting training with {self.agent_type} agent for {num_episodes} episodes")
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
        best_reward = float('-inf')
        
        for episode in tqdm(range(num_episodes), desc="Training"):
            # Reset environment
            obs, info = self.env.reset(seed=self.seed + episode)
            done = False
            total_reward = 0
            step_count = 0
            
            # Get initial graph data
            graph_data = self.env.get_graph_data()
            
            while not done:
                # Select action
                if self.agent_type == "dqn":
                    action = self.agent.select_action(obs, graph_data, training=True)
                elif self.agent_type == "policy_gradient":
                    action = self.agent.select_action(obs, graph_data)
                elif self.agent_type == "actor_critic":
                    action, value = self.agent.select_action(obs, graph_data)
                
                # Execute action
                next_obs, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                
                # Get next graph data
                next_graph_data = self.env.get_graph_data()
                
                # Store experience
                if self.agent_type == "dqn":
                    self.agent.store_experience(obs, action, reward, next_obs, done, graph_data, next_graph_data)
                elif self.agent_type == "policy_gradient":
                    self.agent.store_experience(obs, action, reward, graph_data)
                elif self.agent_type == "actor_critic":
                    self.agent.store_experience(obs, action, reward, next_obs, done, graph_data, next_graph_data, value)
                
                # Train agent
                if self.agent_type == "dqn" and len(self.agent.replay_buffer) >= self.config.batch_size:
                    loss = self.agent.train()
                    if loss is not None:
                        self.training_stats['losses'].append(loss)
                
                # Update state
                obs = next_obs
                graph_data = next_graph_data
                total_reward += reward
                step_count += 1
            
            # Train agent (for policy gradient and actor-critic)
            if self.agent_type == "policy_gradient":
                loss = self.agent.train()
                self.training_stats['losses'].append(loss)
            elif self.agent_type == "actor_critic":
                actor_loss, critic_loss = self.agent.train()
                self.training_stats['losses'].append((actor_loss + critic_loss) / 2)
            
            # Store statistics
            self.training_stats['episode_rewards'].append(total_reward)
            self.training_stats['episode_lengths'].append(step_count)
            self.training_stats['graph_statistics'].append(info['graph_stats'])
            
            if hasattr(self.agent, 'epsilon'):
                self.training_stats['epsilon_values'].append(self.agent.epsilon)
            
            # Log progress
            if episode % 50 == 0:
                log_training_progress(
                    episode, total_reward, 
                    self.training_stats['losses'][-1] if self.training_stats['losses'] else 0.0,
                    self.agent.epsilon if hasattr(self.agent, 'epsilon') else 0.0,
                    info['graph_stats']
                )
            
            # Evaluation
            if episode % eval_freq == 0 and episode > 0:
                eval_reward = self.evaluate(num_episodes=10)
                logger.info(f"Evaluation at episode {episode}: Average reward = {eval_reward:.2f}")
                
                if eval_reward > best_reward:
                    best_reward = eval_reward
                    self.save_checkpoint(os.path.join(save_dir, "best_model.pt"))
            
            # Save checkpoint
            if episode % save_freq == 0 and episode > 0:
                self.save_checkpoint(os.path.join(save_dir, f"checkpoint_episode_{episode}.pt"))
        
        # Save final model
        self.save_checkpoint(os.path.join(save_dir, "final_model.pt"))
        
        logger.info(f"Training completed. Best evaluation reward: {best_reward:.2f}")
        
        return self.training_stats
    
    def evaluate(self, num_episodes: int = 100) -> float:
        """Evaluate the trained agent.
        
        Args:
            num_episodes: Number of evaluation episodes
            
        Returns:
            Average reward over evaluation episodes
        """
        total_rewards = []
        
        for episode in range(num_episodes):
            obs, info = self.env.reset(seed=self.seed + 1000 + episode)
            done = False
            total_reward = 0
            
            graph_data = self.env.get_graph_data()
            
            while not done:
                # Select action (no exploration)
                if self.agent_type == "dqn":
                    action = self.agent.select_action(obs, graph_data, training=False)
                elif self.agent_type == "policy_gradient":
                    action = self.agent.select_action(obs, graph_data)
                elif self.agent_type == "actor_critic":
                    action, _ = self.agent.select_action(obs, graph_data)
                
                # Execute action
                obs, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                
                graph_data = self.env.get_graph_data()
                total_reward += reward
            
            total_rewards.append(total_reward)
        
        return np.mean(total_rewards)
    
    def save_checkpoint(self, filepath: str) -> None:
        """Save model checkpoint."""
        checkpoint = {
            'agent_type': self.agent_type,
            'config': self.config,
            'env_config': self.env_config,
            'training_stats': self.training_stats,
            'seed': self.seed
        }
        
        if self.agent_type == "dqn":
            checkpoint['agent_state'] = {
                'q_network': self.agent.q_network.state_dict(),
                'target_network': self.agent.target_network.state_dict(),
                'optimizer': self.agent.optimizer.state_dict(),
                'epsilon': self.agent.epsilon,
                'training_step': self.agent.training_step
            }
        elif self.agent_type == "policy_gradient":
            checkpoint['agent_state'] = {
                'policy_network': self.agent.policy_network.state_dict(),
                'optimizer': self.agent.optimizer.state_dict()
            }
        elif self.agent_type == "actor_critic":
            checkpoint['agent_state'] = {
                'actor': self.agent.actor.state_dict(),
                'critic': self.agent.critic.state_dict(),
                'actor_optimizer': self.agent.actor_optimizer.state_dict(),
                'critic_optimizer': self.agent.critic_optimizer.state_dict()
            }
        
        torch.save(checkpoint, filepath)
        logger.info(f"Checkpoint saved to {filepath}")
    
    def load_checkpoint(self, filepath: str) -> None:
        """Load model checkpoint."""
        checkpoint = torch.load(filepath, map_location=self.config.device)
        
        if checkpoint['agent_type'] != self.agent_type:
            raise ValueError(f"Checkpoint agent type {checkpoint['agent_type']} doesn't match current agent type {self.agent_type}")
        
        if self.agent_type == "dqn":
            self.agent.q_network.load_state_dict(checkpoint['agent_state']['q_network'])
            self.agent.target_network.load_state_dict(checkpoint['agent_state']['target_network'])
            self.agent.optimizer.load_state_dict(checkpoint['agent_state']['optimizer'])
            self.agent.epsilon = checkpoint['agent_state']['epsilon']
            self.agent.training_step = checkpoint['agent_state']['training_step']
        elif self.agent_type == "policy_gradient":
            self.agent.policy_network.load_state_dict(checkpoint['agent_state']['policy_network'])
            self.agent.optimizer.load_state_dict(checkpoint['agent_state']['optimizer'])
        elif self.agent_type == "actor_critic":
            self.agent.actor.load_state_dict(checkpoint['agent_state']['actor'])
            self.agent.critic.load_state_dict(checkpoint['agent_state']['critic'])
            self.agent.actor_optimizer.load_state_dict(checkpoint['agent_state']['actor_optimizer'])
            self.agent.critic_optimizer.load_state_dict(checkpoint['agent_state']['critic_optimizer'])
        
        self.training_stats = checkpoint['training_stats']
        logger.info(f"Checkpoint loaded from {filepath}")


def plot_training_results(stats: Dict[str, List[float]], save_path: Optional[str] = None) -> None:
    """Plot training results.
    
    Args:
        stats: Training statistics
        save_path: Optional path to save plots
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Episode rewards
    axes[0, 0].plot(stats['episode_rewards'])
    axes[0, 0].set_title('Episode Rewards')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Total Reward')
    axes[0, 0].grid(True)
    
    # Episode lengths
    axes[0, 1].plot(stats['episode_lengths'])
    axes[0, 1].set_title('Episode Lengths')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Steps')
    axes[0, 1].grid(True)
    
    # Losses
    if stats['losses']:
        axes[1, 0].plot(stats['losses'])
        axes[1, 0].set_title('Training Loss')
        axes[1, 0].set_xlabel('Training Step')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].grid(True)
    
    # Epsilon values
    if stats['epsilon_values']:
        axes[1, 1].plot(stats['epsilon_values'])
        axes[1, 1].set_title('Epsilon Decay')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Epsilon')
        axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Training plots saved to {save_path}")
    
    plt.show()


def plot_graph_statistics(stats: Dict[str, List[float]], save_path: Optional[str] = None) -> None:
    """Plot graph statistics over training.
    
    Args:
        stats: Training statistics including graph statistics
        save_path: Optional path to save plots
    """
    if not stats['graph_statistics']:
        return
    
    # Extract graph statistics
    graph_stats = stats['graph_statistics']
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Number of edges
    num_edges = [gs['num_edges'] for gs in graph_stats]
    axes[0, 0].plot(num_edges)
    axes[0, 0].set_title('Number of Edges')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Edges')
    axes[0, 0].grid(True)
    
    # Graph density
    density = [gs['density'] for gs in graph_stats]
    axes[0, 1].plot(density)
    axes[0, 1].set_title('Graph Density')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Density')
    axes[0, 1].grid(True)
    
    # Average clustering
    clustering = [gs['avg_clustering'] for gs in graph_stats]
    axes[1, 0].plot(clustering)
    axes[1, 0].set_title('Average Clustering Coefficient')
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Clustering')
    axes[1, 0].grid(True)
    
    # Average shortest path
    shortest_path = [gs['avg_shortest_path'] for gs in graph_stats]
    axes[1, 1].plot(shortest_path)
    axes[1, 1].set_title('Average Shortest Path Length')
    axes[1, 1].set_xlabel('Episode')
    axes[1, 1].set_ylabel('Path Length')
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Graph statistics plots saved to {save_path}")
    
    plt.show()


def compare_algorithms(
    algorithms: List[str] = ["dqn", "policy_gradient", "actor_critic"],
    num_episodes: int = 1000,
    num_runs: int = 3,
    save_dir: str = "results"
) -> Dict[str, List[float]]:
    """Compare different RL algorithms.
    
    Args:
        algorithms: List of algorithm names to compare
        num_episodes: Number of training episodes
        num_runs: Number of runs per algorithm
        save_dir: Directory to save results
        
    Returns:
        Comparison results
    """
    os.makedirs(save_dir, exist_ok=True)
    
    results = {}
    
    for algorithm in algorithms:
        logger.info(f"Training {algorithm} algorithm")
        
        algorithm_rewards = []
        
        for run in range(num_runs):
            logger.info(f"Run {run + 1}/{num_runs}")
            
            # Create trainer
            trainer = RelationalRLTrainer(
                agent_type=algorithm,
                seed=42 + run
            )
            
            # Train agent
            stats = trainer.train(num_episodes=num_episodes)
            
            # Store results
            algorithm_rewards.append(stats['episode_rewards'])
        
        # Average results across runs
        avg_rewards = np.mean(algorithm_rewards, axis=0)
        std_rewards = np.std(algorithm_rewards, axis=0)
        
        results[algorithm] = {
            'mean': avg_rewards,
            'std': std_rewards,
            'runs': algorithm_rewards
        }
        
        # Save individual run results
        np.save(os.path.join(save_dir, f"{algorithm}_rewards.npy"), algorithm_rewards)
    
    # Plot comparison
    plt.figure(figsize=(12, 8))
    
    for algorithm, data in results.items():
        episodes = range(len(data['mean']))
        plt.plot(episodes, data['mean'], label=algorithm, linewidth=2)
        plt.fill_between(episodes, 
                        data['mean'] - data['std'], 
                        data['mean'] + data['std'], 
                        alpha=0.3)
    
    plt.xlabel('Episode')
    plt.ylabel('Average Reward')
    plt.title('Algorithm Comparison')
    plt.legend()
    plt.grid(True)
    
    plt.savefig(os.path.join(save_dir, 'algorithm_comparison.png'), dpi=300, bbox_inches='tight')
    plt.show()
    
    # Save results
    with open(os.path.join(save_dir, 'comparison_results.json'), 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        json_results = {}
        for alg, data in results.items():
            json_results[alg] = {
                'mean': data['mean'].tolist(),
                'std': data['std'].tolist()
            }
        json.dump(json_results, f, indent=2)
    
    logger.info(f"Comparison results saved to {save_dir}")
    
    return results
