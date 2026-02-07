#!/usr/bin/env python3
"""Simple demo script for Relational Reinforcement Learning."""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from envs import RelationalGraphEnv, GraphConfig
from algorithms import RelationalDQNAgent, RelationalRLConfig
from utils import set_seed, get_device


def main():
    """Run a simple demonstration of Relational RL."""
    print("🕸️ Relational Reinforcement Learning Demo")
    print("=" * 50)
    
    # Set random seed for reproducibility
    set_seed(42)
    
    # Create environment configuration
    config = GraphConfig(
        num_nodes=8,
        edge_probability=0.3,
        node_feature_dim=3,
        max_steps=50,
        reward_type="density"
    )
    
    print(f"Environment: {config.num_nodes} nodes, {config.edge_probability} edge probability")
    print(f"Reward type: {config.reward_type}")
    
    # Create environment
    env = RelationalGraphEnv(config)
    
    # Create agent configuration
    agent_config = RelationalRLConfig(
        learning_rate=0.001,
        gamma=0.99,
        epsilon_start=0.9,
        epsilon_end=0.1,
        epsilon_decay=500,
        batch_size=16,
        device=get_device()
    )
    
    # Create DQN agent
    agent = RelationalDQNAgent(
        agent_config, 
        node_feature_dim=config.node_feature_dim,
        action_dim=env.action_space.n
    )
    
    print(f"Agent: DQN with {agent_config.learning_rate} learning rate")
    print(f"Device: {agent_config.device}")
    print()
    
    # Training loop
    num_episodes = 200
    episode_rewards = []
    episode_lengths = []
    
    print("Training agent...")
    for episode in range(num_episodes):
        obs, info = env.reset(seed=42 + episode)
        done = False
        total_reward = 0
        step_count = 0
        
        graph_data = env.get_graph_data()
        
        while not done:
            # Select action
            action = agent.select_action(obs, graph_data, training=True)
            
            # Execute action
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # Get next graph data
            next_graph_data = env.get_graph_data()
            
            # Store experience
            agent.store_experience(obs, action, reward, next_obs, done, graph_data, next_graph_data)
            
            # Train agent
            if len(agent.replay_buffer) >= agent_config.batch_size:
                loss = agent.train()
            
            # Update state
            obs = next_obs
            graph_data = next_graph_data
            total_reward += reward
            step_count += 1
        
        episode_rewards.append(total_reward)
        episode_lengths.append(step_count)
        
        # Print progress
        if episode % 50 == 0:
            avg_reward = np.mean(episode_rewards[-50:]) if episode >= 50 else np.mean(episode_rewards)
            print(f"Episode {episode:3d}: Reward = {total_reward:6.2f}, "
                  f"Avg Reward = {avg_reward:6.2f}, "
                  f"Epsilon = {agent.epsilon:.3f}")
    
    print("\nTraining completed!")
    
    # Evaluation
    print("\nEvaluating agent...")
    eval_episodes = 20
    eval_rewards = []
    
    for episode in range(eval_episodes):
        obs, info = env.reset(seed=1000 + episode)
        done = False
        total_reward = 0
        
        graph_data = env.get_graph_data()
        
        while not done:
            # Select action (no exploration)
            action = agent.select_action(obs, graph_data, training=False)
            
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            graph_data = env.get_graph_data()
            total_reward += reward
        
        eval_rewards.append(total_reward)
    
    avg_eval_reward = np.mean(eval_rewards)
    std_eval_reward = np.std(eval_rewards)
    
    print(f"Evaluation Results:")
    print(f"  Average Reward: {avg_eval_reward:.2f} ± {std_eval_reward:.2f}")
    print(f"  Min Reward: {np.min(eval_rewards):.2f}")
    print(f"  Max Reward: {np.max(eval_rewards):.2f}")
    
    # Plot results
    print("\nGenerating plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # Episode rewards
    axes[0, 0].plot(episode_rewards)
    axes[0, 0].set_title('Episode Rewards')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Total Reward')
    axes[0, 0].grid(True)
    
    # Episode lengths
    axes[0, 1].plot(episode_lengths)
    axes[0, 1].set_title('Episode Lengths')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Steps')
    axes[0, 1].grid(True)
    
    # Moving average rewards
    window_size = 20
    if len(episode_rewards) >= window_size:
        moving_avg = np.convolve(episode_rewards, np.ones(window_size)/window_size, mode='valid')
        axes[1, 0].plot(range(window_size-1, len(episode_rewards)), moving_avg)
        axes[1, 0].set_title(f'Moving Average Rewards (window={window_size})')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Average Reward')
        axes[1, 0].grid(True)
    
    # Epsilon decay
    epsilon_values = [agent_config.epsilon_start * (agent_config.epsilon_end / agent_config.epsilon_start) ** (ep / agent_config.epsilon_decay) 
                     for ep in range(num_episodes)]
    axes[1, 1].plot(epsilon_values)
    axes[1, 1].set_title('Epsilon Decay')
    axes[1, 1].set_xlabel('Episode')
    axes[1, 1].set_ylabel('Epsilon')
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig('relational_rl_results.png', dpi=300, bbox_inches='tight')
    print("Results saved to 'relational_rl_results.png'")
    
    # Show final graph structure
    print("\nFinal graph structure:")
    obs, info = env.reset(seed=42)
    final_graph_data = env.get_graph_data()
    node_features, adjacency_matrix = final_graph_data
    
    print(f"  Number of nodes: {adjacency_matrix.shape[0]}")
    print(f"  Number of edges: {np.sum(adjacency_matrix) // 2}")
    print(f"  Graph density: {np.sum(adjacency_matrix) / (adjacency_matrix.shape[0] * (adjacency_matrix.shape[0] - 1)):.3f}")
    
    # Create simple graph visualization
    import networkx as nx
    
    G = nx.from_numpy_array(adjacency_matrix)
    plt.figure(figsize=(8, 6))
    pos = nx.spring_layout(G, k=1, iterations=50)
    nx.draw(G, pos, with_labels=True, node_color='lightblue', 
            node_size=500, font_size=10, font_weight='bold')
    plt.title('Final Graph Structure')
    plt.savefig('final_graph.png', dpi=300, bbox_inches='tight')
    print("Final graph saved to 'final_graph.png'")
    
    print("\nDemo completed successfully!")
    print("\nTo run the interactive demo, use:")
    print("  streamlit run demo/app.py")
    print("\nTo run algorithm comparison, use:")
    print("  python scripts/train.py --compare")


if __name__ == "__main__":
    main()
