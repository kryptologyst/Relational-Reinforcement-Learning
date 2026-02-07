"""Interactive demo application for Relational Reinforcement Learning."""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import torch
from typing import Dict, List, Tuple, Optional
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from envs import RelationalGraphEnv, GraphConfig, RelationalMultiAgentEnv
from algorithms import RelationalDQNAgent, RelationalPolicyGradientAgent, RelationalActorCriticAgent, RelationalRLConfig
from models import create_graph_data
from utils import get_device, compute_graph_statistics


def create_graph_visualization(graph_data: Tuple[np.ndarray, np.ndarray], title: str = "Graph Structure") -> go.Figure:
    """Create interactive graph visualization using Plotly."""
    node_features, adjacency_matrix = graph_data
    
    # Create NetworkX graph
    G = nx.from_numpy_array(adjacency_matrix)
    
    # Get layout
    pos = nx.spring_layout(G, k=1, iterations=50)
    
    # Extract coordinates
    x_coords = [pos[node][0] for node in G.nodes()]
    y_coords = [pos[node][1] for node in G.nodes()]
    
    # Create edge traces
    edge_x = []
    edge_y = []
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
    
    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=2, color='#888'),
        hoverinfo='none',
        mode='lines'
    )
    
    # Create node trace
    node_trace = go.Scatter(
        x=x_coords, y=y_coords,
        mode='markers+text',
        hoverinfo='text',
        text=[f'Node {i}' for i in G.nodes()],
        textposition="middle center",
        marker=dict(
            size=20,
            color=node_features[:, 0] if node_features.ndim > 1 else node_features,
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Node Feature"),
            line=dict(width=2, color='black')
        )
    )
    
    # Create figure
    fig = go.Figure(data=[edge_trace, node_trace],
                   layout=go.Layout(
                       title=title,
                       titlefont_size=16,
                       showlegend=False,
                       hovermode='closest',
                       margin=dict(b=20,l=5,r=5,t=40),
                       annotations=[ dict(
                           text="Interactive graph visualization",
                           showarrow=False,
                           xref="paper", yref="paper",
                           x=0.005, y=-0.002,
                           xanchor='left', yanchor='bottom',
                           font=dict(color='#888', size=12)
                       )],
                       xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                       yaxis=dict(showgrid=False, zerolineFalse, showticklabels=False)
                   ))
    
    return fig


def create_training_plots(stats: Dict[str, List]) -> go.Figure:
    """Create interactive training plots."""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Episode Rewards', 'Episode Lengths', 'Training Loss', 'Epsilon Decay'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    episodes = list(range(len(stats['episode_rewards'])))
    
    # Episode rewards
    fig.add_trace(
        go.Scatter(x=episodes, y=stats['episode_rewards'], name='Rewards', line=dict(color='blue')),
        row=1, col=1
    )
    
    # Episode lengths
    fig.add_trace(
        go.Scatter(x=episodes, y=stats['episode_lengths'], name='Lengths', line=dict(color='green')),
        row=1, col=2
    )
    
    # Training loss
    if stats['losses']:
        fig.add_trace(
            go.Scatter(x=list(range(len(stats['losses']))), y=stats['losses'], name='Loss', line=dict(color='red')),
            row=2, col=1
        )
    
    # Epsilon decay
    if stats['epsilon_values']:
        fig.add_trace(
            go.Scatter(x=episodes, y=stats['epsilon_values'], name='Epsilon', line=dict(color='orange')),
            row=2, col=2
        )
    
    fig.update_layout(height=800, showlegend=False, title_text="Training Progress")
    return fig


def create_graph_statistics_plot(stats: Dict[str, List]) -> go.Figure:
    """Create interactive graph statistics plot."""
    if not stats['graph_statistics']:
        return go.Figure()
    
    graph_stats = stats['graph_statistics']
    episodes = list(range(len(graph_stats)))
    
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Number of Edges', 'Graph Density', 'Average Clustering', 'Average Shortest Path'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # Extract statistics
    num_edges = [gs['num_edges'] for gs in graph_stats]
    density = [gs['density'] for gs in graph_stats]
    clustering = [gs['avg_clustering'] for gs in graph_stats]
    shortest_path = [gs['avg_shortest_path'] for gs in graph_stats]
    
    fig.add_trace(go.Scatter(x=episodes, y=num_edges, name='Edges', line=dict(color='blue')), row=1, col=1)
    fig.add_trace(go.Scatter(x=episodes, y=density, name='Density', line=dict(color='green')), row=1, col=2)
    fig.add_trace(go.Scatter(x=episodes, y=clustering, name='Clustering', line=dict(color='red')), row=2, col=1)
    fig.add_trace(go.Scatter(x=episodes, y=shortest_path, name='Shortest Path', line=dict(color='orange')), row=2, col=2)
    
    fig.update_layout(height=800, showlegend=False, title_text="Graph Statistics Over Time")
    return fig


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Relational Reinforcement Learning Demo",
        page_icon="🕸️",
        layout="wide"
    )
    
    st.title("🕸️ Relational Reinforcement Learning Demo")
    st.markdown("""
    This demo showcases Relational Reinforcement Learning (Relational RL) where agents learn to make decisions 
    based on the relational structure of graph environments. The agent can modify graph structures to 
    optimize various graph properties like density, clustering, or connectivity.
    """)
    
    # Sidebar configuration
    st.sidebar.header("Configuration")
    
    # Environment settings
    st.sidebar.subheader("Environment Settings")
    num_nodes = st.sidebar.slider("Number of Nodes", 5, 20, 10)
    edge_probability = st.sidebar.slider("Initial Edge Probability", 0.1, 0.8, 0.3)
    node_feature_dim = st.sidebar.slider("Node Feature Dimension", 2, 10, 3)
    max_steps = st.sidebar.slider("Max Steps per Episode", 50, 200, 100)
    
    reward_type = st.sidebar.selectbox(
        "Reward Type",
        ["density", "clustering", "connectivity"],
        index=0
    )
    
    # Agent settings
    st.sidebar.subheader("Agent Settings")
    agent_type = st.sidebar.selectbox(
        "Agent Type",
        ["dqn", "policy_gradient", "actor_critic"],
        index=0
    )
    
    learning_rate = st.sidebar.slider("Learning Rate", 0.0001, 0.01, 0.001, 0.0001)
    gamma = st.sidebar.slider("Discount Factor (γ)", 0.8, 0.99, 0.99, 0.01)
    
    # Training settings
    st.sidebar.subheader("Training Settings")
    num_episodes = st.sidebar.slider("Number of Episodes", 100, 2000, 500)
    eval_freq = st.sidebar.slider("Evaluation Frequency", 10, 200, 50)
    
    # Initialize session state
    if 'env' not in st.session_state:
        st.session_state.env = None
    if 'agent' not in st.session_state:
        st.session_state.agent = None
    if 'training_stats' not in st.session_state:
        st.session_state.training_stats = None
    
    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["Environment", "Training", "Evaluation", "Analysis"])
    
    with tab1:
        st.header("Environment Visualization")
        
        # Create environment
        if st.button("Create New Environment") or st.session_state.env is None:
            config = GraphConfig(
                num_nodes=num_nodes,
                edge_probability=edge_probability,
                node_feature_dim=node_feature_dim,
                max_steps=max_steps,
                reward_type=reward_type
            )
            st.session_state.env = RelationalGraphEnv(config)
            
            # Reset environment
            obs, info = st.session_state.env.reset()
            st.session_state.current_obs = obs
            st.session_state.current_info = info
        
        if st.session_state.env is not None:
            # Display current graph
            graph_data = st.session_state.env.get_graph_data()
            fig = create_graph_visualization(graph_data, "Current Graph Structure")
            st.plotly_chart(fig, use_container_width=True)
            
            # Display graph statistics
            stats = st.session_state.env._compute_graph_statistics()
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Number of Nodes", stats['num_nodes'])
            with col2:
                st.metric("Number of Edges", stats['num_edges'])
            with col3:
                st.metric("Density", f"{stats['density']:.3f}")
            with col4:
                st.metric("Clustering", f"{stats['avg_clustering']:.3f}")
            
            # Manual action
            st.subheader("Manual Action")
            action = st.selectbox("Select Action", ["Add Edge (0)", "Remove Edge (1)", "No Operation (2)"])
            action_idx = int(action.split()[0].replace("(", "").replace(")", ""))
            
            if st.button("Execute Action"):
                obs, reward, terminated, truncated, info = st.session_state.env.step(action_idx)
                st.session_state.current_obs = obs
                st.session_state.current_info = info
                
                st.success(f"Action executed! Reward: {reward:.3f}")
                
                if terminated or truncated:
                    st.warning("Episode ended!")
                    obs, info = st.session_state.env.reset()
                    st.session_state.current_obs = obs
                    st.session_state.current_info = info
    
    with tab2:
        st.header("Agent Training")
        
        if st.session_state.env is None:
            st.warning("Please create an environment first in the Environment tab.")
        else:
            if st.button("Start Training") or st.session_state.agent is None:
                # Create agent configuration
                agent_config = RelationalRLConfig(
                    learning_rate=learning_rate,
                    gamma=gamma,
                    device=get_device()
                )
                
                # Create agent
                if agent_type == "dqn":
                    st.session_state.agent = RelationalDQNAgent(
                        agent_config, 
                        st.session_state.env.config.node_feature_dim,
                        st.session_state.env.action_space.n
                    )
                elif agent_type == "policy_gradient":
                    st.session_state.agent = RelationalPolicyGradientAgent(
                        agent_config,
                        st.session_state.env.config.node_feature_dim,
                        st.session_state.env.action_space.n
                    )
                elif agent_type == "actor_critic":
                    st.session_state.agent = RelationalActorCriticAgent(
                        agent_config,
                        st.session_state.env.config.node_feature_dim,
                        st.session_state.env.action_space.n
                    )
                
                # Training progress bar
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # Initialize training statistics
                training_stats = {
                    'episode_rewards': [],
                    'episode_lengths': [],
                    'losses': [],
                    'graph_statistics': [],
                    'epsilon_values': []
                }
                
                # Training loop
                for episode in range(num_episodes):
                    obs, info = st.session_state.env.reset()
                    done = False
                    total_reward = 0
                    step_count = 0
                    
                    graph_data = st.session_state.env.get_graph_data()
                    
                    while not done:
                        # Select action
                        if agent_type == "dqn":
                            action = st.session_state.agent.select_action(obs, graph_data, training=True)
                        elif agent_type == "policy_gradient":
                            action = st.session_state.agent.select_action(obs, graph_data)
                        elif agent_type == "actor_critic":
                            action, value = st.session_state.agent.select_action(obs, graph_data)
                        
                        # Execute action
                        next_obs, reward, terminated, truncated, info = st.session_state.env.step(action)
                        done = terminated or truncated
                        
                        next_graph_data = st.session_state.env.get_graph_data()
                        
                        # Store experience
                        if agent_type == "dqn":
                            st.session_state.agent.store_experience(obs, action, reward, next_obs, done, graph_data, next_graph_data)
                        elif agent_type == "policy_gradient":
                            st.session_state.agent.store_experience(obs, action, reward, graph_data)
                        elif agent_type == "actor_critic":
                            st.session_state.agent.store_experience(obs, action, reward, next_obs, done, graph_data, next_graph_data, value)
                        
                        # Train agent
                        if agent_type == "dqn" and len(st.session_state.agent.replay_buffer) >= agent_config.batch_size:
                            loss = st.session_state.agent.train()
                            if loss is not None:
                                training_stats['losses'].append(loss)
                        
                        obs = next_obs
                        graph_data = next_graph_data
                        total_reward += reward
                        step_count += 1
                    
                    # Train agent (for policy gradient and actor-critic)
                    if agent_type == "policy_gradient":
                        loss = st.session_state.agent.train()
                        training_stats['losses'].append(loss)
                    elif agent_type == "actor_critic":
                        actor_loss, critic_loss = st.session_state.agent.train()
                        training_stats['losses'].append((actor_loss + critic_loss) / 2)
                    
                    # Store statistics
                    training_stats['episode_rewards'].append(total_reward)
                    training_stats['episode_lengths'].append(step_count)
                    training_stats['graph_statistics'].append(info['graph_stats'])
                    
                    if hasattr(st.session_state.agent, 'epsilon'):
                        training_stats['epsilon_values'].append(st.session_state.agent.epsilon)
                    
                    # Update progress
                    progress = (episode + 1) / num_episodes
                    progress_bar.progress(progress)
                    status_text.text(f"Episode {episode + 1}/{num_episodes} - Reward: {total_reward:.2f}")
                
                st.session_state.training_stats = training_stats
                st.success("Training completed!")
                
                # Display training plots
                if training_stats['episode_rewards']:
                    st.subheader("Training Progress")
                    fig = create_training_plots(training_stats)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    st.subheader("Graph Statistics")
                    fig_stats = create_graph_statistics_plot(training_stats)
                    st.plotly_chart(fig_stats, use_container_width=True)
    
    with tab3:
        st.header("Agent Evaluation")
        
        if st.session_state.agent is None:
            st.warning("Please train an agent first in the Training tab.")
        else:
            if st.button("Run Evaluation"):
                eval_episodes = st.slider("Number of Evaluation Episodes", 10, 100, 50)
                
                eval_rewards = []
                eval_lengths = []
                eval_graph_stats = []
                
                progress_bar = st.progress(0)
                
                for episode in range(eval_episodes):
                    obs, info = st.session_state.env.reset()
                    done = False
                    total_reward = 0
                    step_count = 0
                    
                    graph_data = st.session_state.env.get_graph_data()
                    
                    while not done:
                        # Select action (no exploration)
                        if agent_type == "dqn":
                            action = st.session_state.agent.select_action(obs, graph_data, training=False)
                        elif agent_type == "policy_gradient":
                            action = st.session_state.agent.select_action(obs, graph_data)
                        elif agent_type == "actor_critic":
                            action, _ = st.session_state.agent.select_action(obs, graph_data)
                        
                        obs, reward, terminated, truncated, info = st.session_state.env.step(action)
                        done = terminated or truncated
                        
                        graph_data = st.session_state.env.get_graph_data()
                        total_reward += reward
                        step_count += 1
                    
                    eval_rewards.append(total_reward)
                    eval_lengths.append(step_count)
                    eval_graph_stats.append(info['graph_stats'])
                    
                    progress_bar.progress((episode + 1) / eval_episodes)
                
                # Display results
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Average Reward", f"{np.mean(eval_rewards):.2f} ± {np.std(eval_rewards):.2f}")
                with col2:
                    st.metric("Average Length", f"{np.mean(eval_lengths):.1f} ± {np.std(eval_lengths):.1f}")
                with col3:
                    st.metric("Success Rate", f"{len([r for r in eval_rewards if r > 0]) / len(eval_rewards) * 100:.1f}%")
                
                # Evaluation plots
                fig = make_subplots(rows=1, cols=2, subplot_titles=('Reward Distribution', 'Episode Length Distribution'))
                
                fig.add_trace(go.Histogram(x=eval_rewards, name='Rewards', nbinsx=20), row=1, col=1)
                fig.add_trace(go.Histogram(x=eval_lengths, name='Lengths', nbinsx=20), row=1, col=2)
                
                fig.update_layout(height=400, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        st.header("Analysis")
        
        if st.session_state.training_stats is None:
            st.warning("Please train an agent first to see analysis.")
        else:
            stats = st.session_state.training_stats
            
            # Performance metrics
            st.subheader("Performance Metrics")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Final Reward", f"{stats['episode_rewards'][-1]:.2f}")
            with col2:
                st.metric("Max Reward", f"{max(stats['episode_rewards']):.2f}")
            with col3:
                st.metric("Average Reward", f"{np.mean(stats['episode_rewards']):.2f}")
            with col4:
                st.metric("Reward Improvement", f"{stats['episode_rewards'][-1] - stats['episode_rewards'][0]:.2f}")
            
            # Learning curve analysis
            st.subheader("Learning Curve Analysis")
            
            # Compute moving averages
            window_size = min(50, len(stats['episode_rewards']) // 10)
            if window_size > 1:
                moving_avg = pd.Series(stats['episode_rewards']).rolling(window=window_size).mean()
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=list(range(len(stats['episode_rewards']))),
                    y=stats['episode_rewards'],
                    mode='lines',
                    name='Raw Rewards',
                    opacity=0.3,
                    line=dict(color='blue')
                ))
                fig.add_trace(go.Scatter(
                    x=list(range(len(moving_avg))),
                    y=moving_avg,
                    mode='lines',
                    name=f'Moving Average ({window_size})',
                    line=dict(color='red', width=2)
                ))
                
                fig.update_layout(
                    title="Learning Curve with Moving Average",
                    xaxis_title="Episode",
                    yaxis_title="Reward",
                    height=400
                )
                
                st.plotly_chart(fig, use_container_width=True)
            
            # Graph statistics analysis
            if stats['graph_statistics']:
                st.subheader("Graph Statistics Analysis")
                
                graph_stats_df = pd.DataFrame(stats['graph_statistics'])
                
                # Correlation analysis
                corr_matrix = graph_stats_df.corr()
                
                fig = px.imshow(
                    corr_matrix,
                    text_auto=True,
                    aspect="auto",
                    title="Graph Statistics Correlation Matrix"
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Statistics over time
                fig = make_subplots(
                    rows=2, cols=2,
                    subplot_titles=('Density Over Time', 'Clustering Over Time', 'Edges Over Time', 'Shortest Path Over Time')
                )
                
                episodes = list(range(len(graph_stats_df)))
                
                fig.add_trace(go.Scatter(x=episodes, y=graph_stats_df['density'], name='Density'), row=1, col=1)
                fig.add_trace(go.Scatter(x=episodes, y=graph_stats_df['avg_clustering'], name='Clustering'), row=1, col=2)
                fig.add_trace(go.Scatter(x=episodes, y=graph_stats_df['num_edges'], name='Edges'), row=2, col=1)
                fig.add_trace(go.Scatter(x=episodes, y=graph_stats_df['avg_shortest_path'], name='Shortest Path'), row=2, col=2)
                
                fig.update_layout(height=600, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main()
