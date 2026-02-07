# Relational Reinforcement Learning

Research-ready implementation of Relational Reinforcement Learning (Relational RL) that extends traditional RL by incorporating relations between entities in graph-structured environments. This project demonstrates how agents can learn to make decisions based on relational patterns in graph environments.

## Overview

Relational Reinforcement Learning addresses the challenge of learning policies in environments where entities have complex relationships. Unlike traditional RL that treats states as independent, Relational RL leverages the relational structure between entities (nodes in a graph) to make more informed decisions.

### Key Features

- **Graph-based Environments**: Custom environments where agents can modify graph structures
- **Multiple RL Algorithms**: DQN, Policy Gradient, and Actor-Critic implementations
- **Graph Neural Networks**: GCN and Graph Attention Networks for relational modeling
- **Comprehensive Evaluation**: Multiple metrics for graph properties and learning performance
- **Interactive Demo**: Streamlit-based visualization and experimentation platform
- **Modern Stack**: PyTorch 2.x, Gymnasium, PyTorch Geometric, and more

## Installation

### Prerequisites

- Python 3.10+
- PyTorch 2.0+
- CUDA (optional, for GPU acceleration)
- MPS support (for Apple Silicon)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Relational-Reinforcement-Learning.git
cd Relational-Reinforcement-Learning
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Verify installation:
```bash
python -c "import torch; import torch_geometric; import gymnasium; print('Installation successful!')"
```

## Quick Start

### Basic Training

Train a DQN agent on a relational graph environment:

```bash
python scripts/train.py --config configs/default.yaml --episodes 1000
```

### Algorithm Comparison

Compare different RL algorithms:

```bash
python scripts/train.py --compare --episodes 1000
```

### Interactive Demo

Launch the interactive Streamlit demo:

```bash
streamlit run demo/app.py
```

## Project Structure

```
relational-reinforcement-learning/
├── src/                          # Source code
│   ├── algorithms/               # RL algorithms (DQN, Policy Gradient, Actor-Critic)
│   ├── envs/                    # Graph environments
│   ├── models/                  # Graph neural network models
│   ├── train/                   # Training and evaluation scripts
│   └── utils/                   # Utility functions
├── configs/                     # Configuration files
├── scripts/                     # Training scripts
├── demo/                        # Interactive demo application
├── tests/                       # Unit tests
├── assets/                      # Generated plots and results
└── requirements.txt             # Dependencies
```

## Environments

### RelationalGraphEnv

A graph-based environment where agents can modify edges between nodes to optimize graph properties.

**Features:**
- Configurable graph size and structure
- Multiple reward types (density, clustering, connectivity)
- Graph statistics tracking
- Visualization support

**Example:**
```python
from src.envs import RelationalGraphEnv, GraphConfig

config = GraphConfig(
    num_nodes=10,
    edge_probability=0.3,
    reward_type="density"
)
env = RelationalGraphEnv(config)
```

### RelationalMultiAgentEnv

Multi-agent extension where multiple agents interact with the same graph structure.

## Algorithms

### Relational DQN

Deep Q-Network adapted for graph environments using Graph Convolutional Networks.

**Key Features:**
- Graph-based Q-network
- Experience replay with relational data
- Target network updates
- Epsilon-greedy exploration

### Relational Policy Gradient

Policy gradient method using graph neural networks for policy representation.

**Key Features:**
- Graph-based policy network
- REINFORCE algorithm
- Return normalization
- Episode-based training

### Relational Actor-Critic

Actor-Critic method with separate networks for policy and value estimation.

**Key Features:**
- Graph-based actor and critic networks
- Advantage estimation
- Separate optimizers
- Stable learning

## Models

### GraphPolicyNetwork

Policy network using Graph Convolutional Networks or Graph Attention Networks.

```python
from src.models import GraphPolicyNetwork

policy_net = GraphPolicyNetwork(
    node_feature_dim=3,
    action_dim=2,
    hidden_dim=64,
    use_attention=True
)
```

### GraphQNetwork

Q-network for value estimation in graph environments.

### RelationalEncoder

Specialized encoder for capturing complex relational patterns between entities.

## Configuration

Configuration files use YAML format and support:

- Environment parameters (graph size, reward type)
- Agent hyperparameters (learning rate, exploration)
- Model architecture (hidden dimensions, attention)
- Training settings (episodes, evaluation frequency)

**Example configuration:**
```yaml
env:
  num_nodes: 10
  edge_probability: 0.3
  reward_type: "density"

agent:
  type: "dqn"
  learning_rate: 0.001
  gamma: 0.99

model:
  hidden_dim: 64
  use_attention: false
```

## Training

### Command Line Interface

```bash
# Basic training
python scripts/train.py --config configs/default.yaml

# Custom parameters
python scripts/train.py --agent dqn --episodes 2000 --seed 42

# Evaluation only
python scripts/train.py --eval-only --checkpoint checkpoints/best_model.pt
```

### Programmatic Training

```python
from src.train import RelationalRLTrainer

trainer = RelationalRLTrainer(
    agent_type="dqn",
    seed=42
)

stats = trainer.train(num_episodes=1000)
```

## Evaluation

The framework provides comprehensive evaluation metrics:

### Learning Metrics
- Episode rewards and lengths
- Training loss curves
- Sample efficiency
- Convergence analysis

### Graph Metrics
- Graph density evolution
- Clustering coefficient changes
- Connectivity patterns
- Structural statistics

### Example Evaluation

```python
# Evaluate trained agent
eval_reward = trainer.evaluate(num_episodes=100)
print(f"Average evaluation reward: {eval_reward:.2f}")

# Generate plots
from src.train import plot_training_results, plot_graph_statistics
plot_training_results(stats, save_path="results/training.png")
plot_graph_statistics(stats, save_path="results/graph_stats.png")
```

## Interactive Demo

The Streamlit demo provides:

- **Environment Visualization**: Interactive graph display
- **Training Interface**: Real-time training with progress tracking
- **Evaluation Tools**: Performance analysis and metrics
- **Analysis Dashboard**: Learning curves and graph statistics

Launch the demo:
```bash
streamlit run demo/app.py
```

## Results and Visualization

### Training Plots

The framework generates comprehensive visualizations:

- Learning curves with confidence intervals
- Graph statistics over time
- Algorithm comparisons
- Attention weight visualizations

### Graph Visualizations

Interactive graph visualizations showing:
- Node features and relationships
- Edge modifications over time
- Structural evolution
- Attention patterns

## Safety and Limitations

**Important Disclaimer**: This implementation is designed for research and educational purposes only. It is NOT intended for production control of real-world systems.

### Limitations

- **Simulation Only**: All environments are synthetic and simplified
- **No Real-World Validation**: No testing on actual control systems
- **Research Focus**: Optimized for learning and experimentation
- **Computational Requirements**: May require significant resources for large graphs

### Safety Considerations

- Deterministic seeding for reproducibility
- Bounded action spaces
- No external system interactions
- Clear separation from production systems

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure code follows the style guidelines
5. Submit a pull request

### Development Setup

```bash
# Install development dependencies
pip install -r requirements.txt
pip install black ruff pytest

# Run tests
pytest tests/

# Format code
black src/
ruff check src/
```

## Citation

If you use this code in your research, please cite:

```bibtex
@software{relational_rl,
  title={Relational Reinforcement Learning: A Modern Implementation},
  author={Kryptologyst},
  year={2026},
  url={https://github.com/kryptologyst/Relational-Reinforcement-Learning}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- PyTorch Geometric for graph neural network implementations
- Gymnasium for the RL environment interface
- NetworkX for graph algorithms
- Streamlit for the interactive demo framework

## Future Work

- [ ] Multi-agent coordination algorithms
- [ ] Hierarchical graph structures
- [ ] Transfer learning across graph types
- [ ] Real-world application domains
- [ ] Advanced attention mechanisms
- [ ] Distributed training support

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**: Reduce batch size or use CPU
2. **Import Errors**: Ensure all dependencies are installed
3. **Graph Visualization Issues**: Check matplotlib backend
4. **Training Instability**: Adjust learning rate or use different algorithm

### Getting Help

- Check the issues section for common problems
- Review the configuration examples
- Ensure your environment matches the requirements
- Test with smaller graph sizes first

For more information, see the documentation in the `docs/` directory or contact the maintainers.
# Relational-Reinforcement-Learning
