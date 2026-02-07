#!/usr/bin/env python3
"""Main training script for Relational Reinforcement Learning."""

import argparse
import logging
import os
import sys
from pathlib import Path
import yaml
from omegaconf import OmegaConf

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from train import RelationalRLTrainer, plot_training_results, plot_graph_statistics, compare_algorithms
from utils import set_seed, get_device


def setup_logging(log_level: str = "INFO") -> None:
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('training.log')
        ]
    )


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train Relational RL Agent")
    parser.add_argument("--config", type=str, default="configs/default.yaml",
                       help="Path to configuration file")
    parser.add_argument("--agent", type=str, choices=["dqn", "policy_gradient", "actor_critic"],
                       help="Override agent type")
    parser.add_argument("--episodes", type=int, help="Override number of episodes")
    parser.add_argument("--seed", type=int, help="Override random seed")
    parser.add_argument("--compare", action="store_true", help="Compare all algorithms")
    parser.add_argument("--eval-only", action="store_true", help="Only evaluate trained model")
    parser.add_argument("--checkpoint", type=str, help="Path to checkpoint for evaluation")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Output directory")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging()
    logger = logging.getLogger(__name__)
    
    # Load configuration
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.agent:
        config['agent']['type'] = args.agent
    if args.episodes:
        config['training']['num_episodes'] = args.episodes
    if args.seed:
        config['training']['seed'] = args.seed
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Set random seed
    seed = config['training']['seed']
    set_seed(seed)
    
    logger.info(f"Starting Relational RL training with seed {seed}")
    logger.info(f"Configuration: {config}")
    
    if args.compare:
        # Compare all algorithms
        logger.info("Comparing all algorithms")
        results = compare_algorithms(
            algorithms=["dqn", "policy_gradient", "actor_critic"],
            num_episodes=config['training']['num_episodes'],
            num_runs=config['evaluation']['num_runs'],
            save_dir=args.output_dir
        )
        
        # Save comparison results
        import json
        with open(os.path.join(args.output_dir, 'comparison_summary.json'), 'w') as f:
            summary = {}
            for alg, data in results.items():
                summary[alg] = {
                    'final_reward_mean': float(data['mean'][-1]),
                    'final_reward_std': float(data['std'][-1]),
                    'max_reward_mean': float(max(data['mean'])),
                    'max_reward_std': float(data['std'][data['mean'].index(max(data['mean']))])
                }
            json.dump(summary, f, indent=2)
        
        logger.info("Algorithm comparison completed")
        
    elif args.eval_only:
        # Only evaluate trained model
        if not args.checkpoint:
            logger.error("Checkpoint path required for evaluation-only mode")
            return
        
        logger.info(f"Evaluating model from {args.checkpoint}")
        
        # Create trainer
        trainer = RelationalRLTrainer(
            agent_type=config['agent']['type'],
            seed=seed
        )
        
        # Load checkpoint
        trainer.load_checkpoint(args.checkpoint)
        
        # Evaluate
        eval_reward = trainer.evaluate(num_episodes=config['evaluation']['num_episodes'])
        logger.info(f"Evaluation result: {eval_reward:.2f}")
        
    else:
        # Train single agent
        logger.info(f"Training {config['agent']['type']} agent")
        
        # Create trainer
        trainer = RelationalRLTrainer(
            agent_type=config['agent']['type'],
            seed=seed
        )
        
        # Train agent
        stats = trainer.train(
            num_episodes=config['training']['num_episodes'],
            eval_freq=config['training']['eval_freq'],
            save_freq=config['training']['save_freq'],
            save_dir=os.path.join(args.output_dir, "checkpoints")
        )
        
        # Plot results
        plot_training_results(stats, save_path=os.path.join(args.output_dir, "training_results.png"))
        plot_graph_statistics(stats, save_path=os.path.join(args.output_dir, "graph_statistics.png"))
        
        # Final evaluation
        final_eval = trainer.evaluate(num_episodes=config['evaluation']['num_episodes'])
        logger.info(f"Final evaluation reward: {final_eval:.2f}")
        
        # Save training statistics
        import json
        with open(os.path.join(args.output_dir, 'training_stats.json'), 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            json_stats = {}
            for key, value in stats.items():
                if isinstance(value, list) and value and isinstance(value[0], dict):
                    # Handle graph statistics
                    json_stats[key] = value
                else:
                    json_stats[key] = [float(v) if isinstance(v, (int, float)) else v for v in value]
            json.dump(json_stats, f, indent=2)
        
        logger.info("Training completed successfully")


if __name__ == "__main__":
    main()
