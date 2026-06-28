# Agentic Monte Carlo: Simulating Reinforcement Learning for Black-Box Agents

## Project Definition

This repository defines an implementation plan for **Agentic Monte Carlo (AMC)**, a method for optimizing black-box language model agents at test time using a reinforcement learning-inspired Bayesian inference framework.

Unlike standard RL approaches that require gradients through model weights, AMC treats a pretrained black-box LLM agent as a fixed prior and uses **Sequential Monte Carlo (SMC)** to sample trajectories from an optimal posterior distribution.

## Goals

1. Define the AMC algorithm in Python.
2. Implement a modular pipeline that supports black-box agent query, trajectory sampling, reward scoring, and value-guided resampling.
3. Validate the approach on task environments inspired by the AgentGym benchmark, with a focus on black-box agent optimization.

## Background

Large Language Model agents are often available as proprietary black-box APIs. Traditional RL methods like PPO and GRPO require white-box access to compute policy gradients, which is not possible for API-only models.

AMC rewrites the problem as Bayesian inference:

- The black-box agent is treated as the prior policy.
- Optimal behavior is represented as a posterior over trajectories.
- Sequential Monte Carlo is used to sample from that posterior.
- A learned value function guides resampling without modifying the underlying agent.

## Core Concepts

- **Black-box agent prior**: The fixed pretrained language model that generates actions given states.
- **Trajectory posterior**: A distribution over sequences of states and actions proportional to the prior times an optimality likelihood.
- **Sequential Monte Carlo**: Importance sampling over trajectories with resampling to focus compute on high-value paths.
- **Value function**: A lightweight learned model that estimates expected reward and steers sampling.

## Proposed Architecture

1. `agents/`
   - A black-box agent wrapper interface.
   - Example API client or simulator that returns actions from prompts.

2. `environments/`
   - Environment wrappers for tasks such as WebShop, SciWorld, and TextCraft.
   - Standard step/reward/observation API.

3. `smc/`
   - The core Agentic Monte Carlo sampler.
   - Trajectory generation, weight computation, and resampling.

4. `value/`
   - Value network definitions.
   - Training routines for reward prediction.

5. `experiments/`
   - Scripts to run benchmarks and compare AMC with prompting baselines.

## Implementation Roadmap

1. Write a clear interface for black-box policy sampling.
2. Define trajectory data structures and environment interaction.
3. Implement SMC with sequential importance resampling.
4. Add a value estimation module to guide trajectory weights.
5. Build evaluation scripts and logging for reward performance.

## Dependencies

This project will require:

- Python 3.11+ (recommended)
- `numpy`
- `torch` or `jax` for value function training
- `PyPDF2` only for reference extraction from the paper if needed
- Optional: API client libraries for black-box LLMs

## Usage

1. Clone the repository.
2. Install dependencies.
3. Implement the black-box agent wrapper.
4. Run the AMC sampler on a chosen task environment.

> Note: This README defines the design and planned implementation steps. The actual Python implementation is the next task.

## References

- Hwang, D. Y., Suri, R., Villecroze, V., Caterini, A. L., Cresswell, J. C., Vouitsis, N., & Ross, B. L. (2026). Agentic Monte Carlo: Simulating Reinforcement Learning for Black-Box Agents.
- Sutton, R. S., & Barto, A. G. (1998). Reinforcement Learning: An Introduction.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal Policy Optimization Algorithms.
- Korbak, D., Rawlik, K., & Rasmussen, C. E. (2022). RL as Bayesian inference.

## Project Status

- `README.md`: defined project scope and architectural plan.
- Next step: implement the AMC algorithm in Python modules.
