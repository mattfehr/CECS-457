"""
rl_agent.py

This module contains the RLAgent class, which implements table-based reinforcement learning
using both Q-learning and SARSA algorithms for the FrozenLake environment.
"""

import numpy as np
import random
import gymnasium as gym
import matplotlib.pyplot as plt

class RLAgent:
    def __init__(self, state_space_size, action_space_size, learning_rate=0.1, discount_factor=0.99,
                 exploration_rate=1.0, exploration_decay=0.995, min_exploration_rate=0.01):
        """
        Initialize the RLAgent with the given hyperparameters.
        
        Args:
            state_space_size (int): Number of states in the environment.
            action_space_size (int): Number of actions available per state.
            learning_rate (float): Learning rate (alpha) for Q-value updates.
            discount_factor (float): Discount factor (gamma) for future rewards.
            exploration_rate (float): Initial epsilon for exploration in the epsilon-greedy policy.
            exploration_decay (float): Decay factor for the exploration rate per episode.
            min_exploration_rate (float): Minimum exploration rate (epsilon).
        """
        self.state_space_size = state_space_size
        self.action_space_size = action_space_size
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = exploration_rate
        self.exploration_decay = exploration_decay
        self.min_epsilon = min_exploration_rate
        
        # Initialize Q-table as a 2D NumPy array filled with zeros.
        self.Q = np.zeros((state_space_size, action_space_size))
    
    def choose_action(self, state, method='q_learning'):
        """
        Choose an action using an epsilon-greedy policy.
        
        Args:
            state (int): The current state.
            method (str): The learning method being used ('q_learning' or 'sarsa'). 
                          This parameter is reserved for potential method-specific tweaks.
        
        Returns:
            int: The chosen action.
        """
        # this the behavior policy for q-learning and main policy for sarsan 
        action_index = random.randint(0, self.action_space_size-1) #choose a random action index
        if random.random() < self.epsilon:
            return action_index #exploration: on a probability less than epsilon --> use the random move
        else:
            max_q = np.max(self.Q[state])
            best_actions = np.flatnonzero(self.Q[state] == max_q)       #fix ties alwasy defaulting to 0 / left (matters for the start with [0,0,0,0])
            return random.choice(best_actions)
            # return np.argmax(self.Q[state]) #exploitation: take the best move with the current policy
    
    def learn_q_learning(self, state, action, reward, next_state, done):
        """
        Update the Q-table using the Q-learning algorithm.
        
        Q(s, a) ← Q(s, a) + α * (reward + γ * max_a' Q(next_state, a') - Q(s, a))
        
        Args:
            state (int): The current state.
            action (int): The action taken.
            reward (float): The reward received.
            next_state (int): The next state after taking the action.
            done (bool): True if the episode has ended.
        """
        if done:
            target = reward #agent reached terminal state or reach max steps so stop learning from future states because there arent any
        else:
            # Off-policy: Uses the MAXIMUM possible future Q-value
            target = reward + self.gamma * max(self.Q[next_state])       
        # Standard TD Update formula
        self.Q[state][action] += self.lr * (target - self.Q[state][action])
    
    def learn_sarsa(self, state, action, reward, next_state, next_action, done):
        """
        Update the Q-table using the SARSA algorithm.
        
        Q(s, a) ← Q(s, a) + α * (reward + γ * Q(next_state, next_action) - Q(s, a))
        
        Args:
            state (int): The current state.
            action (int): The action taken.
            reward (float): The reward received.
            next_state (int): The next state after taking the action.
            next_action (int): The next action chosen by the agent.
            done (bool): True if the episode has ended.
        """
        if done:
            target = reward #Terminal state has no future rewads
        else:
            # On-policy: Uses the Q-value of the ACTUAL next action chosen
            target = reward + self.gamma * self.Q[next_state][next_action]
            
        self.Q[state][action] += self.lr * (target - self.Q[state][action])

    def update_exploration_rate(self):
        """
        Decay the exploration rate (epsilon) after each episode.
        """
        self.epsilon = max(self.min_epsilon, self.epsilon * self.exploration_decay)


# EC: sweep over gamma and learning rate and use a metric to see if it improves, make a graph

def run_training_episode(env, agent, max_steps=100):
        state, _ = env.reset()
        total_reward = 0
        steps = 0
        done = False
        truncated = False

        while not done and not truncated and steps < max_steps:
            action = agent.choose_action(state)
            next_state, reward, done, truncated, info = env.step(action)

            agent.learn_q_learning(
                state,
                action,
                reward,
                next_state,
                done or truncated
            )

            state = next_state
            total_reward += reward
            steps += 1

        return total_reward, steps

if __name__ == "__main__":

    # Hyperparameter values to test
    learning_rates = [0.01, 0.05, 0.1, 0.2]
    gammas = [0.8, 0.9, 0.95, 0.99]

    training_episodes = 10000
    eval_window = 100

    avg_reward_results = np.zeros((len(learning_rates), len(gammas)))   # Average reward over last N episodes
    success_rate_results = np.zeros((len(learning_rates), len(gammas))) # Success rate

    for i, lr in enumerate(learning_rates):
        for j, gamma in enumerate(gammas):
            env = gym.make("FrozenLake-v1", is_slippery=True)

            agent = RLAgent(
                env.observation_space.n,
                env.action_space.n,
                learning_rate=lr,
                discount_factor=gamma,
                exploration_rate=1.0,
                exploration_decay=0.9995,
                min_exploration_rate=0.05
            )

            rewards = []

            for episode in range(training_episodes):
                total_reward, steps = run_training_episode(env, agent)
                rewards.append(total_reward)
                agent.update_exploration_rate()

            env.close()

            last_rewards = rewards[-eval_window:]

            avg_reward = np.mean(last_rewards)
            success_rate = np.sum(last_rewards) / eval_window

            avg_reward_results[i, j] = avg_reward
            success_rate_results[i, j] = success_rate

            print(
                f"lr={lr}, gamma={gamma} | "
                f"Avg Reward={avg_reward:.2f}, Success Rate={success_rate:.2f}"
            )

    # Find best hyperparameter combinations
    best_avg_idx = np.unravel_index(np.argmax(avg_reward_results), avg_reward_results.shape)
    best_success_idx = np.unravel_index(np.argmax(success_rate_results), success_rate_results.shape)

    best_avg_lr = learning_rates[best_avg_idx[0]]
    best_avg_gamma = gammas[best_avg_idx[1]]

    best_success_lr = learning_rates[best_success_idx[0]]
    best_success_gamma = gammas[best_success_idx[1]]

    print("\n===== BEST HYPERPARAMETERS =====")
    print(
        f"Best (Avg Reward): alpha={best_avg_lr}, gamma={best_avg_gamma} "
        f"→ Avg Reward={avg_reward_results[best_avg_idx]:.3f}"
    )
    print(
        f"Best (Success Rate): alpha={best_success_lr}, gamma={best_success_gamma} "
        f"→ Success Rate={success_rate_results[best_success_idx]:.3f}"
    )

    # Plot average reward heatmap
    plt.figure()
    plt.imshow(avg_reward_results)
    plt.colorbar(label="Average Reward (last 100 episodes)")
    plt.xticks(range(len(gammas)), gammas)
    plt.yticks(range(len(learning_rates)), learning_rates)
    plt.xlabel("Discount Factor (gamma)")
    plt.ylabel("Learning Rate (alpha)")
    plt.title("Average Reward by Learning Rate and Gamma")
    plt.show()

    # Plot success rate heatmap
    plt.figure()
    plt.imshow(success_rate_results)
    plt.colorbar(label="Success Rate (last 100 episodes)")
    plt.xticks(range(len(gammas)), gammas)
    plt.yticks(range(len(learning_rates)), learning_rates)
    plt.xlabel("Discount Factor (gamma)")
    plt.ylabel("Learning Rate (alpha)")
    plt.title("Success Rate by Learning Rate and Gamma")
    plt.show()

        # Line graph: average reward vs gamma
    plt.figure()
    for i, lr in enumerate(learning_rates):
        plt.plot(gammas, avg_reward_results[i, :], marker="o", label=f"alpha={lr}")

    plt.xlabel("Discount Factor (gamma)")
    plt.ylabel("Average Reward (last 100 episodes)")
    plt.title("Average Reward vs Gamma")
    plt.legend()
    plt.grid(True)
    plt.show()

    # Line graph: success rate vs gamma
    plt.figure()
    for i, lr in enumerate(learning_rates):
        plt.plot(gammas, success_rate_results[i, :], marker="o", label=f"alpha={lr}")

    plt.xlabel("Discount Factor (gamma)")
    plt.ylabel("Success Rate (last 100 episodes)")
    plt.title("Success Rate vs Gamma")
    plt.legend()
    plt.grid(True)
    plt.show()

    # Line graph: average reward vs learning rate
    plt.figure()
    for j, gamma in enumerate(gammas):
        plt.plot(learning_rates, avg_reward_results[:, j], marker="o", label=f"gamma={gamma}")

    plt.xlabel("Learning Rate (alpha)")
    plt.ylabel("Average Reward (last 100 episodes)")
    plt.title("Average Reward vs Learning Rate")
    plt.legend()
    plt.grid(True)
    plt.show()

    # Line graph: success rate vs learning rate
    plt.figure()
    for j, gamma in enumerate(gammas):
        plt.plot(learning_rates, success_rate_results[:, j], marker="o", label=f"gamma={gamma}")

    plt.xlabel("Learning Rate (alpha)")
    plt.ylabel("Success Rate (last 100 episodes)")
    plt.title("Success Rate vs Learning Rate")
    plt.legend()
    plt.grid(True)
    plt.show()