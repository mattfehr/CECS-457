"""
runner.py

This script manages the interaction between the Reinforcement Learning Agent 
and the Gymnasium environment (FrozenLake).
"""

import gymnasium as gym
import time
from rl_agent import RLAgent

def run_episode(env, agent, method='q_learning', training=True, render=False):
    """
    Executes a single episode from start to finish.
    An episode is one full attempt at navigating the frozen lake until the agent 
    either wins (reaches the goal) or loses (falls in a hole or runs out of time).
    """
    
    # 1. Reset the environment. 
    # This places the agent back at the starting tile and gives us the initial state index.
    state, _ = env.reset()
    
    # `done` becomes True when the agent wins or falls in a hole.
    done = False
    total_reward = 0
    steps = 0

    # --- SARSA INITIALIZATION ---
    # Because SARSA is an "On-Policy" algorithm, the mathematical update rule 
    # requires knowing exactly what the next action is going to be *before* the step is taken.
    if method == 'sarsa':
        action = agent.choose_action(state, method)

    # The main execution loop. This represents the agent taking individual steps through the environment.
    while not done:
        
        # --- Q-LEARNING ACTION SELECTION ---
        # Q-learning is "Off-Policy." It calculates its update using the theoretical *best* future action, 
        # so it doesn't need to commit to its next action in advance. It just picks one right now.
        if method == 'q_learning':
            action = agent.choose_action(state, method) #A_t
        
        # 2. Take the Step!
        # The agent executes the chosen action. The environment calculates the physics/rules and returns:
        # - next_state: Where the agent ended up.
        # - reward: Did it score points? (In FrozenLake, 1 for the goal, 0 for everything else).
        # - done: Did it reach a terminal state (win/lose)?
        # - truncated: Did it run out of a time limit?
        next_state, reward, done, truncated, info = env.step(action)
        
        # Accumulate the reward for tracking purposes.
        total_reward += reward #R_{t+1}

        # 3. Learning Phase (Updating the Q-Table)
        if training:
            
            if method == 'q_learning':
                # Q-learning only needs the current state, action, reward, and next state to learn.
                # It will assume the *best* possible action is taken from next_state during the update calculation.
                agent.learn_q_learning(state, action, reward, next_state, done or truncated)

                #q_learning doesnt care what the epsilon greedy policy will do next, it scans the Q-table for best action in next state
                
            elif method == 'sarsa':
                # SARSA needs to know the EXACT action the agent will take from the next state.
                # So, we must ask the agent to choose its next move right now, based on its current epsilon policy.
                next_action = agent.choose_action(next_state, method) #A_{t+1}
                
                # Pass all 5 pieces of information into the SARSA update function.
                agent.learn_sarsa(state, action, reward, next_state, next_action, done or truncated)
                
                # Critical step for SARSA: The next action has been chosen, so it MUST become 
                # the current action for the next iteration of the while loop.
                action = next_action

                # $S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1}$
        
        # 4. Advance the State
        # The agent physically moves to the new tile.
        state = next_state
        steps += 1
        
        # 5. Visualization
        # If render is True, print the grid to the console so humans can watch.
        if render:
            env.render()
            # time.sleep(0.1) # Uncomment to slow down the rendering so it's easier to watch.
        
        # 6. Check for Episode End
        # If the agent reached a terminal state (done) or hit the max step limit (truncated), break the loop.
        if done or truncated:
            break

    # Return the final stats for this specific episode.
    return total_reward, steps

def main():
    SUCCESS_RATE = 1
    training_episodes = 10000 # The agent will attempt the maze 10,000 times to learn.
    
    # 1. Create the Environment
    # is_slippery=True introduces randomness (stochasticity). If the agent tries to go Right, 
    # it might slip and go Up or Down instead. This makes learning much harder!
    env = gym.make("FrozenLake-v1", is_slippery=True, success_rate=SUCCESS_RATE)
    
    # Extract the dimensions of the environment to build the Q-table.
    # state_space_size = 16 (for a 4x4 grid)
    # action_space_size = 4 (Up, Down, Left, Right)
    state_space_size = env.observation_space.n
    action_space_size = env.action_space.n

    # 2. Instantiate the Agents
    # Create two identical "brains" with blank Q-tables.
    q_agent = RLAgent(state_space_size, action_space_size)
    sarsa_agent = RLAgent(state_space_size, action_space_size)

    # ----------------------------------------
    # TRAINING PHASE
    # ----------------------------------------
    
    print("Training with Q-learning:")
    for episode in range(training_episodes):
        # Run an episode silently (no rendering) and let the agent update its Q-table.
        total_reward, steps = run_episode(env, q_agent, method='q_learning', training=True, render=False)
        
        # VERY IMPORTANT: Decay Epsilon.
        # At the start, the agent explores randomly. Slowly, we shrink the exploration rate
        # so that it starts exploiting the knowledge it has built up in the Q-table.
        q_agent.update_exploration_rate()
        
        # Log progress every 100 episodes
        if (episode + 1) % 100 == 0:
            print(f"Q-learning Episode {episode + 1}: Reward: {total_reward}, Steps: {steps}")

    print("Training with SARSA:")
    for episode in range(training_episodes):
        total_reward, steps = run_episode(env, sarsa_agent, method='sarsa', training=True, render=False)
        sarsa_agent.update_exploration_rate()
        if (episode + 1) % 100 == 0:
            print(f"SARSA Episode {episode + 1}: Reward: {total_reward}, Steps: {steps}")
    
    env.close()

    # ----------------------------------------
    # TESTING / DEMONSTRATION PHASE
    # ----------------------------------------
    
    print("Demonstration episode with Q-learning agent :")
    
    # CRITICAL: Turn off exploration!
    # During a test, we want to see the agent's absolute best performance based on what it learned.
    # By setting epsilon to 0, we force `choose_action` to ONLY pick the highest value from the Q-table.
    q_agent.epsilon = 0.0
    
    # Re-create the environment, but this time set `render_mode="human"` so it pops up a window.
    demo_env = gym.make("FrozenLake-v1", is_slippery=True, render_mode="human", success_rate=SUCCESS_RATE)
    run_episode(demo_env, q_agent, method='q_learning', training=False, render=True)
    demo_env.close()

    print("Demonstration episode with SARSA agent :")
    sarsa_agent.epsilon = 0.0
    demo_env = gym.make("FrozenLake-v1", is_slippery=True, render_mode="human", success_rate=SUCCESS_RATE)
    run_episode(demo_env, sarsa_agent, method='sarsa', training=False, render=True)
    demo_env.close()

if __name__ == "__main__":
    main()