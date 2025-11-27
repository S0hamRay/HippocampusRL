# benchline_nn.py
"""
Soft Actor-Critic (SAC) baseline for discrete action spaces.
Adapted to match the interface of PolicySNN for fair comparison.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import deque
import random


class QNetwork(nn.Module):
    """Q-network for discrete SAC."""
    def __init__(self, obs_dim, hidden_dim, action_dim):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        
    def forward(self, obs):
        x = F.relu(self.fc1(obs))
        x = F.relu(self.fc2(x))
        q_values = self.fc3(x)
        return q_values


class PolicyNetwork(nn.Module):
    """Policy network (actor) for discrete SAC."""
    def __init__(self, obs_dim, hidden_dim, action_dim):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        
    def forward(self, obs):
        x = F.relu(self.fc1(obs))
        x = F.relu(self.fc2(x))
        logits = self.fc3(x)
        return logits
    
    def get_action_probs(self, obs, temperature=1.0):
        """Get action probabilities with temperature scaling."""
        logits = self.forward(obs) / temperature
        probs = F.softmax(logits, dim=-1)
        return probs


class ReplayBuffer:
    """Experience replay buffer for off-policy learning."""
    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(dones)
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self):
        return len(self.buffer)


class SACAgent:
    """
    Soft Actor-Critic agent for discrete action spaces.
    Matches the interface of CartPoleAgent for fair comparison.
    """
    def __init__(
        self,
        env,
        history_len=10,
        lr=3e-4,
        gamma=0.99,
        tau=0.005,
        alpha=0.2,
        device=None,
        hidden_dim=128,
        buffer_size=100000,
        batch_size=256,
        update_frequency=1,
        target_update_frequency=1,
    ):
        self.env = env
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.history_len = history_len
        self.gamma = gamma
        self.tau = tau  # soft update coefficient
        self.alpha = alpha  # temperature parameter (entropy coefficient)
        self.batch_size = batch_size
        self.update_frequency = update_frequency
        self.target_update_frequency = target_update_frequency
        
        obs_dim = env.observation_space.shape[0]
        action_dim = env.action_space.n
        
        # Q-networks (double Q-learning)
        self.q1 = QNetwork(obs_dim, hidden_dim, action_dim).to(self.device)
        self.q2 = QNetwork(obs_dim, hidden_dim, action_dim).to(self.device)
        
        # Target Q-networks
        self.q1_target = QNetwork(obs_dim, hidden_dim, action_dim).to(self.device)
        self.q2_target = QNetwork(obs_dim, hidden_dim, action_dim).to(self.device)
        
        # Copy weights to target networks
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())
        
        # Policy network
        self.policy = PolicyNetwork(obs_dim, hidden_dim, action_dim).to(self.device)
        
        # Optimizers
        self.q1_optimizer = torch.optim.Adam(self.q1.parameters(), lr=lr)
        self.q2_optimizer = torch.optim.Adam(self.q2.parameters(), lr=lr)
        self.policy_optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(capacity=buffer_size)
        
        # Training counters
        self.update_step = 0
        
        # For compatibility with gym_env_wrapper interface
        self.obs_history = deque(maxlen=history_len)
        self.model = self.policy  # Alias for compatibility
    
    def _prepare_observation(self, state):
        """Convert state to tensor and maintain history for compatibility."""
        state_t = torch.tensor(state, dtype=torch.float32, device=self.device)
        self.obs_history.append(state_t)
        # Use only the most recent observation for SAC (no sequence needed)
        return state_t.unsqueeze(0)  # [1, obs_dim]
    
    def select_action(self, state, training=False):
        """
        Select action using the policy network.
        If training: returns (action, log_prob, entropy)
        If eval: returns action
        """
        obs = self._prepare_observation(state)
        
        if training:
            # Sample from policy during training
            logits = self.policy(obs)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            entropy = dist.entropy()
            return action.item(), log_prob, entropy
        else:
            # Deterministic action for evaluation
            logits = self.policy(obs)
            probs = F.softmax(logits, dim=-1)
            return torch.argmax(probs, dim=-1).item()
    
    def update(self, batch_size=None):
        """Update Q-networks and policy using SAC algorithm."""
        if len(self.replay_buffer) < self.batch_size:
            return {}
        
        batch_size = batch_size or self.batch_size
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(batch_size)
        
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        
        # Compute target Q-values
        with torch.no_grad():
            # Get next state action probabilities from policy
            next_logits = self.policy(next_states)
            next_probs = F.softmax(next_logits, dim=-1)
            
            # Compute target Q-values using double Q-learning
            q1_next = self.q1_target(next_states)
            q2_next = self.q2_target(next_states)
            q_next = torch.min(q1_next, q2_next)
            
            # Compute value function: V(s') = sum_a π(a|s') * (Q(s',a) - α * log π(a|s'))
            next_log_probs = torch.log(next_probs + 1e-8)
            next_values = (next_probs * (q_next - self.alpha * next_log_probs)).sum(dim=1)
            
            # Target Q-value: r + γ * (1 - done) * V(s')
            target_q = rewards + self.gamma * (1 - dones) * next_values
        
        # Current Q-values
        q1_current = self.q1(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        q2_current = self.q2(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Q-network losses
        q1_loss = F.mse_loss(q1_current, target_q)
        q2_loss = F.mse_loss(q2_current, target_q)
        
        # Update Q-networks
        self.q1_optimizer.zero_grad()
        q1_loss.backward()
        self.q1_optimizer.step()
        
        self.q2_optimizer.zero_grad()
        q2_loss.backward()
        self.q2_optimizer.step()
        
        # Policy loss
        logits = self.policy(states)
        probs = F.softmax(logits, dim=-1)
        log_probs = torch.log(probs + 1e-8)
        
        # Get Q-values for policy update (use Q1)
        q1_vals = self.q1(states)
        
        # Policy loss: -sum_a π(a|s) * (Q(s,a) - α * log π(a|s))
        policy_loss = (probs * (self.alpha * log_probs - q1_vals)).sum(dim=1).mean()
        
        # Update policy
        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        self.policy_optimizer.step()
        
        # Soft update target networks
        if self.update_step % self.target_update_frequency == 0:
            for param, target_param in zip(self.q1.parameters(), self.q1_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            for param, target_param in zip(self.q2.parameters(), self.q2_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        
        self.update_step += 1
        
        return {
            'q1_loss': q1_loss.item(),
            'q2_loss': q2_loss.item(),
            'policy_loss': policy_loss.item(),
        }
    
    def train(self, episodes=500, max_steps=500, log_interval=10, warmup_steps=1000):
        """
        Train the SAC agent.
        Uses off-policy learning with experience replay.
        """
        episode_rewards = []
        step_count = 0
        
        for episode in range(1, episodes + 1):
            state, _ = self.env.reset()
            self.obs_history.clear()
            episode_reward = 0
            terminated = False
            truncated = False
            step = 0
            
            while not (terminated or truncated):
                # Select action
                if step_count < warmup_steps:
                    # Random action during warmup
                    action = self.env.action_space.sample()
                    # Still need to get log_prob and entropy for compatibility
                    obs = self._prepare_observation(state)
                    logits = self.policy(obs)
                    dist = torch.distributions.Categorical(logits=logits)
                    log_prob = dist.log_prob(torch.tensor(action, device=self.device))
                    entropy = dist.entropy()
                else:
                    action, log_prob, entropy = self.select_action(state, training=True)
                
                # Take step in environment
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                
                # Store transition in replay buffer
                self.replay_buffer.push(state, action, reward, next_state, terminated or truncated)
                
                # Update networks
                if step_count >= warmup_steps and step_count % self.update_frequency == 0:
                    update_info = self.update()
                
                state = next_state
                episode_reward += reward
                step_count += 1
                step += 1
                
                if step >= max_steps:
                    break
            
            episode_rewards.append(episode_reward)
            
            if episode % log_interval == 0:
                avg_reward = sum(episode_rewards[-log_interval:]) / log_interval
                print(f"Episode {episode}/{episodes} - Avg Reward: {avg_reward:.2f} (Steps: {step_count})")
        
        return episode_rewards


if __name__ == "__main__":
    import gymnasium as gym
    
    env = gym.make("CartPole-v1")
    agent = SACAgent(
        env,
        history_len=10,
        lr=3e-4,
        gamma=0.99,
        tau=0.005,
        alpha=0.2,
        hidden_dim=128,
        batch_size=256,
        warmup_steps=1000,
    )
    
    print("Starting SAC training...")
    rewards = agent.train(episodes=500)
    
    # Evaluation
    observation, info = env.reset()
    agent.model.eval()
    agent.obs_history.clear()
    terminated = False
    truncated = False
    total_reward = 0
    
    while not (terminated or truncated):
        action = agent.select_action(observation, training=False)
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
    
    print("Evaluation total reward:", total_reward)
    env.close()

