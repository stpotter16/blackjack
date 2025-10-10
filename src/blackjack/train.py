import gymnasium as gym
from tqdm import tqdm
from .agent import BlackjackAgent

LEARNING_RATE = 0.01
N_EPISODES = 100_000
START_EPSILON = 1.0
EPSILON_DECAY = START_EPSILON / (N_EPISODES / 2)
FINAL_EPSILON = 0.1

def train():
    env = gym.make("Blackjack-v1", sab=False)
    env = gym.wrappers.RecordEpisodeStatistics(env, buffer_length=N_EPISODES)

    agent = BlackjackAgent(
        env,
        learning_rate=LEARNING_RATE,
        initial_epsilon=START_EPSILON,
        epsilon_decay=EPSILON_DECAY,
        final_epsilon=FINAL_EPSILON
    )

    for episode in tqdm(range(N_EPISODES)):
        obs, info = env.reset()
        done = False

        while not done:
            action = agent.get_action(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            agent.update(obs, action, reward, terminated, next_obs)
            done = terminated or truncated
            obs = next_obs

        agent.decay_epsilon()


if __name__ == '__main__':
    train()

