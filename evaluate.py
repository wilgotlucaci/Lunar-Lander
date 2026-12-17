"""Testa den tränade modellen från terminalen.

Exempel:
    python evaluate.py                     # 100 testbanor, skriver ut resultatet
    python evaluate.py --episodes 5 --render   # titta på 5 landningar i ett fönster
    python evaluate.py --model models/final_model.pt --seed 100000
"""

import argparse

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """Samma nätverk som i notebooken: 8 tal in, ett Q-värde per handling ut."""

    def __init__(self, state_size=8, action_size=4, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_size),
        )

    def forward(self, x):
        return self.net(x)


def load_model(path):
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    hidden = state_dict["net.0.weight"].shape[0]  # läs ut lagerstorleken ur vikterna
    model = QNetwork(hidden=hidden)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(description="Utvärdera en tränad DQN-modell på LunarLander-v3")
    parser.add_argument("--model", default="models/final_model.pt")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=100_000, help="seed för första banan")
    parser.add_argument("--render", action="store_true", help="visa landningarna i ett fönster")
    args = parser.parse_args()

    model = load_model(args.model)
    env = gym.make("LunarLander-v3", render_mode="human" if args.render else None)

    scores = []
    for i in range(args.episodes):
        state, _ = env.reset(seed=args.seed + i)
        total_reward, done = 0.0, False
        while not done:
            with torch.no_grad():
                action = int(model(torch.tensor(state, dtype=torch.float32).unsqueeze(0)).argmax())
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            done = terminated or truncated
        scores.append(total_reward)
        if args.render or args.episodes <= 10:
            print(f"Bana {args.seed + i}: {total_reward:7.1f} poäng")
    env.close()

    scores = np.array(scores)
    print(
        f"\n{args.episodes} landningar | medel {scores.mean():.1f} ± {scores.std():.1f} | "
        f"min {scores.min():.1f} | lyckade (>= 200) {np.mean(scores >= 200) * 100:.0f} %"
    )


if __name__ == "__main__":
    main()
