from pathlib import Path
import random

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Rectangle


class IntersectionEnv:
    def __init__(self, steps=600):
        self.max_steps = steps
        self.reset()

    def reset(self):
        self.step_count = 0
        self.ns_queue = 0
        self.ew_queue = 0
        self.green_dir = 0
        self.total_wait_time = 0
        return self._get_state()

    def _get_state(self):
        ns_level = min(3, self.ns_queue // 4)
        ew_level = min(3, self.ew_queue // 4)
        return (ns_level, ew_level, self.green_dir)

    def step(self, action):
        if action not in (0, 1):
            raise ValueError("action must be 0 (keep) or 1 (switch)")

        switch_penalty = 0
        if action == 1:
            self.green_dir = 1 - self.green_dir
            switch_penalty = 2

        reward = 0
        for sec in range(5):
            self.step_count += 1
            if random.random() < 0.45:
                self.ns_queue += 1
            if random.random() < 0.20:
                self.ew_queue += 1

            if sec >= switch_penalty:
                if self.green_dir == 0 and self.ns_queue > 0:
                    self.ns_queue -= 1
                elif self.green_dir == 1 and self.ew_queue > 0:
                    self.ew_queue -= 1

            waiting_cars = self.ns_queue + self.ew_queue
            self.total_wait_time += waiting_cars
            reward -= waiting_cars

        done = self.step_count >= self.max_steps
        return self._get_state(), reward, done


def run_fixed_baseline(episodes=20):
    wait_times = []
    for ep in range(episodes):
        random.seed(ep)
        env = IntersectionEnv()
        env.reset()
        done = False
        step = 0
        while not done:
            action = 1 if (step > 0 and step % 6 == 0) else 0
            _, _, done = env.step(action)
            step += 1
        wait_times.append(env.total_wait_time)
    return np.mean(wait_times)


def train_ai_controller(train_episodes=150):
    q_table = {}
    alpha = 0.1
    gamma = 0.9
    epsilon = 0.2

    for _ in range(train_episodes):
        env = IntersectionEnv()
        state = env.reset()
        done = False
        while not done:
            q_table.setdefault(state, [0.0, 0.0])
            if random.random() < epsilon:
                action = random.choice([0, 1])
            else:
                action = int(np.argmax(q_table[state]))

            next_state, reward, done = env.step(action)
            q_table.setdefault(next_state, [0.0, 0.0])
            best_next = max(q_table[next_state])
            q_table[state][action] += alpha * (
                reward + gamma * best_next - q_table[state][action]
            )
            state = next_state

    return q_table


def evaluate_ai_controller(q_table, test_episodes=20):
    wait_times = []
    for ep in range(test_episodes):
        random.seed(ep)
        env = IntersectionEnv()
        state = env.reset()
        done = False
        while not done:
            action = int(np.argmax(q_table.get(state, [0.0, 0.0])))
            state, _, done = env.step(action)
        wait_times.append(env.total_wait_time)
    return np.mean(wait_times)


def run_ai_controller(train_episodes=150, test_episodes=20):
    q_table = train_ai_controller(train_episodes)
    return evaluate_ai_controller(q_table, test_episodes)


def create_traffic_animation(q_table, steps=600):
    env = IntersectionEnv(steps)
    state = env.reset()
    done = False

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_facecolor("#8fbf88")
    ax.axvspan(-0.8, 0.8, color="#414b59")
    ax.axhspan(-0.8, 0.8, color="#414b59")

    for y_start, y_end in ((-3.5, -0.8), (0.8, 3.5)):
        ax.plot([0, 0], [y_start, y_end], color="white", linestyle="--", linewidth=1)
    for x_start, x_end in ((-3.5, -0.8), (0.8, 3.5)):
        ax.plot([x_start, x_end], [0, 0], color="white", linestyle="--", linewidth=1)

    ax.plot([-0.8, 0.8], [-0.8, -0.8], color="white", linewidth=2)
    ax.plot([-0.8, -0.8], [-0.8, 0.8], color="white", linewidth=2)

    ax.text(-3.2, 2.45, "NORTH-SOUTH", color="#1f2937", weight="bold")
    ns_light = Circle((-3.1, 2.0), 0.13, color="#22c55e")
    ns_status = ax.text(-2.85, 1.95, "GREEN", color="#166534", weight="bold")
    ax.text(1.05, 2.45, "EAST-WEST", color="#1f2937", weight="bold")
    ew_light = Circle((1.15, 2.0), 0.13, color="#ef4444")
    ew_status = ax.text(1.4, 1.95, "RED", color="#991b1b", weight="bold")
    ax.add_patch(ns_light)
    ax.add_patch(ew_light)

    ns_cars = []
    ew_cars = []
    for i in range(10):
        ns_car = Rectangle(
            (-0.12, -1.15 - i * 0.23),
            0.24,
            0.34,
            facecolor="#38bdf8",
            edgecolor="white",
            linewidth=0.7,
        )
        ew_car = Rectangle(
            (-1.15 - i * 0.23, -0.12),
            0.34,
            0.24,
            facecolor="#fbbf24",
            edgecolor="white",
            linewidth=0.7,
        )
        ax.add_patch(ns_car)
        ax.add_patch(ew_car)
        ns_cars.append(ns_car)
        ew_cars.append(ew_car)

    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(-3.5, 3.5)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.suptitle("Q-Learning Traffic Signal Simulation", fontsize=15, weight="bold")
    progress = ax.set_title("")
    fig.text(
        0.5,
        0.025,
        "Each colored vehicle represents one waiting car; counts are exact.",
        ha="center",
        fontsize=9,
    )

    def update_display():
        ns_is_green = env.green_dir == 0
        ns_light.set_facecolor("#22c55e" if ns_is_green else "#ef4444")
        ew_light.set_facecolor("#ef4444" if ns_is_green else "#22c55e")
        ns_status.set_text("GREEN" if ns_is_green else "RED")
        ns_status.set_color("#166534" if ns_is_green else "#991b1b")
        ew_status.set_text("RED" if ns_is_green else "GREEN")
        ew_status.set_color("#991b1b" if ns_is_green else "#166534")

        for i, car in enumerate(ns_cars):
            car.set_visible(i < env.ns_queue)
        for i, car in enumerate(ew_cars):
            car.set_visible(i < env.ew_queue)

        progress.set_text(
            f"Time: {env.step_count} / {steps} seconds    "
            f"N-S queue: {env.ns_queue}    E-W queue: {env.ew_queue}    "
            f"Total delay: {env.total_wait_time} car-seconds"
        )

    artists = [ns_light, ew_light, ns_status, ew_status, progress, *ns_cars, *ew_cars]

    def initialize():
        nonlocal state, done
        state = env.reset()
        done = False
        update_display()
        return artists

    def update(_):
        nonlocal state, done
        if not done:
            action = int(np.argmax(q_table.get(state, [0.0, 0.0])))
            state, _, done = env.step(action)
        update_display()
        return artists

    animation = FuncAnimation(
        fig,
        update,
        init_func=initialize,
        frames=(steps + 4) // 5,
        interval=200,
        repeat=False,
        blit=False,
    )
    return fig, animation


def main():
    fixed_delay = run_fixed_baseline()
    q_table = train_ai_controller()
    ai_delay = evaluate_ai_controller(q_table)

    print(f"Fixed-Time Baseline Avg Wait Time: {fixed_delay:.2f} car-seconds")
    print(f"Q-Learning AI Controller Avg Wait Time: {ai_delay:.2f} car-seconds")

    random.seed(0)
    traffic_figure, traffic_animation = create_traffic_animation(q_table)
    animation_path = Path(__file__).with_name("traffic_simulation.gif")
    traffic_animation.save(animation_path, writer="pillow", fps=5)
    print(f"Animated simulation saved to: {animation_path}")

    labels = ["Fixed-Time Baseline", "Q-Learning AI"]
    delays = [fixed_delay, ai_delay]

    plt.figure(figsize=(6, 4))
    plt.bar(labels, delays, color=["gray", "green"])
    plt.ylabel("Average Cumulative Delay (car-seconds)")
    plt.title("Traffic Control Comparison")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
