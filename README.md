# Traffic Simulation

A small traffic-intersection simulation comparing a fixed-time signal with a
Q-learning signal controller. Each decision simulates five seconds of traffic;
the reported delay is accumulated from the number of cars waiting each second.

## Live website

The browser-based moving visualization is available at
[trevonsalas-crypto.github.io/Traffic-simulation](https://trevonsalas-crypto.github.io/Traffic-simulation/).

## Run

Install the dependencies and start the simulation:

```bash
python -m pip install -r requirements.txt
python traffic_simulation.py
```

The script prints the average cumulative delay across the test episodes,
creates `traffic_simulation.gif` with an animated view of the Q-learning
controller, and displays the animation and comparison chart when a graphical
Matplotlib backend is available. You can open the GIF from the project folder
to view the simulation in environments without an interactive display.
