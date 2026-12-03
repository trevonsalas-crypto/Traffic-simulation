const SIMULATION_SECONDS = 600;
const SECONDS_PER_DECISION = 5;
const TRAINING_EPISODES = 150;

function createRandom(seed) {
  let state = seed >>> 0;
  return () => {
    state += 0x6d2b79f5;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function getStateKey(simulation) {
  const nsLevel = Math.min(3, Math.floor(simulation.nsQueue / 4));
  const ewLevel = Math.min(3, Math.floor(simulation.ewQueue / 4));
  return `${nsLevel},${ewLevel},${simulation.greenDir}`;
}

function createSimulation() {
  return {
    stepCount: 0,
    nsQueue: 0,
    ewQueue: 0,
    greenDir: 0,
    totalWaitTime: 0,
  };
}

function advanceSimulation(simulation, action, random) {
  const switchPenalty = action === 1 ? 2 : 0;
  if (action === 1) {
    simulation.greenDir = 1 - simulation.greenDir;
  }

  let reward = 0;
  let carsPassed = 0;
  for (let second = 0; second < SECONDS_PER_DECISION; second += 1) {
    simulation.stepCount += 1;
    if (random() < 0.45) simulation.nsQueue += 1;
    if (random() < 0.2) simulation.ewQueue += 1;

    if (second >= switchPenalty) {
      if (simulation.greenDir === 0 && simulation.nsQueue > 0) {
        simulation.nsQueue -= 1;
        carsPassed += 1;
      } else if (simulation.greenDir === 1 && simulation.ewQueue > 0) {
        simulation.ewQueue -= 1;
        carsPassed += 1;
      }
    }

    const waitingCars = simulation.nsQueue + simulation.ewQueue;
    simulation.totalWaitTime += waitingCars;
    reward -= waitingCars;
  }

  return { reward, carsPassed };
}

function trainController() {
  const qTable = new Map();
  const random = createRandom(20261203);
  const learningRate = 0.1;
  const discount = 0.9;
  const explorationRate = 0.2;
  const decisionsPerEpisode = SIMULATION_SECONDS / SECONDS_PER_DECISION;

  for (let episode = 0; episode < TRAINING_EPISODES; episode += 1) {
    const simulation = createSimulation();
    for (let decision = 0; decision < decisionsPerEpisode; decision += 1) {
      const stateKey = getStateKey(simulation);
      if (!qTable.has(stateKey)) qTable.set(stateKey, [0, 0]);

      const values = qTable.get(stateKey);
      const action = random() < explorationRate
        ? Math.floor(random() * 2)
        : Number(values[1] > values[0]);
      const { reward } = advanceSimulation(simulation, action, random);
      const nextStateKey = getStateKey(simulation);
      if (!qTable.has(nextStateKey)) qTable.set(nextStateKey, [0, 0]);

      const nextValues = qTable.get(nextStateKey);
      values[action] += learningRate * (
        reward + discount * Math.max(...nextValues) - values[action]
      );
    }
  }

  return qTable;
}

const elements = {
  clock: document.querySelector("#clock"),
  nsCount: document.querySelector("#ns-count"),
  ewCount: document.querySelector("#ew-count"),
  delay: document.querySelector("#delay"),
  nsLight: document.querySelector("#ns-light"),
  ewLight: document.querySelector("#ew-light"),
  nsSignal: document.querySelector("#ns-signal"),
  ewSignal: document.querySelector("#ew-signal"),
  nsCars: document.querySelector("#ns-cars"),
  ewCars: document.querySelector("#ew-cars"),
  play: document.querySelector("#play"),
  reset: document.querySelector("#reset"),
  speed: document.querySelector("#speed"),
};

function createCars(container, count, direction) {
  container.replaceChildren();
  const visibleCount = Math.min(count, 10);
  for (let index = 0; index < visibleCount; index += 1) {
    const car = document.createElement("span");
    car.className = `car car-${direction}`;
    container.append(car);
  }
}

const qTable = trainController();
let simulation;
let stateRandom;
let timer;
let isPlaying = false;

function render() {
  const minutes = Math.floor(simulation.stepCount / 60);
  const seconds = simulation.stepCount % 60;
  const nsIsGreen = simulation.greenDir === 0;

  elements.clock.textContent = `${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}`;
  elements.nsCount.textContent = simulation.nsQueue;
  elements.ewCount.textContent = simulation.ewQueue;
  elements.delay.textContent = simulation.totalWaitTime.toLocaleString();
  elements.nsSignal.textContent = nsIsGreen ? "GREEN" : "RED";
  elements.ewSignal.textContent = nsIsGreen ? "RED" : "GREEN";
  elements.nsLight.classList.toggle("green", nsIsGreen);
  elements.ewLight.classList.toggle("green", !nsIsGreen);
  createCars(elements.nsCars, simulation.nsQueue, "ns");
  createCars(elements.ewCars, simulation.ewQueue, "ew");
}

function showPassingCar() {
  const car = document.createElement("span");
  car.className = `passing-car passing-car-${simulation.greenDir === 0 ? "ns" : "ew"}`;
  document.querySelector(".intersection").append(car);
  car.addEventListener("animationend", () => car.remove(), { once: true });
}

function stopSimulation() {
  window.clearInterval(timer);
  timer = undefined;
  isPlaying = false;
  elements.play.textContent = simulation.stepCount >= SIMULATION_SECONDS
    ? "Finished"
    : "Resume";
  elements.play.disabled = simulation.stepCount >= SIMULATION_SECONDS;
}

function tick() {
  if (simulation.stepCount >= SIMULATION_SECONDS) {
    stopSimulation();
    return;
  }

  const values = qTable.get(getStateKey(simulation)) ?? [0, 0];
  const action = Number(values[1] > values[0]);
  const { carsPassed } = advanceSimulation(simulation, action, stateRandom);
  if (carsPassed > 0) showPassingCar();
  render();

  if (simulation.stepCount >= SIMULATION_SECONDS) {
    stopSimulation();
  }
}

function startSimulation() {
  if (isPlaying || simulation.stepCount >= SIMULATION_SECONDS) return;
  isPlaying = true;
  elements.play.textContent = "Pause";
  elements.play.disabled = false;
  timer = window.setInterval(
    tick,
    400 / Number(elements.speed.value)
  );
}

function resetSimulation() {
  window.clearInterval(timer);
  simulation = createSimulation();
  stateRandom = createRandom(7);
  elements.play.disabled = false;
  render();
  startSimulation();
}

elements.play.addEventListener("click", () => {
  if (isPlaying) {
    stopSimulation();
  } else {
    startSimulation();
  }
});
elements.reset.addEventListener("click", resetSimulation);
elements.speed.addEventListener("change", () => {
  if (isPlaying) {
    window.clearInterval(timer);
    timer = window.setInterval(tick, 400 / Number(elements.speed.value));
  }
});

resetSimulation();
