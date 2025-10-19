# DQN-Based Traffic Light Optimization Simulator

**Course:** 68-1-305121-2[001] Computer Programming 1
**Professor:** Jiraporn Pooksook  
**Author:** Tarathep Dechaphon 68362131  
**Date:** October 17, 2025

## 1. Project Overview

This project is a 2D traffic simulation environment designed to explore the use of Deep Reinforcement Learning (DRL) for optimizing traffic light control. The simulation features a grid of four intersections, each managed by an independent Deep Q-Network (DQN) agent. These agents learn in real-time to make intelligent decisions about traffic light phases, with the primary goal of minimizing vehicle waiting times and reducing overall congestion.

The simulation is built using Python, with **Pygame** for visualization and **PyTorch** for the implementation of the neural networks that power the DQN agents. The project demonstrates a practical application of AI in solving complex, dynamic problems like urban traffic management.

## 2. Key Features

* **Dynamic Traffic Simulation:** A continuous simulation of vehicles (cars and motorcycles) with physics-based movement, including acceleration and car-following logic.
* **Realistic Spawning:** Vehicle spawn rates follow a daily rush-hour schedule, creating dynamic traffic patterns that challenge the AI agents.
* **Multi-Agent Reinforcement Learning:** Each of the four intersections is controlled by its own independent DQN agent, representing a decentralized control system.
* **Real-Time Learning:** Agents learn and adapt their strategies "on-the-fly" by interacting with the simulation, storing experiences in a replay buffer, and periodically training their neural networks.
* **Modular and Extensible Codebase:** The project is structured into logical modules (configuration, simulation, agent, vehicle), making it easy to understand, maintain, and extend.
* **Interactive User Controls:** The simulation can be paused, stepped through frame-by-frame, and sped up or slowed down for analysis. AI training and debug visuals can also be toggled during runtime.

## 3. Technical Stack

* **Language:** Python 3
* **Libraries:**
    * `pygame`: For rendering the 2D graphics and handling user input.
    * `pytorch`: For building and training the deep neural networks for the DQN agents.
    * `numpy`: For efficient numerical operations, particularly in the AI and simulation logic.

## 4. Project Structure

The code is organized into five distinct files, each with a clear responsibility:

* `main.py`: The main entry point of the application. Initializes Pygame and runs the main simulation loop.
* `simulation.py`: Contains the `TrafficSim` class, which manages the overall simulation state, vehicle spawning, agent interactions, and rendering.
* `vehicle.py`: Defines the `Vehicle` class, including its movement logic, state, and behavior.
* `dqn_agent.py`: Implements the `DQNAgent`, the `QNetwork` (neural network), and the `ReplayBuffer`. This file contains all the core reinforcement learning logic.
* `config.py`: A centralized file for all global constants and hyperparameters, such as screen dimensions, traffic parameters, and DQN settings.

## 5. Setup and Installation

To run this project, a Python 3 environment with the required libraries is necessary. Using a virtual environment is highly recommended.

**Step 1: Create a Virtual Environment (Recommended)**
```bash
# Create a virtual environment named 'venv'
python -m venv venv

# Activate the environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
.\venv\Scripts\activate
```

**Step 2: Install Dependencies**
I create a file named `requirements.txt` in the project folder with the following content:
```
pygame
torch
numpy
```
Then, install the libraries using pip:
```bash
pip install -r requirements.txt
```

## 6. How to Run the Simulation

Once the dependencies are installed, run the `main.py` script from the project's root directory:

```bash
python main.py
```
A Pygame window will open, and the simulation will begin. Log messages showing the simulation's progress and the agent's learning metrics will be printed to the console every simulated minute.

## 7. Interactive Controls

The simulation can be controlled with the following keys:

| Key      | Action                                        |
|----------|-----------------------------------------------|
| `SPACE`  | Pause or resume the simulation.               |
| `N`      | When paused, advance the simulation by one step. |
| `T`      | Toggle the AI agent's training on or off.       |
| `D`      | Toggle the debug visuals (e.g., vehicle targets).|
| `+` / `=`  | Increase the simulation speed (time scale).     |
| `-` / `_`  | Decrease the simulation speed (time scale).     |
| `ESC`    | Quit the application.                         |

## 8. Core Concepts: The DQN Agent

The intelligence of the system lies in the DQN agents. Each agent learns a policy that maps the current traffic state to the best possible action (traffic light phase).

#### State Space
The agent observes the environment and represents it as a state vector with four components:
1.  **Normalized Queue Length (Group 0):** The number of vehicles approaching on the vertical roads, normalized to a value between 0 and 1.
2.  **Normalized Queue Length (Group 1):** The number of vehicles approaching on the horizontal roads, normalized to a value between 0 and 1.
3.  **Current Phase Owner:** A flag (`0.0` or `1.0`) indicating which group of roads currently has the green light.
4.  **Time of Day:** The current minute of the simulated day, normalized between 0 and 1, allowing the agent to learn time-dependent strategies (e.g., for rush hour).

#### Action Space
The agent can choose one of four discrete actions at the end of each fixed-duration phase:
* **Action 0:** `{'passing': 1, 'coming': 0}` (Horizontal Green, Vertical Red)
* **Action 1:** `{'passing': 0, 'coming': 1}` (Horizontal Red, Vertical Green)
* **Action 2:** `{'passing': 0, 'coming': 0}` (All Red)
* **Action 3:** `{'passing': 1, 'coming': 1}` (All Green)

#### Reward Function
The goal is to minimize waiting time. Therefore, the agent receives a reward at the end of each traffic light phase based on the vehicles it served. The reward is calculated as the **negative average waiting time** of all vehicles that passed through the intersection during that phase. This incentivizes the agent to choose actions that clear queues efficiently.

#### Learning Process
The agent uses an **experience replay buffer** to store past transitions (`state`, `action`, `reward`, `next_state`). During training, it samples random mini-batches from this buffer to break the correlation between consecutive experiences. It uses two neural networks: a **policy network** that selects actions and a **target network** that provides stable Q-value targets, a key technique for stabilizing the learning process in DQN.