# Robot Manipulation with PyBullet Simulation

This repository contains a simulation where a **KUKA IIWA** robot arm picks up and places cubes on a table using the **PyBullet** physics engine. The robot arm interacts with a table and randomly placed cubes, simulating simple pick-and-place tasks.

## Prerequisites

### Python 3.x
Make sure you have Python 3.x installed on your system. You can check your Python version using the command:

```bash
python3 --version
````

### Required Libraries

* **PyBullet**: A physics engine for simulating rigid body dynamics and robot movements.
* **NumPy**: A library for numerical computing in Python.

The easiest way to install the required libraries is to use a `virtual environment` (optional but recommended).

### Setting Up the Environment

1. **Clone this repository** to your local machine:

```bash
git clone 
cd robot-manipulation
```

2. **Create and activate a virtual environment** (optional but recommended):

```bash
python3 -m venv venv
source venv/bin/activate   # For Linux/macOS
.\venv\Scripts\activate    # For Windows
```

3. **Install the required dependencies**:

```bash
pip install -r requirements.txt
```
## Running the Simulation

### Step-by-Step Instructions
1. **Ensure all the URDF files** (such as `plane.urdf`, `kuka_iiwa/model.urdf`, etc.) are in the appropriate directory. These are required by PyBullet to load the models into the simulation. You can use the default PyBullet data path by ensuring the `pybullet_data` package is available.

2. **Run the Python Script** to start the simulation:

```bash
python simulation.py
```

This script will:

* Initialize the PyBullet simulation environment.
* Load the table and robot arm.
* Randomly spawn 5 cubes on the table.
* Perform a pick-and-place task, where the robot arm picks up cubes and places them at specified locations.

> Make sure you have a GUI enabled for real-time interaction:
>
> ```python
> p.connect(p.GUI)
> ```

3. The simulation will continue running until all cubes are placed on the table. You will see visual feedback of the arm's movement and interaction with the environment.

### Stopping the Simulation
You can stop the simulation by closing the PyBullet GUI window or by interrupting the script (Ctrl+C in terminal).

## Contributing
Feel free to fork this repository and make contributions. If you find have any suggestions for improvements, please open an issue or a pull request.

## Acknowledgements

* **PyBullet**: A powerful physics engine for robot simulation.
* **KUKA IIWA**: A 6-DOF industrial robot that is used in this simulation for pick-and-place tasks.

---

> For more detailed documentation on **PyBullet**, visit [PyBullet Documentation](https://pybullet.org/)
