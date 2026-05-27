# Unitree Go2 RL Deploy

[![IsaacSim](https://img.shields.io/badge/IsaacSim-4.5.0-silver.svg)](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-2.1.0-silver)](https://isaac-sim.github.io/IsaacLab)
[![License](https://img.shields.io/badge/license-Apache2.0-yellow.svg)](https://opensource.org/license/apache-2-0)

## Overview

This repository provides a **Sim2Sim** and **Sim2Real** deployment framework for reinforcement learning policies on the Unitree Go2 quadruped robot.


## Directory Structure

```
deploy/
├── include/                     # Header files
│   ├── FSM/                     # Finite State Machine
│   │   ├── BaseState.h
│   │   ├── CtrlFSM.h
│   │   ├── FSMState.h
│   │   ├── State_FixStand.h
│   │   ├── State_Passive.h
│   │   └── State_RLBase.h
│   ├── isaaclab/                # Isaac Lab runtime interfaces
│   │   ├── algorithms/
│   │   ├── assets/
│   │   ├── devices/
│   │   ├── envs/
│   │   └── manager/
│   ├── unitree/                 # Unitree SDK interfaces
│   │   └── dds_wrapper/
│   ├── LinearInterpolator.h
│   ├── param.h
│   └── unitree_articulation.h
├── robots/                      # Robot controllers
│   └── go2/
│       ├── CMakeLists.txt
│       ├── main.cpp
│       ├── config/
│       │   └── config.yaml
│       ├── include/
│       │   └── Types.h
│       └── src/
│           └── State_RLBase.cpp
└── thirdparty/                  # Third-party dependencies
    ├── onnxruntime-linux-aarch64-1.22.0/
    └── onnxruntime-linux-x64-1.22.0/
```

## Dependencies

### System Dependencies

```bash
sudo apt install -y libyaml-cpp-dev libboost-all-dev libeigen3-dev libspdlog-dev
```

### Unitree SDK2

```bash
git clone git@github.com:unitreerobotics/unitree_sdk2.git
cd unitree_sdk2
mkdir build && cd build
cmake .. -DBUILD_EXAMPLES=OFF
sudo make install
```

### ONNX Runtime

Included in the `thirdparty/` directory:
- `onnxruntime-linux-x64-1.22.0/` — x86_64 architecture (Sim2Sim)
- `onnxruntime-linux-aarch64-1.22.0/` — ARM64 architecture (real robot deployment)

## Build

### Compile the Go2 Controller

```bash
cd robots/go2
mkdir build && cd build
cmake ..
make
```

Build artifacts:
- `go2_ctrl` — executable
- `libgo2_controller_lib.a` — static library

## Usage

### Policy Export

```bash
cd /path/to/unitree_rl_lab
python scripts/rsl_rl/export.py \
    --task Unitree-Go2-Velocity \
    --checkpoint logs/rsl_rl/Unitree-Go2-Velocity/<run>/model_<iter>.pt \
    --output /path/to/deploy/exported_unitree/
```

### Sim2Sim (Mujoco)

#### 1. Install unitree_mujoco

Refer to the [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco?tab=readme-ov-file#installation) installation guide.

#### 2. Configure Mujoco Simulation

Edit `unitree_mujoco/simulate/config.yaml`:

```yaml
robot: go2
domain_id: 0
use_joystck: 1
```

#### 3. Launch Simulation

```bash
cd unitree_mujoco/simulate/build
./unitree_mujoco
```

#### 4. Launch Controller

```bash
cd robots/go2/build
./go2_ctrl
```

#### 5. Controls

- **[L2 + A]** or **Keyboard [1]**: Enter FixStand mode (robot stands up)
- **[Start]** or **Keyboard [2]**: Start RL policy control
- **[Select/Back]** or **Keyboard [3]**: Exit policy mode, hold FixStand
- **[L2 + B]**: Disable motors in any mode, enter Passive mode

### Sim2Real (Real Robot Deployment)

#### 1. Connect to the Robot

Ensure the robot is powered on and connected to the same network.

#### 2. Launch Controller

```bash
cd robots/go2/build
./go2_ctrl --network eth0  # eth0 is the network interface name
```

#### 3. Controls

Same as Sim2Sim.

**Note**: Make sure the on-board control program is shut down before deploying on the real robot.

## Configuration

### config.yaml

```yaml
FSM:
  Passive:
    mode: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # Motor mode
    kd: [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3]      # Damping coefficients
  FixStand:
    kp: [60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60]  # Stiffness coefficients
    kd: [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5]              # Damping coefficients
    ts: [0, 1, 2]                                           # Time sequence
    qs:                                                    # Joint angle sequence
      - []
      - [0.0, 1.36, -2.65, 0.0, 1.36, -2.65, 0.0, 1.36, -2.65, 0.0, 1.36, -2.65]
      - [0., 0.8, -1.5, 0., 0.8, -1.5, 0., 0.8, -1.5, 0., 0.8, -1.5]
  Velocity:
    policy_dir: /home/dedsecer/deploy  # Policy directory
    control_source: joystick           # Control source: joystick or keyboard
```

### deploy.yaml

Deployment parameter configuration, including:
- `joint_ids_map` — Joint ID mapping
- `step_dt` — Control period (0.02s = 50Hz)
- `stiffness` / `damping` — Joint stiffness and damping
- `default_joint_pos` — Default joint positions
- `commands` — Velocity command ranges
- `actions` — Action scaling and offset
- `observations` — Observation configuration (including history)

## Supported Policy Sources

### unitree_rl_lab

- **Unitree-Go2-Velocity** — Go2 velocity tracking policy
- **Unitree-G1-29dof-Velocity** — G1 velocity tracking policy
- **Unitree-H1-Velocity** — H1 velocity tracking policy

## Troubleshooting

### 1. Motor Occupied

```
The other process is using the lowcmd channel, please close it first.
```

**Solution**: Shut down other processes that are using the motors.

### 2. Connection Timeout

```
Waiting for connection to robot...
```

**Solution**:
- Check network connectivity
- Confirm the robot is powered on
- Verify the network interface name is correct

### 3. ONNX Runtime Error

**Solution**:
- Confirm the correct architecture version is used (x64 or aarch64)
- Check that the ONNX model file exists

### 4. Joint Mapping Error

**Solution**:
- Verify that `joint_ids_map` in `deploy.yaml` matches the robot hardware
- Refer to the Unitree SDK documentation for the correct joint ordering

## Acknowledgements

This repository is built upon the following open-source projects:

- [Isaac Lab](https://github.com/isaac-sim/IsaacLab) — Foundation for training and runtime code
- [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2) — Unitree robot communication SDK
- [ONNX Runtime](https://github.com/microsoft/onnxruntime) — Model inference engine
- [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) — Unitree official RL training framework

## License

This project is licensed under the [Apache 2.0 License](LICENSE).