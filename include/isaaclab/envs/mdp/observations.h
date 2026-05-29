// Copyright (c) 2025, Unitree Robotics Co., Ltd.
// All rights reserved.

#pragma once

#include "isaaclab/envs/manager_based_rl_env.h"
#include "FSM/FSMState.h"
#include <map>
#include <deque>
#include <cmath>

namespace isaaclab
{
namespace mdp
{

REGISTER_OBSERVATION(base_ang_vel)
{
    auto & asset = env->robot;
    auto & data = asset->data.root_ang_vel_b;
    return std::vector<float>(data.data(), data.data() + data.size());
}

REGISTER_OBSERVATION(projected_gravity)
{
    auto & asset = env->robot;
    auto & data = asset->data.projected_gravity_b;
    return std::vector<float>(data.data(), data.data() + data.size());
}

REGISTER_OBSERVATION(joint_pos_rel)
{
    auto & asset = env->robot;
    std::vector<float> data;

    auto cfg = env->cfg["observations"]["joint_pos_rel"];
    if(cfg["params"]["asset_cfg"]["joint_ids"].IsDefined())
    {
        auto joint_ids = cfg["params"]["asset_cfg"]["joint_ids"].as<std::vector<int>>();
        data.resize(joint_ids.size());
        for(size_t i = 0; i < joint_ids.size(); ++i)
        {
            data[i] = asset->data.joint_pos[joint_ids[i]] - asset->data.default_joint_pos[joint_ids[i]];
        }
    }
    else
    {
        data.resize(asset->data.joint_pos.size());
        for(size_t i = 0; i < asset->data.joint_pos.size(); ++i)
        {
            data[i] = asset->data.joint_pos[i] - asset->data.default_joint_pos[i];
        }
    }

    return data;
}

REGISTER_OBSERVATION(joint_vel_rel)
{
    auto & asset = env->robot;
    auto & data = asset->data.joint_vel;
    return std::vector<float>(data.data(), data.data() + data.size());
}

REGISTER_OBSERVATION(last_action)
{
    auto data = env->action_manager->action();
    return std::vector<float>(data.data(), data.data() + data.size());
};

inline std::string velocity_command_source(ManagerBasedRLEnv* env)
{
    auto source = env->cfg["commands"]["base_velocity"]["control_source"];
    if (source.IsDefined()) return source.as<std::string>();

    auto state_source = param::config["FSM"]["Velocity"]["control_source"];
    if (state_source.IsDefined()) return state_source.as<std::string>();

    return "keyboard";
}

REGISTER_OBSERVATION(velocity_commands)
{
    std::vector<float> obs(3);
    auto cfg = env->cfg["commands"]["base_velocity"]["ranges"];
    auto source = velocity_command_source(env);

    if (source == "joystick")
    {
        auto & joystick = env->robot->data.joystick;
        obs[0] = std::clamp(joystick->ly(), cfg["lin_vel_x"][0].as<float>(), cfg["lin_vel_x"][1].as<float>());
        obs[1] = std::clamp(-joystick->lx(), cfg["lin_vel_y"][0].as<float>(), cfg["lin_vel_y"][1].as<float>());
        obs[2] = std::clamp(-joystick->rx(), cfg["ang_vel_z"][0].as<float>(), cfg["ang_vel_z"][1].as<float>());
    }
    else if (::FSMState::keyboard != nullptr)
    {
        std::string key = ::FSMState::keyboard->key();
        float lin_x_max = cfg["lin_vel_x"][1].as<float>();
        float lin_y_max = cfg["lin_vel_y"][1].as<float>();
        float ang_z_max = cfg["ang_vel_z"][1].as<float>();

        if (key == "w") obs[0] = lin_x_max;
        else if (key == "s") obs[0] = -lin_x_max;
        else if (key == "a") obs[1] = lin_y_max;
        else if (key == "d") obs[1] = -lin_y_max;
        else if (key == "q") obs[2] = ang_z_max;
        else if (key == "e") obs[2] = -ang_z_max;
    }

    return obs;
}

REGISTER_OBSERVATION(gait_phase)
{
    float period = env->cfg["observations"]["gait_phase"]["params"]["period"].as<float>();
    float delta_phase = env->step_dt * (1.0f / period);

    env->global_phase += delta_phase;
    env->global_phase = std::fmod(env->global_phase, 1.0f);

    std::vector<float> obs(2);
    obs[0] = std::sin(env->global_phase * 2 * M_PI);
    obs[1] = std::cos(env->global_phase * 2 * M_PI);
    return obs;
}


// --- Aliases for IsaacLab default obs term names (used by gen_loco_isaac_lab) ---
// These allow deploying models trained with IsaacLab's default ObservationsCfg,
// where the term names differ from unitree_rl_lab's conventions.
//
// NOTE: joint_pos must NOT delegate to joint_pos_rel, because joint_pos_rel
// accesses env->cfg["observations"]["joint_pos_rel"] which auto-vivifies a
// null entry in the YAML map (yaml-cpp behaviour). The observation_manager
// then iterates over this phantom entry and crashes.

REGISTER_OBSERVATION(joint_pos)
{
    auto & asset = env->robot;
    std::vector<float> data(asset->data.joint_pos.size());
    for(size_t i = 0; i < asset->data.joint_pos.size(); ++i)
    {
        data[i] = asset->data.joint_pos[i] - asset->data.default_joint_pos[i];
    }
    return data;
}

REGISTER_OBSERVATION(joint_vel)
{
    return joint_vel_rel(env);
}

REGISTER_OBSERVATION(actions)
{
    return last_action(env);
}

// --- Rolling-history observations (used by gen_loco_isaac_lab) ---
// Emulates GenLoco's HistoricSensorWrapper / obs_history.py:
//   - Maintains a per-env rolling buffer of the last N single-step observations.
//   - Returns the full concatenated history (newest-first), e.g. 12×15 = 180 dims.
//   - The YAML field `params.history_length` controls N (default 15).
//   - The top-level `history_length: 1` means the ObservationTermCfg itself
//     does NOT add any additional buffering.

namespace _history_detail {

// Per-env rolling buffer: maps env pointer → deque of observation vectors.
// Each deque stores the last `history_length` single-step observations,
// newest at the front.
inline std::map<ManagerBasedRLEnv*, std::deque<std::vector<float>>>& buffer(const std::string& name)
{
    static std::map<std::string, std::map<ManagerBasedRLEnv*, std::deque<std::vector<float>>>> buffers;
    return buffers[name];
}

inline std::vector<float> update_and_get(
    ManagerBasedRLEnv* env,
    const std::string& name,
    const std::vector<float>& current,
    int history_length)
{
    auto& buf = buffer(name)[env];

    // Push newest observation to front
    buf.push_front(current);
    // Trim to history_length
    while (static_cast<int>(buf.size()) > history_length) {
        buf.pop_back();
    }
    // Pad with zeros if not yet full (first few steps after init)
    while (static_cast<int>(buf.size()) < history_length) {
        buf.push_back(std::vector<float>(current.size(), 0.0f));
    }

    // Concatenate: newest first (matches Python: torch.cat([current, buf[:, :-dim]]))
    std::vector<float> result;
    result.reserve(current.size() * history_length);
    for (auto& obs : buf) {
        result.insert(result.end(), obs.begin(), obs.end());
    }
    return result;
}

} // namespace _history_detail

REGISTER_OBSERVATION(joint_pos_history)
{
    auto current = joint_pos(env);
    int hl = env->cfg["observations"]["joint_pos_history"]["params"]["history_length"].as<int>(15);
    return _history_detail::update_and_get(env, "joint_pos_history", current, hl);
}

REGISTER_OBSERVATION(base_ang_vel_history)
{
    auto current = base_ang_vel(env);
    int hl = env->cfg["observations"]["base_ang_vel_history"]["params"]["history_length"].as<int>(15);
    return _history_detail::update_and_get(env, "base_ang_vel_history", current, hl);
}

REGISTER_OBSERVATION(last_action_history)
{
    auto current = last_action(env);
    int hl = env->cfg["observations"]["last_action_history"]["params"]["history_length"].as<int>(15);
    return _history_detail::update_and_get(env, "last_action_history", current, hl);
}

REGISTER_OBSERVATION(target_height)
{
    auto cfg = param::config["FSM"]["Velocity"]["target_height"];

    if (cfg["normalized_height"].IsDefined())
    {
        return std::vector<float>{cfg["normalized_height"].as<float>()};
    }

    float height = cfg["height"].as<float>(0.30534f);
    float normalization_mean = cfg["normalization_mean"].as<float>(0.30f);
    float normalization_std = cfg["normalization_std"].as<float>(0.10f);
    if (std::abs(normalization_std) < 1e-6f)
    {
        normalization_mean = 0.30f;
        normalization_std = 0.10f;
    }

    return std::vector<float>{(height - normalization_mean) / normalization_std};
}

} // namespace mdp

} // namespace isaaclab
