#include "FSM/State_RLBase.h"
#include "unitree_articulation.h"
#include "isaaclab/envs/mdp/observations.h"
#include "isaaclab/envs/mdp/actions/joint_actions.h"

State_RLBase::State_RLBase(int state_mode, std::string state_string)
: FSMState(state_mode, state_string) 
{
    spdlog::info("Initializing State_{}...", state_string);
    auto cfg = param::config["FSM"][state_string];
    auto policy_dir = parser_policy_dir(cfg["policy_dir"].as<std::string>());

    env = std::make_unique<isaaclab::ManagerBasedRLEnv>(
        YAML::LoadFile(policy_dir / "params" / "deploy.yaml"),
        std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(FSMState::lowstate)
    );

    auto policy_model_path = policy_dir / "exported" / "policy.onnx";
    auto tcn_probe_cfg = cfg["tcn_leg_probe"];
    const bool tcn_probe_enabled = tcn_probe_cfg.IsDefined() && tcn_probe_cfg["enabled"].as<bool>(false);

    if (tcn_probe_enabled)
    {
        auto resolve_path = [&](const std::string& raw_path) -> std::filesystem::path {
            std::filesystem::path path(raw_path);
            if (path.is_absolute()) {
                return path;
            }
            auto policy_relative_path = policy_dir / path;
            if (std::filesystem::exists(policy_relative_path)) {
                return policy_relative_path;
            }
            return param::proj_dir / path;
        };

        isaaclab::TcnLegProbeConfig probe_cfg;
        probe_cfg.model_path = resolve_path(tcn_probe_cfg["model_path"].as<std::string>()).string();
        probe_cfg.history_length = tcn_probe_cfg["history_length"].as<int>(30);
        probe_cfg.raw_obs_dim = tcn_probe_cfg["raw_obs_dim"].as<int>(-1);
        probe_cfg.input_from_policy_obs_without_last_dim =
            tcn_probe_cfg["input_from_policy_obs_without_last_dim"].as<bool>(true);
        if (tcn_probe_cfg["expected_leg_lengths"].IsDefined()) {
            probe_cfg.expected_leg_lengths = tcn_probe_cfg["expected_leg_lengths"].as<std::vector<float>>();
        }
        if (tcn_probe_cfg["expected_target_height"].IsDefined()) {
            probe_cfg.expected_target_height = tcn_probe_cfg["expected_target_height"].as<float>();
        }
        probe_cfg.log_interval_steps = tcn_probe_cfg["log_interval_steps"].as<int>(50);
        if (tcn_probe_cfg["csv_path"].IsDefined()) {
            probe_cfg.csv_path = resolve_path(tcn_probe_cfg["csv_path"].as<std::string>()).string();
        }
        auto clamp_cfg = tcn_probe_cfg["clamp"];
        if (clamp_cfg.IsDefined()) {
            probe_cfg.leg_min = clamp_cfg["leg_min"].as<float>(probe_cfg.leg_min);
            probe_cfg.leg_max = clamp_cfg["leg_max"].as<float>(probe_cfg.leg_max);
            probe_cfg.height_min = clamp_cfg["height_min"].as<float>(probe_cfg.height_min);
            probe_cfg.height_max = clamp_cfg["height_max"].as<float>(probe_cfg.height_max);
        }

        spdlog::info("TCN leg probe enabled: {}", probe_cfg.model_path);
        env->alg = std::make_unique<isaaclab::TcnLegProbePolicyRunner>(
            policy_model_path.string(), probe_cfg
        );
    }
    else
    {
        env->alg = std::make_unique<isaaclab::OrtRunner>(policy_model_path.string());
    }

    this->registered_checks.emplace_back(
        std::make_pair(
            [&]()->bool{ return isaaclab::mdp::bad_orientation(env.get(), 1.0); },
            (int)FSMMode::Passive
        )
    );
}

void State_RLBase::run()
{
    auto action = env->action_manager->processed_actions();
    for(int i(0); i < env->robot->data.joint_ids_map.size(); i++) {
        lowcmd->msg_.motor_cmd()[env->robot->data.joint_ids_map[i]].q() = action[i];
    }
}