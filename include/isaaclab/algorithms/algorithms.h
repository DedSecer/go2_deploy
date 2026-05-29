// Copyright (c) 2025, Unitree Robotics Co., Ltd.
// All rights reserved.

#pragma once

#include "onnxruntime_cxx_api.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace isaaclab
{

class Algorithms
{
public:
    virtual std::vector<float> act(std::vector<float> obs) = 0;
    
    std::vector<float> get_action()
    {
        std::lock_guard<std::mutex> lock(act_mtx_);
        return action;
    }
    
    std::vector<float> action;
protected:
    std::mutex act_mtx_;
};

class OrtRunner : public Algorithms
{
public:
    OrtRunner(std::string model_path)
    {
        // Init Model
        env = Ort::Env(ORT_LOGGING_LEVEL_WARNING, "onnx_model");
        session_options.SetGraphOptimizationLevel(ORT_ENABLE_EXTENDED);

        session = std::make_unique<Ort::Session>(env, model_path.c_str(), session_options);

        Ort::TypeInfo input_type = session->GetInputTypeInfo(0);
        input_shape = input_type.GetTensorTypeAndShapeInfo().GetShape();
        Ort::TypeInfo output_type = session->GetOutputTypeInfo(0);
        output_shape = output_type.GetTensorTypeAndShapeInfo().GetShape();

        action.resize(output_shape[1]);
    }

    std::vector<float> act(std::vector<float> obs)
    {
        auto memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
        auto input_tensor = Ort::Value::CreateTensor<float>(memory_info, obs.data(), obs.size(), input_shape.data(), input_shape.size());
        auto output_tensor = session->Run(Ort::RunOptions{nullptr}, input_names.data(), &input_tensor, 1, output_names.data(), 1);
        auto floatarr = output_tensor.front().GetTensorMutableData<float>();

        std::lock_guard<std::mutex> lock(act_mtx_);
        std::memcpy(action.data(), floatarr, output_shape[1] * sizeof(float));
        return action;
    }

private:
    Ort::Env env;
    Ort::SessionOptions session_options;
    std::unique_ptr<Ort::Session> session;
    Ort::AllocatorWithDefaultOptions allocator;

    const std::vector<const char*> input_names = {"obs"};
    const std::vector<const char*> output_names = {"actions"};

    std::vector<int64_t> input_shape;
    std::vector<int64_t> output_shape;
};

struct TcnLegProbeConfig
{
    std::string model_path;
    int history_length = 30;
    int raw_obs_dim = -1;
    bool input_from_policy_obs_without_last_dim = true;
    std::vector<float> expected_leg_lengths;
    float expected_target_height = std::numeric_limits<float>::quiet_NaN();
    int log_interval_steps = 50;
    std::string csv_path;
    float leg_min = 0.0f;
    float leg_max = 10.0f;
    float height_min = 0.0f;
    float height_max = 10.0f;
};

class OrtTensorRunner
{
public:
    explicit OrtTensorRunner(const std::string& model_path)
    {
        env = Ort::Env(ORT_LOGGING_LEVEL_WARNING, "onnx_tensor_model");
        session_options.SetGraphOptimizationLevel(ORT_ENABLE_EXTENDED);
        session = std::make_unique<Ort::Session>(env, model_path.c_str(), session_options);

        auto input_name_alloc = session->GetInputNameAllocated(0, allocator);
        input_name = input_name_alloc.get();
        auto output_name_alloc = session->GetOutputNameAllocated(0, allocator);
        output_name = output_name_alloc.get();
    }

    std::vector<float> run(std::vector<float>& input, const std::vector<int64_t>& shape)
    {
        auto memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
        auto input_tensor = Ort::Value::CreateTensor<float>(
            memory_info, input.data(), input.size(), shape.data(), shape.size()
        );

        const char* input_name_ptr = input_name.c_str();
        const char* output_name_ptr = output_name.c_str();
        auto output_tensor = session->Run(
            Ort::RunOptions{nullptr}, &input_name_ptr, &input_tensor, 1, &output_name_ptr, 1
        );

        auto& first = output_tensor.front();
        auto output_info = first.GetTensorTypeAndShapeInfo();
        size_t output_count = output_info.GetElementCount();
        auto output_data = first.GetTensorMutableData<float>();
        return std::vector<float>(output_data, output_data + output_count);
    }

private:
    Ort::Env env;
    Ort::SessionOptions session_options;
    std::unique_ptr<Ort::Session> session;
    Ort::AllocatorWithDefaultOptions allocator;
    std::string input_name;
    std::string output_name;
};

class TcnLegProbePolicyRunner : public Algorithms
{
public:
    TcnLegProbePolicyRunner(std::string policy_model_path, TcnLegProbeConfig config)
        : policy_runner(std::move(policy_model_path)), cfg(std::move(config)), tcn_runner(cfg.model_path)
    {
        if (cfg.history_length <= 0) {
            throw std::runtime_error("TCN leg probe history_length must be positive.");
        }
        if (cfg.model_path.empty()) {
            throw std::runtime_error("TCN leg probe model_path is empty.");
        }
        if (!cfg.csv_path.empty()) {
            auto csv_file_path = std::filesystem::path(cfg.csv_path);
            auto parent = csv_file_path.parent_path();
            if (!parent.empty()) {
                std::filesystem::create_directories(parent);
            }
            csv.open(cfg.csv_path, std::ios::out | std::ios::trunc);
            csv << "step,fr,fl,rr,rl,mean_leg,target_height,leg_mae,target_height_error,warmup\n";
        }
        std::cout << "[TCNProbe] enabled model=" << cfg.model_path
                  << " history_length=" << cfg.history_length
                  << " raw_obs_dim=" << cfg.raw_obs_dim << std::endl;
    }

    std::vector<float> act(std::vector<float> obs) override
    {
        auto policy_action = policy_runner.act(obs);

        if (!probe_failed) {
            try {
                run_probe(obs);
            } catch (const std::exception& exc) {
                probe_failed = true;
                std::cerr << "[TCNProbe] disabled after runtime error: " << exc.what() << std::endl;
            }
        }

        std::lock_guard<std::mutex> lock(act_mtx_);
        action = policy_action;
        return action;
    }

private:
    void run_probe(const std::vector<float>& policy_obs)
    {
        const int available_dim = cfg.input_from_policy_obs_without_last_dim
            ? static_cast<int>(policy_obs.size()) - 1
            : static_cast<int>(policy_obs.size());

        if (available_dim <= 0) {
            throw std::runtime_error("Policy observation is too small for TCN leg probe.");
        }
        if (raw_obs_dim <= 0) {
            raw_obs_dim = cfg.raw_obs_dim > 0 ? cfg.raw_obs_dim : available_dim;
        }
        if (available_dim < raw_obs_dim) {
            std::ostringstream oss;
            oss << "TCN leg probe raw_obs_dim=" << raw_obs_dim
                << " exceeds available_dim=" << available_dim;
            throw std::runtime_error(oss.str());
        }

        std::vector<float> raw_obs(policy_obs.begin(), policy_obs.begin() + raw_obs_dim);
        history.push_front(std::move(raw_obs));
        while (static_cast<int>(history.size()) > cfg.history_length) {
            history.pop_back();
        }

        const bool warmup = static_cast<int>(history.size()) < cfg.history_length;
        std::vector<float> tcn_input;
        tcn_input.reserve(static_cast<size_t>(cfg.history_length) * raw_obs_dim);
        for (const auto& frame : history) {
            tcn_input.insert(tcn_input.end(), frame.begin(), frame.end());
        }
        while (static_cast<int>(tcn_input.size()) < cfg.history_length * raw_obs_dim) {
            tcn_input.push_back(0.0f);
        }

        std::vector<int64_t> input_shape = {1, cfg.history_length, raw_obs_dim};
        auto legs = tcn_runner.run(tcn_input, input_shape);
        if (legs.size() < 4) {
            std::ostringstream oss;
            oss << "TCN leg probe expected at least 4 outputs, got " << legs.size();
            throw std::runtime_error(oss.str());
        }

        std::vector<float> leg4(legs.begin(), legs.begin() + 4);
        for (auto& leg : leg4) {
            if (!std::isfinite(leg)) {
                throw std::runtime_error("TCN leg probe produced non-finite leg length.");
            }
            leg = std::clamp(leg, cfg.leg_min, cfg.leg_max);
        }

        float mean_leg = std::accumulate(leg4.begin(), leg4.end(), 0.0f) / 4.0f;
        float target_height = std::clamp(0.727f * mean_leg, cfg.height_min, cfg.height_max);
        float leg_mae = compute_leg_mae(leg4);
        float height_error = std::isfinite(cfg.expected_target_height)
            ? std::abs(target_height - cfg.expected_target_height)
            : std::numeric_limits<float>::quiet_NaN();

        if (cfg.log_interval_steps > 0 && step % cfg.log_interval_steps == 0) {
            std::cout << std::fixed << std::setprecision(4)
                      << "[TCNProbe] step=" << step
                      << " legs=[" << leg4[0] << ", " << leg4[1] << ", " << leg4[2] << ", " << leg4[3] << "]"
                      << " mean_leg=" << mean_leg
                      << " target_height=" << target_height
                      << " leg_mae=" << leg_mae
                      << " height_err=" << height_error
                      << " warmup=" << (warmup ? 1 : 0)
                      << std::endl;
        }

        if (csv.is_open()) {
            csv << step << ","
                << leg4[0] << "," << leg4[1] << "," << leg4[2] << "," << leg4[3] << ","
                << mean_leg << "," << target_height << "," << leg_mae << "," << height_error << ","
                << (warmup ? 1 : 0) << "\n";
        }

        ++step;
    }

    float compute_leg_mae(const std::vector<float>& legs) const
    {
        if (cfg.expected_leg_lengths.size() < 4) {
            return std::numeric_limits<float>::quiet_NaN();
        }
        float total = 0.0f;
        for (size_t i = 0; i < 4; ++i) {
            total += std::abs(legs[i] - cfg.expected_leg_lengths[i]);
        }
        return total / 4.0f;
    }

    OrtRunner policy_runner;
    TcnLegProbeConfig cfg;
    OrtTensorRunner tcn_runner;
    std::deque<std::vector<float>> history;
    std::ofstream csv;
    int raw_obs_dim = -1;
    long step = 0;
    bool probe_failed = false;
};

};