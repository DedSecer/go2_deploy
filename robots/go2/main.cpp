#include "FSM/CtrlFSM.h"
#include "FSM/State_Passive.h"
#include "FSM/State_FixStand.h"
#include "FSM/State_RLBase.h"

std::unique_ptr<LowCmd_t> FSMState::lowcmd = nullptr;
std::shared_ptr<LowState_t> FSMState::lowstate = nullptr;
std::shared_ptr<Keyboard> FSMState::keyboard = std::make_shared<Keyboard>();

void init_fsm_state()
{
    auto lowcmd_sub = std::make_shared<unitree::robot::go2::subscription::LowCmd>();
    usleep(0.2 * 1e6);
    if(!lowcmd_sub->isTimeout())
    {
        spdlog::critical("The other process is using the lowcmd channel, please close it first.");
        unitree::robot::go2::shutdown();
        // exit(0);
    }
    FSMState::lowcmd = std::make_unique<LowCmd_t>();
    FSMState::lowstate = std::make_shared<LowState_t>();
    spdlog::info("Waiting for connection to robot...");
    FSMState::lowstate->wait_for_connection();
    spdlog::info("Connected to robot.");
}

int main(int argc, char** argv)
{
    // Load parameters
    auto vm = param::helper(argc, argv);

    std::cout << " --- Unitree Robotics --- \n";
    std::cout << "     Go2 Controller \n";

    // Unitree DDS Config
    unitree::robot::ChannelFactory::Instance()->Init(0, vm["network"].as<std::string>());

    init_fsm_state();

    // Initialize FSM
    auto & joy = FSMState::lowstate->joystick;
    auto fsm = std::make_unique<CtrlFSM>(new State_Passive(FSMMode::Passive));
    fsm->states.back()->registered_checks.emplace_back(
        std::make_pair(
            [&]()->bool{
                bool joy_trigger = joy.LT.pressed && joy.A.on_pressed;
                bool key_trigger = FSMState::keyboard && FSMState::keyboard->key() == "1";
                return joy_trigger || key_trigger;
            }, // L2 + A or Keyboard '1'
            (int)FSMMode::FixStand
        )
    );
    fsm->add(new State_FixStand(FSMMode::FixStand));
    fsm->states.back()->registered_checks.emplace_back(
        std::make_pair(
            [&]()->bool{
                bool joy_trigger = joy.start.on_pressed;
                bool key_trigger = FSMState::keyboard && FSMState::keyboard->key() == "2";
                return joy_trigger || key_trigger;
            }, // Start or Keyboard '2'
            FSMMode::Velocity
        )
    );
    fsm->add(new State_RLBase(FSMMode::Velocity, "Velocity"));
    fsm->states.back()->registered_checks.emplace_back(
        std::make_pair(
            [&]()->bool{
                bool joy_trigger = joy.back.on_pressed;
                bool key_trigger = FSMState::keyboard && FSMState::keyboard->key() == "3";
                return joy_trigger || key_trigger;
            }, // Select/Back or Keyboard '3'
            (int)FSMMode::FixStand
        )
    );

    std::cout << "Press [L2 + A] or Keyboard [1] to enter FixStand mode.\n";
    std::cout << "And then press [Start] or Keyboard [2] to start controlling the robot.\n";
    std::cout << "Press [Select/Back] or Keyboard [3] to exit policy mode and hold FixStand.\n";
    std::cout << "Press [L2 + B] in any mode to disable motors and enter Passive mode.\n";
    std::cout << "Set FSM.Velocity.control_source to [keyboard] or [joystick] in config/config.yaml.\n";

    while (true)
    {
        sleep(1);
    }
    
    return 0;
}

