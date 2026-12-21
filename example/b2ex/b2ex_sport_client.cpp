#include <iostream>
#include <string>
#include <vector>

#include <unitree/robot/b2ex/sport/sport_client.hpp>

struct TestOption
{
    std::string name;
    int id;
};

const std::vector<TestOption> option_list = {
    {"damp", 0},
    {"stand_up", 1},
    {"stand_down", 2},
    {"balance_stand", 3},
    {"recovery_stand", 4},
    {"free_walk", 5},
    {"move", 6},
    {"stop_move", 7},
    {"fast_walk_on", 8},
    {"fast_walk_off", 9},
    {"continuous_gait_on", 10},
    {"continuous_gait_off", 11},
    {"euler", 12},
    {"body_height", 13},
    {"speed_level_low", 14},
    {"speed_level_high", 15},
    {"get_speed_level", 16},
    {"switch_move_mode_on", 17},
    {"switch_move_mode_off", 18},
};

int ConvertToInt(const std::string &str)
{
    try
    {
        size_t used = 0;
        const int value = std::stoi(str, &used);
        return used == str.size() ? value : -1;
    }
    catch (const std::exception &)
    {
        return -1;
    }
}

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::cout << "Usage: " << argv[0] << " networkInterface" << std::endl;
        return -1;
    }
    unitree::robot::ChannelFactory::Instance()->Init(0, argv[1]);

    unitree::robot::b2ex::SportClient sport_client;
    sport_client.SetTimeout(10.0f);
    sport_client.Init();

    std::cout << "Input \"list\" to list all test options, an option name or its id to call it,"
                 " \"quit\" to exit." << std::endl;
    std::cout << "Every call acts on the real robot: keep the area clear and the remote at hand." << std::endl;

    std::string input;
    while (std::getline(std::cin, input))
    {
        if (input == "quit")
        {
            break;
        }
        if (input == "list")
        {
            for (const TestOption &option : option_list)
            {
                std::cout << option.name << ", id: " << option.id << std::endl;
            }
            continue;
        }

        const TestOption *selected = nullptr;
        for (const TestOption &option : option_list)
        {
            if (input == option.name || ConvertToInt(input) == option.id)
            {
                selected = &option;
                break;
            }
        }
        if (selected == nullptr)
        {
            std::cout << "Unknown option: " << input << std::endl;
            continue;
        }

        // One request per input line. Move is cleared by the service 1 s after the last call
        // (unless switch_move_mode_on was sent), so a single "move" only turns briefly.
        int32_t res = 0;
        int level = 0;
        switch (selected->id)
        {
        case 0: res = sport_client.Damp(); break;
        case 1: res = sport_client.StandUp(); break;
        case 2: res = sport_client.StandDown(); break;
        case 3: res = sport_client.BalanceStand(); break;
        case 4: res = sport_client.RecoveryStand(); break;
        case 5: res = sport_client.FreeWalk(); break;
        case 6: res = sport_client.Move(0.0f, 0.0f, 0.5f); break;
        case 7: res = sport_client.StopMove(); break;
        case 8: res = sport_client.FastWalk(true); break;
        case 9: res = sport_client.FastWalk(false); break;
        case 10: res = sport_client.ContinuousGait(true); break;
        case 11: res = sport_client.ContinuousGait(false); break;
        case 12: res = sport_client.Euler(0.0f, 0.2f, 0.0f); break;
        case 13: res = sport_client.BodyHeight(-0.1f); break;
        case 14: res = sport_client.SpeedLevel(-1); break;
        case 15: res = sport_client.SpeedLevel(1); break;
        case 16: res = sport_client.GetSpeedLevel(level); break;
        case 17: res = sport_client.SwitchMoveMode(true); break;
        case 18: res = sport_client.SwitchMoveMode(false); break;
        default: break;
        }

        if (res != 0)
        {
            std::cout << "Request error for: " << selected->name << ", code: " << res << std::endl;
        }
        else if (selected->id == 16)
        {
            std::cout << "Request succeeded: " << selected->name << ", speed level: " << level << std::endl;
        }
        else
        {
            std::cout << "Request succeeded: " << selected->name << std::endl;
        }
    }
    return 0;
}
