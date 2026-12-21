#include <iostream>
#include <sstream>
#include <string>

#include <unitree/robot/b2ex/sport_config/sport_config_client.hpp>

namespace
{
void PrintUsage()
{
    std::cout << "Commands:\n"
              << "  get            Read active payload mass [kg]\n"
              << "  set <mass_kg>  Set payload mass in [0, 70] kg (<30: payload_0, >=30: payload_1)\n"
              << "  help           Show this help\n"
              << "  quit           Exit\n";
}

bool ParseDouble(const std::string &str, double &value)
{
    try
    {
        size_t used = 0;
        value = std::stod(str, &used);
        return used == str.size();
    }
    catch (const std::exception &)
    {
        return false;
    }
}
} // namespace

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::cout << "Usage: " << argv[0] << " networkInterface" << std::endl;
        return -1;
    }

    unitree::robot::ChannelFactory::Instance()->Init(0, argv[1]);

    unitree::robot::b2ex::SportConfigClient config_client;
    config_client.SetTimeout(35.0f);
    config_client.Init();

    std::cout << "B2-EX sport_config client ready." << std::endl;
    std::cout << "Note: switching across 30 kg in WALK makes the robot stop, lie down, switch, and stand up.\n"
              << "Keep the area clear and the remote at hand." << std::endl;
    PrintUsage();

    std::string line;
    while (std::getline(std::cin, line))
    {
        std::istringstream iss(line);
        std::string cmd;
        if (!(iss >> cmd))
        {
            continue;
        }

        if (cmd == "quit")
        {
            break;
        }
        if (cmd == "help")
        {
            PrintUsage();
            continue;
        }
        if (cmd == "get")
        {
            double mass = 0.0;
            const int32_t res = config_client.GetPayload(mass);
            if (res == 0)
            {
                const int profile = mass < 30.0 ? 0 : 1;
                std::cout << "Active payload: " << mass << " kg (payload_" << profile << ")" << std::endl;
            }
            else
            {
                std::cout << "GetPayload failed, code: " << res << std::endl;
            }
            continue;
        }
        if (cmd == "set")
        {
            std::string mass_str, extra;
            double mass = 0.0;
            if (!(iss >> mass_str) || (iss >> extra) || !ParseDouble(mass_str, mass))
            {
                std::cout << "Usage: set <mass_kg>" << std::endl;
                continue;
            }

            std::string error_message;
            const int32_t res = config_client.SetPayload(mass, error_message);
            if (res == 0)
            {
                const int profile = mass < 30.0 ? 0 : 1;
                std::cout << "SetPayload succeeded: " << mass << " kg (payload_" << profile << ")" << std::endl;
            }
            else
            {
                std::cout << "SetPayload failed, code: " << res;
                if (!error_message.empty())
                {
                    std::cout << ", message: " << error_message;
                }
                std::cout << "\nHint: on failure or timeout, run \"get\" to verify the active payload." << std::endl;
            }
            continue;
        }

        std::cout << "Unknown command: " << cmd << std::endl;
    }

    return 0;
}
