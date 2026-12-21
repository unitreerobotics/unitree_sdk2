#include <iostream>
#include <mutex>
#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/idl/go2/LowState_.hpp>
#include <unitree/idl/go2/LowCmd_.hpp>
#include <unitree/common/time/time_tool.hpp>
#include <unitree/common/thread/thread.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>

using namespace unitree::common;
using namespace unitree::robot;
using namespace unitree::robot::b2;

#define TOPIC_LOWCMD "rt/lowcmd"
#define TOPIC_LOWSTATE "rt/lowstate"

constexpr double PosStopF = (2.146E+9f);
constexpr double VelStopF = (16000.0f);

class Custom
{
public:
    explicit Custom() {}
    ~Custom() {}

    void Init();
    void Start();

private:
    void InitLowCmd();
    void LowStateMessageHandler(const void* messages);
    void LowCmdWrite();
    int queryMotionStatus();
    std::string queryServiceName(std::string form, std::string name);

private:
    float Kp = 1000.0f;
    float Kd = 10.0f;
    int motiontime = 0;
    float dt = 0.002f; // 500 Hz

    MotionSwitcherClient msc;

    std::mutex state_mutex;
    bool has_state = false;
    unitree_go::msg::dds_::LowCmd_ low_cmd{};      // default init
    unitree_go::msg::dds_::LowState_ low_state{};  // default init

    /*publisher*/
    ChannelPublisherPtr<unitree_go::msg::dds_::LowCmd_> lowcmd_publisher;
    /*subscriber*/
    ChannelSubscriberPtr<unitree_go::msg::dds_::LowState_> lowstate_subscriber;

    /*LowCmd write thread*/
    ThreadPtr lowCmdWriteThreadPtr;

    // B2-EX joint targets (flat ground, lying start, no payload; SDK joint order FR/FL/RR/RL):
    // 1. Symmetric pre-stand crouch (~0.15 m body height)
    float _targetPos_1[12] = {0.0f, 1.35f, -2.70f,  0.0f, 1.35f, -2.70f,
                              0.0f, 1.35f, -2.70f,  0.0f, 1.35f, -2.70f};

    // 2. B2-EX stand pose (posture.json init_jpos, ~0.535 m body height)
    float _targetPos_2[12] = {0.0f, 0.70f, -1.40f,  0.0f, 0.70f, -1.40f,
                              0.0f, 0.70f, -1.40f,  0.0f, 0.70f, -1.40f};

    // 3. Symmetric crouch before folding legs out
    float _targetPos_3[12] = {0.0f, 1.35f, -2.70f,  0.0f, 1.35f, -2.70f,
                              0.0f, 1.35f, -2.70f,  0.0f, 1.35f, -2.70f};

    // 4. B2-EX lie-down pose (posture.json fall_jpos)
    float _targetPos_4[12] = {-0.31f, 1.225f, -2.82f,  0.31f, 1.225f, -2.82f,
                              -0.31f, 1.225f, -2.82f,  0.31f, 1.225f, -2.82f};

    float _startPos[12]{};
    // Step counts at 500 Hz (2 ms per step): 2.0 s, 3.0 s, 2.0 s, 3.0 s, 1.5 s, 1.0 s settle
    float _duration_1 = 1000.0f;
    float _duration_2 = 1500.0f;
    float _duration_3 = 1000.0f;
    float _duration_4 = 1500.0f;
    float _duration_5 = 750.0f;
    float _duration_6 = 500.0f;
    float _percent_1 = 0.0f;
    float _percent_2 = 0.0f;
    float _percent_3 = 0.0f;
    float _percent_4 = 0.0f;
    float _percent_5 = 0.0f;
    float _percent_6 = 0.0f;

    bool firstRun = true;
    bool done = false;
};

uint32_t crc32_core(uint32_t* ptr, uint32_t len)
{
    unsigned int xbit = 0;
    unsigned int data = 0;
    unsigned int CRC32 = 0xFFFFFFFF;
    const unsigned int dwPolynomial = 0x04c11db7;

    for (unsigned int i = 0; i < len; i++)
    {
        xbit = 1 << 31;
        data = ptr[i];
        for (unsigned int bits = 0; bits < 32; bits++)
        {
            if (CRC32 & 0x80000000)
            {
                CRC32 <<= 1;
                CRC32 ^= dwPolynomial;
            }
            else
            {
                CRC32 <<= 1;
            }

            if (data & xbit)
                CRC32 ^= dwPolynomial;
            xbit >>= 1;
        }
    }

    return CRC32;
}

void Custom::Init()
{
    InitLowCmd();

    /*create publisher*/
    lowcmd_publisher.reset(new ChannelPublisher<unitree_go::msg::dds_::LowCmd_>(TOPIC_LOWCMD));
    lowcmd_publisher->InitChannel();

    /*create subscriber*/
    lowstate_subscriber.reset(new ChannelSubscriber<unitree_go::msg::dds_::LowState_>(TOPIC_LOWSTATE));
    lowstate_subscriber->InitChannel(std::bind(&Custom::LowStateMessageHandler, this, std::placeholders::_1), 1);

    /*init MotionSwitcherClient*/
    msc.SetTimeout(10.0f);
    msc.Init();

    /*Shut down motion control-related service*/
    constexpr int kMaxReleaseAttempts = 5;
    for (int attempt = 0; attempt < kMaxReleaseAttempts; ++attempt)
    {
        const int status = queryMotionStatus();
        if (status == 0)
        {
            return;
        }
        if (status > 0)
        {
            std::cout << "Try to deactivate the motion control-related service." << std::endl;
            int32_t ret = msc.ReleaseMode();
            if (ret == 0)
            {
                std::cout << "ReleaseMode succeeded." << std::endl;
            }
            else
            {
                std::cout << "ReleaseMode failed. Error code: " << ret << std::endl;
            }
        }
        sleep(5);
    }

    if (queryMotionStatus() != 0)
    {
        std::cerr << "Failed to confirm motion control service is deactivated; aborting." << std::endl;
        exit(-1);
    }
}

void Custom::InitLowCmd()
{
    low_cmd.head()[0] = 0xFE;
    low_cmd.head()[1] = 0xEF;
    low_cmd.level_flag() = 0xFF;
    low_cmd.gpio() = 0;

    for (int i = 0; i < 20; i++)
    {
        low_cmd.motor_cmd()[i].mode() = (0x0A); // motor switch to servo (PMSM) mode
        low_cmd.motor_cmd()[i].q() = (PosStopF);
        low_cmd.motor_cmd()[i].kp() = (0);
        low_cmd.motor_cmd()[i].dq() = (VelStopF);
        low_cmd.motor_cmd()[i].kd() = (0);
        low_cmd.motor_cmd()[i].tau() = (0);
    }
}

// Returns 0 when deactivated, 1 when an active motion service is reported, or -1 on query failure.
int Custom::queryMotionStatus()
{
    std::string robotForm, motionName;
    int32_t ret = msc.CheckMode(robotForm, motionName);
    if (ret != 0)
    {
        std::cout << "CheckMode failed. Error code: " << ret << std::endl;
        return -1;
    }

    std::cout << "CheckMode succeeded." << std::endl;
    if (motionName.empty())
    {
        std::cout << "The motion control-related service is deactivated." << std::endl;
        return 0;
    }

    std::string serviceName = queryServiceName(robotForm, motionName);
    std::cout << "Service: " << serviceName << " is active." << std::endl;
    return 1;
}

std::string Custom::queryServiceName(std::string form, std::string name)
{
    if (form == "0")
    {
        if (name == "normal") return "sport_mode";
        if (name == "ai") return "ai_sport";
        if (name == "advanced") return "advanced_sport";
    }
    else
    {
        if (name == "ai-w") return "wheeled_sport(go2W)";
        if (name == "normal-w") return "wheeled_sport(b2W)";
    }
    return name;
}

void Custom::Start()
{
    /*loop publishing thread*/
    lowCmdWriteThreadPtr = CreateRecurrentThreadEx("writebasiccmd", UT_CPU_ID_NONE, 2000, &Custom::LowCmdWrite, this);
}

void Custom::LowStateMessageHandler(const void* message)
{
    std::lock_guard<std::mutex> lock(state_mutex);
    low_state = *(const unitree_go::msg::dds_::LowState_*)message;
    has_state = true;
}

void Custom::LowCmdWrite()
{
    unitree_go::msg::dds_::LowState_ state_copy{};
    {
        std::lock_guard<std::mutex> lock(state_mutex);
        if (!has_state)
        {
            return;
        }
        state_copy = low_state;
    }

    if (_percent_6 < 1.0f && (motiontime % 50 == 0))
    {
        std::cout << "Read sensor data example:" << std::endl;
        std::cout << "Joint 0 pos: " << state_copy.motor_state()[0].q() << std::endl;
        std::cout << "Imu accelerometer: x: " << state_copy.imu_state().accelerometer()[0]
                  << " y: " << state_copy.imu_state().accelerometer()[1]
                  << " z: " << state_copy.imu_state().accelerometer()[2] << std::endl;
        std::cout << "Foot force: " << state_copy.foot_force()[0] << std::endl;
        std::cout << std::endl;
    }

    motiontime++;
    if (motiontime < 500)
    {
        return;
    }

    if (firstRun)
    {
        for (int i = 0; i < 12; i++)
        {
            _startPos[i] = state_copy.motor_state()[i].q();
        }
        firstRun = false;
    }

    if (_percent_1 < 1.0f)
    {
        _percent_1 += 1.0f / _duration_1;
        _percent_1 = _percent_1 > 1.0f ? 1.0f : _percent_1;
        for (int j = 0; j < 12; j++)
        {
            low_cmd.motor_cmd()[j].q() = (1.0f - _percent_1) * _startPos[j] + _percent_1 * _targetPos_1[j];
            low_cmd.motor_cmd()[j].dq() = 0.0f;
            low_cmd.motor_cmd()[j].kp() = Kp;
            low_cmd.motor_cmd()[j].kd() = Kd;
            low_cmd.motor_cmd()[j].tau() = 0.0f;
        }
    }
    else if (_percent_2 < 1.0f)
    {
        _percent_2 += 1.0f / _duration_2;
        _percent_2 = _percent_2 > 1.0f ? 1.0f : _percent_2;
        for (int j = 0; j < 12; j++)
        {
            low_cmd.motor_cmd()[j].q() = (1.0f - _percent_2) * _targetPos_1[j] + _percent_2 * _targetPos_2[j];
            low_cmd.motor_cmd()[j].dq() = 0.0f;
            low_cmd.motor_cmd()[j].kp() = Kp;
            low_cmd.motor_cmd()[j].kd() = Kd;
            low_cmd.motor_cmd()[j].tau() = 0.0f;
        }
    }
    else if (_percent_3 < 1.0f)
    {
        _percent_3 += 1.0f / _duration_3;
        _percent_3 = _percent_3 > 1.0f ? 1.0f : _percent_3;
        for (int j = 0; j < 12; j++)
        {
            low_cmd.motor_cmd()[j].q() = _targetPos_2[j];
            low_cmd.motor_cmd()[j].dq() = 0.0f;
            low_cmd.motor_cmd()[j].kp() = Kp;
            low_cmd.motor_cmd()[j].kd() = Kd;
            low_cmd.motor_cmd()[j].tau() = 0.0f;
        }
    }
    else if (_percent_4 < 1.0f)
    {
        _percent_4 += 1.0f / _duration_4;
        _percent_4 = _percent_4 > 1.0f ? 1.0f : _percent_4;
        for (int j = 0; j < 12; j++)
        {
            low_cmd.motor_cmd()[j].q() = (1.0f - _percent_4) * _targetPos_2[j] + _percent_4 * _targetPos_3[j];
            low_cmd.motor_cmd()[j].dq() = 0.0f;
            low_cmd.motor_cmd()[j].kp() = Kp;
            low_cmd.motor_cmd()[j].kd() = Kd;
            low_cmd.motor_cmd()[j].tau() = 0.0f;
        }
    }
    else if (_percent_5 < 1.0f)
    {
        _percent_5 += 1.0f / _duration_5;
        _percent_5 = _percent_5 > 1.0f ? 1.0f : _percent_5;
        for (int j = 0; j < 12; j++)
        {
            low_cmd.motor_cmd()[j].q() = (1.0f - _percent_5) * _targetPos_3[j] + _percent_5 * _targetPos_4[j];
            low_cmd.motor_cmd()[j].dq() = 0.0f;
            low_cmd.motor_cmd()[j].kp() = Kp;
            low_cmd.motor_cmd()[j].kd() = Kd;
            low_cmd.motor_cmd()[j].tau() = 0.0f;
        }
    }
    else if (_percent_6 < 1.0f)
    {
        _percent_6 += 1.0f / _duration_6;
        _percent_6 = _percent_6 > 1.0f ? 1.0f : _percent_6;
        for (int j = 0; j < 12; j++)
        {
            low_cmd.motor_cmd()[j].q() = _targetPos_4[j];
            low_cmd.motor_cmd()[j].dq() = 0.0f;
            low_cmd.motor_cmd()[j].kp() = Kp;
            low_cmd.motor_cmd()[j].kd() = Kd;
            low_cmd.motor_cmd()[j].tau() = 0.0f;
        }
    }
    else
    {
        // Body is resting on the ground; enter damping instead of holding Kp=1000 indefinitely.
        for (int j = 0; j < 12; j++)
        {
            low_cmd.motor_cmd()[j].q() = state_copy.motor_state()[j].q();
            low_cmd.motor_cmd()[j].dq() = 0.0f;
            low_cmd.motor_cmd()[j].kp() = 0.0f;
            low_cmd.motor_cmd()[j].kd() = Kd;
            low_cmd.motor_cmd()[j].tau() = 0.0f;
        }
        if (!done)
        {
            std::cout << "The example is done! Entering damping mode." << std::endl;
            done = true;
        }
    }

    low_cmd.crc() = crc32_core((uint32_t *)&low_cmd, (sizeof(unitree_go::msg::dds_::LowCmd_) >> 2) - 1);
    lowcmd_publisher->Write(low_cmd);
}

int main(int argc, const char** argv)
{
    if (argc < 2)
    {
        std::cout << "Usage: " << argv[0] << " networkInterface" << std::endl;
        exit(-1);
    }

    std::cout << "WARNING: Make sure the robot is lying on flat ground with no payload." << std::endl
              << "Press Enter to continue..." << std::endl;
    std::cin.ignore();

    ChannelFactory::Instance()->Init(0, argv[1]);

    Custom custom;
    custom.Init();
    custom.Start();

    while (1)
    {
        sleep(10);
    }

    return 0;
}
