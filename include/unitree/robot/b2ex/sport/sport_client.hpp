#ifndef __UT_ROBOT_B2EX_SPORT_CLIENT_HPP__
#define __UT_ROBOT_B2EX_SPORT_CLIENT_HPP__

#include <exception>
#include <string>

#include <unitree/robot/client/client.hpp>
#include <unitree/robot/go2/public/jsonize_type.hpp>

#include "sport_api.hpp"
#include "sport_error.hpp"

namespace unitree
{
namespace robot
{
namespace b2ex
{
/*
 * SportClient for the B2-EX AI sport service.
 *
 * Header-only client built on unitree::robot::Client. Function names and API IDs follow the B2
 * SportClient. Every function returns 0 on success, -1 when the service rejects the request in
 * the current state, or an SDK error code (for example 3104 on timeout).
 */
class SportClient : public Client
{
public:
    explicit SportClient(bool enableLease = false) : Client(ROBOT_SPORT_SERVICE_NAME, enableLease)
    {}

    ~SportClient()
    {}

    void Init()
    {
        SetApiVersion(ROBOT_SPORT_API_VERSION);

        UT_ROBOT_CLIENT_REG_API(ROBOT_SPORT_API_ID_DAMP, 1);
        UT_ROBOT_CLIENT_REG_API_NO_PROI(ROBOT_SPORT_API_ID_BALANCESTAND);
        UT_ROBOT_CLIENT_REG_API(ROBOT_SPORT_API_ID_STOPMOVE, 1);
        UT_ROBOT_CLIENT_REG_API_NO_PROI(ROBOT_SPORT_API_ID_STANDUP);
        UT_ROBOT_CLIENT_REG_API_NO_PROI(ROBOT_SPORT_API_ID_STANDDOWN);
        UT_ROBOT_CLIENT_REG_API_NO_PROI(ROBOT_SPORT_API_ID_RECOVERYSTAND);
        UT_ROBOT_CLIENT_REG_API_NO_PROI(ROBOT_SPORT_API_ID_MOVE);
        UT_ROBOT_CLIENT_REG_API_NO_PROI(ROBOT_SPORT_API_ID_BODYHEIGHT);
        UT_ROBOT_CLIENT_REG_API_NO_PROI(ROBOT_SPORT_API_ID_SPEEDLEVEL);
        UT_ROBOT_CLIENT_REG_API_NO_PROI(ROBOT_SPORT_API_ID_CONTINUOUSGAIT);
        UT_ROBOT_CLIENT_REG_API_NO_PROI(ROBOT_SPORT_API_ID_GETSPEEDLEVEL);
        UT_ROBOT_CLIENT_REG_API_NO_PROI(ROBOT_SPORT_API_ID_SWITCHMOVEMODE);
        UT_ROBOT_CLIENT_REG_API_NO_PROI(ROBOT_SPORT_API_ID_FREEWALK);
        UT_ROBOT_CLIENT_REG_API_NO_PROI(ROBOT_SPORT_API_ID_FASTWALK);
        UT_ROBOT_CLIENT_REG_API_NO_PROI(ROBOT_SPORT_API_ID_FREEEULER);
    }

    /*
     * @brief Damp: all joints enter damping. Accepted in every state.
     * @api: 1001
     */
    int32_t Damp()
    {
        return CallEmpty(ROBOT_SPORT_API_ID_DAMP);
    }

    /*
     * @brief BalanceStand: ends in the default WALK mode. From lying or damping the robot
     * stands up first; the call returns immediately.
     * @api: 1002
     */
    int32_t BalanceStand()
    {
        return CallEmpty(ROBOT_SPORT_API_ID_BALANCESTAND);
    }

    /*
     * @brief StopMove: clears the velocity set by Move and keeps the current mode.
     * @api: 1003
     */
    int32_t StopMove()
    {
        return CallEmpty(ROBOT_SPORT_API_ID_STOPMOVE);
    }

    /*
     * @brief StandUp: stands up from lying or damping into the joint-locked stand.
     * @api: 1004
     */
    int32_t StandUp()
    {
        return CallEmpty(ROBOT_SPORT_API_ID_STANDUP);
    }

    /*
     * @brief StandDown: lies down.
     * @api: 1005
     */
    int32_t StandDown()
    {
        return CallEmpty(ROBOT_SPORT_API_ID_STANDDOWN);
    }

    /*
     * @brief RecoveryStand: rights the robot if it has fallen, stands up and enters WALK.
     * @api: 1006
     */
    int32_t RecoveryStand()
    {
        return CallEmpty(ROBOT_SPORT_API_ID_RECOVERYSTAND);
    }

    /*
     * @brief Move: body-frame velocity [m/s, m/s, rad/s]. Valid in WALK, GAIT_WALK, RUN and CRAWL;
     * out-of-range values are clamped. The velocity is cleared 1 s after the last Move unless
     * SwitchMoveMode(true) is set, so call it periodically while moving.
     * @api: 1008
     */
    int32_t Move(float vx, float vy, float vyaw)
    {
        return CallVec3(ROBOT_SPORT_API_ID_MOVE, vx, vy, vyaw);
    }

    /*
     * @brief BodyHeight: enters CRAWL (if needed) and sets the body height offset [m] relative
     * to the default height. Leave with FreeWalk() or BalanceStand().
     * @api: 1013
     */
    int32_t BodyHeight(float height)
    {
        go2::JsonizeDataFloat json;
        json.data = height;
        return CallJson(ROBOT_SPORT_API_ID_BODYHEIGHT, common::ToJsonString(json));
    }

    /*
     * @brief SpeedLevel: -1 low speed, 1 high speed. Global setting for the joystick speed
     * range and stepping frequency; it does not change the Move limits.
     * @api: 1015
     */
    int32_t SpeedLevel(int level)
    {
        go2::JsonizeDataInt json;
        json.data = level;
        return CallJson(ROBOT_SPORT_API_ID_SPEEDLEVEL, common::ToJsonString(json));
    }

    /*
     * @brief GetSpeedLevel: reads the speed level, -1 low speed, 1 high speed.
     * @api: 1026
     */
    int32_t GetSpeedLevel(int& level)
    {
        std::string parameter, data;
        const int32_t ret = Call(ROBOT_SPORT_API_ID_GETSPEEDLEVEL, parameter, data);
        if (ret != 0)
        {
            return ret;
        }

        try
        {
            go2::JsonizeDataInt json;
            common::FromJsonString(data, json);
            level = json.data;
            return 0;
        }
        catch (const std::exception&)
        {
            return UT_ROBOT_SPORT_ERR_SERVER_REJECTED;
        }
    }

    /*
     * @brief ContinuousGait: true enters GAIT_WALK (keeps stepping at zero velocity),
     * false returns to WALK.
     * @api: 1019
     */
    int32_t ContinuousGait(bool flag)
    {
        return CallBool(ROBOT_SPORT_API_ID_CONTINUOUSGAIT, flag);
    }

    /*
     * @brief SwitchMoveMode: true keeps responding to the latest Move, false clears the
     * velocity 1 s after the last Move (default).
     * @api: 1038
     */
    int32_t SwitchMoveMode(bool flag)
    {
        return CallBool(ROBOT_SPORT_API_ID_SWITCHMOVEMODE, flag);
    }

    /*
     * @brief FreeWalk: enters the default WALK mode.
     * @api: 1045
     */
    int32_t FreeWalk()
    {
        return CallEmpty(ROBOT_SPORT_API_ID_FREEWALK);
    }

    /*
     * @brief FastWalk: true enters RUN, false returns to WALK.
     * @api: 1050
     */
    int32_t FastWalk(bool flag)
    {
        return CallBool(ROBOT_SPORT_API_ID_FASTWALK, flag);
    }

    /*
     * @brief Euler: enters POSE (if needed) and sets roll/pitch/yaw [rad].
     * Leave with FreeWalk() or BalanceStand().
     * @api: 1051
     */
    int32_t Euler(float roll, float pitch, float yaw)
    {
        return CallVec3(ROBOT_SPORT_API_ID_FREEEULER, roll, pitch, yaw);
    }

private:
    int32_t CallEmpty(int32_t apiId)
    {
        std::string parameter, data;
        return Call(apiId, parameter, data);
    }

    int32_t CallJson(int32_t apiId, const std::string& parameter)
    {
        std::string data;
        return Call(apiId, parameter, data);
    }

    int32_t CallBool(int32_t apiId, bool flag)
    {
        go2::JsonizeDataBool json;
        json.data = flag;
        return CallJson(apiId, common::ToJsonString(json));
    }

    int32_t CallVec3(int32_t apiId, float x, float y, float z)
    {
        go2::JsonizeVec3 json;
        json.x = x;
        json.y = y;
        json.z = z;
        return CallJson(apiId, common::ToJsonString(json));
    }
};
}
}
}

#endif //__UT_ROBOT_B2EX_SPORT_CLIENT_HPP__
