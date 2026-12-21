#ifndef __UT_ROBOT_B2EX_SPORT_CONFIG_CLIENT_HPP__
#define __UT_ROBOT_B2EX_SPORT_CONFIG_CLIENT_HPP__

#include <cmath>
#include <exception>
#include <string>

#include <unitree/robot/client/client.hpp>

#include "sport_config_api.hpp"
#include "sport_config_error.hpp"

namespace unitree
{
namespace robot
{
namespace b2ex
{
class JsonizePayloadMass : public common::Jsonize
{
public:
    JsonizePayloadMass() : mass(0.0)
    {}

    explicit JsonizePayloadMass(double m) : mass(m)
    {}

    ~JsonizePayloadMass()
    {}

    void fromJson(common::JsonMap& json)
    {
        common::FromJson(json["mass"], mass);
    }

    void toJson(common::JsonMap& json) const
    {
        common::ToJson(mass, json["mass"]);
    }

public:
    double mass;
};

/*
 * SportConfigClient for the B2-EX payload configuration service ("sport_config").
 *
 * Payload range is 0..70 kg (< 30 kg selects payload_0, >= 30 kg selects payload_1).
 * Cross-profile switching in WALK automatically stops, lies down, switches, and stands up before
 * replying, so the default timeout is set to 35 s (can be overridden with SetTimeout).
 */
class SportConfigClient : public Client
{
public:
    explicit SportConfigClient(bool enableLease = false)
        : Client(ROBOT_SPORT_CONFIG_SERVICE_NAME, enableLease)
    {
        SetTimeout(35.0f);
    }

    ~SportConfigClient()
    {}

    void Init()
    {
        SetApiVersion(ROBOT_SPORT_CONFIG_API_VERSION);

        UT_ROBOT_CLIENT_REG_API_NO_PROI(ROBOT_SPORT_CONFIG_API_ID_SET_PAYLOAD);
        UT_ROBOT_CLIENT_REG_API_NO_PROI(ROBOT_SPORT_CONFIG_API_ID_GET_PAYLOAD);
    }

    /*
     * @brief GetPayload: reads the currently active payload mass [kg].
     * @api: 1002
     */
    int32_t GetPayload(double& mass)
    {
        std::string data;
        const int32_t ret = Call(ROBOT_SPORT_CONFIG_API_ID_GET_PAYLOAD, "{}", data);
        if (ret != 0)
        {
            return ret;
        }

        try
        {
            JsonizePayloadMass json;
            common::FromJsonString(data, json);
            mass = json.mass;
            return 0;
        }
        catch (const std::exception&)
        {
            return UT_ROBOT_SPORT_CONFIG_ERR_SERVER_REJECTED;
        }
    }

    /*
     * @brief SetPayload: sets the payload mass [kg] (0..70) and returns any server error message.
     * Accepted in WALK, DAMPING or FALL mode. On timeout, call GetPayload() to check active mass.
     * @api: 1001
     */
    int32_t SetPayload(double mass, std::string& error_message)
    {
        error_message.clear();
        if (!std::isfinite(mass))
        {
            error_message = "mass must be a finite number";
            return UT_ROBOT_SPORT_CONFIG_ERR_SERVER_REJECTED;
        }

        JsonizePayloadMass request(mass);
        const std::string parameter = common::ToJsonString(request);
        std::string data;
        const int32_t ret = Call(ROBOT_SPORT_CONFIG_API_ID_SET_PAYLOAD, parameter, data);
        if (ret != 0 && !data.empty())
        {
            try
            {
                common::JsonMap json = common::AnyCast<common::JsonMap>(common::FromJsonString(data));
                auto it = json.find("message");
                if (it != json.end())
                {
                    common::FromJson(it->second, error_message);
                }
            }
            catch (const std::exception&)
            {
            }
        }
        return ret;
    }

    /*
     * @brief SetPayload: sets the payload mass [kg] (0..70).
     * @api: 1001
     */
    int32_t SetPayload(double mass)
    {
        std::string error_message;
        return SetPayload(mass, error_message);
    }
};
}
}
}

#endif //__UT_ROBOT_B2EX_SPORT_CONFIG_CLIENT_HPP__
