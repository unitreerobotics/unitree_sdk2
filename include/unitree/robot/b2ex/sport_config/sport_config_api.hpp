#ifndef __UT_ROBOT_B2EX_SPORT_CONFIG_API_HPP__
#define __UT_ROBOT_B2EX_SPORT_CONFIG_API_HPP__

#include <unitree/common/json/jsonize.hpp>

namespace unitree
{
namespace robot
{
namespace b2ex
{
/*service name*/
const std::string ROBOT_SPORT_CONFIG_SERVICE_NAME = "sport_config";

/*api version*/
const std::string ROBOT_SPORT_CONFIG_API_VERSION = "1.0.0.0";

/*api id*/
const int32_t ROBOT_SPORT_CONFIG_API_ID_SET_PAYLOAD = 1001;
const int32_t ROBOT_SPORT_CONFIG_API_ID_GET_PAYLOAD = 1002;
}
}
}

#endif //__UT_ROBOT_B2EX_SPORT_CONFIG_API_HPP__
