#ifndef __UT_ROBOT_B2EX_SPORT_ERROR_HPP__
#define __UT_ROBOT_B2EX_SPORT_ERROR_HPP__

#include <unitree/common/decl.hpp>

namespace unitree
{
namespace robot
{
namespace b2ex
{
// Returned by the B2-EX AI sport service when a request is not accepted in the current state
// (wrong mode, robot not standing still, input blocked, invalid parameter).
UT_DECL_ERR(UT_ROBOT_SPORT_ERR_SERVER_REJECTED,     -1,     "request rejected in the current state.")

// Same codes as the B2 SDK, kept for source compatibility. The B2-EX service does not return them.
UT_DECL_ERR(UT_ROBOT_SPORT_ERR_CLIENT_POINT_PATH,   4101,   "point path error.")
UT_DECL_ERR(UT_ROBOT_SPORT_ERR_SERVER_OVERTIME,     4201,   "server overtime.")
UT_DECL_ERR(UT_ROBOT_SPORT_ERR_SERVER_NOT_INIT,     4205,   "server function not init.")
}
}
}

#endif //__UT_ROBOT_B2EX_SPORT_ERROR_HPP__
