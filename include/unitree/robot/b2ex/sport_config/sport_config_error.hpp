#ifndef __UT_ROBOT_B2EX_SPORT_CONFIG_ERROR_HPP__
#define __UT_ROBOT_B2EX_SPORT_CONFIG_ERROR_HPP__

#include <unitree/common/decl.hpp>

namespace unitree
{
namespace robot
{
namespace b2ex
{
// Returned by the B2-EX sport_config service when a payload request is rejected or aborted
// (invalid mass, unsupported state, concurrent set in progress, or switch aborted).
UT_DECL_ERR(UT_ROBOT_SPORT_CONFIG_ERR_SERVER_REJECTED, -1, "request rejected by sport_config service.")
}
}
}

#endif //__UT_ROBOT_B2EX_SPORT_CONFIG_ERROR_HPP__
