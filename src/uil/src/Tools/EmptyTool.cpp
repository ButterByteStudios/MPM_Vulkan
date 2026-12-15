#include <uil/Tool.h>
#include <imgui.h>

#define _USE_MATH_DEFINES
#include <math.h>

namespace uil
{
    ToolGPUData uil::EmptyTool::getGPUData()
    {
        return std::monostate{};
    }

    bool uil::EmptyTool::render()
    {
        return false;
    }
}