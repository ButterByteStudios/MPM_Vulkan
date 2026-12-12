#include <uil/Tool.h>
#include <imgui.h>

#define _USE_MATH_DEFINES
#include <math.h>

namespace uil
{
    void uil::EmptyTool::enable()
    { }

    void uil::EmptyTool::disable()
    { }

    void uil::EmptyTool::handleInput(glm::vec2 cellPos)
    { }

    ToolGPUData uil::EmptyTool::getGPUData()
    {
        return std::monostate{};
    }

    bool uil::EmptyTool::render()
    {
        return false;
    }
}