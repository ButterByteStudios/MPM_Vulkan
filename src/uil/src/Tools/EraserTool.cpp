#include <uil/Tool.h>
#include <imgui.h>

#define _USE_MATH_DEFINES
#include <math.h>

namespace uil
{
    uil::EraserTool::EraserTool()
    {
    }

    void uil::EraserTool::enable()
    {

    }

    void uil::EraserTool::disable()
    {
        gpuData = std::monostate{};
    }

    void uil::EraserTool::handleInput(glm::vec2 cellPos)
    {
        EraserToolData gpuData{};

        glm::vec2 blockPos = (cellPos - 2.0f) * 0.25f;

        glm::ivec2 bottomLeftBlock = glm::ivec2(blockPos - eraserSize);
        //glm::uvec2 topLeftBlock = glm::uvec2(glm::ceil(blockPos + eraserSize));

        gpuData.blockCoords = bottomLeftBlock;
        gpuData.eraserSize = eraserSize;
    }

    ToolGPUData uil::EraserTool::getGPUData()
    {
        return gpuData;
    }

    bool uil::EraserTool::render()
    {
        bool changed = false;
        uint32_t uiId = 0;

        ImGui::Spacing();

        ImGui::Text("Eraser shape");
        ImGui::SameLine();

        if (ImGui::BeginCombo("##Eraser shape", eraserShapes[eraserShape]))
        {
            for (size_t i = 0; i < 2; i++)
            {
                bool isSelected = (eraserShape == i);

                ImGui::PushID(uiId);
                uiId++;
                if (ImGui::Selectable(eraserShapes[i], isSelected))
                {
                    if (eraserShape != i)
                    {
                        eraserShape = i;
                        changed = true;
                    }
                }

                ImGui::PopID();

                if (isSelected)
                    ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }

        changed |= ImGui::InputFloat("Eraser size", &eraserSize, 0.5f, 2.0f, "%.3f", 0);

        return changed;
    }
}