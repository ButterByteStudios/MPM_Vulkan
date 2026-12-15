#include <uil/Tool.h>
#include <imgui.h>

#define _USE_MATH_DEFINES
#include <math.h>

namespace uil
{
    bool uil::EraserTool::active()
    {
        return strokeActive;
    }

    void uil::EraserTool::startStroke(glm::vec2 cellPos, float dx)
    {
        strokeActive = true;
    }

    void uil::EraserTool::endStroke(glm::vec2 cellPos, float dx)
    {
        strokeActive = false;
    }

    // Add two point handling
    bool uil::EraserTool::handleInput(glm::vec2 cellPos, float dx)
    {
        EraserToolData gpuData{};

        gpuData.cellPos = cellPos;
        gpuData.eraserRadius = eraserRadius;
        gpuData.eraserShape = eraserShape;

        this->gpuData = gpuData;

        return true;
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

        changed |= ImGui::InputFloat("Eraser size", &eraserRadius, 0.5f, 2.0f, "%.3f", 0);

        return changed;
    }
}