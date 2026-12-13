#include <uil/Tool.h>
#include <imgui.h>

#define _USE_MATH_DEFINES
#include <math.h>

namespace uil
{
    uil::InteractTool::InteractTool()
    {
    }

    void uil::InteractTool::enable()
    {
        enabled = true;
    }

    void uil::InteractTool::disable()
    {
        gpuData = std::monostate{};
    }

    void uil::InteractTool::handleInput(glm::vec2 cellPos)
    {
        if (enabled)
        {
            previousCellPos = cellPos;
            enabled = false;
        }

        InteractToolData gpuData{};

        gpuData.cellPos = cellPos;
        gpuData.previousPos = previousCellPos;
        gpuData.strength = strength;
        gpuData.forceMode = forceMode;
        gpuData.interactShape = interactShape;
        gpuData.interactRadius = interactRadius;

        this->gpuData = gpuData;
        previousCellPos = cellPos;
    }

    ToolGPUData uil::InteractTool::getGPUData()
    {
        return gpuData;
    }

    bool uil::InteractTool::render()
    {
        bool changed = false;
        uint32_t uiId = 0;

        ImGui::Spacing();

        ImGui::Text("Interact type");
        ImGui::SameLine();

        if (ImGui::BeginCombo("##Interact type", forceModes[forceMode]))
        {
            for (size_t i = 0; i < 4; i++)
            {
                bool isSelected = (forceMode == i);

                ImGui::PushID(uiId);
                uiId++;
                if (ImGui::Selectable(forceModes[i], isSelected))
                {
                    if (forceMode != i)
                    {
                        changed = true;
                        forceMode = i;
                    }
                }

                ImGui::PopID();

                if (isSelected)
                    ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }

        ImGui::Text("Interact shape");
        ImGui::SameLine();

        if (ImGui::BeginCombo("##Interact shape", interactShapes[interactShape]))
        {
            for (size_t i = 0; i < 2; i++)
            {
                bool isSelected = (interactShape == i);

                ImGui::PushID(uiId);
                uiId++;
                if (ImGui::Selectable(interactShapes[i], isSelected))
                {
                    if (interactShape != i)
                    {
                        interactShape = i;
                        changed = true;
                    }
                }

                ImGui::PopID();

                if (isSelected)
                    ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }

        changed |= ImGui::InputFloat("Strength", &strength, 100.0f, 1000.0f, "%.3f", 0);

        changed |= ImGui::InputFloat("Radius", &interactRadius, 0.5f, 0.1f, "%.3f", 0);

        return changed;
    }
}