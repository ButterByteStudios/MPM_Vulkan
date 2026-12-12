#include <uil/Tool.h>
#include <imgui.h>

#define _USE_MATH_DEFINES
#include <math.h>

namespace uil
{    
    uil::BrushTool::BrushTool(MaterialsManager* materialsManager) : materialsManager(materialsManager)
    { }

    void uil::BrushTool::enable()
    {
        enabled = true;
    }

    void uil::BrushTool::disable() 
    {
        gpuData = std::monostate{};
    }

    void uil::BrushTool::handleInput(glm::vec2 cellPos)
    {
        if (enabled)
        {
            previousCellPos = cellPos;
            enabled = false;
        }

        BrushToolData gpuData{};

        gpuData.pos = cellPos;
        gpuData.previousPos = previousCellPos;

        float distance = glm::length(cellPos - previousCellPos);
        float brushArea = shapeArea(brushSize);

        float diameter = 2.0f * brushSize;
        float rectangleArea = diameter * distance;
        float areaFactor = (rectangleArea) / brushArea; // Maybe add hold to draw which adds brusharea to rectangle area

        if (continuousDraw)
            areaFactor += 1;

        float realArea = rectangleArea + brushArea;
        uint32_t particleCount = static_cast<uint32_t>(static_cast<float>(particleDensity) * brushArea * areaFactor);

        gpuData.particleCount = particleCount;
        gpuData.seed = seed;
        gpuData.brushSize = brushSize;
        gpuData.brushShape = brushShape;
        gpuData.mass = realArea / static_cast<float>(particleCount) * materialsManager->items[materialId].mat.params[0];
        gpuData.materialId = materialId;
        gpuData.hardening = -hardening;

        this->gpuData = gpuData;
        previousCellPos = cellPos;

        seed++;
    }

    ToolGPUData uil::BrushTool::getGPUData()
    {
        return gpuData;
    }

    float uil::BrushTool::shapeArea(float size)
    {
        switch (brushShape)
        {
        case 0:
            return M_PI * size * size;
        case 1:
            return 4.0f * size * size;
        }
    }

    bool uil::BrushTool::render()
    {
        bool changed = false;
        uint32_t uiId = 0;
        
        ImGui::PushID(uiId);
        uiId++;
        if (ImGui::TreeNode("Brush###00"))
        {
            ImGui::Text("Material Type");
            ImGui::SameLine();

            if (ImGui::BeginCombo("##Material", materialsManager->items[materialId].name.c_str()))
            {
                for (size_t i = 0; i < materialsManager->items.size(); i++)
                {
                    bool isSelected = (materialId == i);

                    ImGui::PushID(uiId);
                    uiId++;
                    if (ImGui::Selectable(materialsManager->items[i].name.c_str(), isSelected))
                    {
                        if (materialId != i)
                        {
                            changed = true;
                            materialId = i;
                        }
                    }

                    ImGui::PopID();

                    if (isSelected)
                        ImGui::SetItemDefaultFocus();
                }
                ImGui::EndCombo();
            }

            ImGui::Text("Brush shape");
            ImGui::SameLine();

            if (ImGui::BeginCombo("##Brush shape", brushShapes[brushShape]))
            {
                for (size_t i = 0; i < 2; i++)
                {
                    bool isSelected = (brushShape == i);

                    ImGui::PushID(uiId);
                    uiId++;
                    if (ImGui::Selectable(brushShapes[i], isSelected))
                    {
                        if (brushShape != i)
                        {
                            brushShape = i;
                            changed = true;
                        }
                    }

                    ImGui::PopID();

                    if (isSelected)
                        ImGui::SetItemDefaultFocus();
                }
                ImGui::EndCombo();
            }

            changed |= ImGui::InputFloat("Brush size", &brushSize, 0.5f, 2.0f, "%.3f", 0);
                
            if (ImGui::InputInt("PPC", &particleDensity, 1.0f, 2.0f, 0))
            {
                changed = true;
                if (particleDensity < 1)
                    particleDensity = 1;
            }

            changed |= ImGui::InputFloat("Hardening", &hardening, 0.01f, 0.1f, "%.3f", 0);

            changed |= ImGui::Checkbox("Continuous draw", &continuousDraw);
            
            ImGui::TreePop();
        }
        ImGui::PopID();
        
        return changed;
    }
}