#include <uil/Tool.h>
#include <imgui.h>
#include <iostream>

#define _USE_MATH_DEFINES
#include <math.h>

namespace uil
{    
    uil::BrushTool::BrushTool(MaterialsManager* materialsManager) : materialsManager(materialsManager)
    { }

    bool uil::BrushTool::active()
    {
        return strokeActive;
    }

    void uil::BrushTool::startStroke(glm::vec2 cellPos, float dx)
    {
        strokeStart = cellPos;
        strokeActive = true;
        firstSegment = true;
        particleFract = 0;

        smoothPos = cellPos;
    }

    void uil::BrushTool::endStroke(glm::vec2 cellPos, float dx)
    {
        strokeActive = false;
    }

    bool uil::BrushTool::handleInput(glm::vec2 cellPos, float dx)
    {
        glm::vec2 newPos = glm::vec2(
            smoothing * cellPos.x + (1.0f - smoothing) * smoothPos.x,
            smoothing * cellPos.y + (1.0f - smoothing) * smoothPos.y
        );

        BrushToolData gpuData{};
        glm::vec2 drag = newPos - smoothPos;
        glm::vec2 dir = glm::normalize(drag);
        gpuData.pos = newPos;
        gpuData.previousPos = smoothPos;
        gpuData.brushRadius = brushRadius;
        gpuData.brushShape = brushShape;
        gpuData.seed = seed;
        gpuData.materialId = materialId;
        gpuData.hardening = -hardening;

        float distance = glm::length(newPos - smoothPos);
        float diameter = 2.0f * brushRadius;

        if (brushMode == 0)
        {
            if (distance <= 0.5f)
                return false;
            // Change to paralellogram sampling instead of rectangle so curves are still uniform
            gpuData.brushType = static_cast<uint32_t>(BrushOperation::Strip);
            float area = diameter * distance;

            float particles = static_cast<float>(particleDensity) * area + particleFract;
            uint32_t particleCount = static_cast<uint32_t>(glm::round(particles));
            particleFract = particles - particleCount;

            gpuData.particleCount = particleCount;
            gpuData.mass = (area * dx * dx / static_cast<float>(particleCount)) * materialsManager->items[materialId].mat.params[0];
        }
        else if (brushMode == 1)
        {
            gpuData.brushType = static_cast<uint32_t>(BrushOperation::Stamp);
            float area = diameter * distance + shapeArea(brushShape, brushRadius);
            gpuData.brushArea = shapeArea(brushShape, brushRadius);
            
            float particles = static_cast<float>(particleDensity) * area + particleFract;
            uint32_t particleCount = static_cast<uint32_t>(glm::round(particles));
            particleFract = particles - particleCount;

            gpuData.particleCount = particleCount;
            gpuData.mass = area * dx * dx / static_cast<float>(particleCount) * materialsManager->items[materialId].mat.params[0];
            gpuData.angle = autoRotate ? glm::atan(dir.y, dir.x) : angle;

            if (autoRotate && distance <= 0.5f)
            {
                return false;
            }
        }
        else if (brushMode == 2)
        {
            if (!firstSegment)
            {
                strokeActive = false;
                return false;
            }

            gpuData.brushType = static_cast<uint32_t>(BrushOperation::Stamp);
            float area = shapeArea(brushShape, brushRadius);
            gpuData.brushArea = area;

            float particles = static_cast<float>(particleDensity) * area + particleFract;
            uint32_t particleCount = static_cast<uint32_t>(glm::round(particles));
            particleFract = particles - particleCount;

            gpuData.particleCount = particleCount;
            gpuData.mass = area * dx * dx / static_cast<float>(particleCount) * materialsManager->items[materialId].mat.params[0];
            gpuData.angle = angle;

            gpuData.pos = cellPos;
            gpuData.previousPos = cellPos;
        }

        this->gpuData = gpuData;
        smoothPos = newPos;

        seed++;

        if (firstSegment)
            firstSegment = false;

        return true;
    }

    ToolGPUData uil::BrushTool::getGPUData()
    {
        return gpuData;
    }

    float uil::BrushTool::shapeArea(uint32_t brushShape, float size)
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
        
        ImGui::Spacing();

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

        if (brushMode != 0)
        {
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
        }

        ImGui::Text("Brush mode");
        ImGui::SameLine();

        if (ImGui::BeginCombo("##Brush mode", brushModes[brushMode]))
        {
            for (size_t i = 0; i < 3; i++)
            {
                bool isSelected = (brushMode == i);

                ImGui::PushID(uiId);
                uiId++;
                if (ImGui::Selectable(brushModes[i], isSelected))
                {
                    if (brushMode != i)
                    {
                        brushMode = i;
                        changed = true;
                    }
                }

                ImGui::PopID();

                if (isSelected)
                    ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }

        changed |= ImGui::InputFloat("Brush size", &brushRadius, 0.5f, 2.0f, "%.2f", 0);
            
        if (ImGui::InputInt("PPC", &particleDensity, 1.0f, 2.0f, 0))
        {
            changed = true;
            if (particleDensity < 1)
                particleDensity = 1;
        }

        changed |= ImGui::InputFloat("Hardening", &hardening, 0.01f, 0.1f, "%.2f", 0);

        if (!autoRotate && brushMode != 0)
            changed |= ImGui::SliderFloat("Angle", &angle, 0.0f, 180.0f, "%.1f", 0);
        
        if (brushMode == 1)
            changed |= ImGui::Checkbox("Auto rotate", &autoRotate);

        if (brushMode != 2)
            ImGui::SliderFloat("Smoothing", &smoothing, 0.0f, 1.0f, "%.2f", 0);
        
        return changed;
    }
}