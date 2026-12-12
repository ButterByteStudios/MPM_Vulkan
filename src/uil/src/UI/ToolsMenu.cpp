#include <uil/ToolsMenu.h>

namespace uil
{
	uil::ToolsMenu::ToolsMenu(ToolsManager* toolsManager) : manager(toolsManager)
	{ }

	void uil::ToolsMenu::render(UIStyle& style, ImVec2 position)
	{
        uint32_t uiId = 0;

        ImVec2 displaySize = ImGui::GetIO().DisplaySize;
        ImGui::SetNextWindowPos(position);

        ImGui::SetNextWindowSize(ImVec2(style.toolsWidth, displaySize.y));

        ImGui::Begin(
            "ToolsBar",
            nullptr,
            ImGuiWindowFlags_NoTitleBar |
            ImGuiWindowFlags_NoResize |
            ImGuiWindowFlags_NoMove |
            ImGuiWindowFlags_NoScrollbar |
            ImGuiWindowFlags_NoSavedSettings
        );

        ImGui::SetCursorPos(ImVec2(style.outerPadding, style.outerPadding));

        if (ImGui::BeginListBox("##00", ImVec2(style.toolsWidth - style.outerPadding * 2, displaySize.y - style.outerPadding * 2)))
        {
            if (ImGui::BeginCombo("##Tool type", toolTypes[selectedTool]))
            {
                for (size_t i = 0; i < 2; i++)
                {
                    bool isSelected = (selectedTool == i);

                    ImGui::PushID(uiId);
                    uiId++;
                    if (ImGui::Selectable(toolTypes[i], isSelected))
                    {
                        selectedTool = i;
                        manager->setTool(i);
                    }

                    ImGui::PopID();

                    if (isSelected)
                        ImGui::SetItemDefaultFocus();
                }
                ImGui::EndCombo();
            }

            if (selectedTool != 0 && manager->currentTool->render())
                manager->setDirty();

            ImGui::EndListBox();
        }

        ImGui::End();
	}
}