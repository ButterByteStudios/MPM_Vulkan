#pragma once

#include <uil/ToolsManager.h>
#include <uil/UIStyle.h>
#include <imgui.h>

namespace uil
{
	class ToolsMenu
	{
	public:
		ToolsMenu(ToolsManager* manager);
	
		void render(UIStyle& style, ImVec2 position);
	
	private:
		ToolsManager* manager;
		uint32_t selectedTool = 0;

		static constexpr const char* toolTypes[] = { "None", "Brush", "Eraser", "Interact"};
	};
}