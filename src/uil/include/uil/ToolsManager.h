#pragma once

#include <iml/keyInput.h>
#include <iml/mouseInput.h>
#include <uil/Tool.h>
#include <uil/MaterialsManager.h>

namespace uil
{
	class ToolsManager
	{
	public:
		ToolsManager(MaterialsManager* materialsManager);

		bool isDirty();
		void setDirty();
		void setClean();

		void setTool(uint32_t toolId);

		void handleInput(glm::vec2 cellPos);

		void initializeTool();

		ToolGPUData getToolStruct();

		Tool* currentTool;
		EmptyTool emptyTool;
		BrushTool brushTool;
		EraserTool eraserTool;
		InteractTool interactTool;

	private:
		bool dirty = false; // Can be changed to a layout version int64 if there are multiple consumers (like for rendering)
	};
}