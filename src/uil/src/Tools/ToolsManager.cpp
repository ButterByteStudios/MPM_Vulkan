#include <uil/ToolsManager.h>

namespace uil
{
	uil::ToolsManager::ToolsManager(MaterialsManager* materialsManager) : emptyTool(EmptyTool()), brushTool(BrushTool(materialsManager)), eraserTool(EraserTool())
	{ 
		currentTool = &emptyTool;
	}

	bool uil::ToolsManager::isDirty()
	{
		return dirty;
	}

	void uil::ToolsManager::setDirty()
	{
		dirty = true;
	}

	void uil::ToolsManager::setClean()
	{
		dirty = false;
	}

	void uil::ToolsManager::initializeTool()
	{
		currentTool->disable();
		currentTool->enable();
	}

	void uil::ToolsManager::setTool(uint32_t toolId)
	{
		setDirty();

		currentTool->disable();

		switch (toolId)
		{
		case 0:
			currentTool = &emptyTool;
			setClean();
			break;
		case 1:
			currentTool = &brushTool;
			break;
		case 2:
			currentTool = &eraserTool;
			break;
		case 3:
			currentTool = &interactTool;
			break;
		}

		currentTool->enable();
	}

	ToolGPUData uil::ToolsManager::getToolStruct()
	{
		return currentTool->getGPUData();
	}

	void uil::ToolsManager::handleInput(glm::vec2 cellPos)
	{
		if (currentTool != &emptyTool)
		{
			currentTool->handleInput(cellPos);
			setDirty();
		}
	}
}