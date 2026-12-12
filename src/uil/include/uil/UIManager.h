#pragma once

#include <uil/MaterialsMenu.h>
#include <uil/ToolsMenu.h>
#include <uil/UIStyle.h>

namespace uil
{
	enum class MenuPage
	{
		Home,
		Tools,
		Materials
	};

	class UIManager
	{
	public:
		UIManager(MaterialsManager* materialsManager, ToolsManager* toolsManager);

		void render();

		void renderHome();

		void togglePage(MenuPage page);

		UIStyle& getStyle();

	private:
		UIStyle style;
		MenuPage currentPage = MenuPage::Home;
		bool expanded = false;
		float extraWidth = 0;

		MaterialsMenu materialsMenu;
		ToolsMenu toolsMenu;
	};
}