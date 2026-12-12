#pragma once

#include <glfw/glfw3.h>
#include <vector>
#include <map>

namespace iml
{
	struct MouseState
	{
		bool isDown = false;
		bool wasPressed = false;
		bool wasReleased = false;
	};

	class MouseInput
	{
	public:
		MouseInput(std::vector<int> buttonsToMonitor);
		~MouseInput();

		bool isButtonDown(int button);

		bool wasButtonPressed(int key);

		bool wasButtonReleased(int key);

		bool getIsEnabled() { return isEnabled; }
		void setIsEnabled(bool value) { isEnabled = value; }

	private:
		void setButtonState(int button, int action);

		std::map<int, MouseState> buttons;
		bool isEnabled;

	public:
		static void setupMouseInputs(GLFWwindow* window);
		static void clearFrameValues(); // Use for "waspressedthisframe"?

		static double scrollDX;
		static double scrollDY;
		static double posX;
		static double posY;
	private:
		static void buttonCallback(GLFWwindow* window, int button, int action, int mods);
		static void scrollCallback(GLFWwindow* window, double xoffset, double yoffset);
		static void moveCallback(GLFWwindow* window, double xpos, double ypos);

		static std::vector<MouseInput*> instances;
	};
}