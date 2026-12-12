#include <iml/mouseInput.h>
#include <algorithm>

namespace iml
{
	std::vector<MouseInput*> MouseInput::instances;

	double MouseInput::posX;
	double MouseInput::posY;
	double MouseInput::scrollDX;
	double MouseInput::scrollDY;

	MouseInput::MouseInput(std::vector<int> buttonsToMonitor) : isEnabled(true)
	{
		for (int button : buttonsToMonitor)
		{
			buttons[button] = MouseState();
		}

		MouseInput::instances.push_back(this);
	}

	MouseInput::~MouseInput()
	{
		instances.erase(std::remove(instances.begin(), instances.end(), this), instances.end());
	}

	void MouseInput::setupMouseInputs(GLFWwindow* window)
	{
		glfwSetMouseButtonCallback(window, MouseInput::buttonCallback);
		glfwSetScrollCallback(window, MouseInput::scrollCallback);
		glfwSetCursorPosCallback(window, MouseInput::moveCallback);
	}

	void MouseInput::clearFrameValues()
	{
		for (MouseInput* instance : instances)
		{
			MouseInput& input = *instance;
			for (auto& [key, state] : input.buttons)
			{
				state.wasPressed = false;
				state.wasReleased = false;
			}
		}

		MouseInput::scrollDX = 0;
		MouseInput::scrollDY = 0;
	}

	bool MouseInput::isButtonDown(int button)
	{
		bool result = false;
		if (isEnabled)
		{
			std::map<int, MouseState>::iterator it = buttons.find(button);
			if (it == buttons.end())
				return false;

			result = it->second.isDown;
		}

		return result;
	}

	bool MouseInput::wasButtonPressed(int key)
	{
		bool result = false;
		if (isEnabled)
		{
			std::map<int, MouseState>::iterator it = buttons.find(key);
			if (it == buttons.end())
				return false;

			result = it->second.wasPressed;
		}

		return result;
	}

	bool MouseInput::wasButtonReleased(int key)
	{
		bool result = false;
		if (isEnabled)
		{
			std::map<int, MouseState>::iterator it = buttons.find(key);
			if (it == buttons.end())
				return false;

			result = it->second.wasReleased;
		}

		return result;
	}

	void MouseInput::setButtonState(int key, int action)
	{
		std::map<int, MouseState>::iterator it = buttons.find(key);
		if (it == buttons.end())
			return;

		MouseState& state = it->second;

		if (action == GLFW_RELEASE && state.isDown)
		{
			state.wasReleased = true;
			state.isDown = false;
		}
		if (action == GLFW_PRESS && !state.isDown)
		{
			state.wasPressed = true;
			state.isDown = true;
		}
	}

	void MouseInput::buttonCallback(GLFWwindow* window, int button, int action, int mods)
	{
		for (MouseInput* mouseInput : instances)
		{
			mouseInput->setButtonState(button, action);
		}
	}

	void MouseInput::scrollCallback(GLFWwindow* window, double xoffset, double yoffset)
	{
		MouseInput::scrollDX = xoffset;
		MouseInput::scrollDY = yoffset;
	}

	void MouseInput::moveCallback(GLFWwindow* window, double xpos, double ypos)
	{
		MouseInput::posX = xpos;
		MouseInput::posY = ypos;
	}
}