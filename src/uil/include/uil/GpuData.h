#pragma once

#include <variant>
#include <glm/glm.hpp>

namespace uil
{
	struct BrushToolData
	{
		glm::vec2 pos = glm::vec2(0.0);
		glm::vec2 previousPos = glm::vec2(0.0);
		float brushRadius = 0;
		uint32_t brushShape = 0;
		uint32_t particleCount = 0;
		uint32_t seed = 0;
		float mass = 0;
		uint32_t materialId = 0;
		float hardening = 0;
		float angle = 0;
		uint32_t brushType = 0;
		float brushArea = 0;
	};

	struct EraserToolData
	{
		glm::vec2 cellPos = glm::vec2(0.0);
		uint32_t eraserShape = 0;
		float eraserRadius = 0;
	};

	struct InteractToolData
	{
		glm::vec2 cellPos = glm::vec2(0.0);
		glm::vec2 previousPos = glm::vec2(0.0);
		float strength = 0;
		uint32_t forceMode = 0;
		uint32_t interactShape = 0;
		float interactRadius = 0;
	};

	using ToolGPUData = std::variant<std::monostate, BrushToolData, EraserToolData, InteractToolData>;
}