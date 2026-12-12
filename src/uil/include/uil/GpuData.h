#pragma once

#include <variant>
#include <glm/glm.hpp>

namespace uil
{
	struct BrushToolData
	{
		glm::vec2 pos = glm::vec2(0.0);
		glm::vec2 previousPos = glm::vec2(0.0);
		float brushSize = 0;
		uint32_t brushShape = 0;
		uint32_t particleCount = 0;
		uint32_t seed = 0;
		float mass = 0;
		uint32_t materialId = 0;
		float hardening;
	};

	struct EraserToolData
	{
		glm::ivec2 blockCoords = glm::ivec2(0.0);
		uint32_t eraserShape = 0;
		float eraserSize;
	};

	using ToolGPUData = std::variant<std::monostate, BrushToolData, EraserToolData>;
}