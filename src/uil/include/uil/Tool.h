#pragma once

#include <uil/GpuData.h>
#include <variant>
#include <glm/glm.hpp>
#include <uil/MaterialsManager.h>
#include <iml/keyInput.h>
#include <iml/mouseInput.h>

namespace uil
{
	class Tool
	{
	public:
		virtual ~Tool() = default;

		virtual void enable() = 0;
		virtual void disable() = 0;

		virtual void handleInput(glm::vec2 cellPos) = 0;

		virtual ToolGPUData getGPUData() = 0;

		virtual bool render() = 0;

		ToolGPUData gpuData{};
	};

	class EmptyTool : public Tool
	{
	public:
		void enable() override;
		void disable() override;

		void handleInput(glm::vec2 cellPos) override;

		ToolGPUData getGPUData() override;

		bool render() override;
	};

	class BrushTool : public Tool
	{
	public:
		BrushTool(MaterialsManager* materialsManager);

		void enable() override;
		void disable() override;

		void handleInput(glm::vec2 cellPos) override;

		ToolGPUData getGPUData() override;

		bool render() override;

		float shapeArea(float size);

	private:
		glm::vec2 previousCellPos = glm::vec2(0.0);
		float brushRadius = 4;
		uint32_t materialId = 0;
		int particleDensity = 4;
		uint32_t brushShape = 0;
		uint32_t seed = 0;
		float hardening = 0;
		MaterialsManager* materialsManager;
		bool enabled = false;
		bool continuousDraw = false;

		static constexpr const char* brushShapes[] = { "Disk", "Box" };
	};

	class EraserTool : public Tool
	{
	public:
		EraserTool();

		void enable() override;
		void disable() override;

		void handleInput(glm::vec2 cellPos) override;

		ToolGPUData getGPUData() override;

		bool render() override;

	private:
		float eraserRadius = 4;
		uint32_t eraserShape = 0;

		static constexpr const char* eraserShapes[] = { "Disk", "Box" };
	};

	class InteractTool : public Tool
	{
	public:
		InteractTool();

		void enable() override;
		void disable() override;

		void handleInput(glm::vec2 cellPos) override;

		ToolGPUData getGPUData() override;

		bool render() override;

	private:
		glm::vec2 previousCellPos = glm::vec2(0.0);
		float strength = 1;
		uint32_t forceMode = 0;
		uint32_t interactShape = 0;
		float interactRadius = 4;
		bool enabled = false;

		static constexpr const char* interactShapes[] = { "Disk", "Box" };
		static constexpr const char* forceModes[] = { "Force", "Drag", "Push", "Rotate" };
	};
}