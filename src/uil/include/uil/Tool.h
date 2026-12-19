#pragma once

#include <uil/GpuData.h>
#include <variant>
#include <glm/glm.hpp>
#include <uil/MaterialsManager.h>
#include <iml/keyInput.h>
#include <iml/mouseInput.h>

namespace uil
{
	enum class BrushOperation
	{
		Stamp = 0,
		Strip = 1,
	};

	class Tool
	{
	public:
		virtual ~Tool() = default;

		virtual void enable() {}
		virtual void disable() {}

		virtual void startStroke(glm::vec2 cellPos, float dx) {}
		virtual void endStroke(glm::vec2 cellPos, float dx) {}

		virtual bool handleInput(glm::vec2 cellPos, float dx) { return false; }

		virtual ToolGPUData getGPUData() = 0;

		virtual virtual bool active() { return false; }

		virtual bool render() = 0;

		ToolGPUData gpuData{};

	protected:
		bool strokeActive = false;
	};

	class EmptyTool : public Tool
	{
	public:
		ToolGPUData getGPUData() override;

		bool render() override;
	};

	class BrushTool : public Tool
	{
	public:
		BrushTool(MaterialsManager* materialsManager);

		void startStroke(glm::vec2 cellPos, float dx) override;
		void endStroke(glm::vec2 cellPos, float dx) override;

		bool active() override;

		bool handleInput(glm::vec2 cellPos, float dx) override;

		ToolGPUData getGPUData() override;

		bool render() override;

		float shapeArea(uint32_t brushShape, float size);

	private:
		glm::vec2 smoothPos = glm::vec2(0.0);
		float smoothing = 0.2f;

		float brushRadius = 4;
		uint32_t materialId = 0;
		int particleDensity = 4;
		uint32_t brushShape = 0;
		uint32_t seed = 0;
		float plasticOffset = 0;
		MaterialsManager* materialsManager;
		bool autoRotate = false;
		float angle = 0;
		float particleFract = 0;
		uint32_t brushMode = 0;

		glm::vec2 strokeStart = glm::vec2(0.0);
		bool firstSegment = true;

		static constexpr const char* brushShapes[] = { "Circle", "Square" };
		static constexpr const char* brushModes[] = { "Uniform", "Continuous", "Stamp"};
		
	};

	class EraserTool : public Tool
	{
	public:
		void startStroke(glm::vec2 cellPos, float dx) override;
		void endStroke(glm::vec2 cellPos, float dx) override;

		bool active() override;

		bool handleInput(glm::vec2 cellPos, float dx) override;

		ToolGPUData getGPUData() override;

		bool render() override;

	private:
		float eraserRadius = 4;
		uint32_t eraserShape = 0;

		static constexpr const char* eraserShapes[] = { "Circle", "Square" };
	};

	class InteractTool : public Tool
	{
	public:
		void startStroke(glm::vec2 cellPos, float dx) override;
		void endStroke(glm::vec2 cellPos, float dx) override;

		bool active() override;

		bool handleInput(glm::vec2 cellPos, float dx) override;

		ToolGPUData getGPUData() override;

		bool render() override;

	private:
		glm::vec2 previousCellPos = glm::vec2(0.0);
		float strength = 1;
		uint32_t forceMode = 0;
		uint32_t interactShape = 0;
		float interactRadius = 4;
		bool enabled = false;

		static constexpr const char* interactShapes[] = { "Circle", "Square" };
		static constexpr const char* forceModes[] = { "Force", "Drag", "Push", "Rotate" };
	};
}