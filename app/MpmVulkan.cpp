#define GLFW_INCLUDE_VULKAN

#include <glfw/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/integer.hpp>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>
#include <vulkan/vulkan.h>
#include <vulkan/vk_enum_string_helper.h>

#include <dsl/descriptorAllocator.h>
#include <dsl/descriptorLayoutBuilder.h>
#include <ldl/deviceBuilder.h>
#include <iml/keyInput.h>
#include <iml/mouseInput.h>
#include <val/vulkanAllocator.h>
#include <uil/UIManager.h>
#include <uil/MaterialsMenu.h>

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <algorithm>
#include <vector>
#include <cstring>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <optional>
#include <set>
#include <fstream>
#include <array>
#include <random>

const uint32_t WIDTH = 800;
const uint32_t HEIGHT = 800;
const uint32_t MAX_MATERIAL_COUNT = 10;
const uint32_t MAX_FRAMES_IN_FLIGHT = 2;
const uint32_t MAX_PARTICLE_COUNT = 1 << 20;
const uint32_t GRID_KERNEL_SIZE = 32;
const uint32_t BLOCK_KERNEL_SIZE = 16;
const uint32_t SUM_KERNEL_SIZE = 256;
const uint32_t BIN_SIZE = 64; // Change to specialization constant and set to the retrieved subgroupsize

const std::vector<const char*> validationLayers =
{
	"VK_LAYER_KHRONOS_validation"
};

const std::vector<const char*> instanceExtensions =
{

};

const std::vector<VkValidationFeatureEnableEXT> validationExtensions =
{
	VK_VALIDATION_FEATURE_ENABLE_GPU_ASSISTED_EXT,
	VK_VALIDATION_FEATURE_ENABLE_GPU_ASSISTED_RESERVE_BINDING_SLOT_EXT
};

const std::vector<const char*> deviceExtensions =
{
	VK_KHR_SWAPCHAIN_EXTENSION_NAME,
	VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME
};

#ifdef NDEBUG
const bool enableValidationLayers = false;
#else
const bool enableValidationLayers = true;
#endif

struct alignas(8) ParameterUBO
{
	glm::vec2 speed;
	float dx;
	float invDx;
	uint32_t dimensions;
	uint32_t particleBlockDimensions;
	uint32_t particleBlocks;
	uint32_t gridBlockDimensions;
	uint32_t gridBlocks;
	float dt;
	float invDt;
	uint32_t substeps;
	float staticFriction;
	float dynamicFriction;
};

struct alignas(8) CameraUBO
{
	glm::vec2 pos;
	float invAspectRatio;
	float zoom;
};

struct IndirectDispatchData
{
	uint32_t dispatchX;
	uint32_t dispatchY;
	uint32_t dispatchZ;

	uint32_t vertexCount;
	uint32_t instanceCount;
	uint32_t firstVertex;
	uint32_t firstInstance;

	uint32_t particleX;
	uint32_t particleY;
	uint32_t particleZ;

	uint32_t gridX;
	uint32_t gridY;
	uint32_t gridZ;

	uint32_t g2pX;
	uint32_t g2pY;
	uint32_t g2pZ;

	uint32_t totalParticleBins;
	uint32_t totalMapBins;
	uint32_t nextTotalMapBins;
};

struct alignas(4) PushConstants
{
	uint32_t substep;
};

// WATCH FOR ALIGNMENT ISSUES. 
// Structs on the gpu need to be a multiple of an alignment value. 
// In std140 this is automatically a multiple of 16.
// In std430 this is the largest alignment in the struct.
// Individual variables (such as float, vec2, vec3, vec4) need to be on an adress divisible by their alignment. They are automatically padded if they dont line up.
// Scalar types (float, int, etc): 4.
// vec2: 8.
// vec3: 16!!
// vec4: 16.
// mat2: 8 per collumn.
// mat3: 16 per collumn (3 vec3s padded to vec4).
// mat4: 16 per collumn.

struct alignas(8) Bin
{
	glm::mat2 F[BIN_SIZE]; // (8 + 8) * 64 = 1024
	glm::mat2 affine[BIN_SIZE];
	glm::mat2 plastic[BIN_SIZE];
	glm::vec2 momentum[BIN_SIZE];
	glm::vec2 position[BIN_SIZE]; // 8 * 32 = 256
	float V0[BIN_SIZE]; // 4 * 32 = 128
	uint32_t materialId[BIN_SIZE]; // 4 * 32
	// Max alignment = 8, so pad till nearest multiple of 8
};

struct alignas(4) Map
{
	uint32_t particleMap[BIN_SIZE];
	uint32_t particleInCell[BIN_SIZE];
	uint32_t particleCount;
};

VkResult CreateDebugUtilsMessengerEXT(VkInstance instance, const VkDebugUtilsMessengerCreateInfoEXT* pCreateInfo,
	const VkAllocationCallbacks* pAllocator, VkDebugUtilsMessengerEXT* pDebugMessenger)
{
	auto func = (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT");
	if (func != nullptr)
	{
		return func(instance, pCreateInfo, pAllocator, pDebugMessenger);
	}
	else
	{
		return VK_ERROR_EXTENSION_NOT_PRESENT;
	}
}

void DestroyDebugUtilsMessengerEXT(VkInstance instance, VkDebugUtilsMessengerEXT debugMessenger,
	const VkAllocationCallbacks* pAllocator)
{
	auto func = (PFN_vkDestroyDebugUtilsMessengerEXT)vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT");
	if (func != nullptr)
	{
		func(instance, debugMessenger, pAllocator);
	}
}

class MpmVulkan
{
public:
	void run()
	{
		initWindow();
		initVulkan();
		initImgui();
		initGui();
		mainLoop();
		cleanup();
	}

private:
	std::vector<int> keys{
		GLFW_KEY_W,
		GLFW_KEY_A,
		GLFW_KEY_S,
		GLFW_KEY_D,
		GLFW_KEY_SPACE
	};

	std::vector<int> buttons{
		GLFW_MOUSE_BUTTON_1,
		GLFW_MOUSE_BUTTON_2,
		GLFW_MOUSE_BUTTON_3,
		GLFW_MOUSE_BUTTON_4,
		GLFW_MOUSE_BUTTON_5,
		GLFW_MOUSE_BUTTON_6,
		GLFW_MOUSE_BUTTON_7,
		GLFW_MOUSE_BUTTON_8
	};

	GLFWwindow* window;
	VkInstance instance;
	VkDebugUtilsMessengerEXT debugMessenger;
	VkPhysicalDevice physicalDevice;
	VkDevice device;

	iml::KeyInput keyInput{ keys };
	iml::MouseInput mouseInput{ buttons };

	VkQueue computeQueue;
	uint32_t computeFamilyIndex;

	VkQueue graphicsQueue;
	uint32_t graphicsFamilyIndex;

	VkQueue presentQueue;
	uint32_t presentFamilyIndex;

	VkSurfaceKHR surface;

	dsl::DescriptorAllocator substepComputeDescriptorAllocator;
	dsl::DescriptorAllocator frameComputeDescriptorAllocator;
	dsl::DescriptorAllocator mapDescriptorAllocator;
	dsl::DescriptorAllocator binDescriptorAllocator;
	dsl::DescriptorAllocator graphicsDescriptorAllocator;
	dsl::DescriptorAllocator imguiDescriptorAllocator;
	ldl::DeviceBuilder deviceBuilder;

	VkRenderPass renderPass;

	std::vector<VkDescriptorSet> graphicsDescriptorSets;
	VkDescriptorSetLayout graphicsDescriptorSetLayout;
	VkPipelineLayout graphicsPipelineLayout;

	VkPipeline graphicsPipeline;
	
	std::vector<VkDescriptorSet> substepDescriptorSets;
	std::vector<VkDescriptorSet> frameDescriptorSets;
	std::vector<VkDescriptorSet> mapDescriptorSets;
	std::vector<VkDescriptorSet> binDescriptorSets;
	VkDescriptorSetLayout substepComputeDescriptorSetLayout;
	VkDescriptorSetLayout frameComputeDescriptorSetLayout;
	VkDescriptorSetLayout mapDescriptorSetLayout;
	VkDescriptorSetLayout binDescriptorSetLayout;
	VkPipelineLayout computePipelineLayout;

	VkPipeline g2pComputePipeline;
	VkPipeline processhistogramComputePipeline;
	VkPipeline cellsumComputePipeline;
	VkPipeline scatterComputePipeline;
	VkPipeline indirectsetupComputePipeline;
	VkPipeline clearhistogramComputePipeline;
	VkPipeline p2gComputePipeline;
	VkPipeline registerparticlesComputePipeline;
	VkPipeline eraseparticlesComputePipeline;
	VkPipeline interactComputePipeline;
	VkPipeline mapscatterComputePipeline;

	VkSwapchainKHR swapChain;
	std::vector<VkImage> swapChainImages;
	VkFormat swapChainImageFormat;
	VkExtent2D swapChainExtent;
	std::vector<VkImageView> swapChainImageViews;
	std::vector<VkFramebuffer> swapChainFramebuffers;

	VkCommandPool graphicsCommandPool;
	VkCommandPool transientGraphicsCommandPool;

	VkCommandPool computeCommandPool;
	VkCommandPool transientComputeCommandPool;

	std::vector<VkCommandBuffer> commandBuffers;
	std::vector<VkCommandBuffer> computeCommandBuffers;

	std::vector<VkSemaphore> imageAquireSemaphores;
	std::vector<VkSemaphore> imageSubmitSemaphores;
	std::vector<VkFence> inFlightFences;

	std::vector<VkSemaphore> computeFinishedSemaphores;
	std::vector<VkFence> computeInFlightFences;

	std::optional<uil::ToolsManager> toolsManager;
	std::optional<uil::MaterialsManager> materialsManager;
	std::optional<uil::UIManager> uiManager;

	bool framebufferResized = false;
	bool pausedSimulation = false;

	uint32_t currentFrame = 0;
	uint32_t currentCompute = 0;
	uint32_t currentMap = 0;
	uint32_t currentBin = 0;

	val::VulkanAllocator bufferAllocator;

	std::vector<val::AllocatedBuffer> binBuffers; // Scatter requires a seperate read and write buffer to prevent race conditions
	val::AllocatedBuffer vBuffer;
	val::AllocatedBuffer histogramBuffer;
	val::AllocatedBuffer binCountBuffer;
	val::AllocatedBuffer binOffsetsBuffer;
	val::AllocatedBuffer materialsBuffer; // add a framesinflight amount of material buffers in case it gets used in rendering
	val::AllocatedBuffer materialStagingBuffer;
	val::AllocatedBuffer gridBlockFlagBuffer;
	val::AllocatedBuffer particleBlockOffsetBuffer; 
	val::AllocatedBuffer gridBlockOffsetBuffer;
	val::AllocatedBuffer cellHistogramBuffer;
	val::AllocatedBuffer cellOffsetBuffer;
	std::vector<val::AllocatedBuffer> particleMapBuffers;
	val::AllocatedBuffer strBuffer;

	val::AllocatedBuffer indirectDispatchBuffer;

	std::vector<val::AllocatedBuffer> parameterBuffers;
	std::vector<val::AllocatedBuffer> cameraBuffers;
	std::vector<val::AllocatedBuffer> brushBuffers;
	std::vector<val::AllocatedBuffer> eraserBuffers;
	std::vector<val::AllocatedBuffer> interactBuffers;

	uint32_t dimensions = 1 << 9;
	uint32_t nodeCount = dimensions * dimensions;
	uint32_t validNodeCount = (dimensions - 4) * (dimensions - 4);
	uint32_t gridBlockDimensions = dimensions / 4;
	uint32_t gridBlockCount = gridBlockDimensions * gridBlockDimensions;
	uint32_t paddedGridBlockDimensions = glm::exp2(glm::ceil(glm::log2(static_cast<float>(gridBlockDimensions))));
	uint32_t paddedGridBlockCount = paddedGridBlockDimensions * paddedGridBlockDimensions;
	uint32_t particleBlockDimensions = gridBlockDimensions - 1;
	uint32_t particleBlockCount = particleBlockDimensions * particleBlockDimensions;
	uint32_t paddedParticleBlockDimensions = glm::exp2(glm::ceil(glm::log2(static_cast<float>(particleBlockDimensions))));

	uint32_t binCount = particleBlockDimensions * particleBlockDimensions + ceilIntDivision(MAX_PARTICLE_COUNT, BIN_SIZE) + 1; // Impossibly worst case scenario. Every bin is full and all blocks have one non-full bin plus 1 bin for particle adding

	double lastTime = 0;
	double lastFrameTime = 0;
	uint64_t stepCount = 0;

	glm::vec2 lastMousePos = glm::vec2(0);
	glm::vec2 mousePos = glm::vec2(0);
	glm::vec2 lastCellspaceMousePos = glm::vec2(0);
	glm::vec2 cellspaceMousePos = glm::vec2(0);

	float sensitivity = 1.0f;
	float scrollSensitivity = 0.05f;

	float dx = 4.0f / dimensions;
	float dt = 0.0001f;
	uint32_t substeps = 30;
	uint32_t scatterDelay = 8;
	glm::vec2 cameraPos = glm::vec2(0.0);
	float zoom = 1;
	glm::vec2 accel = glm::vec2(0);

	float staticFriction = 0.74;
	float dynamicFriction = 0.57;

	uint32_t particleCount = 0;

	void mainLoop()
	{
		while (!glfwWindowShouldClose(window))
		{
			iml::MouseInput::clearFrameValues();
			iml::KeyInput::clearFrameValues();
			glfwPollEvents();

			uiManager->render();

			if (materialsManager->isDirty())
			{
				memcpy(materialStagingBuffer.mapped, materialsManager->materialLayouts.data(), sizeof(uil::MaterialLayout) * MAX_MATERIAL_COUNT);
			}

			getInput();

			drawFrame();

			double currentTime = glfwGetTime();

			lastFrameTime = currentTime - lastTime;
			lastTime = currentTime;
		}

		vkDeviceWaitIdle(device);
	}

	void initWindow()
	{
		glfwInit();
		glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
		glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);

		window = glfwCreateWindow(WIDTH, HEIGHT, "MpmVulkan", nullptr, nullptr);
		iml::KeyInput::setupKeyInputs(window);
		iml::MouseInput::setupMouseInputs(window);

		glfwSetWindowUserPointer(window, this);
		glfwSetFramebufferSizeCallback(window, framebufferResizeCallback);
		lastTime = glfwGetTime();

		double posX;
		double posY;
		glfwGetCursorPos(window, &posX, &posY);
		lastMousePos = glm::vec2(posX, posY);
	} 

	void initVulkan()
	{
		createInstance();
		setupDebugMessenger();
		createSurface();
		createDevices();
		createSwapChain();
		createSwapchainImageViews();
		createRenderPass();
		createUniformBuffers();
		createCommandPools();
		createShaderStorageBuffers();
		createGraphicsDescriptors();
		createGraphicsPipeline();
		createFrameBuffers();
		createComputeDescriptors();
		createComputePipelines();
		createCommandBuffers();
		createComputeCommandBuffers();
		createSyncObjects();
	}

	void initImgui()
	{
		std::vector<dsl::DescriptorAllocator::PoolSizeRatio> sizes =
		{
			{ VK_DESCRIPTOR_TYPE_SAMPLER, 0.0909f },
			{ VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 0.0909f },
			{ VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 0.0909f },
			{ VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 0.0909f },
			{ VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 0.0909f },
			{ VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 0.0909f },
			{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 0.0909f },
			{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0.0909f },
			{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 0.0909f },
			{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 0.0909f },
			{ VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 0.0909f }
		};

		imguiDescriptorAllocator.initPool(device, 11000, sizes, VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT);

		ImGui::CreateContext();

		ImGui_ImplGlfw_InitForVulkan(window, true);

		ImGui_ImplVulkan_PipelineInfo pipelineInfo = {};
		pipelineInfo.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
		pipelineInfo.RenderPass = renderPass;
		
		ImGui_ImplVulkan_InitInfo initInfo = {};
		initInfo.Instance = instance;
		initInfo.PhysicalDevice = physicalDevice;
		initInfo.Device = device;
		initInfo.Queue = graphicsQueue;
		initInfo.DescriptorPool = imguiDescriptorAllocator.pool;
		initInfo.MinImageCount = 3;
		initInfo.ImageCount = 3;
		initInfo.PipelineInfoMain = pipelineInfo;

		ImGui_ImplVulkan_Init(&initInfo);
		
		setupImGuiStyle(true, 0.5f);
	}

	void setupImGuiStyle(bool bStyleDark_, float alpha_)
	{
		ImGuiStyle& style = ImGui::GetStyle();

		// light style from Pacôme Danhiez (user itamago) https://github.com/ocornut/imgui/pull/511#issuecomment-175719267
		style.Alpha = 1.0f;
		style.FrameRounding = 3.0f;
		style.Colors[ImGuiCol_Text] = ImVec4(0.00f, 0.00f, 0.00f, 1.00f);
		style.Colors[ImGuiCol_TextDisabled] = ImVec4(0.60f, 0.60f, 0.60f, 1.00f);
		style.Colors[ImGuiCol_WindowBg] = ImVec4(0.94f, 0.94f, 0.94f, 0.94f);
		style.Colors[ImGuiCol_PopupBg] = ImVec4(1.00f, 1.00f, 1.00f, 0.94f);
		style.Colors[ImGuiCol_Border] = ImVec4(0.00f, 0.00f, 0.00f, 0.39f);
		style.Colors[ImGuiCol_BorderShadow] = ImVec4(1.00f, 1.00f, 1.00f, 0.10f);
		style.Colors[ImGuiCol_FrameBg] = ImVec4(1.00f, 1.00f, 1.00f, 0.94f);
		style.Colors[ImGuiCol_FrameBgHovered] = ImVec4(0.26f, 0.59f, 0.98f, 0.40f);
		style.Colors[ImGuiCol_FrameBgActive] = ImVec4(0.26f, 0.59f, 0.98f, 0.67f);
		style.Colors[ImGuiCol_TitleBg] = ImVec4(0.96f, 0.96f, 0.96f, 1.00f);
		style.Colors[ImGuiCol_TitleBgCollapsed] = ImVec4(1.00f, 1.00f, 1.00f, 0.51f);
		style.Colors[ImGuiCol_TitleBgActive] = ImVec4(0.82f, 0.82f, 0.82f, 1.00f);
		style.Colors[ImGuiCol_MenuBarBg] = ImVec4(0.86f, 0.86f, 0.86f, 1.00f);
		style.Colors[ImGuiCol_ScrollbarBg] = ImVec4(0.98f, 0.98f, 0.98f, 0.53f);
		style.Colors[ImGuiCol_ScrollbarGrab] = ImVec4(0.69f, 0.69f, 0.69f, 1.00f);
		style.Colors[ImGuiCol_ScrollbarGrabHovered] = ImVec4(0.59f, 0.59f, 0.59f, 1.00f);
		style.Colors[ImGuiCol_ScrollbarGrabActive] = ImVec4(0.49f, 0.49f, 0.49f, 1.00f);
		style.Colors[ImGuiCol_CheckMark] = ImVec4(0.26f, 0.59f, 0.98f, 1.00f);
		style.Colors[ImGuiCol_SliderGrab] = ImVec4(0.24f, 0.52f, 0.88f, 1.00f);
		style.Colors[ImGuiCol_SliderGrabActive] = ImVec4(0.26f, 0.59f, 0.98f, 1.00f);
		style.Colors[ImGuiCol_Button] = ImVec4(0.26f, 0.59f, 0.98f, 0.40f);
		style.Colors[ImGuiCol_ButtonHovered] = ImVec4(0.26f, 0.59f, 0.98f, 1.00f);
		style.Colors[ImGuiCol_ButtonActive] = ImVec4(0.06f, 0.53f, 0.98f, 1.00f);
		style.Colors[ImGuiCol_Header] = ImVec4(0.26f, 0.59f, 0.98f, 0.31f);
		style.Colors[ImGuiCol_HeaderHovered] = ImVec4(0.26f, 0.59f, 0.98f, 0.80f);
		style.Colors[ImGuiCol_HeaderActive] = ImVec4(0.26f, 0.59f, 0.98f, 1.00f);
		style.Colors[ImGuiCol_ResizeGrip] = ImVec4(1.00f, 1.00f, 1.00f, 0.50f);
		style.Colors[ImGuiCol_ResizeGripHovered] = ImVec4(0.26f, 0.59f, 0.98f, 0.67f);
		style.Colors[ImGuiCol_ResizeGripActive] = ImVec4(0.26f, 0.59f, 0.98f, 0.95f);
		style.Colors[ImGuiCol_PlotLines] = ImVec4(0.39f, 0.39f, 0.39f, 1.00f);
		style.Colors[ImGuiCol_PlotLinesHovered] = ImVec4(1.00f, 0.43f, 0.35f, 1.00f);
		style.Colors[ImGuiCol_PlotHistogram] = ImVec4(0.90f, 0.70f, 0.00f, 1.00f);
		style.Colors[ImGuiCol_PlotHistogramHovered] = ImVec4(1.00f, 0.60f, 0.00f, 1.00f);
		style.Colors[ImGuiCol_TextSelectedBg] = ImVec4(0.26f, 0.59f, 0.98f, 0.35f);

		if (bStyleDark_)
		{
			for (int i = 0; i <= ImGuiCol_COUNT; i++)
			{
				ImVec4& col = style.Colors[i];
				float H, S, V;
				ImGui::ColorConvertRGBtoHSV(col.x, col.y, col.z, H, S, V);

				if (S < 0.1f)
				{
					V = 1.0f - V;
				}
				ImGui::ColorConvertHSVtoRGB(H, S, V, col.x, col.y, col.z);
				if (col.w < 1.00f)
				{
					col.w *= alpha_;
				}
			}
		}
		else
		{
			for (int i = 0; i <= ImGuiCol_COUNT; i++)
			{
				ImVec4& col = style.Colors[i];
				if (col.w < 1.00f)
				{
					col.x *= alpha_;
					col.y *= alpha_;
					col.z *= alpha_;
					col.w *= alpha_;
				}
			}
		}
	}

	void initGui()
	{
		materialsManager.emplace(uil::MaterialsManager(MAX_MATERIAL_COUNT));

		std::vector<uil::InputData> neoHookeanInputs{
			uil::InputData("Density", uil::InputData::InputType::INPUT_FLOAT, 1.0f, 100.0f, 1000.0f, 0, "Density in kg/m^2"),
			uil::InputData("E", uil::InputData::InputType::INPUT_FLOAT, 1.0f, 100.0f, 1000000.0f, 0, "Young's modulus: Stiffness of material"),
			uil::InputData("v", uil::InputData::InputType::SLIDER_FLOAT, 0.0f, 0.49f, 0.4f, 0, "Poisson ratio: Incompressability of material")
		};
		std::vector<uil::Conversion> neoHookeanConversions{
			[](const uil::Parameters& p) { return p[0]; },
			[](const uil::Parameters& p) { return p[1] * p[2] / ((1 + p[2]) * (1 - 2 * p[2])); },
			[](const uil::Parameters& p) { return p[1] / (2.0 + 2.0 * p[2]); }
		};
		materialsManager->addMaterialType("Hyper-elastic", neoHookeanInputs, neoHookeanConversions);

		std::vector<uil::InputData> naccInputs{
			uil::InputData("Density", uil::InputData::InputType::INPUT_FLOAT, 1.0f, 100.0f, 1000.0f, 0, "Density in kg/m^2"),
			uil::InputData("E", uil::InputData::InputType::INPUT_FLOAT, 1.0f, 100.0f, 1000000.0f, 0, "Young's modulus: Stiffness of material"),
			uil::InputData("E", uil::InputData::InputType::INPUT_FLOAT, 1.0f, 100.0f, 1000000.0f, 0, "Young's modulus: Stiffness of material"),
			uil::InputData("v", uil::InputData::InputType::SLIDER_FLOAT, 0.0f, 0.49f, 0.4f, 0, "Poisson ratio: Incompressability of material"),
			uil::InputData("beta", uil::InputData::InputType::SLIDER_FLOAT, 0.0f, 2.0f, 1.0f, 0, "The cohesion parameter"),
			uil::InputData("friction angle", uil::InputData::InputType::SLIDER_FLOAT, 1.0f, 90.0f, 20.0f, 0, "Internal friction angle"),
			uil::InputData("xi", uil::InputData::InputType::SLIDER_FLOAT, 0.0f, 4.0f, 0.8f, 0, "Hardening sensitivity parameter")
		};
		std::vector<uil::Conversion> naccConversions{
			[](const uil::Parameters& p) { return p[0]; }, // rho
			[](const uil::Parameters& p) { return p[1] / (3.0 - 6.0 * p[2]); }, // E and v to k
			[](const uil::Parameters& p) { return p[1] / (2.0 + 2.0 * p[2]); }, // E and v to mu
			[](const uil::Parameters& p) { return p[3]; }, // beta
			[](const uil::Parameters& p) { return (6.0 * glm::sin(glm::radians(p[4]))) / (3.0f - glm::sin(glm::radians(p[4]))); }, // M
			[](const uil::Parameters& p) { return p[5]; }, // xi
		};
		materialsManager->addMaterialType("Non-associative cam clay", naccInputs, naccConversions);

		std::vector<uil::InputData> nadpInputs{
			uil::InputData("Density", uil::InputData::InputType::INPUT_FLOAT, 1.0f, 100.0f, 1400.0f, 0, "Density in kg/m^2"),
			uil::InputData("E", uil::InputData::InputType::INPUT_FLOAT, 1.0f, 100.0f, 1000000.0f, 0, "Young's modulus: Stiffness of material"),
			uil::InputData("v", uil::InputData::InputType::SLIDER_FLOAT, 0.0f, 0.49f, 0.4f, 0, "Poisson ratio: Incompressability of material"),
			uil::InputData("Friction angle", uil::InputData::InputType::SLIDER_FLOAT, 0.0f, 90.0f, 38.0f, 0, "Initial friction angle without hardening"),
			uil::InputData("Initial hardening", uil::InputData::InputType::SLIDER_FLOAT, 0.0f, 2.0f, 0.1f, 0, "How much initial little hardening affects the friction angle"),
			uil::InputData("Hardening rate", uil::InputData::InputType::SLIDER_FLOAT, 0.0f, 2.0f, 0.1f, 0, "How fast hardening changes with plastic deformation"),
			uil::InputData("Offset", uil::InputData::InputType::SLIDER_FLOAT, 0.0f, 90.0f, 5.0f, 0, "Friction angle offset after fully hardening"),
		};
		std::vector<uil::Conversion> nadpConversions{
			[](const uil::Parameters& p) { return p[0]; }, // rho
			[](const uil::Parameters& p) { return p[1] * p[2] / ((1 + p[2]) * (1 - 2 * p[2])); }, // E and v to lambda
			[](const uil::Parameters& p) { return p[1] / (2.0 + 2.0 * p[2]); }, // E and v to mu
			[](const uil::Parameters& p) { return glm::radians(p[3] + p[6]); }, // h_0
			[](const uil::Parameters& p) { return glm::radians(p[4]); }, // h_1
			[](const uil::Parameters& p) { return glm::radians(p[5]); }, // h_2
			[](const uil::Parameters& p) { return glm::radians(p[6]); }, // h_3
		};
		materialsManager->addMaterialType("drucker prager", nadpInputs, nadpConversions);

		std::vector<uil::InputData> vonMisesInputs{
			uil::InputData("Density", uil::InputData::InputType::INPUT_FLOAT, 1.0f, 100.0f, 1000.0f, 0, "Density in kg/m^2"),
			uil::InputData("E", uil::InputData::InputType::INPUT_FLOAT, 1.0f, 100.0f, 1000000.0f, 0, "Young's modulus: Stiffness of material"),
			uil::InputData("v", uil::InputData::InputType::SLIDER_FLOAT, 0.0f, 0.49f, 0.4f, 0, "Poisson ratio: Incompressability of material"),
			uil::InputData("Yield strength", uil::InputData::InputType::SLIDER_FLOAT, 0.0001f, 1000.0f, 30.0f, ImGuiSliderFlags_Logarithmic, "Resistance to plastic deformation in megapascal"),
		};
		std::vector<uil::Conversion> vonMisesConversions{
			[](const uil::Parameters& p) { return p[0]; }, // rho
			[](const uil::Parameters& p) { return p[1] / (3.0 - 6.0 * p[2]); }, // E and v to k
			[](const uil::Parameters& p) { return p[1] / (2.0 + 2.0 * p[2]); }, // E and v to mu
			[](const uil::Parameters& p) { return p[3] * 1000000.0f; }, // Megapascal to pascal
		};
		materialsManager->addMaterialType("Von-Mises", vonMisesInputs, vonMisesConversions);

		std::vector<uil::InputData> taitEOSInputs{
			uil::InputData("Density", uil::InputData::InputType::INPUT_FLOAT, 1.0f, 100.0f, 1000.0f, 0, "Density in kg/m^2"),
			uil::InputData("K", uil::InputData::InputType::INPUT_FLOAT, 1.0f, 100.0f, 1000000.0f, 0, "Bulk modulus: Incompressability of material"),
			uil::InputData("Gamma", uil::InputData::InputType::SLIDER_INT, 1, 10, 7, 0, "How sharply pressure rises with compression (as exponent) water = 7"),
			uil::InputData("Dynamic viscosity", uil::InputData::InputType::INPUT_FLOAT, 0.0f, 2.0f, 0.0016f, 0, "Viscosity of the fluid in Pascal-seconds")
		};
		std::vector<uil::Conversion> taitEOSConversions{
			[](const uil::Parameters& p) { return p[0]; }, // rho
			[](const uil::Parameters& p) { return p[1]; }, // k
			[](const uil::Parameters& p) { return p[2]; }, // gamma
			[](const uil::Parameters& p) { return p[3]; }, // dynamic viscosity
		};
		materialsManager->addMaterialType("Tait EOS", taitEOSInputs, taitEOSConversions);

		std::vector<uil::InputData> snowInputs{
			uil::InputData("Density", uil::InputData::InputType::INPUT_FLOAT, 1.0f, 100.0f, 1000.0f, 0, "Density in kg/m^2"),
			uil::InputData("E", uil::InputData::InputType::INPUT_FLOAT, 1.0f, 100.0f, 100000.0f, 0, "Young's modulus: Stiffness of material"),
			uil::InputData("v", uil::InputData::InputType::SLIDER_FLOAT, 0.0f, 0.49f, 0.25f, 0, "Poisson ratio: Incompressability of material"),
			uil::InputData("Critical compression", uil::InputData::InputType::SLIDER_FLOAT, 0.0f, 2.0f, 0.025f, ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_NoRoundToFormat, "Compressive strength before stiffening"),
			uil::InputData("Critical stretch", uil::InputData::InputType::SLIDER_FLOAT, 0.0f, 2.0f, 0.0075f, ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_NoRoundToFormat, "Tensile strength before weakening"),
			uil::InputData("Hardening strength", uil::InputData::InputType::SLIDER_FLOAT, 0.0f, 30.0f, 20.0f, 0, "Weakening and strengthening of the material")
		};
		std::vector<uil::Conversion> snowConversions{
			[](const uil::Parameters& p) { return p[0]; }, // rho
			[](const uil::Parameters& p) { return p[1] * p[2] / ((1 + p[2]) * (1 - 2 * p[2])); }, // E and v to lambda
			[](const uil::Parameters& p) { return p[1] / (2.0 + 2.0 * p[2]); }, // E and v to mu
			[](const uil::Parameters& p) { return p[3]; }, // Theta_C
			[](const uil::Parameters& p) { return p[4]; }, // Theta_S
			[](const uil::Parameters& p) { return p[5]; } // Xi
		};
		materialsManager->addMaterialType("Snow plasticity", snowInputs, snowConversions, 1.0f);

		std::vector<uil::InputData> oldroysBInputs{
			uil::InputData("Density", uil::InputData::InputType::INPUT_FLOAT, 1.0f, 100.0f, 1000.0f, 0, "Density in kg/m^2"),
			uil::InputData("E", uil::InputData::InputType::INPUT_FLOAT, 1.0f, 100.0f, 10000.0f, 0, "Young's modulus: Stiffness of material"),
			uil::InputData("v", uil::InputData::InputType::SLIDER_FLOAT, 0.0f, 0.49f, 0.25f, 0, "Poisson ratio: Incompressability of material"),
			uil::InputData("muN", uil::InputData::InputType::INPUT_FLOAT, 0.0f, 10.0f, 100.0f, 0, "Shear modulus: Resistance to shear of fluid in Pa"),
			uil::InputData("Wi", uil::InputData::InputType::SLIDER_FLOAT, 0.0f, 1000000.0f, 1.0f, ImGuiSliderFlags_Logarithmic, "Weissenberg number: Modifies duration of elastic deformation")
		};
		std::vector<uil::Conversion> oldroysBConversions{
			[](const uil::Parameters& p) { return p[0]; }, // rho
			[](const uil::Parameters& p) { return p[1] * p[2] / ((1 + p[2]) * (1 - 2 * p[2])); }, // E and v to lambda
			[](const uil::Parameters& p) { return p[1] / (2.0 + 2.0 * p[2]); }, // E and v to mu
			[](const uil::Parameters& p) { return p[3]; }, // muN
			[](const uil::Parameters& p) { return 1.0f / p[4]; } // invWi
		};
		materialsManager->addMaterialType("Oldroys B", oldroysBInputs, oldroysBConversions, 1.0f);
						
		materialsManager->createMaterial(0);
		materialsManager->createMaterial(1);
		materialsManager->createMaterial(2);
		materialsManager->createMaterial(3);
		materialsManager->createMaterial(4);
		materialsManager->createMaterial(5);
		materialsManager->createMaterial(6);

		toolsManager.emplace(&materialsManager.value());
		uiManager.emplace(uil::UIManager(&materialsManager.value(), &toolsManager.value()));
	}

	void createInstance()
	{
		if (enableValidationLayers && !checkValidationLayerSupport())
		{
			throw std::runtime_error("Validation layers requested, but not available.");
		}

		VkApplicationInfo appInfo{};
		appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
		appInfo.pApplicationName = "MpmVulkan";
		appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
		appInfo.pEngineName = "No Engine";
		appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
		appInfo.apiVersion = VK_API_VERSION_1_1;

		VkValidationFeaturesEXT features{};
		features.sType = VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT;
		features.enabledValidationFeatureCount = static_cast<uint32_t>(validationExtensions.size());
		features.pEnabledValidationFeatures = validationExtensions.data();

		VkInstanceCreateInfo createInfo{};
		createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
		createInfo.pApplicationInfo = &appInfo;
		createInfo.pNext = &features;

		auto glfwExtensions = getRequiredExtensions();
		for (auto instanceExtension : instanceExtensions)
		{
			glfwExtensions.push_back(instanceExtension);
		}

		uint32_t glfwExtensionCount = static_cast<uint32_t>(glfwExtensions.size());
		createInfo.enabledExtensionCount = glfwExtensionCount;
		createInfo.ppEnabledExtensionNames = glfwExtensions.data();

		VkDebugUtilsMessengerCreateInfoEXT debugCreateInfo{};
		if (enableValidationLayers)
		{
			createInfo.enabledLayerCount = static_cast<uint32_t>(validationLayers.size());
			createInfo.ppEnabledLayerNames = validationLayers.data();

			populateDebugMessengerCreateInfo(debugCreateInfo);
			createInfo.pNext = (VkDebugUtilsMessengerCreateInfoEXT*)&debugCreateInfo;
		}
		else
		{
			createInfo.enabledLayerCount = 0;

			createInfo.pNext = nullptr;
		}

		if (vkCreateInstance(&createInfo, nullptr, &instance) != VK_SUCCESS)
		{
			throw std::runtime_error("failed to create instance.");
		}

		uint32_t extensionCount = 0;
		vkEnumerateInstanceExtensionProperties(nullptr, &extensionCount, nullptr);

		std::vector<VkExtensionProperties> extensions(extensionCount);

		vkEnumerateInstanceExtensionProperties(nullptr, &extensionCount, extensions.data());

		std::cout << "Required extensions:\n";

		for (uint32_t i = 0; i < glfwExtensionCount; i++)
		{
			const char* requiredExtension = glfwExtensions[i];

			bool containsExtension = false;
			for (const auto& extension : extensions)
			{
				if (strcmp(extension.extensionName, requiredExtension) == 0)
				{
					containsExtension = true;
					break;
				}
			}

			std::cout << (containsExtension ? "Available:" : "Unavailable:") << ' ' << requiredExtension << '\n';
		}
	}

	void getInput()
	{
		ImGuiIO& io = ImGui::GetIO();
		mousePos = glm::vec2((float)mouseInput.posX, (float)mouseInput.posY);
		lastCellspaceMousePos = mousePosToCellspace(lastMousePos);
		cellspaceMousePos = mousePosToCellspace(mousePos);

		if (!io.WantCaptureMouse)
		{
			glm::vec2 deltaMouse = mouseInput.isButtonDown(GLFW_MOUSE_BUTTON_RIGHT) ? mousePos - lastMousePos : glm::vec2(0);

			int width, height;
			glfwGetFramebufferSize(window, &width, &height);

			// height determines what 1 unit of screenspace is. The simulation renders as 1x1 centered on 0,0
			deltaMouse = screenspaceToCamspace(deltaMouse);
			deltaMouse.y *= -1;

			zoom += (mouseInput.scrollDY * scrollSensitivity) * zoom;

			float aspectRatio = (float)width / (float)height;
			cameraPos -= deltaMouse * sensitivity / zoom;
			//cameraPos = glm::vec2(glm::clamp(cameraPos.x, -aspectRatio, aspectRatio), glm::clamp(cameraPos.y, -1.0f, 1.0f));

			if (mouseInput.wasButtonPressed(GLFW_MOUSE_BUTTON_LEFT))
			{
				toolsManager->currentTool->startStroke(cellspaceMousePos, dx);
			}

			if (mouseInput.wasButtonReleased(GLFW_MOUSE_BUTTON_LEFT))
			{
				toolsManager->currentTool->endStroke(cellspaceMousePos, dx);
			}

			if (mouseInput.isButtonDown(GLFW_MOUSE_BUTTON_LEFT))
			{
				toolsManager->handleInput(cellspaceMousePos, dx);
			}
		}

		if (!io.WantCaptureKeyboard)
		{
			int y = keyInput.isKeyDown(GLFW_KEY_W) - keyInput.isKeyDown(GLFW_KEY_S);
			int x = keyInput.isKeyDown(GLFW_KEY_D) - keyInput.isKeyDown(GLFW_KEY_A);
			accel = glm::vec2(x, y) * 9.81f;

			if (keyInput.wasKeyPressed(GLFW_KEY_SPACE))
			{
				pausedSimulation = !pausedSimulation;
			}
		}

		lastMousePos = mousePos;
	}

	void drawFrame()
	{
		vkWaitForFences(device, 1, &computeInFlightFences[currentFrame], VK_TRUE, UINT64_MAX);

		updateUniformBuffer(currentFrame);

		vkResetFences(device, 1, &computeInFlightFences[currentFrame]);

		vkResetCommandBuffer(computeCommandBuffers[currentFrame], 0);
		recordComputeCommandBuffer(computeCommandBuffers[currentFrame]);

		VkSubmitInfo computeSubmitInfo = {};
		computeSubmitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
		computeSubmitInfo.commandBufferCount = 1;
		computeSubmitInfo.pCommandBuffers = &computeCommandBuffers[currentFrame];
		computeSubmitInfo.signalSemaphoreCount = 1;
		computeSubmitInfo.pSignalSemaphores = &computeFinishedSemaphores[currentFrame];

		if (vkQueueSubmit(computeQueue, 1, &computeSubmitInfo, computeInFlightFences[currentFrame]) != VK_SUCCESS)
		{
			throw std::runtime_error("Failed to submit compute command buffer.");
		}

		vkWaitForFences(device, 1, &inFlightFences[currentFrame], VK_TRUE, UINT64_MAX);

		ImGui::Render();

		uint32_t imageIndex;
		VkResult result = vkAcquireNextImageKHR(device, swapChain, UINT64_MAX, imageAquireSemaphores[currentFrame], VK_NULL_HANDLE, &imageIndex);

		if (result == VK_ERROR_OUT_OF_DATE_KHR)
		{
			recreateSwapchain();
			return;
		}
		else if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR)
		{
			throw std::runtime_error("Failed to aquire swap chain image.");
		}

		vkResetFences(device, 1, &inFlightFences[currentFrame]);

		vkResetCommandBuffer(commandBuffers[currentFrame], 0);
		recordCommandBuffer(commandBuffers[currentFrame], imageIndex);

		// What semaphores to wait on and for what stages
		VkSemaphore waitSemaphores[] = { computeFinishedSemaphores[currentFrame], imageAquireSemaphores[currentFrame] };
		VkPipelineStageFlags waitStages[] = { VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT };

		VkSubmitInfo graphicsSubmitInfo{};
		graphicsSubmitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
		graphicsSubmitInfo.commandBufferCount = 1;
		graphicsSubmitInfo.pCommandBuffers = &commandBuffers[currentFrame];
		graphicsSubmitInfo.waitSemaphoreCount = 2;
		graphicsSubmitInfo.pWaitSemaphores = waitSemaphores;
		graphicsSubmitInfo.pWaitDstStageMask = waitStages;
		graphicsSubmitInfo.signalSemaphoreCount = 1;
		graphicsSubmitInfo.pSignalSemaphores = &imageSubmitSemaphores[imageIndex];

		// VKRESULTDEVICELOST (undefined behavior on the gpu) Check out the substep stuff further
		if (vkQueueSubmit(graphicsQueue, 1, &graphicsSubmitInfo, inFlightFences[currentFrame]) != VK_SUCCESS)
		{
			throw std::runtime_error("Failed to submit draw command buffer.");
		}

		VkPresentInfoKHR presentInfo{};
		presentInfo.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
		presentInfo.waitSemaphoreCount = 1;
		presentInfo.pWaitSemaphores = &imageSubmitSemaphores[imageIndex];
		presentInfo.swapchainCount = 1;
		presentInfo.pSwapchains = &swapChain;
		presentInfo.pImageIndices = &imageIndex;

		result = vkQueuePresentKHR(presentQueue, &presentInfo);

		if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR || framebufferResized)
		{
			framebufferResized = false;
			recreateSwapchain();
		}
		else if (result != VK_SUCCESS)
		{
			throw std::runtime_error("Failed to present swap chain image.");
		}

		currentFrame = (currentFrame + 1) % MAX_FRAMES_IN_FLIGHT;
	}

	void updateUniformBuffer(uint32_t currentImage)
	{
		int width, height;
		glfwGetFramebufferSize(window, &width, &height);

		ParameterUBO pUBO{};
		pUBO.dx = dx;
		pUBO.invDx = 1.0f / dx;
		pUBO.dimensions = dimensions;
		pUBO.particleBlockDimensions = particleBlockDimensions;
		pUBO.particleBlocks = particleBlockDimensions * particleBlockDimensions;
		pUBO.gridBlockDimensions = gridBlockDimensions;
		pUBO.gridBlocks = gridBlockDimensions * gridBlockDimensions;
		pUBO.dt = pausedSimulation ? 0 : dt;
		pUBO.invDt = 1.0f / pUBO.dt;
		pUBO.speed = accel;
		pUBO.substeps = substeps;
		pUBO.staticFriction = staticFriction;
		pUBO.dynamicFriction = dynamicFriction;

		memcpy(parameterBuffers[currentImage].mapped, &pUBO, sizeof(pUBO));

		CameraUBO cUBO{};
		cUBO.invAspectRatio = (float)height / (float)width;
		cUBO.pos = cameraPos;
		cUBO.zoom = zoom;

		memcpy(cameraBuffers[currentImage].mapped, &cUBO, sizeof(cUBO));

		if (toolsManager->isDirty() && toolsManager->currentTool == &toolsManager->brushTool)
		{
			uil::BrushToolData data = std::get<1>(toolsManager->currentTool->getGPUData());

			memcpy(brushBuffers[currentImage].mapped, &data, sizeof(data));
		}

		if (toolsManager->isDirty() && toolsManager->currentTool == &toolsManager->eraserTool)
		{
			uil::EraserToolData data = std::get<2>(toolsManager->currentTool->getGPUData());

			memcpy(eraserBuffers[currentImage].mapped, &data, sizeof(data));
		}

		if (toolsManager->isDirty() && toolsManager->currentTool == &toolsManager->interactTool)
		{
			uil::InteractToolData data = std::get<3>(toolsManager->currentTool->getGPUData());

			memcpy(interactBuffers[currentImage].mapped, &data, sizeof(data));
		}
	}

	std::vector<const char*> getRequiredExtensions()
	{
		uint32_t glfwExtensionCount = 0;
		const char** glfwExtensions = glfwGetRequiredInstanceExtensions(&glfwExtensionCount);

		std::vector<const char*> extensions(glfwExtensions, glfwExtensions + glfwExtensionCount);

		if (enableValidationLayers)
		{
			extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
		}

		return extensions;
	}

	bool checkValidationLayerSupport()
	{
		uint32_t layerCount;
		vkEnumerateInstanceLayerProperties(&layerCount, nullptr);

		std::vector<VkLayerProperties> availableLayers(layerCount);
		vkEnumerateInstanceLayerProperties(&layerCount, availableLayers.data());

		for (const char* layerName : validationLayers)
		{
			bool layerFound = false;

			for (const auto& layerProperties : availableLayers)
			{
				if (strcmp(layerName, layerProperties.layerName) == 0)
				{
					layerFound = true;
					break;
				}
			}

			if (!layerFound)
			{
				return false;
			}
		}

		return true;
	}

	void setupDebugMessenger()
	{
		if (!enableValidationLayers)
			return;

		VkDebugUtilsMessengerCreateInfoEXT createInfo;
		populateDebugMessengerCreateInfo(createInfo);

		if (CreateDebugUtilsMessengerEXT(instance, &createInfo, nullptr, &debugMessenger) != VK_SUCCESS)
		{
			throw std::runtime_error("Failed to set up debug messenger.");
		}
	}

	void populateDebugMessengerCreateInfo(VkDebugUtilsMessengerCreateInfoEXT& createInfo)
	{
		createInfo = {};
		createInfo.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
		createInfo.messageSeverity =
			VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT |
			VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
			VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
		createInfo.messageType =
			VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
			VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
			VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
		createInfo.pfnUserCallback = debugCallback;
	}

	void createSurface()
	{
		if (glfwCreateWindowSurface(instance, window, nullptr, &surface) != VK_SUCCESS)
		{
			throw std::runtime_error("Failed to create window surface.");
		}
	}

	void createDevices()
	{
		deviceBuilder.surface = surface;
		deviceBuilder.instance = instance;
		deviceBuilder.deviceExtensions = deviceExtensions;
		deviceBuilder.validationLayers = validationLayers;

		deviceBuilder.addQueue(VK_QUEUE_GRAPHICS_BIT, 0, 1.0f, false);
		deviceBuilder.addQueue(VK_QUEUE_COMPUTE_BIT, VK_QUEUE_GRAPHICS_BIT, 1.0f, false);
		deviceBuilder.addQueue(0, 0, 1.0f, true);

		deviceBuilder.pickPhysicalDevice(physicalDevice);

		deviceBuilder.build(device, enableValidationLayers);

		bufferAllocator = { device, physicalDevice };

		deviceBuilder.getQueue(VK_QUEUE_GRAPHICS_BIT, 0, false, graphicsQueue);
		graphicsFamilyIndex = deviceBuilder.getQueueFamily(VK_QUEUE_GRAPHICS_BIT, 0, false);

		deviceBuilder.getQueue(VK_QUEUE_COMPUTE_BIT, VK_QUEUE_GRAPHICS_BIT, false, computeQueue);
		computeFamilyIndex = deviceBuilder.getQueueFamily(VK_QUEUE_COMPUTE_BIT, VK_QUEUE_GRAPHICS_BIT, false);

		deviceBuilder.getQueue(0, 0, true, presentQueue);
		presentFamilyIndex = deviceBuilder.getQueueFamily(0, 0, false);
	}

	static VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback
	(
		VkDebugUtilsMessageSeverityFlagBitsEXT messageSeverity,
		VkDebugUtilsMessageTypeFlagsEXT messageType,
		const VkDebugUtilsMessengerCallbackDataEXT* pCallbackData,
		void* pUserData
	)
	{
		std::cerr << "Validation layer: " << pCallbackData->pMessage << std::endl;

		return VK_FALSE;
	}

	VkSurfaceFormatKHR chooseSwapSurfaceFormat(const std::vector<VkSurfaceFormatKHR>& availableFormats)
	{
		for (const auto& availableFormat : availableFormats)
		{
			if (availableFormat.format == VK_FORMAT_B8G8R8A8_SRGB && availableFormat.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)
			{
				return availableFormat;
			}
		}

		return availableFormats[0];
	}

	VkPresentModeKHR chooseSwapPresentMode(const std::vector<VkPresentModeKHR>& availablePresentModes)
	{
		for (const auto& availablePresentMode : availablePresentModes)
		{
			if (availablePresentMode == VK_PRESENT_MODE_MAILBOX_KHR)
			{
				return availablePresentMode;
			}
		}

		return VK_PRESENT_MODE_FIFO_KHR;
	}

	VkExtent2D chooseSwapExtent(const VkSurfaceCapabilitiesKHR& capabilities)
	{
		if (capabilities.currentExtent.width != std::numeric_limits<uint32_t>::max())
		{
			return capabilities.currentExtent;
		}
		else
		{
			int width, height;
			glfwGetFramebufferSize(window, &width, &height);

			VkExtent2D actualExtent = {
				static_cast<uint32_t>(width),
				static_cast<uint32_t>(height)
			};

			actualExtent.width = std::clamp(actualExtent.width, capabilities.minImageExtent.width, capabilities.maxImageExtent.width);
			actualExtent.height = std::clamp(actualExtent.height, capabilities.minImageExtent.height, capabilities.maxImageExtent.height);

			return actualExtent;
		}
	}

	void createSwapChain()
	{
		ldl::DeviceBuilder::SwapChainSupportDetails swapChainSupport = deviceBuilder.querySwapChainSupport(physicalDevice);

		VkSurfaceFormatKHR surfaceFormat = chooseSwapSurfaceFormat(swapChainSupport.formats);
		VkPresentModeKHR presentMode = chooseSwapPresentMode(swapChainSupport.presentModes);
		VkExtent2D extent = chooseSwapExtent(swapChainSupport.capabilities);

		uint32_t imageCount = swapChainSupport.capabilities.minImageCount + 1;

		if (swapChainSupport.capabilities.maxImageCount > 0 && imageCount > swapChainSupport.capabilities.maxImageCount)
		{
			imageCount = swapChainSupport.capabilities.maxImageCount;
		}

		VkSwapchainCreateInfoKHR createInfo{};
		createInfo.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
		createInfo.surface = surface;

		createInfo.minImageCount = imageCount;
		createInfo.imageFormat = surfaceFormat.format;
		createInfo.imageColorSpace = surfaceFormat.colorSpace;
		createInfo.imageExtent = extent;
		createInfo.imageArrayLayers = 1;
		createInfo.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;

		if (graphicsFamilyIndex != presentFamilyIndex)
		{
			createInfo.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
			createInfo.queueFamilyIndexCount = 2;
			createInfo.pQueueFamilyIndices = std::vector<uint32_t>{ graphicsFamilyIndex, presentFamilyIndex }.data();
		}
		else
		{
			createInfo.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
			createInfo.queueFamilyIndexCount = 0;
			createInfo.pQueueFamilyIndices = nullptr;
		}

		createInfo.preTransform = swapChainSupport.capabilities.currentTransform;
		createInfo.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;

		createInfo.presentMode = presentMode;
		createInfo.clipped = VK_TRUE;

		createInfo.oldSwapchain = VK_NULL_HANDLE;

		if (vkCreateSwapchainKHR(device, &createInfo, nullptr, &swapChain) != VK_SUCCESS)
		{
			throw std::runtime_error("Failed to create swap chain.");
		}

		vkGetSwapchainImagesKHR(device, swapChain, &imageCount, nullptr);
		swapChainImages.resize(imageCount);
		vkGetSwapchainImagesKHR(device, swapChain, &imageCount, swapChainImages.data());

		swapChainImageFormat = surfaceFormat.format;
		swapChainExtent = extent;
	}

	void createSwapchainImageViews()
	{
		swapChainImageViews.resize(swapChainImages.size());

		for (size_t i = 0; i < swapChainImages.size(); i++)
		{
			createImageView(swapChainImages[i], swapChainImageViews[i], swapChainImageFormat);
		}
	}

	void createRenderPass()
	{
		VkAttachmentDescription colorAttachment{};
		colorAttachment.format = swapChainImageFormat;
		colorAttachment.samples = VK_SAMPLE_COUNT_1_BIT;

		colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
		colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

		colorAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
		colorAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;

		colorAttachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
		colorAttachment.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

		VkAttachmentReference colorAttachmentRef{};
		colorAttachmentRef.attachment = 0;
		colorAttachmentRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

		VkSubpassDescription subpass{};
		subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
		subpass.colorAttachmentCount = 1;
		subpass.pColorAttachments = &colorAttachmentRef;

		VkRenderPassCreateInfo renderPassInfo{};
		renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
		renderPassInfo.attachmentCount = 1;
		renderPassInfo.pAttachments = &colorAttachment;
		renderPassInfo.subpassCount = 1;
		renderPassInfo.pSubpasses = &subpass;

		VkSubpassDependency dependency{};
		dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
		dependency.dstSubpass = 0;
		dependency.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
		dependency.srcAccessMask = 0;
		dependency.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;;
		dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

		renderPassInfo.dependencyCount = 1;
		renderPassInfo.pDependencies = &dependency;

		if (vkCreateRenderPass(device, &renderPassInfo, nullptr, &renderPass) != VK_SUCCESS)
		{
			throw std::runtime_error("Failed to create render pass.");
		}
	}

	void createGraphicsDescriptors()
	{
		std::vector<dsl::DescriptorAllocator::PoolSizeRatio> sizes =
		{
			{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2.0f / 3.0f },
			{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1.0f / 3.0f }
		};

		graphicsDescriptorAllocator.initPool(device, MAX_FRAMES_IN_FLIGHT * 3, sizes);

		dsl::DescriptorLayoutBuilder builder{};
		builder.addBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
		builder.addBinding(1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
		builder.addBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);

		builder.build(device, VK_SHADER_STAGE_VERTEX_BIT, graphicsDescriptorSetLayout);

		std::vector<VkDescriptorSetLayout> layouts(MAX_FRAMES_IN_FLIGHT, graphicsDescriptorSetLayout);

		graphicsDescriptorSets.resize(MAX_FRAMES_IN_FLIGHT);
		graphicsDescriptorAllocator.allocate(device, layouts.data(), (uint32_t)MAX_FRAMES_IN_FLIGHT, graphicsDescriptorSets.data());

		for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++)
		{
			std::vector<VkWriteDescriptorSet> descriptorWrites(3);

			VkDescriptorBufferInfo parameterBufferInfo{};
			parameterBufferInfo.buffer = parameterBuffers[i].buffer;
			parameterBufferInfo.offset = 0;
			parameterBufferInfo.range = sizeof(ParameterUBO);

			descriptorWrites[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			descriptorWrites[0].dstSet = graphicsDescriptorSets[i];
			descriptorWrites[0].dstBinding = 0;
			descriptorWrites[0].dstArrayElement = 0;
			descriptorWrites[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
			descriptorWrites[0].descriptorCount = 1;
			descriptorWrites[0].pBufferInfo = &parameterBufferInfo;

			VkDescriptorBufferInfo cameraBufferInfo{};
			cameraBufferInfo.buffer = cameraBuffers[i].buffer;
			cameraBufferInfo.offset = 0;
			cameraBufferInfo.range = sizeof(CameraUBO);

			descriptorWrites[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			descriptorWrites[1].dstSet = graphicsDescriptorSets[i];
			descriptorWrites[1].dstBinding = 1;
			descriptorWrites[1].dstArrayElement = 0;
			descriptorWrites[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
			descriptorWrites[1].descriptorCount = 1;
			descriptorWrites[1].pBufferInfo = &cameraBufferInfo;

			VkDescriptorBufferInfo materialsBufferInfo{};
			materialsBufferInfo.buffer = materialsBuffer.buffer;
			materialsBufferInfo.offset = 0;
			materialsBufferInfo.range = sizeof(uil::MaterialLayout) * MAX_MATERIAL_COUNT;

			descriptorWrites[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			descriptorWrites[2].dstSet = graphicsDescriptorSets[i];
			descriptorWrites[2].dstBinding = 2;
			descriptorWrites[2].dstArrayElement = 0;
			descriptorWrites[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
			descriptorWrites[2].descriptorCount = 1;
			descriptorWrites[2].pBufferInfo = &materialsBufferInfo;

			vkUpdateDescriptorSets(device, (uint32_t)descriptorWrites.size(), descriptorWrites.data(), 0, nullptr);
		}


		std::vector<dsl::DescriptorAllocator::PoolSizeRatio> mapSizes =
		{
			{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2.0f / 2.0f }
		};

		mapDescriptorAllocator.initPool(device, 2 * MAX_FRAMES_IN_FLIGHT, mapSizes);

		dsl::DescriptorLayoutBuilder mapBuilder{};
		mapBuilder.addBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); // MR
		mapBuilder.addBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); // MW

		mapBuilder.build(device, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT, mapDescriptorSetLayout);

		std::vector<VkDescriptorSetLayout> mapLayouts(MAX_FRAMES_IN_FLIGHT, mapDescriptorSetLayout);

		mapDescriptorSets.resize(MAX_FRAMES_IN_FLIGHT);
		mapDescriptorAllocator.allocate(device, mapLayouts.data(), (uint32_t)MAX_FRAMES_IN_FLIGHT, mapDescriptorSets.data());

		for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++)
		{
			uint32_t binding = 0;
			std::array<VkWriteDescriptorSet, 2> descriptorWrites{};

			VkDescriptorBufferInfo mapBufferReadInfo{};
			mapBufferReadInfo.buffer = particleMapBuffers[i].buffer;
			mapBufferReadInfo.offset = 0;
			mapBufferReadInfo.range = sizeof(Map) * binCount;

			binding = 0;
			descriptorWrites[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			descriptorWrites[binding].dstSet = mapDescriptorSets[i];
			descriptorWrites[binding].dstBinding = binding;
			descriptorWrites[binding].dstArrayElement = 0;
			descriptorWrites[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
			descriptorWrites[binding].descriptorCount = 1;
			descriptorWrites[binding].pBufferInfo = &mapBufferReadInfo;

			VkDescriptorBufferInfo mapBufferWriteInfo{};
			mapBufferWriteInfo.buffer = particleMapBuffers[(i + 1) % MAX_FRAMES_IN_FLIGHT].buffer;
			mapBufferWriteInfo.offset = 0;
			mapBufferWriteInfo.range = sizeof(Map) * binCount;

			binding = 1;
			descriptorWrites[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			descriptorWrites[binding].dstSet = mapDescriptorSets[i];
			descriptorWrites[binding].dstBinding = binding;
			descriptorWrites[binding].dstArrayElement = 0;
			descriptorWrites[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
			descriptorWrites[binding].descriptorCount = 1;
			descriptorWrites[binding].pBufferInfo = &mapBufferWriteInfo;

			vkUpdateDescriptorSets(device, descriptorWrites.size(), descriptorWrites.data(), 0, nullptr);
		}

		std::vector<dsl::DescriptorAllocator::PoolSizeRatio> binSizes =
		{
			{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2.0f / 2.0f }
		};

		binDescriptorAllocator.initPool(device, 2 * MAX_FRAMES_IN_FLIGHT, binSizes);

		dsl::DescriptorLayoutBuilder binBuilder{};
		binBuilder.addBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); // BR
		binBuilder.addBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); // BW

		binBuilder.build(device, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT, binDescriptorSetLayout);

		std::vector<VkDescriptorSetLayout> binLayouts(MAX_FRAMES_IN_FLIGHT, binDescriptorSetLayout);

		binDescriptorSets.resize(MAX_FRAMES_IN_FLIGHT);
		binDescriptorAllocator.allocate(device, binLayouts.data(), (uint32_t)MAX_FRAMES_IN_FLIGHT, binDescriptorSets.data());

		for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++)
		{
			uint32_t binding = 0;
			std::array<VkWriteDescriptorSet, 2> descriptorWrites{};

			VkDescriptorBufferInfo binBufferReadInfo{};
			binBufferReadInfo.buffer = binBuffers[i].buffer;
			binBufferReadInfo.offset = 0;
			binBufferReadInfo.range = sizeof(Bin) * binCount;

			binding = 0;
			descriptorWrites[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			descriptorWrites[binding].dstSet = binDescriptorSets[i];
			descriptorWrites[binding].dstBinding = binding;
			descriptorWrites[binding].dstArrayElement = 0;
			descriptorWrites[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
			descriptorWrites[binding].descriptorCount = 1;
			descriptorWrites[binding].pBufferInfo = &binBufferReadInfo;

			VkDescriptorBufferInfo BinBufferWriteInfo{};
			BinBufferWriteInfo.buffer = binBuffers[(i + 1) % MAX_FRAMES_IN_FLIGHT].buffer;
			BinBufferWriteInfo.offset = 0;
			BinBufferWriteInfo.range = sizeof(Bin) * binCount;

			binding = 1;
			descriptorWrites[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			descriptorWrites[binding].dstSet = binDescriptorSets[i];
			descriptorWrites[binding].dstBinding = binding;
			descriptorWrites[binding].dstArrayElement = 0;
			descriptorWrites[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
			descriptorWrites[binding].descriptorCount = 1;
			descriptorWrites[binding].pBufferInfo = &BinBufferWriteInfo;

			vkUpdateDescriptorSets(device, descriptorWrites.size(), descriptorWrites.data(), 0, nullptr);
		}
	}

	void createGraphicsPipeline()
	{
		auto vertShaderCode = readFile("../shaders/shader.vert.spv");
		auto fragShaderCode = readFile("../shaders/shader.frag.spv");

		VkShaderModule vertShaderModule = createShaderModule(vertShaderCode);
		VkShaderModule fragShaderModule = createShaderModule(fragShaderCode);

		VkPipelineShaderStageCreateInfo vertShaderStageInfo{};
		vertShaderStageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
		vertShaderStageInfo.stage = VK_SHADER_STAGE_VERTEX_BIT;
		vertShaderStageInfo.module = vertShaderModule;
		vertShaderStageInfo.pName = "main";
		vertShaderStageInfo.pSpecializationInfo = nullptr;

		VkPipelineShaderStageCreateInfo fragShaderStageInfo{};
		fragShaderStageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
		fragShaderStageInfo.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
		fragShaderStageInfo.module = fragShaderModule;
		fragShaderStageInfo.pName = "main";
		fragShaderStageInfo.pSpecializationInfo = nullptr;

		VkPipelineShaderStageCreateInfo shaderStages[] = { vertShaderStageInfo, fragShaderStageInfo };

		std::vector<VkDynamicState> dynamicStates =
		{
			VK_DYNAMIC_STATE_VIEWPORT,
			VK_DYNAMIC_STATE_SCISSOR
		};

		VkPipelineDynamicStateCreateInfo dynamicState{};
		dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
		dynamicState.dynamicStateCount = static_cast<uint32_t>(dynamicStates.size());
		dynamicState.pDynamicStates = dynamicStates.data();

		VkPipelineVertexInputStateCreateInfo vertexInputInfo{};
		vertexInputInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

		//auto bindingDescription = Particle::getBindingDescription();
		//auto attributeDescriptions = Particle::getAttributeDescriptions();

		vertexInputInfo.vertexBindingDescriptionCount = 0;
		vertexInputInfo.pVertexBindingDescriptions = nullptr;
		vertexInputInfo.vertexAttributeDescriptionCount = 0;
		vertexInputInfo.pVertexAttributeDescriptions = nullptr;

		VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
		inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
		inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
		inputAssembly.primitiveRestartEnable = VK_FALSE;

		VkViewport viewPort{};
		viewPort.x = 0.0f;
		viewPort.y = 0.0f;
		viewPort.width = (float)swapChainExtent.width;
		viewPort.height = (float)swapChainExtent.height;
		viewPort.minDepth = 0.0f;
		viewPort.maxDepth = 1.0f;

		VkPipelineViewportStateCreateInfo viewportState{};
		viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
		viewportState.viewportCount = 1;
		viewportState.scissorCount = 1;

		VkPipelineRasterizationStateCreateInfo rasterizer{};
		rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
		rasterizer.depthClampEnable = VK_FALSE;
		rasterizer.rasterizerDiscardEnable = VK_FALSE;
		rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
		rasterizer.lineWidth = 1.0f;

		rasterizer.cullMode = VK_CULL_MODE_BACK_BIT;
		rasterizer.frontFace = VK_FRONT_FACE_CLOCKWISE;

		rasterizer.depthBiasEnable = VK_FALSE;
		rasterizer.depthBiasConstantFactor = 0.0f;
		rasterizer.depthBiasClamp = 0.0f;
		rasterizer.depthBiasSlopeFactor = 0.0f;

		VkPipelineMultisampleStateCreateInfo multisampling{};
		multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
		multisampling.sampleShadingEnable = VK_FALSE;
		multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
		multisampling.minSampleShading = 1.0f;
		multisampling.pSampleMask = nullptr;
		multisampling.alphaToCoverageEnable = VK_FALSE;
		multisampling.alphaToOneEnable = VK_FALSE;

		VkPipelineColorBlendAttachmentState colorBlendAttachment{};
		colorBlendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
		colorBlendAttachment.blendEnable = VK_TRUE;
		colorBlendAttachment.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
		colorBlendAttachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
		colorBlendAttachment.colorBlendOp = VK_BLEND_OP_ADD;
		colorBlendAttachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
		colorBlendAttachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
		colorBlendAttachment.alphaBlendOp = VK_BLEND_OP_ADD;

		VkPipelineColorBlendStateCreateInfo colorBlending{};
		colorBlending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
		colorBlending.logicOpEnable = VK_FALSE;
		colorBlending.logicOp = VK_LOGIC_OP_COPY;
		colorBlending.attachmentCount = 1;
		colorBlending.pAttachments = &colorBlendAttachment;
		colorBlending.blendConstants[0] = 0.0f;
		colorBlending.blendConstants[1] = 0.0f;
		colorBlending.blendConstants[2] = 0.0f;
		colorBlending.blendConstants[3] = 0.0f;

		std::vector<VkDescriptorSetLayout> descriptorSetLayouts{ graphicsDescriptorSetLayout, mapDescriptorSetLayout, binDescriptorSetLayout };

		VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
		pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
		pipelineLayoutInfo.setLayoutCount = static_cast<uint32_t>(descriptorSetLayouts.size());
		pipelineLayoutInfo.pSetLayouts = descriptorSetLayouts.data();

		if (vkCreatePipelineLayout(device, &pipelineLayoutInfo, nullptr, &graphicsPipelineLayout) != VK_SUCCESS)
		{
			throw std::runtime_error("Failed to create graphics pipeline layout.");
		}

		VkGraphicsPipelineCreateInfo pipelineInfo{};
		pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
		pipelineInfo.stageCount = 2;
		pipelineInfo.pStages = shaderStages;

		pipelineInfo.pVertexInputState = &vertexInputInfo;
		pipelineInfo.pInputAssemblyState = &inputAssembly;
		pipelineInfo.pViewportState = &viewportState;
		pipelineInfo.pRasterizationState = &rasterizer;
		pipelineInfo.pMultisampleState = &multisampling;
		pipelineInfo.pColorBlendState = &colorBlending;
		pipelineInfo.pDepthStencilState = nullptr;
		pipelineInfo.pDynamicState = &dynamicState;

		pipelineInfo.layout = graphicsPipelineLayout;
		pipelineInfo.renderPass = renderPass;
		pipelineInfo.subpass = 0;

		pipelineInfo.basePipelineHandle = VK_NULL_HANDLE;
		pipelineInfo.basePipelineIndex = -1;

		if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &graphicsPipeline) != VK_SUCCESS)
		{
			throw std::runtime_error("Failed to create graphics pipeline.");
		}

		vkDestroyShaderModule(device, fragShaderModule, nullptr);
		vkDestroyShaderModule(device, vertShaderModule, nullptr);
	}

	void createComputeDescriptors()
	{
		std::vector<dsl::DescriptorAllocator::PoolSizeRatio> substepSizes =
		{
			{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 12.0f / 12.0f }
		};

		substepComputeDescriptorAllocator.initPool(device, 2 * 12, substepSizes);

		dsl::DescriptorLayoutBuilder substepBuilder{};
		substepBuilder.addBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); // V
		substepBuilder.addBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); // H
		substepBuilder.addBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); // BC
		substepBuilder.addBinding(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); // BO
		substepBuilder.addBinding(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); // ID
		substepBuilder.addBinding(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); // MAT
		substepBuilder.addBinding(6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); // GBF
		substepBuilder.addBinding(7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); // PBOR
		substepBuilder.addBinding(8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); // CH
		substepBuilder.addBinding(9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); // GBO
		substepBuilder.addBinding(10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); // CO
		substepBuilder.addBinding(11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); // STR

		substepBuilder.build(device, VK_SHADER_STAGE_COMPUTE_BIT, substepComputeDescriptorSetLayout);

		std::vector<VkDescriptorSetLayout> substepLayouts(2, substepComputeDescriptorSetLayout);

		substepDescriptorSets.resize(2);
		substepComputeDescriptorAllocator.allocate(device, substepLayouts.data(), 2, substepDescriptorSets.data());

		for (size_t i = 0; i < 2; i++)
		{
			uint32_t binding = 0;
			std::array<VkWriteDescriptorSet, 12> descriptorWrites{};

			VkDescriptorBufferInfo vBufferInfo{};
			vBufferInfo.buffer = vBuffer.buffer;
			vBufferInfo.offset = 0;
			vBufferInfo.range = sizeof(glm::vec2) * nodeCount;

			binding = 0;
			descriptorWrites[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			descriptorWrites[binding].dstSet = substepDescriptorSets[i];
			descriptorWrites[binding].dstBinding = binding;
			descriptorWrites[binding].dstArrayElement = 0;
			descriptorWrites[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
			descriptorWrites[binding].descriptorCount = 1;
			descriptorWrites[binding].pBufferInfo = &vBufferInfo;

			VkDescriptorBufferInfo histogramBufferInfo{};
			histogramBufferInfo.buffer = histogramBuffer.buffer;
			histogramBufferInfo.offset = 0;
			histogramBufferInfo.range = sizeof(uint32_t) * paddedGridBlockCount;

			binding = 1;
			descriptorWrites[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			descriptorWrites[binding].dstSet = substepDescriptorSets[i];
			descriptorWrites[binding].dstBinding = binding;
			descriptorWrites[binding].dstArrayElement = 0;
			descriptorWrites[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
			descriptorWrites[binding].descriptorCount = 1;
			descriptorWrites[binding].pBufferInfo = &histogramBufferInfo;

			VkDescriptorBufferInfo binCountBufferInfo{};
			binCountBufferInfo.buffer = binCountBuffer.buffer;
			binCountBufferInfo.offset = 0;
			binCountBufferInfo.range = sizeof(uint32_t) * paddedGridBlockCount;

			binding = 2;
			descriptorWrites[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			descriptorWrites[binding].dstSet = substepDescriptorSets[i];
			descriptorWrites[binding].dstBinding = binding;
			descriptorWrites[binding].dstArrayElement = 0;
			descriptorWrites[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
			descriptorWrites[binding].descriptorCount = 1;
			descriptorWrites[binding].pBufferInfo = &binCountBufferInfo;

			VkDescriptorBufferInfo binOffsetsBufferInfo{};
			binOffsetsBufferInfo.buffer = binOffsetsBuffer.buffer;
			binOffsetsBufferInfo.offset = 0;
			binOffsetsBufferInfo.range = sizeof(uint32_t) * paddedGridBlockCount;

			binding = 3;
			descriptorWrites[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			descriptorWrites[binding].dstSet = substepDescriptorSets[i];
			descriptorWrites[binding].dstBinding = binding;
			descriptorWrites[binding].dstArrayElement = 0;
			descriptorWrites[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
			descriptorWrites[binding].descriptorCount = 1;
			descriptorWrites[binding].pBufferInfo = &binOffsetsBufferInfo;

			VkDescriptorBufferInfo indirectDispatchBufferInfo{};
			indirectDispatchBufferInfo.buffer = indirectDispatchBuffer.buffer;
			indirectDispatchBufferInfo.offset = 0;
			indirectDispatchBufferInfo.range = sizeof(IndirectDispatchData);

			binding = 4;
			descriptorWrites[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			descriptorWrites[binding].dstSet = substepDescriptorSets[i];
			descriptorWrites[binding].dstBinding = binding;
			descriptorWrites[binding].dstArrayElement = 0;
			descriptorWrites[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
			descriptorWrites[binding].descriptorCount = 1;
			descriptorWrites[binding].pBufferInfo = &indirectDispatchBufferInfo;

			VkDescriptorBufferInfo materialsBufferInfo{};
			materialsBufferInfo.buffer = materialsBuffer.buffer;
			materialsBufferInfo.offset = 0;
			materialsBufferInfo.range = sizeof(uil::MaterialLayout) * MAX_MATERIAL_COUNT;

			binding = 5;
			descriptorWrites[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			descriptorWrites[binding].dstSet = substepDescriptorSets[i];
			descriptorWrites[binding].dstBinding = binding;
			descriptorWrites[binding].dstArrayElement = 0;
			descriptorWrites[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
			descriptorWrites[binding].descriptorCount = 1;
			descriptorWrites[binding].pBufferInfo = &materialsBufferInfo;

			VkDescriptorBufferInfo gridBlockFlagBufferInfo{};
			gridBlockFlagBufferInfo.buffer = gridBlockFlagBuffer.buffer;
			gridBlockFlagBufferInfo.offset = 0;
			gridBlockFlagBufferInfo.range = sizeof(uint32_t) * paddedGridBlockCount;

			binding = 6;
			descriptorWrites[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			descriptorWrites[binding].dstSet = substepDescriptorSets[i];
			descriptorWrites[binding].dstBinding = binding;
			descriptorWrites[binding].dstArrayElement = 0;
			descriptorWrites[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
			descriptorWrites[binding].descriptorCount = 1;
			descriptorWrites[binding].pBufferInfo = &gridBlockFlagBufferInfo;

			VkDescriptorBufferInfo particleBlockOffsetBufferInfo{};
			particleBlockOffsetBufferInfo.buffer = particleBlockOffsetBuffer.buffer;
			particleBlockOffsetBufferInfo.offset = 0;
			particleBlockOffsetBufferInfo.range = sizeof(uint32_t) * paddedGridBlockCount;

			binding = 7;
			descriptorWrites[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			descriptorWrites[binding].dstSet = substepDescriptorSets[i];
			descriptorWrites[binding].dstBinding = binding;
			descriptorWrites[binding].dstArrayElement = 0;
			descriptorWrites[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
			descriptorWrites[binding].descriptorCount = 1;
			descriptorWrites[binding].pBufferInfo = &particleBlockOffsetBufferInfo;

			VkDescriptorBufferInfo cellHistogramBufferInfo{};
			cellHistogramBufferInfo.buffer = cellHistogramBuffer.buffer;
			cellHistogramBufferInfo.offset = 0;
			cellHistogramBufferInfo.range = sizeof(uint32_t) * nodeCount;

			binding = 8;
			descriptorWrites[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			descriptorWrites[binding].dstSet = substepDescriptorSets[i];
			descriptorWrites[binding].dstBinding = binding;
			descriptorWrites[binding].dstArrayElement = 0;
			descriptorWrites[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
			descriptorWrites[binding].descriptorCount = 1;
			descriptorWrites[binding].pBufferInfo = &cellHistogramBufferInfo;

			VkDescriptorBufferInfo gridBlockOffsetBufferInfo{};
			gridBlockOffsetBufferInfo.buffer = gridBlockOffsetBuffer.buffer;
			gridBlockOffsetBufferInfo.offset = 0;
			gridBlockOffsetBufferInfo.range = sizeof(uint32_t) * paddedGridBlockCount;

			binding = 9;
			descriptorWrites[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			descriptorWrites[binding].dstSet = substepDescriptorSets[i];
			descriptorWrites[binding].dstBinding = binding;
			descriptorWrites[binding].dstArrayElement = 0;
			descriptorWrites[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
			descriptorWrites[binding].descriptorCount = 1;
			descriptorWrites[binding].pBufferInfo = &gridBlockOffsetBufferInfo;

			VkDescriptorBufferInfo cellOffsetBufferInfo{};
			cellOffsetBufferInfo.buffer = cellOffsetBuffer.buffer;
			cellOffsetBufferInfo.offset = 0;
			cellOffsetBufferInfo.range = sizeof(uint32_t) * nodeCount;

			binding = 10;
			descriptorWrites[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			descriptorWrites[binding].dstSet = substepDescriptorSets[i];
			descriptorWrites[binding].dstBinding = binding;
			descriptorWrites[binding].dstArrayElement = 0;
			descriptorWrites[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
			descriptorWrites[binding].descriptorCount = 1;
			descriptorWrites[binding].pBufferInfo = &cellOffsetBufferInfo;

			VkDescriptorBufferInfo strBufferInfo{};
			strBufferInfo.buffer = strBuffer.buffer;
			strBufferInfo.offset = 0;
			strBufferInfo.range = sizeof(float) * nodeCount;

			binding = 11;
			descriptorWrites[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			descriptorWrites[binding].dstSet = substepDescriptorSets[i];
			descriptorWrites[binding].dstBinding = binding;
			descriptorWrites[binding].dstArrayElement = 0;
			descriptorWrites[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
			descriptorWrites[binding].descriptorCount = 1;
			descriptorWrites[binding].pBufferInfo = &strBufferInfo;

			vkUpdateDescriptorSets(device, descriptorWrites.size(), descriptorWrites.data(), 0, nullptr);
		}

		std::vector<dsl::DescriptorAllocator::PoolSizeRatio> frameSizes =
		{
			{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4.0f / 4.0f }
		};
		
		frameComputeDescriptorAllocator.initPool(device, 4 * MAX_FRAMES_IN_FLIGHT, frameSizes);

		dsl::DescriptorLayoutBuilder frameBuilder{};
		frameBuilder.addBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER); // PUBO
		frameBuilder.addBinding(1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER); // BUBO
		frameBuilder.addBinding(2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER); // EUBO
		frameBuilder.addBinding(3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER); // IUBO

		frameBuilder.build(device, VK_SHADER_STAGE_COMPUTE_BIT, frameComputeDescriptorSetLayout);

		std::vector<VkDescriptorSetLayout> frameLayouts(MAX_FRAMES_IN_FLIGHT, frameComputeDescriptorSetLayout);

		frameDescriptorSets.resize(MAX_FRAMES_IN_FLIGHT);
		frameComputeDescriptorAllocator.allocate(device, frameLayouts.data(), (uint32_t)MAX_FRAMES_IN_FLIGHT, frameDescriptorSets.data());

		for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++)
		{
			uint32_t binding = 0;
			std::array<VkWriteDescriptorSet, 4> descriptorWrites{};

			VkDescriptorBufferInfo parameterUniformBufferInfo{};
			parameterUniformBufferInfo.buffer = parameterBuffers[i].buffer;
			parameterUniformBufferInfo.offset = 0;
			parameterUniformBufferInfo.range = sizeof(ParameterUBO);

			binding = 0;
			descriptorWrites[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			descriptorWrites[binding].dstSet = frameDescriptorSets[i];
			descriptorWrites[binding].dstBinding = binding;
			descriptorWrites[binding].dstArrayElement = 0;
			descriptorWrites[binding].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
			descriptorWrites[binding].descriptorCount = 1;
			descriptorWrites[binding].pBufferInfo = &parameterUniformBufferInfo;

			VkDescriptorBufferInfo brushUniformBufferInfo{};
			brushUniformBufferInfo.buffer = brushBuffers[i].buffer;
			brushUniformBufferInfo.offset = 0;
			brushUniformBufferInfo.range = sizeof(uil::BrushToolData);

			binding = 1;
			descriptorWrites[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			descriptorWrites[binding].dstSet = frameDescriptorSets[i];
			descriptorWrites[binding].dstBinding = binding;
			descriptorWrites[binding].dstArrayElement = 0;
			descriptorWrites[binding].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
			descriptorWrites[binding].descriptorCount = 1;
			descriptorWrites[binding].pBufferInfo = &brushUniformBufferInfo;

			VkDescriptorBufferInfo eraserUniformBufferInfo{};
			eraserUniformBufferInfo.buffer = eraserBuffers[i].buffer;
			eraserUniformBufferInfo.offset = 0;
			eraserUniformBufferInfo.range = sizeof(uil::EraserToolData);

			binding = 2;
			descriptorWrites[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			descriptorWrites[binding].dstSet = frameDescriptorSets[i];
			descriptorWrites[binding].dstBinding = binding;
			descriptorWrites[binding].dstArrayElement = 0;
			descriptorWrites[binding].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
			descriptorWrites[binding].descriptorCount = 1;
			descriptorWrites[binding].pBufferInfo = &eraserUniformBufferInfo;

			VkDescriptorBufferInfo interactUniformBufferInfo{};
			interactUniformBufferInfo.buffer = interactBuffers[i].buffer;
			interactUniformBufferInfo.offset = 0;
			interactUniformBufferInfo.range = sizeof(uil::InteractToolData);

			binding = 3;
			descriptorWrites[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			descriptorWrites[binding].dstSet = frameDescriptorSets[i];
			descriptorWrites[binding].dstBinding = binding;
			descriptorWrites[binding].dstArrayElement = 0;
			descriptorWrites[binding].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
			descriptorWrites[binding].descriptorCount = 1;
			descriptorWrites[binding].pBufferInfo = &interactUniformBufferInfo;

			vkUpdateDescriptorSets(device, descriptorWrites.size(), descriptorWrites.data(), 0, nullptr);
		}
	}

	void createComputePipelines()
	{
		auto g2pCode = readFile("../shaders/g2p.comp.spv");
		auto processhistogramCode = readFile("../shaders/processhistogram.comp.spv");
		auto cellsumCode = readFile("../shaders/cellsum.comp.spv");
		auto scatterCode = readFile("../shaders/scatter.comp.spv");
		auto indirectsetupCode = readFile("../shaders/indirectsetup.comp.spv");
		auto clearhistogramCode = readFile("../shaders/clearhistogram.comp.spv");
		auto p2gCode = readFile("../shaders/p2g.comp.spv");
		auto registerparticlesCode = readFile("../shaders/registerparticles.comp.spv");
		auto eraseparticlesCode = readFile("../shaders/eraseparticles.comp.spv");
		auto interactCode = readFile("../shaders/interact.comp.spv");
		auto mapscatterCode = readFile("../shaders/mapscatter.comp.spv");

		std::vector<VkShaderModule> shaderModules =
		{
			createShaderModule(g2pCode),
			createShaderModule(processhistogramCode),
			createShaderModule(cellsumCode),
			createShaderModule(scatterCode),
			createShaderModule(indirectsetupCode),
			createShaderModule(clearhistogramCode),
			createShaderModule(p2gCode),
			createShaderModule(registerparticlesCode),
			createShaderModule(eraseparticlesCode),
			createShaderModule(interactCode),
			createShaderModule(mapscatterCode)
		};

		std::vector<VkPipelineShaderStageCreateInfo> stageInfos{};
		for (VkShaderModule& module : shaderModules)
		{
			VkPipelineShaderStageCreateInfo computeStageInfo{};
			computeStageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
			computeStageInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
			computeStageInfo.module = module;
			computeStageInfo.pName = "main";

			stageInfos.push_back(computeStageInfo);
		}

		std::vector<VkDescriptorSetLayout> setLayouts{
			substepComputeDescriptorSetLayout,
			frameComputeDescriptorSetLayout,
			mapDescriptorSetLayout,
			binDescriptorSetLayout
		};

		VkPushConstantRange push_constant;
		push_constant.offset = 0;
		push_constant.size = sizeof(PushConstants);
		push_constant.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

		VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
		pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
		pipelineLayoutInfo.setLayoutCount = (uint32_t)setLayouts.size();
		pipelineLayoutInfo.pSetLayouts = setLayouts.data();
		pipelineLayoutInfo.pushConstantRangeCount = 1;
		pipelineLayoutInfo.pPushConstantRanges = &push_constant; // Remember if i ever want to use push constants

		if (vkCreatePipelineLayout(device, &pipelineLayoutInfo, nullptr, &computePipelineLayout) != VK_SUCCESS)
		{
			throw std::runtime_error("Failed to create compute pipeline layout.");
		}

		std::vector<VkComputePipelineCreateInfo> pipelineInfos{};

		for (VkPipelineShaderStageCreateInfo& stageInfo : stageInfos)
		{
			VkComputePipelineCreateInfo pipelineInfo{};
			pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
			pipelineInfo.layout = computePipelineLayout;
			pipelineInfo.stage = stageInfo;

			pipelineInfos.push_back(pipelineInfo);
		}

		std::vector<VkPipeline> pipelines(shaderModules.size());
		if (vkCreateComputePipelines(device, VK_NULL_HANDLE, pipelineInfos.size(), pipelineInfos.data(), nullptr, pipelines.data()) != VK_SUCCESS)
		{
			throw std::runtime_error("Failed to create compute pipelines.");
		}

		g2pComputePipeline = pipelines[0];
		processhistogramComputePipeline = pipelines[1];
		cellsumComputePipeline = pipelines[2];
		scatterComputePipeline = pipelines[3];
		indirectsetupComputePipeline = pipelines[4];
		clearhistogramComputePipeline = pipelines[5];
		p2gComputePipeline = pipelines[6];
		registerparticlesComputePipeline = pipelines[7];
		eraseparticlesComputePipeline = pipelines[8];
		interactComputePipeline = pipelines[9];
		mapscatterComputePipeline = pipelines[10];

		for (VkShaderModule& module : shaderModules)
		{
			vkDestroyShaderModule(device, module, nullptr);
		}
	}

	void createFrameBuffers()
	{
		swapChainFramebuffers.resize(swapChainImageViews.size());

		for (size_t i = 0; i < swapChainImageViews.size(); i++)
		{
			VkImageView attachments[] =
			{
				swapChainImageViews[i]
			};

			VkFramebufferCreateInfo framebufferInfo{};
			framebufferInfo.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
			framebufferInfo.renderPass = renderPass;
			framebufferInfo.attachmentCount = 1;
			framebufferInfo.pAttachments = attachments;
			framebufferInfo.width = swapChainExtent.width;
			framebufferInfo.height = swapChainExtent.height;
			framebufferInfo.layers = 1;

			if (vkCreateFramebuffer(device, &framebufferInfo, nullptr, &swapChainFramebuffers[i]) != VK_SUCCESS)
			{
				throw std::runtime_error("Failed to create frameBuffer.");
			}
		}
	}

	void createCommandPools()
	{
		createCommandPool(graphicsFamilyIndex, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, &graphicsCommandPool);
		createCommandPool(graphicsFamilyIndex, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, &transientGraphicsCommandPool);

		createCommandPool(computeFamilyIndex, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, &computeCommandPool);
		createCommandPool(computeFamilyIndex, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, &transientComputeCommandPool);
	}

	void createCommandPool(uint32_t queueFamilyIndex, VkCommandPoolCreateFlags flags, VkCommandPool* commandPool)
	{
		VkCommandPoolCreateInfo poolInfo{};
		poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
		poolInfo.flags = flags;
		poolInfo.queueFamilyIndex = queueFamilyIndex;

		if (vkCreateCommandPool(device, &poolInfo, nullptr, commandPool) != VK_SUCCESS)
		{
			throw std::runtime_error("Failed to create command pool.");
		}
	}

	void createCommandBuffers()
	{
		commandBuffers.resize(MAX_FRAMES_IN_FLIGHT);

		VkCommandBufferAllocateInfo allocInfo{};
		allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
		allocInfo.commandPool = graphicsCommandPool;
		allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		allocInfo.commandBufferCount = (uint32_t)commandBuffers.size();

		if (vkAllocateCommandBuffers(device, &allocInfo, commandBuffers.data()) != VK_SUCCESS)
		{
			throw std::runtime_error("Failed to allocate command buffers.");
		}
	}

	void createComputeCommandBuffers()
	{
		computeCommandBuffers.resize(MAX_FRAMES_IN_FLIGHT);

		VkCommandBufferAllocateInfo allocInfo{};
		allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
		allocInfo.commandPool = computeCommandPool; // Probably change this for future async compute
		allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		allocInfo.commandBufferCount = (uint32_t)commandBuffers.size();

		if (vkAllocateCommandBuffers(device, &allocInfo, computeCommandBuffers.data()) != VK_SUCCESS)
		{
			throw std::runtime_error("Failed to allovate compute command buffers.");
		}
	}

	void recordCommandBuffer(VkCommandBuffer commandBuffer, uint32_t imageIndex)
	{
		VkCommandBufferBeginInfo beginInfo{};
		beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
		beginInfo.flags = 0;
		beginInfo.pInheritanceInfo = nullptr;

		if (vkBeginCommandBuffer(commandBuffer, &beginInfo) != VK_SUCCESS)
		{
			throw std::runtime_error("Failed to begin recording command buffer.");
		}

		VkRenderPassBeginInfo renderPassInfo{};
		renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
		renderPassInfo.renderPass = renderPass;
		renderPassInfo.framebuffer = swapChainFramebuffers[imageIndex];
		renderPassInfo.renderArea.offset = { 0, 0 };
		renderPassInfo.renderArea.extent = swapChainExtent;

		VkClearValue clearColor = { {{0.0f, 0.0f, 0.0f, 1.0f}} };
		renderPassInfo.clearValueCount = 1;
		renderPassInfo.pClearValues = &clearColor;

		vkCmdBeginRenderPass(commandBuffer, &renderPassInfo, VK_SUBPASS_CONTENTS_INLINE);

		vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, graphicsPipelineLayout, 0, 1, &graphicsDescriptorSets[currentFrame], 0, nullptr);
		vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, graphicsPipelineLayout, 1, 1, &mapDescriptorSets[currentMap], 0, nullptr);
		vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, graphicsPipelineLayout, 2, 1, &binDescriptorSets[currentBin], 0, nullptr);

		vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, graphicsPipeline);

		VkViewport viewPort{};
		viewPort.x = 0.0f;
		viewPort.y = 0.0f;
		viewPort.width = static_cast<float>(swapChainExtent.width);
		viewPort.height = static_cast<float>(swapChainExtent.height);
		viewPort.minDepth = 0.0f;
		viewPort.maxDepth = 1.0f;
		vkCmdSetViewport(commandBuffer, 0, 1, &viewPort);

		VkRect2D scissor{};
		scissor.offset = { 0, 0 };
		scissor.extent = swapChainExtent;
		vkCmdSetScissor(commandBuffer, 0, 1, &scissor);

		vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, graphicsPipeline);

		vkCmdDrawIndirect(commandBuffer, indirectDispatchBuffer.buffer, 3 * sizeof(uint32_t), 1, 0);

		ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), commandBuffer);

		vkCmdEndRenderPass(commandBuffer);

		if (vkEndCommandBuffer(commandBuffer) != VK_SUCCESS)
		{
			throw std::runtime_error("Failed to record command buffer.");
		}
	}

	void recordComputeCommandBuffer(VkCommandBuffer commandBuffer)
	{
		VkCommandBufferBeginInfo beginInfo{};
		beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
		beginInfo.flags = 0;
		beginInfo.pInheritanceInfo = nullptr;

		if (vkBeginCommandBuffer(commandBuffer, &beginInfo) != VK_SUCCESS)
		{
			throw std::runtime_error("Failed to begin recording compute command buffer.");
		}

		VkMemoryBarrier computeToComputeBarrier{};
		computeToComputeBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
		computeToComputeBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
		computeToComputeBarrier.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;

		VkMemoryBarrier computeToIndirectBarrier{};
		computeToIndirectBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
		computeToIndirectBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
		computeToIndirectBarrier.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;

		VkMemoryBarrier transferToComputeBarrier{};
		transferToComputeBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
		transferToComputeBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
		transferToComputeBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

		if (materialsManager->isDirty())
		{
			materialsManager->setClean();

			VkBufferCopy copyRegion{};
			copyRegion.srcOffset = 0;
			copyRegion.dstOffset = 0;
			copyRegion.size = sizeof(uil::MaterialLayout) * MAX_MATERIAL_COUNT;
			vkCmdCopyBuffer(commandBuffer, materialStagingBuffer.buffer, materialsBuffer.buffer, 1, &copyRegion);

			vkCmdPipelineBarrier(commandBuffer,
				VK_PIPELINE_STAGE_TRANSFER_BIT,
				VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
				0,
				1, &transferToComputeBarrier,
				0, nullptr,
				0, nullptr
			);
		}

		vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computePipelineLayout, 1, 1, &frameDescriptorSets[currentFrame], 0, nullptr);

		for (uint32_t i = 0; i < substeps; i++)
		{
			bool scatter = false;

			vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computePipelineLayout, 0, 1, &substepDescriptorSets[currentCompute], 0, nullptr);
			vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computePipelineLayout, 2, 1, &mapDescriptorSets[currentMap], 0, nullptr);
			vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computePipelineLayout, 3, 1, &binDescriptorSets[currentBin], 0, nullptr);

			PushConstants constants{};
			constants.substep = i;

			vkCmdPushConstants(commandBuffer, computePipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants), &constants);

			if (toolsManager->isDirty() && toolsManager->currentTool == &toolsManager->eraserTool && toolsManager->currentTool->active())
			{
				scatter = true;
				toolsManager->setClean();

				vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, eraseparticlesComputePipeline);
				vkCmdDispatchIndirect(commandBuffer, indirectDispatchBuffer.buffer, 0);

				vkCmdPipelineBarrier(commandBuffer,
					VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
					VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
					0,
					1, &computeToIndirectBarrier,
					0, nullptr,
					0, nullptr
				);
			}

			// Dispatch indirectly using particle block mapping buffer and total blocks used
			vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, g2pComputePipeline);
			vkCmdDispatchIndirect(commandBuffer, indirectDispatchBuffer.buffer, sizeof(uint32_t) * 13);

			vkCmdPipelineBarrier(commandBuffer,
				VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
				VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
				0,
				1, &computeToIndirectBarrier,
				0, nullptr,
				0, nullptr
			);

			if (toolsManager->isDirty() && toolsManager->currentTool == &toolsManager->brushTool && toolsManager->currentTool->active())
			{
				scatter = true;
				toolsManager->setClean();

			 	uil::BrushToolData data = std::get<1>(toolsManager->currentTool->getGPUData());

				vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, registerparticlesComputePipeline);
				vkCmdDispatch(commandBuffer, ceilIntDivision(data.particleCount, BIN_SIZE), 1, 1);

				vkCmdPipelineBarrier(commandBuffer,
					VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
					VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
					0,
					1, &computeToIndirectBarrier,
					0, nullptr,
					0, nullptr
				);
			}

			if (!pausedSimulation && toolsManager->isDirty() && toolsManager->currentTool == &toolsManager->interactTool && toolsManager->currentTool->active())
			{
				vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, interactComputePipeline);
				vkCmdDispatchIndirect(commandBuffer, indirectDispatchBuffer.buffer, 0);

				vkCmdPipelineBarrier(commandBuffer,
					VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
					VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
					0,
					1, &computeToIndirectBarrier,
					0, nullptr,
					0, nullptr
				);
			}

			vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, cellsumComputePipeline);
			vkCmdDispatchIndirect(commandBuffer, indirectDispatchBuffer.buffer, sizeof(uint32_t) * 7);

			vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, processhistogramComputePipeline);
			vkCmdDispatchIndirect(commandBuffer, indirectDispatchBuffer.buffer, sizeof(uint32_t) * 7);

			vkCmdPipelineBarrier(commandBuffer,
				VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
				VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
				0,
				1, &computeToIndirectBarrier,
				0, nullptr,
				0, nullptr
			);

			vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, mapscatterComputePipeline);
			vkCmdDispatchIndirect(commandBuffer, indirectDispatchBuffer.buffer, 0);

			vkCmdPipelineBarrier(commandBuffer,
				VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
				VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
				0,
				1, &computeToIndirectBarrier,
				0, nullptr,
				0, nullptr
			);

			vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, p2gComputePipeline);
			vkCmdDispatchIndirect(commandBuffer, indirectDispatchBuffer.buffer, sizeof(uint32_t) * 10);

			vkCmdPipelineBarrier(commandBuffer,
				VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
				VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
				0,
				1, &computeToIndirectBarrier,
				0, nullptr,
				0, nullptr
			);

			if (stepCount % (scatterDelay + 1u) == 0u || scatter)
			{
				vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, scatterComputePipeline);
				vkCmdDispatchIndirect(commandBuffer, indirectDispatchBuffer.buffer, 0);

				vkCmdPipelineBarrier(commandBuffer,
					VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
					VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
					0,
					1, &computeToIndirectBarrier,
					0, nullptr,
					0, nullptr
				);

				currentBin = (currentBin + 1) % MAX_FRAMES_IN_FLIGHT;
			}

			vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, clearhistogramComputePipeline);
			vkCmdDispatchIndirect(commandBuffer, indirectDispatchBuffer.buffer, sizeof(uint32_t) * 10);

			vkCmdPipelineBarrier(commandBuffer,
				VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
				VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
				0,
				1, &computeToComputeBarrier,
				0, nullptr,
				0, nullptr
			);

			vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, indirectsetupComputePipeline);
			vkCmdDispatch(commandBuffer, 1, 1, 1);

			vkCmdPipelineBarrier(commandBuffer,
				VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
				VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
				0,
				1, &computeToIndirectBarrier,
				0, nullptr,
				0, nullptr
			);

			currentMap = (currentMap + 1) % MAX_FRAMES_IN_FLIGHT;
			currentCompute = (currentCompute + 1) % 2;
			stepCount++;
		}
		
		if (toolsManager->isDirty() && toolsManager->currentTool->getGPUData().index() == 3)
		{
			toolsManager->setClean();
		}

		if (vkEndCommandBuffer(commandBuffer) != VK_SUCCESS)
		{
			throw std::runtime_error("Failed to record compute command buffer");
		}
	}

	void createSyncObjects()
	{
		imageAquireSemaphores.resize(MAX_FRAMES_IN_FLIGHT);
		computeFinishedSemaphores.resize(MAX_FRAMES_IN_FLIGHT);
		inFlightFences.resize(MAX_FRAMES_IN_FLIGHT);
		computeInFlightFences.resize(MAX_FRAMES_IN_FLIGHT);

		VkSemaphoreCreateInfo semaphoreInfo{};
		semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

		VkFenceCreateInfo fenceInfo{};
		fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
		fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;

		for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++)
		{
			if (vkCreateSemaphore(device, &semaphoreInfo, nullptr, &imageAquireSemaphores[i]) != VK_SUCCESS ||
				vkCreateSemaphore(device, &semaphoreInfo, nullptr, &computeFinishedSemaphores[i]) != VK_SUCCESS ||
				vkCreateFence(device, &fenceInfo, nullptr, &inFlightFences[i]) != VK_SUCCESS ||
				vkCreateFence(device, &fenceInfo, nullptr, &computeInFlightFences[i]) != VK_SUCCESS)
			{
				throw std::runtime_error("Failed to create sync objects for a frame.");
			}
		}

		createSwapchainSyncObjects();
	}

	void createSwapchainSyncObjects()
	{
		VkSemaphoreCreateInfo semaphoreInfo{};
		semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

		imageSubmitSemaphores.resize(swapChainImages.size());
		for (size_t i = 0; i < swapChainImages.size(); i++)
		{
			if (vkCreateSemaphore(device, &semaphoreInfo, nullptr, &imageSubmitSemaphores[i]) != VK_SUCCESS)
			{
				throw std::runtime_error("Failed to create swapchain semaphores.");
			}
		}
	}

	void recreateSwapchain()
	{
		int width, height;
		glfwGetFramebufferSize(window, &width, &height);
		while (width == 0 || height == 0)
		{
			glfwGetFramebufferSize(window, &width, &height);
			glfwWaitEvents();
		}

		vkDeviceWaitIdle(device);

		cleanupSwapchain();

		createSwapChain();
		createSwapchainImageViews();
		createFrameBuffers();
		createSwapchainSyncObjects();
	}

	void cleanupSwapchain()
	{
		for (auto submitSemaphore : imageSubmitSemaphores)
		{
			vkDestroySemaphore(device, submitSemaphore, nullptr);
		}

		for (auto framebuffer : swapChainFramebuffers)
		{
			vkDestroyFramebuffer(device, framebuffer, nullptr);
		}

		for (auto imageView : swapChainImageViews)
		{
			vkDestroyImageView(device, imageView, nullptr);
		}

		vkDestroySwapchainKHR(device, swapChain, nullptr);
	}

	// Make a method for these copies or smth
	void createShaderStorageBuffers()
	{
		binBuffers.resize(MAX_FRAMES_IN_FLIGHT);
		particleMapBuffers.resize(MAX_FRAMES_IN_FLIGHT);

		//float pi = 3.14159265358979323846f;
		//float worldR = size * (dimensions / 2) * dx;
		//float volume = worldR * worldR * pi;
		//float totalMass = volume * 1000;
		//float mass = totalMass / MAX_PARTICLE_COUNT;

		//std::default_random_engine rndEngine((unsigned)time(nullptr));
		std::default_random_engine rndEngine((unsigned)2u);
		std::uniform_real_distribution<float> rndDist(0.0f, 1.0f);

		uint32_t cells = nodeCount;

		std::vector<uint32_t> histogram(paddedGridBlockCount);
		std::vector<glm::vec2> particles(MAX_PARTICLE_COUNT);
		std::vector<uint32_t> blockIndices(MAX_PARTICLE_COUNT);
		std::vector<uint32_t> blockPIndex(MAX_PARTICLE_COUNT);
		//for (size_t i = 0; i < MAX_PARTICLE_COUNT; i++)
		//{
		//	//float r = size * sqrt(rndDist(rndEngine));
		//	//float theta = rndDist(rndEngine) * 2 * pi;
		//	//float x = r * cos(theta);
		//	//float y = r * sin(theta);
		//
		//	float x = size * rndDist(rndEngine) * dimensions + dimensions / 2 - size * dimensions / 2;
		//	float y = size * rndDist(rndEngine) * dimensions + dimensions / 2 - size * dimensions / 2;
		//	//x = (x + 1.0f) / 2.0f * dimensions;
		//	//y = (y + 1.0f) / 2.0f * dimensions;
		//
		//	glm::vec2 cellPos = glm::vec2(x, y);
		//	glm::ivec2 coords = glm::ivec2(glm::floor(cellPos - 1.5f));
		//	glm::ivec2 blockCoords = coords / 4;
		//	uint32_t blockIndex = blockCoords.x + blockCoords.y * particleBlockDimensions;
		//
		//	blockIndices[i] = blockIndex;
		//	auto test1 = blockPIndex[i];
		//	auto test2 = histogram[blockIndex];
		//	blockPIndex[i] = histogram[blockIndex]++;
		//	particles[i] = cellPos;
		//}

		std::vector<uint32_t> binCounts(paddedGridBlockCount);
		std::vector<uint32_t> binOffsets(paddedGridBlockCount);

		//for (size_t i = 1; i < paddedGridBlockCount; i++)
		//{
		//	uint32_t binCount = ceilIntDivision(histogram[i - 1], BIN_SIZE);
		//	binCounts[i - 1] = binCount;
		//	binOffsets[i] = binCount + binOffsets[i - 1];
		//
		//}
		binCounts[paddedGridBlockCount - 1] = ceilIntDivision(histogram[paddedGridBlockCount - 1], BIN_SIZE);
		uint32_t totalUsedBins = binOffsets[paddedGridBlockCount - 1] + binCounts[paddedGridBlockCount - 1];

		std::vector<Bin> bins(binCount);
		//for (size_t i = 0; i < MAX_PARTICLE_COUNT; i++)
		//{
		//	glm::vec2 pos = particles[i];
		//	uint32_t blockIndex = blockIndices[i];
		//	uint32_t baseBin = binOffsets[blockIndex];
		//	uint32_t binIndex = baseBin + (blockPIndex[i] / BIN_SIZE);
		//	uint32_t pIndex = blockPIndex[i] % BIN_SIZE;
		//
		//	bins[binIndex].F[pIndex] = glm::mat2(1.0f);
		//	bins[binIndex].position[pIndex] = pos;
		//	bins[binIndex].mass[pIndex] = mass;
		//	bins[binIndex].hardening[pIndex] = hardening;
		//	bins[binIndex].blockParticleIndex[pIndex] = blockPIndex[i];
		//	bins[binIndex].particleId[pIndex] = i;
		//	bins[binIndex].materialId[pIndex] = defaultMaterial;
		//	bins[binIndex].particleCount++;
		//}

		// Bins. can be removed prob
		VkDeviceSize bufferSize = sizeof(Bin) * binCount;

		val::AllocatedBuffer stagingBuffer = createStagingBuffer(bufferSize);
		memcpy(stagingBuffer.mapped, bins.data(), (size_t)bufferSize);

		for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++)
		{
			binBuffers[i] = bufferAllocator.create({
				bufferSize,
				val::BufferUsage::Storage,
				val::BufferLifetime::Static
				});

			copyBuffer(stagingBuffer.buffer, binBuffers[i].buffer, bufferSize);
		}

		stagingBuffer.dispose();
		//

		// Maps. can be removed prob
		std::vector<Map> maps(binCount);
		bufferSize = sizeof(Map) * binCount;

		stagingBuffer = createStagingBuffer(bufferSize);
		memcpy(stagingBuffer.mapped, maps.data(), (size_t)bufferSize);

		for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++)
		{
			particleMapBuffers[i] = bufferAllocator.create({
				bufferSize,
				val::BufferUsage::Storage,
				val::BufferLifetime::Static
				});

			copyBuffer(stagingBuffer.buffer, particleMapBuffers[i].buffer, bufferSize);
		}

		stagingBuffer.dispose();
		//

		// V
		std::vector<glm::vec2> v(cells);
		bufferSize = sizeof(glm::vec2) * cells;

		stagingBuffer = createStagingBuffer(bufferSize);
		memcpy(stagingBuffer.mapped, v.data(), (size_t)bufferSize);

		vBuffer = bufferAllocator.create({
			bufferSize,
			val::BufferUsage::Storage,
			val::BufferLifetime::Static
			});

		copyBuffer(stagingBuffer.buffer, vBuffer.buffer, bufferSize);
		

		stagingBuffer.dispose();
		//

		// STR
		std::vector<float> str(cells);
		bufferSize = sizeof(float) * cells;

		stagingBuffer = createStagingBuffer(bufferSize);
		memcpy(stagingBuffer.mapped, str.data(), (size_t)bufferSize);

		strBuffer = bufferAllocator.create({
			bufferSize,
			val::BufferUsage::Storage,
			val::BufferLifetime::Static
			});

		copyBuffer(stagingBuffer.buffer, strBuffer.buffer, bufferSize);


		stagingBuffer.dispose();
		//

		// Histogram
		std::vector<uint32_t> h(paddedGridBlockCount);
		bufferSize = sizeof(uint32_t) * paddedGridBlockCount;
		
		stagingBuffer = createStagingBuffer(bufferSize);
		memcpy(stagingBuffer.mapped, h.data(), (size_t)bufferSize);

		histogramBuffer = bufferAllocator.create({
			bufferSize,
			val::BufferUsage::Storage,
			val::BufferLifetime::Static
			});

		copyBuffer(stagingBuffer.buffer, histogramBuffer.buffer, bufferSize);

		stagingBuffer.dispose();
		//

		// BinCount
		bufferSize = sizeof(uint32_t) * paddedGridBlockCount;

		stagingBuffer = createStagingBuffer(bufferSize);
		memcpy(stagingBuffer.mapped, binCounts.data(), (size_t)bufferSize);

		binCountBuffer = bufferAllocator.create({
			bufferSize,
			val::BufferUsage::Storage,
			val::BufferLifetime::Static
			});

		copyBuffer(stagingBuffer.buffer, binCountBuffer.buffer, bufferSize);

		stagingBuffer.dispose();
		//

		// BinOffsets
		bufferSize = sizeof(uint32_t) * paddedGridBlockCount;

		stagingBuffer = createStagingBuffer(bufferSize);
		memcpy(stagingBuffer.mapped, binOffsets.data(), (size_t)bufferSize);

		binOffsetsBuffer = bufferAllocator.create({
			bufferSize,
			val::BufferUsage::Storage,
			val::BufferLifetime::Static
			});

		copyBuffer(stagingBuffer.buffer, binOffsetsBuffer.buffer, bufferSize);

		stagingBuffer.dispose();
		//

		// Indirect dispatches
		bufferSize = sizeof(IndirectDispatchData);
		IndirectDispatchData indirectDispatchData{};
		indirectDispatchData.dispatchX = totalUsedBins;
		indirectDispatchData.dispatchY = 1;
		indirectDispatchData.dispatchZ = 1;

		indirectDispatchData.vertexCount = 6;
		indirectDispatchData.instanceCount = totalUsedBins * BIN_SIZE;
		indirectDispatchData.firstVertex = 0;
		indirectDispatchData.firstInstance = 0;

		indirectDispatchData.particleX = 0;
		indirectDispatchData.particleY = 1;
		indirectDispatchData.particleZ = 1;

		indirectDispatchData.gridX = 0;
		indirectDispatchData.gridY = 1;
		indirectDispatchData.gridZ = 1;

		indirectDispatchData.g2pX = 0;
		indirectDispatchData.g2pY = 1;
		indirectDispatchData.g2pZ = 1;

		indirectDispatchData.totalMapBins = totalUsedBins;
		indirectDispatchData.totalParticleBins = totalUsedBins;
		indirectDispatchData.nextTotalMapBins = 0;

		stagingBuffer = createStagingBuffer(bufferSize);
		memcpy(stagingBuffer.mapped, &indirectDispatchData, (size_t)bufferSize);

		indirectDispatchBuffer = bufferAllocator.create({
			bufferSize,
			val::BufferUsage::Indirect,
			val::BufferLifetime::Static
			});

		copyBuffer(stagingBuffer.buffer, indirectDispatchBuffer.buffer, bufferSize);

		stagingBuffer.dispose();
		//

		// Materials buffer
		bufferSize = sizeof(uil::MaterialLayout) * MAX_MATERIAL_COUNT;

		materialsBuffer = bufferAllocator.create({
			bufferSize,
			val::BufferUsage::Storage,
			val::BufferLifetime::Static
			});
		// Staging buffer for materials
		bufferSize = sizeof(uil::MaterialLayout) * MAX_MATERIAL_COUNT;
		
		materialStagingBuffer = bufferAllocator.create({
			bufferSize,
			val::BufferUsage::Staging,
			val::BufferLifetime::Static
			});
		//

		// Grid block flags
		std::vector<uint32_t> gFlags(paddedGridBlockCount);
		bufferSize = sizeof(uint32_t) * paddedGridBlockCount;

		stagingBuffer = createStagingBuffer(bufferSize);
		memcpy(stagingBuffer.mapped, gFlags.data(), (size_t)bufferSize);

		gridBlockFlagBuffer = bufferAllocator.create({
			bufferSize,
			val::BufferUsage::Storage,
			val::BufferLifetime::Static
			});

		copyBuffer(stagingBuffer.buffer, gridBlockFlagBuffer.buffer, bufferSize);

		stagingBuffer.dispose();
		//

		// Particle block offsets
		std::vector<uint32_t> pOffsets(paddedGridBlockCount);
		bufferSize = sizeof(uint32_t) * paddedGridBlockCount;

		stagingBuffer = createStagingBuffer(bufferSize);
		memcpy(stagingBuffer.mapped, pOffsets.data(), (size_t)bufferSize);

		particleBlockOffsetBuffer = bufferAllocator.create({
			bufferSize,
			val::BufferUsage::Storage,
			val::BufferLifetime::Static
			});

		copyBuffer(stagingBuffer.buffer, particleBlockOffsetBuffer.buffer, bufferSize);

		stagingBuffer.dispose();
		//

		// Particle block index hashmap
		std::vector<uint32_t> gh(nodeCount);
		bufferSize = sizeof(uint32_t) * nodeCount;

		stagingBuffer = createStagingBuffer(bufferSize);
		memcpy(stagingBuffer.mapped, gh.data(), (size_t)bufferSize);

		cellHistogramBuffer = bufferAllocator.create({
			bufferSize,
			val::BufferUsage::Storage,
			val::BufferLifetime::Static
			});

		copyBuffer(stagingBuffer.buffer, cellHistogramBuffer.buffer, bufferSize);

		stagingBuffer.dispose();
		//

		// Grid block flags
		std::vector<uint32_t> gOffsets(paddedGridBlockCount);
		bufferSize = sizeof(uint32_t) * paddedGridBlockCount;

		stagingBuffer = createStagingBuffer(bufferSize);
		memcpy(stagingBuffer.mapped, gFlags.data(), (size_t)bufferSize);

		gridBlockOffsetBuffer = bufferAllocator.create({
			bufferSize,
			val::BufferUsage::Storage,
			val::BufferLifetime::Static
			});

		copyBuffer(stagingBuffer.buffer, gridBlockOffsetBuffer.buffer, bufferSize);

		stagingBuffer.dispose();
		//

		// Particle block index hashmap
		std::vector<uint32_t> go(nodeCount);
		bufferSize = sizeof(uint32_t) * nodeCount;

		stagingBuffer = createStagingBuffer(bufferSize);
		memcpy(stagingBuffer.mapped, go.data(), (size_t)bufferSize);

		cellOffsetBuffer = bufferAllocator.create({
			bufferSize,
			val::BufferUsage::Storage,
			val::BufferLifetime::Static
			});

		copyBuffer(stagingBuffer.buffer, cellOffsetBuffer.buffer, bufferSize);

		stagingBuffer.dispose();
		//
		
		// Maybe create seperate transferqueue?
		vkQueueWaitIdle(graphicsQueue);
		//
	}

	val::AllocatedBuffer createStagingBuffer(VkDeviceSize bufferSize)
	{
		val::AllocatedBuffer stagingBuffer = bufferAllocator.create({
			bufferSize,
			val::BufferUsage::Staging,
			val::BufferLifetime::Dynamic
			});

		return stagingBuffer;
	}

	uint32_t ceilIntDivision(uint32_t a, uint32_t b)
	{
		return a / b + (a % b != 0);
	}

	void createUniformBuffers()
	{
		parameterBuffers.resize(MAX_FRAMES_IN_FLIGHT);

		cameraBuffers.resize(MAX_FRAMES_IN_FLIGHT);

		brushBuffers.resize(MAX_FRAMES_IN_FLIGHT);

		eraserBuffers.resize(MAX_FRAMES_IN_FLIGHT);

		interactBuffers.resize(MAX_FRAMES_IN_FLIGHT);

		for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++)
		{
			parameterBuffers[i] = bufferAllocator.create({
				sizeof(ParameterUBO),
				val::BufferUsage::Uniform,
				val::BufferLifetime::Dynamic
				});

			cameraBuffers[i] = bufferAllocator.create({
				sizeof(CameraUBO),
				val::BufferUsage::Uniform,
				val::BufferLifetime::Dynamic
				});

			brushBuffers[i] = bufferAllocator.create({
				sizeof(uil::BrushToolData),
				val::BufferUsage::Uniform,
				val::BufferLifetime::Dynamic
				});

			eraserBuffers[i] = bufferAllocator.create({
				sizeof(uil::EraserToolData),
				val::BufferUsage::Uniform,
				val::BufferLifetime::Dynamic
				});

			interactBuffers[i] = bufferAllocator.create({
				sizeof(uil::InteractToolData),
				val::BufferUsage::Uniform,
				val::BufferLifetime::Dynamic
				});
		}
	}

	void createImage(uint32_t width, uint32_t height, VkFormat format, VkImageTiling tiling, VkImageUsageFlags usage, VkMemoryPropertyFlags properties, VkImage& image, VkDeviceMemory& imageMemory)
	{
		VkImageCreateInfo imageInfo{};
		imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
		imageInfo.imageType = VK_IMAGE_TYPE_2D;
		imageInfo.extent.width = width;
		imageInfo.extent.height = height;
		imageInfo.extent.depth = 1;
		imageInfo.mipLevels = 1;
		imageInfo.arrayLayers = 1;

		imageInfo.format = format;
		imageInfo.tiling = tiling;
		imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

		imageInfo.usage = usage;
		imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

		imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
		imageInfo.flags = 0;

		if (vkCreateImage(device, &imageInfo, nullptr, &image) != VK_SUCCESS)
		{
			throw std::runtime_error("Failed to create image.");
		}

		VkMemoryRequirements memRequirements;
		vkGetImageMemoryRequirements(device, image, &memRequirements);

		VkMemoryAllocateInfo allocInfo{};
		allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
		allocInfo.allocationSize = memRequirements.size;
		allocInfo.memoryTypeIndex = findMemoryType(memRequirements.memoryTypeBits, properties);

		if (vkAllocateMemory(device, &allocInfo, nullptr, &imageMemory) != VK_SUCCESS)
		{
			throw std::runtime_error("Failed to allocate image memory.");
		}

		vkBindImageMemory(device, image, imageMemory, 0);
	}

	void transitionImageLayout(VkImage image, VkFormat format, VkImageLayout oldLayout, VkImageLayout newLayout)
	{
		VkCommandBuffer commandBuffer = beginSingleTimeCommands();

		VkImageMemoryBarrier barrier{};
		barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
		barrier.oldLayout = oldLayout;
		barrier.newLayout = newLayout;

		barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;

		barrier.image = image;
		barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
		barrier.subresourceRange.baseMipLevel = 0;
		barrier.subresourceRange.levelCount = 1;
		barrier.subresourceRange.baseArrayLayer = 0;
		barrier.subresourceRange.layerCount = 1;

		VkPipelineStageFlags srcStageMask;
		VkPipelineStageFlags dstStageMask;

		if (oldLayout == VK_IMAGE_LAYOUT_UNDEFINED && newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
		{
			barrier.srcAccessMask = 0;
			barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;

			srcStageMask = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
			dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT;
		}
		else if (oldLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL && newLayout == VK_IMAGE_LAYOUT_GENERAL)
		{
			barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
			barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

			srcStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT;
			dstStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
		}
		else if (oldLayout == VK_IMAGE_LAYOUT_GENERAL && newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
		{
			barrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
			barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;

			srcStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
			dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT;
		}
		else
		{
			throw std::invalid_argument("Unsupported layout transition.");
		}

		barrier.srcAccessMask = 0;
		barrier.dstAccessMask = 0;

		vkCmdPipelineBarrier(
			commandBuffer,
			srcStageMask, dstStageMask,
			0,
			0, nullptr,
			0, nullptr,
			1, &barrier
		);

		endSingleTimeCommands(commandBuffer);
	}

	void copyBufferToImage(VkBuffer buffer, VkImage image, uint32_t width, uint32_t height)
	{
		VkCommandBuffer commandBuffer = beginSingleTimeCommands();

		VkBufferImageCopy region{};
		region.bufferOffset = 0;
		region.bufferRowLength = 0;
		region.bufferImageHeight = 0;

		region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
		region.imageSubresource.mipLevel = 0;
		region.imageSubresource.baseArrayLayer = 0;
		region.imageSubresource.layerCount = 1;

		region.imageOffset = { 0, 0, 0 };
		region.imageExtent = {
			width,
			height,
			1
		};

		vkCmdCopyBufferToImage(
			commandBuffer,
			buffer,
			image,
			VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			1,
			&region
		);

		endSingleTimeCommands(commandBuffer);
	}

	void clearImage(VkImage image)
	{
		VkCommandBuffer commandBuffer = beginSingleTimeCommands();

		VkClearColorValue clear{};
		clear.float32[0] = 0.0f;
		clear.float32[1] = 0.0f;
		clear.float32[2] = 0.0f;
		clear.float32[3] = 0.0f;

		VkImageSubresourceRange range{};
		range.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
		range.baseArrayLayer = 0;
		range.layerCount = 1;
		range.baseMipLevel = 0;
		range.levelCount = 1;

		vkCmdClearColorImage(
			commandBuffer, 
			image, 
			VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 
			&clear, 
			1, 
			&range);

		endSingleTimeCommands(commandBuffer);
	}

	void createImageView(VkImage image, VkImageView& imageView, VkFormat format)
	{
		VkImageViewCreateInfo viewInfo{};
		viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
		viewInfo.image = image;
		viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
		viewInfo.format = format;

		viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
		viewInfo.subresourceRange.baseMipLevel = 0;
		viewInfo.subresourceRange.levelCount = 1;
		viewInfo.subresourceRange.baseArrayLayer = 0;
		viewInfo.subresourceRange.layerCount = 1;

		viewInfo.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
		viewInfo.components.g = VK_COMPONENT_SWIZZLE_IDENTITY;
		viewInfo.components.b = VK_COMPONENT_SWIZZLE_IDENTITY;
		viewInfo.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;

		if (vkCreateImageView(device, &viewInfo, nullptr, &imageView) != VK_SUCCESS)
		{
			throw std::runtime_error("Failed to create image view.");
		}
	}

	void createBuffer(VkDeviceSize bufferSize, VkBufferUsageFlags usage, VkMemoryPropertyFlags properties, VkBuffer& buffer, VkDeviceMemory& bufferMemory)
	{
		VkBufferCreateInfo bufferInfo{};
		bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
		bufferInfo.size = bufferSize;
		bufferInfo.usage = usage;
		bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

		if (vkCreateBuffer(device, &bufferInfo, nullptr, &buffer) != VK_SUCCESS)
		{
			throw std::runtime_error("Failed to create vertex buffer.");
		}

		VkMemoryRequirements memRequirements;
		vkGetBufferMemoryRequirements(device, buffer, &memRequirements);

		VkMemoryAllocateInfo allocInfo{};
		allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
		allocInfo.allocationSize = memRequirements.size;
		allocInfo.memoryTypeIndex = findMemoryType(memRequirements.memoryTypeBits, properties);

		if (vkAllocateMemory(device, &allocInfo, nullptr, &bufferMemory) != VK_SUCCESS)
		{
			throw std::runtime_error("Failed to allocate vertex buffer memory.");
		}

		vkBindBufferMemory(device, buffer, bufferMemory, 0);
	}

	void copyBuffer(VkBuffer srcBuffer, VkBuffer dstBuffer, VkDeviceSize size)
	{
		VkCommandBuffer commandBuffer = beginSingleTimeCommands();

		VkBufferCopy copyRegion{};
		copyRegion.srcOffset = 0;
		copyRegion.dstOffset = 0;
		copyRegion.size = size;
		vkCmdCopyBuffer(commandBuffer, srcBuffer, dstBuffer, 1, &copyRegion);

		endSingleTimeCommands(commandBuffer);
	}

	VkCommandBuffer beginSingleTimeCommands()
	{
		VkCommandBufferAllocateInfo allocInfo{};
		allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
		allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		allocInfo.commandPool = transientGraphicsCommandPool;
		allocInfo.commandBufferCount = 1;

		VkCommandBuffer commandBuffer;
		vkAllocateCommandBuffers(device, &allocInfo, &commandBuffer);

		VkCommandBufferBeginInfo beginInfo{};
		beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
		beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

		vkBeginCommandBuffer(commandBuffer, &beginInfo);

		return commandBuffer;
	}

	void endSingleTimeCommands(VkCommandBuffer commandBuffer)
	{
		vkEndCommandBuffer(commandBuffer);
		VkSubmitInfo submitInfo{};
		submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
		submitInfo.commandBufferCount = 1;
		submitInfo.pCommandBuffers = &commandBuffer;

		vkQueueSubmit(graphicsQueue, 1, &submitInfo, VK_NULL_HANDLE);
		vkQueueWaitIdle(graphicsQueue);

		vkFreeCommandBuffers(device, transientGraphicsCommandPool, 1, &commandBuffer);
	}

	VkCommandBuffer beginSingleTimeComputeCommands()
	{
		VkCommandBufferAllocateInfo allocInfo{};
		allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
		allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		allocInfo.commandPool = transientComputeCommandPool;
		allocInfo.commandBufferCount = 1;

		VkCommandBuffer commandBuffer;
		vkAllocateCommandBuffers(device, &allocInfo, &commandBuffer);

		VkCommandBufferBeginInfo beginInfo{};
		beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
		beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

		vkBeginCommandBuffer(commandBuffer, &beginInfo);

		return commandBuffer;
	}

	void endSingleTimeComputeCommands(VkCommandBuffer commandBuffer)
	{
		vkEndCommandBuffer(commandBuffer);

		VkSubmitInfo submitInfo{};
		submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
		submitInfo.commandBufferCount = 1;
		submitInfo.pCommandBuffers = &commandBuffer;

		vkQueueSubmit(graphicsQueue, 1, &submitInfo, VK_NULL_HANDLE);
		vkQueueWaitIdle(graphicsQueue);

		vkFreeCommandBuffers(device, transientComputeCommandPool, 1, &commandBuffer);
	}

	uint32_t findMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags properties)
	{
		VkPhysicalDeviceMemoryProperties memProperties;
		vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProperties);

		for (uint32_t i = 0; i < memProperties.memoryTypeCount; i++)
		{
			if ((typeFilter & (1 << i)) && (memProperties.memoryTypes[i].propertyFlags & properties) == properties)
			{
				return i;
			}
		}

		throw std::runtime_error("Failed to find suitable memory type.");
	}

	VkShaderModule createShaderModule(const std::vector<char>& code)
	{
		VkShaderModuleCreateInfo createInfo{};

		createInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
		createInfo.codeSize = code.size();
		createInfo.pCode = reinterpret_cast<const uint32_t*>(code.data());

		VkShaderModule shaderModule;
		if (vkCreateShaderModule(device, &createInfo, nullptr, &shaderModule) != VK_SUCCESS)
		{
			throw std::runtime_error("Failed to create shader module.");
		}

		return shaderModule;
	}

	void cleanup()
	{
		cleanupSwapchain();

		vkDestroyPipeline(device, graphicsPipeline, nullptr);
		vkDestroyPipelineLayout(device, graphicsPipelineLayout, nullptr);

		vkDestroyPipeline(device, g2pComputePipeline, nullptr);
		vkDestroyPipeline(device, processhistogramComputePipeline, nullptr);
		vkDestroyPipeline(device, cellsumComputePipeline, nullptr);
		vkDestroyPipeline(device, indirectsetupComputePipeline, nullptr);
		vkDestroyPipeline(device, scatterComputePipeline, nullptr);
		vkDestroyPipeline(device, clearhistogramComputePipeline, nullptr);
		vkDestroyPipeline(device, p2gComputePipeline, nullptr);
		vkDestroyPipeline(device, registerparticlesComputePipeline, nullptr);
		vkDestroyPipeline(device, eraseparticlesComputePipeline, nullptr);
		vkDestroyPipeline(device, interactComputePipeline, nullptr);
		vkDestroyPipeline(device, mapscatterComputePipeline, nullptr);

		vkDestroyPipelineLayout(device, computePipelineLayout, nullptr);

		vkDestroyRenderPass(device, renderPass, nullptr);

		for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++)
		{
			parameterBuffers[i].dispose();
			cameraBuffers[i].dispose();
			brushBuffers[i].dispose();
			eraserBuffers[i].dispose();
			interactBuffers[i].dispose();
		}

		ImGui_ImplVulkan_Shutdown();
		ImGui_ImplGlfw_Shutdown();

		ImGui::DestroyContext();

		graphicsDescriptorAllocator.destroyPool(device);
		substepComputeDescriptorAllocator.destroyPool(device);
		frameComputeDescriptorAllocator.destroyPool(device);
		mapDescriptorAllocator.destroyPool(device);
		binDescriptorAllocator.destroyPool(device);
		imguiDescriptorAllocator.destroyPool(device);

		vkDestroyDescriptorSetLayout(device, graphicsDescriptorSetLayout, nullptr);
		vkDestroyDescriptorSetLayout(device, substepComputeDescriptorSetLayout, nullptr);
		vkDestroyDescriptorSetLayout(device, frameComputeDescriptorSetLayout, nullptr);
		vkDestroyDescriptorSetLayout(device, mapDescriptorSetLayout, nullptr);
		vkDestroyDescriptorSetLayout(device, binDescriptorSetLayout, nullptr);

		vBuffer.dispose();
		histogramBuffer.dispose();
		binCountBuffer.dispose();
		binOffsetsBuffer.dispose();
		indirectDispatchBuffer.dispose();
		materialsBuffer.dispose();
		materialStagingBuffer.dispose();
		gridBlockFlagBuffer.dispose();
		cellHistogramBuffer.dispose();
		gridBlockOffsetBuffer.dispose();
		cellOffsetBuffer.dispose();
		particleBlockOffsetBuffer.dispose();
		strBuffer.dispose();

		for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++)
		{
			binBuffers[i].dispose();
			particleMapBuffers[i].dispose();
		}

		for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++)
		{
			vkDestroySemaphore(device, imageAquireSemaphores[i], nullptr);
			vkDestroySemaphore(device, computeFinishedSemaphores[i], nullptr);
			vkDestroyFence(device, inFlightFences[i], nullptr);
			vkDestroyFence(device, computeInFlightFences[i], nullptr);
		}

		vkDestroyCommandPool(device, graphicsCommandPool, nullptr);
		vkDestroyCommandPool(device, transientGraphicsCommandPool, nullptr);

		vkDestroyCommandPool(device, computeCommandPool, nullptr);
		vkDestroyCommandPool(device, transientComputeCommandPool, nullptr);

		vkDestroyDevice(device, nullptr);

		if (enableValidationLayers)
		{
			DestroyDebugUtilsMessengerEXT(instance, debugMessenger, nullptr);
		}

		vkDestroySurfaceKHR(instance, surface, nullptr);
		vkDestroyInstance(instance, nullptr);

		glfwDestroyWindow(window);

		glfwTerminate();
	}

	static std::vector<char> readFile(const std::string& filename)
	{
		std::ifstream file(filename, std::ios::ate | std::ios::binary);

		if (!file.is_open())
		{
			throw std::runtime_error("Failed to open file " + filename + ".");
		}

		size_t fileSize = (size_t)file.tellg();
		std::vector<char> buffer(fileSize);

		file.seekg(0);
		file.read(buffer.data(), fileSize);

		file.close();

		return buffer;
	}

	static void framebufferResizeCallback(GLFWwindow* window, int width, int height)
	{
		auto app = reinterpret_cast<MpmVulkan*>(glfwGetWindowUserPointer(window));
		app->framebufferResized = true;
	}

	glm::vec2 screenspaceToCamspace(glm::vec2 pos)
	{
		int width, height;
		glfwGetFramebufferSize(window, &width, &height);

		return glm::vec2(
			pos.x / static_cast<float>(height),
			pos.y / static_cast<float>(height)
		);
	}

	glm::vec2 mousePosToCellspace(glm::vec2 mousePos)
	{
		int width, height;
		glfwGetFramebufferSize(window, &width, &height);

		glm::vec2 cellspaceRelativeMouse = screenspaceToCamspace(mousePos);
		cellspaceRelativeMouse.y -= 0.5f;
		cellspaceRelativeMouse.x -= (float)width / (float)height * 0.5f;
		cellspaceRelativeMouse *= static_cast<float>(dimensions);
		cellspaceRelativeMouse.y *= -1;

		cellspaceRelativeMouse /= zoom;

		glm::vec2 cellspaceCamCenter = (cameraPos + 0.5f) * static_cast<float>(dimensions);

		return cellspaceRelativeMouse + cellspaceCamCenter;
	}
};

int main()
{
	MpmVulkan app;

	try
	{
		app.run();
	}
	catch (const std::exception& e)
	{
		std::cerr << e.what() << std::endl;
		return EXIT_FAILURE;
	}

	return EXIT_SUCCESS;
}
