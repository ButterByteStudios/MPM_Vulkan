#extension GL_ARB_shading_language_include: enable
#include "global.glsl"

layout( push_constant ) uniform PushConstants
{
	uint substep;
} pc;

layout(set = 1, binding = BIND_PUBO) uniform ParameterUBO
{
	vec2 speed;
	float dx;
	float invDx;
	uint dimensions;
	uint particleBlockDimensions;
	uint particleBlocks;
	uint gridBlockDimensions;
	uint gridBlocks;
	float dt;
	float invDt;
	uint substeps;
	float staticFriction;
	float dynamicFriction;
} pubo;