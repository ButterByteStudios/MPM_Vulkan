#version 450

#extension GL_ARB_shading_language_include: enable
#include "global.glsl"

layout(set = 2, std430, binding = 0) readonly buffer BinSSBOIn
{
	Bin bins[];
};

layout(set = 1, std430, binding = 0) readonly buffer MapSSBOIn
{
	Map map[];
};


layout(set = 0, binding = 0) uniform ParameterUBO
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

layout(set = 0, binding = 1) uniform CameraUBO
{
	vec2 pos;
	float invAspectRatio;
	float zoom;
} cam;

layout(set = 0, std430, binding = 2) readonly buffer MaterialsSSBOIn
{
	Material mats[];
};

vec3 OklabToRgb(vec3 lab)
{
	// 1. Convert Oklab to LMS
	float l_ = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
	float m_ = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
	float s_ = lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z;

	// 2. Cube values
	float l = l_ * l_ * l_;
	float m = m_ * m_ * m_;
	float s = s_ * s_ * s_;

	// 3. LMS to linear sRGB
	float r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
	float g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
	float b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;

	// 4. Clamp to [0,1]
	r = clamp(r, 0, 1);
	g = clamp(g, 0, 1);
	b = clamp(b, 0, 1);

	return vec3(r, g, b);
}

vec3 RgbToOklab(vec3 rgb)
{
	// 1. Linear RGB to LMS
	float r = pow(rgb.r, 1.0f / 2.2f);
	float g = pow(rgb.g, 1.0f / 2.2f);
	float b = pow(rgb.b, 1.0f / 2.2f);

	float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
	float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
	float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;

	// 2. Cube roots
	float l_ = pow(l, 1.0 / 3.0);
	float m_ = pow(m, 1.0 / 3.0);
	float s_ = pow(s, 1.0 / 3.0);

	// 3. LMS to Oklab
	float L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_;
	float a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_;
	float b_ = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_;

	return vec3(L, a, b_);
}

const vec2 vertices[6] = vec2[](
	vec2( 0.5,  0.5),
	vec2( 0.5, -0.5),
    vec2(-0.5, -0.5),
    
	vec2(-0.5,  0.5),
    vec2( 0.5,  0.5),
    vec2(-0.5, -0.5)
);

layout(location = 0) out vec3 fragColor;
layout(location = 1) out vec2 fragUV;

void main()
{
	int particle = gl_InstanceIndex;
	int bIndex = particle >> LOG2_BIN_SIZE;
	uint pIndex = particle & BIN_MASK;
	uint particleCount = map[bIndex].particleCount;
	float cflSpeed = pubo.dx * pubo.invDt;

	if (pIndex >= particleCount)
	{
		// Map position from 0-dimensions to 0-1
		gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
		fragColor = vec3(0, 0, 0);
	}
	else
	{
		uint mapParticle = map[bIndex].map[pIndex];
		uint mapBIndex = mapParticle >> LOG2_BIN_SIZE;
		uint mapPIndex = mapParticle & BIN_MASK;

		uint matId = bins[mapBIndex].materialId[mapPIndex];
		float mass = bins[mapBIndex].V0[mapPIndex] * mats[matId].params[0];
		float cellArea = bins[mapBIndex].V0[mapPIndex] * pubo.invDx * pubo.invDx;
		float cellDiameter = clamp(2.0 * sqrt(cellArea * 0.31830987), 0.01, 2);

		
		vec2 quadPos = vertices[gl_VertexIndex] * cellDiameter;

		switch (mats[matId].materialType)
		{
			case NEO_HOOKEAN:
				quadPos = bins[mapBIndex].F[mapPIndex] * quadPos;
				break;
			case NACC:
				quadPos = bins[mapBIndex].F[mapPIndex] * quadPos;
				break;
			case NADP:
				quadPos = bins[mapBIndex].F[mapPIndex] * quadPos;
				break;
			case VON_MISES:
				quadPos = bins[mapBIndex].F[mapPIndex] * quadPos;
				break;
			case TAIT_EOS:
				quadPos = quadPos * bins[mapBIndex].F[mapPIndex][0][0];
				break;
			case SNOW:
				quadPos = bins[mapBIndex].F[mapPIndex] * quadPos;
				break;
			case OLDROYS_B:
				quadPos = quadPos * bins[mapBIndex].F[mapPIndex][0][0];
				break;
		}

		quadPos = clamp(quadPos, -5, 5);

		// Map position from 0-dimensions to -0.5-0.5
		vec2 pos = (bins[mapBIndex].position[mapPIndex] + quadPos) / pubo.dimensions - 0.5;
		vec2 relative = pos - cam.pos;
		vec2 scaled = relative * cam.zoom;
		vec2 clipPos = scaled * 2.0;
		gl_Position = vec4(clipPos.x * cam.invAspectRatio, -clipPos.y, 0.0, 1.0);

		vec2 col = bins[mapBIndex].momentum[mapPIndex] / mass;
		vec3 velColor = vec3(min(length(col / cflSpeed * 30), 1), clamp(col / cflSpeed * 5, -0.5, 0.5));

		vec3 matColor = RgbToOklab(vec3(mats[matId].r, mats[matId].g, mats[matId].b));

		fragColor = matColor.x == 1 ? OklabToRgb(matColor) : OklabToRgb(mix(matColor, vec3(max(velColor.x, matColor.x), velColor.y, velColor.z), max(velColor.x - matColor.x, 0.0) / (1.0 - matColor.x)));
		fragUV = vertices[gl_VertexIndex] + 0.5;
	}
}