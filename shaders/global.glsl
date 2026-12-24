#define BIND_V (0)
#define BIND_H (1)
#define BIND_BC (2)
#define BIND_BO (3)
#define BIND_ID (4)
#define BIND_MAT (5)
#define BIND_GBF (6)
#define BIND_PBO (7)
#define BIND_CH (8)
#define BIND_GBO (9)
#define BIND_CO (10)
#define BIND_STR (11)


#define BIND_PUBO (0)
#define BIND_BUBO (1)
#define BIND_EUBO (2)
#define BIND_IUBO (3)

#define BIND_MR (0)
#define BIND_MW (1)

#define BIND_BR (0)
#define BIND_BW (1)


#define BIN_SIZE (64)

#define LOG2_BIN_SIZE (6)
#define BIN_MASK (BIN_SIZE - 1u)


#define NEO_HOOKEAN (0)
#define NACC (1)
#define NADP (2)
#define VON_MISES (3)
#define TAIT_EOS (4)
#define SNOW (5)
#define OLDROYS_B (6)


#define G (4)
#define LOG2_G (2)
#define G_MASK (G - 1)


#define I_RHO (0)

#define I_LAMBDA (1)
#define I_K (1)

#define I_MU (2)
#define I_GAMMA (2)

#define I_BETA (3)
#define I_H0 (3)
#define I_TAU_Y (3)
#define I_DYN_VIS (3)
#define I_THETA_C (3)
#define I_MUN (3)

#define I_M (4)
#define I_H1 (4)
#define I_THETA_S (4)
#define I_INV_WI (4)

#define I_XI (5)
#define I_H2 (5)

#define I_H3 (6)


#define CIRCLE (0)
#define SQUARE (1)

struct Bin
{
	mat2[BIN_SIZE] F;
	vec2[BIN_SIZE] position;
	float[BIN_SIZE] V0;
	uint[BIN_SIZE] materialId;
	mat2[BIN_SIZE] affine;
	mat2[BIN_SIZE] plastic;
	vec2[BIN_SIZE] Hx12;
	vec2[BIN_SIZE] Hy12;
	vec2[BIN_SIZE] Hxy3;
	vec2[BIN_SIZE] lapV;
	vec2[BIN_SIZE] momentum;
};

struct Map
{
	uint[BIN_SIZE] map;
	uint[BIN_SIZE] particleInCell;
	uint particleCount;
};

struct Material
{
	float[8] params;
	int materialType;
	float r;
	float g;
	float b;
};

struct GridBlock
{
	vec2 v[16];
};

uint compact1by1(uint x)
{
	x &= 0x55555555;                  // x = -f-e -d-c -b-a -9-8 -7-6 -5-4 -3-2 -1-0
	x = (x ^ (x >>  1)) & 0x33333333; // x = --fe --dc --ba --98 --76 --54 --32 --10
	x = (x ^ (x >>  2)) & 0x0f0f0f0f; // x = ---- fedc ---- ba98 ---- 7654 ---- 3210
	x = (x ^ (x >>  4)) & 0x00ff00ff; // x = ---- ---- fedc ba98 ---- ---- 7654 3210
	x = (x ^ (x >>  8)) & 0x0000ffff; // x = ---- ---- ---- ---- fedc ba98 7654 3210
	return x;
}

uint part1by1(uint x)
{
	x = (x | (x << 8)) & 0x00FF00FF;
	x = (x | (x << 4)) & 0x0F0F0F0F;
	x = (x | (x << 2)) & 0x33333333;
	x = (x | (x << 1)) & 0x55555555;
	return x;
}

uint morton(uint x, uint y)
{
	return part1by1(x) | (part1by1(y) << 1);
}

uint partialMorton(uint x, uint y)
{
	uint perserve = (((x & 0x3)) | ((y & 0x3) << 2));
	
	return (((part1by1(x)) | (part1by1(y) << 1)) & 0xFFFFFFF0) | perserve;
}

uint lossyMorton(uint x, uint y)
{
	return (((part1by1(x)) | (part1by1(y) << 1)) & 0xFFFFFFF0);
}

vec2 hash22(uvec2 q)
{
	q *= uvec2(1597334673U, 3812015801U);
	q = (q.x ^ q.y) * uvec2(1597334673U, 3812015801U);
	return vec2(q) * 2.328306437080797e-10;
}

vec3 hash32(uvec2 q)
{
	uvec3 n = q.xyx * uvec3(1597334673U, 3812015801U, 2798796415U);
	n = (n.x ^ n.y ^ n.z) * uvec3(1597334673U, 3812015801U, 2798796415U);
	return vec3(n) * 2.328306437080797e-10;
}

vec3 qw(float x)
{
    float a = x + 1.5;
    float b = x + 1.0;
    float c = x + 0.5;

    return vec3(
        0.5 * a * a,
        fma(-b, b, 0.75),
        0.5 * c * c
    );
}

vec3 qdw(float x)
{
	return vec3( 
		1.5 + x,
		-2.0 * x - 2.0,
		x + 0.5
	);
}

vec3 qddw(float x)
{
	return vec3(
		1.0,
		-2.0,
		1.0
	);
}

// X is negative
float qw0(float x)
{
	float xp = 1.5 + x;
	return 0.5 * xp * xp;
}

float qw1(float x)
{
    return fma(-x, x, 0.75);
}

// X is positive
float qw2(float x)
{
	float xp = 1.5 - x;
	return 0.5 * xp * xp;
}

float qdw0(float x)
{
	return 1.5 + x;
}

float qdw1(float x)
{
	return -2.0 * x;
}

float qdw2(float x)
{
	return x - 1.5;
}

