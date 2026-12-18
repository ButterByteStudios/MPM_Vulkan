#version 450

layout(location = 0) in vec3 fragColor;
layout(location = 1) in vec2 fragUV;

layout(location = 0) out vec4 outColor;

void main() 
{
    vec2 coord = fragUV - vec2(0.5);
    float dist = length(coord);
    
    if (dist > 0.5)
        discard;

    outColor = vec4(fragColor, 1 - smoothstep(0.45, 0.5, dist));
}