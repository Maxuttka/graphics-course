#version 450
#extension GL_GOOGLE_include_directive : require

layout(location = 0) in vec3 inWorldPosition;
layout(location = 1) in vec3 inWorldNormal;
layout(location = 2) in vec2 inUv;
layout(location = 3) in vec3 inColorVariation;

layout(early_fragment_tests) in;

layout(location = 0) out vec4 outAlbedoAo;
layout(location = 1) out vec4 outNormalMaterial;

#include "gbuffer.glsl"

layout(set = 0, binding = 1) uniform sampler2D albedoMap;
layout(set = 0, binding = 2) uniform sampler2D normalMap;
layout(set = 0, binding = 3) uniform sampler2D armMap;

vec3 mappedNormal()
{
  vec3 normal = normalize(inWorldNormal);
  vec3 positionDx = dFdx(inWorldPosition);
  vec3 positionDy = dFdy(inWorldPosition);
  vec2 uvDx = dFdx(inUv);
  vec2 uvDy = dFdy(inUv);
  vec3 tangent = positionDx * uvDy.y - positionDy * uvDx.y;

  if (dot(tangent, tangent) < 0.000001)
    return normal;

  tangent = normalize(tangent - normal * dot(normal, tangent));
  vec3 bitangent = normalize(cross(normal, tangent));
  vec3 textureNormal = texture(normalMap, inUv).xyz * 2.0 - 1.0;
  return normalize(mat3(tangent, bitangent, normal) * textureNormal);
}

void main()
{
  vec3 albedo = texture(albedoMap, inUv).rgb * inColorVariation;
  vec3 arm = texture(armMap, inUv).rgb;
  float ambientOcclusion = arm.r;
  float roughness = clamp(arm.g, 0.08, 1.0);
  float metallic = clamp(arm.b, 0.0, 1.0);
  vec3 normal = mappedNormal();

  outAlbedoAo = vec4(albedo, ambientOcclusion);
  outNormalMaterial = vec4(encodeNormal(normal), roughness, metallic);
}
