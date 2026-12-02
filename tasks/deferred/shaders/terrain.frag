#version 450
#extension GL_GOOGLE_include_directive : require

layout(location = 0) in vec2 inUv;
layout(location = 1) in vec3 inWorldPosition;
layout(location = 2) in float inHeight;

layout(early_fragment_tests) in;

layout(location = 0) out vec4 outAlbedoAo;
layout(location = 1) out vec4 outNormalMaterial;

#include "scene.glsl"
#include "gbuffer.glsl"

layout(set = 0, binding = 1) uniform sampler2D heightMap;
layout(set = 0, binding = 2) uniform sampler2DArray albedoMaps;
layout(set = 0, binding = 3) uniform sampler2DArray roughnessMaps;
layout(set = 0, binding = 4) uniform sampler2DArray detailHeightMaps;

vec4 materialWeights(float height)
{
  float blend = scene.materialLevels.w;
  float sandGrass = smoothstep(
    scene.materialLevels.x - blend,
    scene.materialLevels.x + blend,
    height);
  float grassRock = smoothstep(
    scene.materialLevels.y - blend,
    scene.materialLevels.y + blend,
    height);
  float rockSnow = smoothstep(
    scene.materialLevels.z - blend,
    scene.materialLevels.z + blend,
    height);

  vec4 weights = vec4(
    1.0 - sandGrass,
    sandGrass * (1.0 - grassRock),
    grassRock * (1.0 - rockSnow),
    rockSnow);
  return weights / max(dot(weights, vec4(1.0)), 0.0001);
}

vec3 terrainNormal()
{
  ivec2 size = textureSize(heightMap, 0);
  vec2 texel = 1.0 / vec2(size);
  float left = texture(heightMap, inUv - vec2(texel.x, 0.0)).r;
  float right = texture(heightMap, inUv + vec2(texel.x, 0.0)).r;
  float down = texture(heightMap, inUv - vec2(0.0, texel.y)).r;
  float up = texture(heightMap, inUv + vec2(0.0, texel.y)).r;
  float worldTexel = scene.terrain.x / float(size.x - 1);
  float dx = (right - left) * scene.terrain.y;
  float dz = (up - down) * scene.terrain.y;
  return normalize(vec3(-dx / (2.0 * worldTexel), 1.0, -dz / (2.0 * worldTexel)));
}

vec2 detailGradient(vec2 uv, vec4 weights)
{
  vec2 texel = 1.0 / vec2(textureSize(detailHeightMaps, 0).xy);
  vec2 result = vec2(0.0);

  for (int layer = 0; layer < 4; ++layer)
  {
    float left = texture(detailHeightMaps, vec3(uv - vec2(texel.x, 0.0), layer)).r;
    float right = texture(detailHeightMaps, vec3(uv + vec2(texel.x, 0.0), layer)).r;
    float down = texture(detailHeightMaps, vec3(uv - vec2(0.0, texel.y), layer)).r;
    float up = texture(detailHeightMaps, vec3(uv + vec2(0.0, texel.y), layer)).r;
    result += weights[layer] * vec2(right - left, up - down);
  }

  return result;
}

void main()
{
  vec4 weights = materialWeights(inHeight);
  vec2 materialUv = inWorldPosition.xz * scene.terrain.z;
  vec3 albedo = vec3(0.0);
  float roughness = 0.0;

  for (int layer = 0; layer < 4; ++layer)
  {
    albedo += weights[layer] * texture(albedoMaps, vec3(materialUv, layer)).rgb;
    roughness += weights[layer] * texture(roughnessMaps, vec3(materialUv, layer)).r;
  }

  vec3 macroNormal = terrainNormal();
  vec3 tangent = normalize(
    vec3(1.0, 0.0, 0.0) - macroNormal * dot(macroNormal, vec3(1.0, 0.0, 0.0)));
  vec3 bitangent = normalize(cross(tangent, macroNormal));
  vec2 gradient = detailGradient(materialUv, weights) * scene.terrain.w;
  vec3 normal = normalize(macroNormal - tangent * gradient.x - bitangent * gradient.y);

  outAlbedoAo = vec4(albedo, 1.0);
  outNormalMaterial = vec4(encodeNormal(normal), clamp(roughness, 0.05, 1.0), 0.0);
}
