#version 450
#extension GL_GOOGLE_include_directive : require

#include "scene.glsl"
#include "gbuffer.glsl"
#include "read_gbuffer.glsl"

layout(set = 0, binding = 4) uniform sampler2D decalAlbedoMap;
layout(set = 0, binding = 5) uniform sampler2D decalNormalRoughnessMap;

layout(location = 0) out vec4 outAlbedoAo;
layout(location = 1) out vec4 outNormalMaterial;

void main()
{
  ivec2 pixel = clamp(ivec2(gl_FragCoord.xy), ivec2(0), textureSize(depthMap, 0) - 1);
  float depth = texelFetch(depthMap, pixel, 0).r;
  vec3 position = reconstructWorldPosition(pixel, depth);
  vec3 positionDx = dFdx(position);
  vec3 positionDy = dFdy(position);
  if (depth >= 1.0)
    discard;

  vec4 albedoAo = texelFetch(albedoAoMap, pixel, 0);
  vec4 normalMaterial = texelFetch(normalMaterialMap, pixel, 0);
  vec3 normal = decodeNormal(normalMaterial.xy);
  vec3 surfaceNormal = normal;
  for (int i = 0; i < scene.decals.length(); ++i)
  {
    mat4 worldToLocal = scene.decals[i].worldToLocal;
    vec3 local = (worldToLocal * vec4(position, 1.0)).xyz;
    if (any(greaterThan(abs(local), vec3(1.0))))
      continue;

    vec3 up = normalize(transpose(mat3(worldToLocal))[1]);
    float alignment = smoothstep(0.25, 0.65, dot(surfaceNormal, up));
    if (alignment <= 0.0)
      continue;

    vec2 uv = local.xz * 0.5 + 0.5;
    vec2 uvDx = (mat3(worldToLocal) * positionDx).xz * 0.5;
    vec2 uvDy = (mat3(worldToLocal) * positionDy).xz * 0.5;
    vec4 decalAlbedo = textureGrad(decalAlbedoMap, uv, uvDx, uvDy);
    float fade = 1.0 - smoothstep(0.7, 1.0, abs(local.y));
    float alpha = decalAlbedo.a * scene.decalInfluence.x * fade * alignment;
    if (alpha <= 0.0)
      continue;

    vec4 decalMaterial = textureGrad(decalNormalRoughnessMap, uv, uvDx, uvDy);
    vec3 axis = normalize(transpose(mat3(worldToLocal))[0]);
    vec3 tangent = normalize(axis - normal * dot(axis, normal));
    vec3 bitangent = cross(tangent, normal);
    vec3 decalNormal = mat3(tangent, bitangent, normal) * normalize(decalMaterial.xyz * 2.0 - 1.0);

    albedoAo.rgb = mix(albedoAo.rgb, decalAlbedo.rgb * scene.decals[i].tint.rgb,
      alpha * scene.decalInfluence.y);
    normal = normalize(mix(normal, decalNormal, alpha * scene.decalInfluence.z));
    normalMaterial.z = mix(normalMaterial.z, decalMaterial.w, alpha * scene.decalInfluence.w);
  }

  outAlbedoAo = albedoAo;
  outNormalMaterial = vec4(encodeNormal(normal), normalMaterial.zw);
}
