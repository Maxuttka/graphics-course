#version 450
#extension GL_GOOGLE_include_directive : require

#include "scene.glsl"
#include "gbuffer.glsl"
#include "read_gbuffer.glsl"

layout(location = 0) out vec4 outColor;

const float Pi = 3.14159265359;

float distributionGgx(vec3 normal, vec3 halfway, float roughness)
{
  float a = roughness * roughness;
  float a2 = a * a;
  float nDotH = max(dot(normal, halfway), 0.0);
  float denominator = nDotH * nDotH * (a2 - 1.0) + 1.0;
  return a2 / max(Pi * denominator * denominator, 0.0001);
}

float geometrySchlick(float nDot, float roughness)
{
  float value = roughness + 1.0;
  float k = value * value / 8.0;
  return nDot / max(nDot * (1.0 - k) + k, 0.0001);
}

vec3 fresnelSchlick(float cosTheta, vec3 baseReflectance)
{
  return baseReflectance + (1.0 - baseReflectance) * pow(1.0 - cosTheta, 5.0);
}

void main()
{
  ivec2 pixel = ivec2(gl_FragCoord.xy);
  float depth = texelFetch(depthMap, pixel, 0).r;
  if (depth >= 1.0)
  {
    outColor = vec4(0.42, 0.61, 0.78, 1.0);
    return;
  }

  vec4 albedoAo = texelFetch(albedoAoMap, pixel, 0);
  vec4 normalMaterial = texelFetch(normalMaterialMap, pixel, 0);
  vec3 albedo = albedoAo.rgb;
  float roughness = clamp(normalMaterial.z, 0.05, 1.0);
  float metallic = normalMaterial.w;
  vec3 normal = decodeNormal(normalMaterial.xy);
  vec3 position = reconstructWorldPosition(pixel, depth);

  vec3 viewDirection = normalize(scene.cameraPosition.xyz - position);
  vec3 lightDirection = normalize(-scene.lightDirectionIntensity.xyz + vec3(0.00001));
  vec3 halfway = normalize(viewDirection + lightDirection);
  float nDotL = max(dot(normal, lightDirection), 0.0);
  float nDotV = max(dot(normal, viewDirection), 0.0);
  vec3 baseReflectance = mix(vec3(0.04), albedo, metallic);
  vec3 reflectance = fresnelSchlick(clamp(dot(halfway, viewDirection), 0.0, 1.0), baseReflectance);
  float distribution = distributionGgx(normal, halfway, roughness);
  float geometry = geometrySchlick(nDotL, roughness) * geometrySchlick(nDotV, roughness);
  vec3 specular = distribution * geometry * reflectance / max(4.0 * nDotV * nDotL, 0.0001);
  vec3 diffuse = (1.0 - reflectance) * (1.0 - metallic) * albedo / Pi;
  vec3 radiance = scene.lightColorAmbient.rgb * scene.lightDirectionIntensity.w;
  vec3 color = (diffuse + specular) * radiance * nDotL;
  color += albedo * scene.lightColorAmbient.w * albedoAo.a;
  outColor = vec4(color / (color + 1.0), 1.0);
}
