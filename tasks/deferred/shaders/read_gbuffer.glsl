layout(set = 0, binding = 1) uniform sampler2D albedoAoMap;
layout(set = 0, binding = 2) uniform sampler2D normalMaterialMap;
layout(set = 0, binding = 3) uniform sampler2D depthMap;

vec3 reconstructWorldPosition(ivec2 pixel, float depth)
{
  vec2 screen = (vec2(pixel) + 0.5) / vec2(textureSize(depthMap, 0));
  vec4 world = scene.inverseProjView * vec4(screen * 2.0 - 1.0, depth, 1.0);
  return world.xyz / world.w;
}
