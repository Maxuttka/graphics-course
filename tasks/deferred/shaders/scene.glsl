struct Decal
{
  mat4 worldToLocal;
  vec4 tint;
};

layout(std140, set = 0, binding = 0) uniform Scene
{
  mat4 projView;
  mat4 inverseProjView;
  vec4 cameraPosition;
  vec4 lightDirectionIntensity;
  vec4 lightColorAmbient;
  vec4 terrain;
  vec4 materialLevels;
  vec4 decalInfluence;
  Decal decals[3];
} scene;
