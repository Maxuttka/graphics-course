vec2 signNotZero(vec2 value)
{
  return mix(vec2(-1.0), vec2(1.0), greaterThanEqual(value, vec2(0.0)));
}

vec2 encodeNormal(vec3 normal)
{
  normal /= abs(normal.x) + abs(normal.y) + abs(normal.z);
  vec2 oct = normal.xy;
  if (normal.z < 0.0)
    oct = (1.0 - abs(oct.yx)) * signNotZero(oct);
  return oct * 0.5 + 0.5;
}

vec3 decodeNormal(vec2 oct)
{
  oct = oct * 2.0 - 1.0;
  vec3 normal = vec3(oct, 1.0 - abs(oct.x) - abs(oct.y));
  if (normal.z < 0.0)
    normal.xy = (1.0 - abs(normal.yx)) * signNotZero(normal.xy);
  return normalize(normal);
}
