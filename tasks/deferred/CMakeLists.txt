add_executable(deferred
  main.cpp
  App.cpp
  Renderer.cpp
  WorldRenderer.cpp
)

target_link_libraries(deferred
  PRIVATE glfw etna glm::glm tinygltf wsi gui scene)

target_shader_include_directories(deferred PRIVATE shaders)
target_add_shaders(deferred
  shaders/heightmap.comp
  shaders/terrain.vert
  shaders/terrain.frag
  shaders/rock.vert
  shaders/rock.frag
  shaders/fullscreen.vert
  shaders/decal.frag
  shaders/lighting.frag
)
