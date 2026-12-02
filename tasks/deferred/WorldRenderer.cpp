#include "WorldRenderer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <imgui.h>
#include <tiny_gltf.h>

#include <etna/BlockingTransferHelper.hpp>
#include <etna/Etna.hpp>
#include <etna/GlobalContext.hpp>
#include <etna/PipelineManager.hpp>
#include <etna/RenderTargetStates.hpp>
#include <glm/ext/matrix_transform.hpp>
#include <spdlog/spdlog.h>


namespace
{
constexpr uint32_t GridCells = 256;
constexpr uint32_t HeightMapSize = 1024;
constexpr uint32_t MaterialSize = 64;
constexpr uint32_t MaterialCount = 4;
constexpr uint32_t DecalTextureSize = 128;
constexpr uint32_t MaxRockInstances = 4096;
constexpr float RockCellSize = 2.2f;
constexpr uint32_t TimestampCount = 4;
constexpr vk::Format DepthFormat = vk::Format::eD32Sfloat;
constexpr vk::ImageLayout ShaderRead = vk::ImageLayout::eShaderReadOnlyOptimal;
constexpr vk::ImageLayout DepthRead = vk::ImageLayout::eDepthStencilReadOnlyOptimal;

vk::Format gBufferFormat(bool compact)
{
  return compact ? vk::Format::eR8G8B8A8Unorm : vk::Format::eR32G32B32A32Sfloat;
}

etna::RenderTargetState::AttachmentParams colorAttachment(const etna::Image& image)
{
  return {.image = image.get(), .view = image.getView({}), .loadOp = vk::AttachmentLoadOp::eDontCare};
}

float randomValue(uint32_t x, uint32_t y, uint32_t layer)
{
  uint32_t value = x * 374761393u + y * 668265263u + layer * 2246822519u;
  value = (value ^ (value >> 13u)) * 1274126177u;
  value ^= value >> 16u;
  return static_cast<float>(value & 255u) / 255.0f;
}

std::span<const std::byte> asBytes(const std::vector<uint8_t>& data)
{
  return {
    reinterpret_cast<const std::byte*>(data.data()),
    data.size(),
  };
}

void generateMipmaps(vk::CommandBuffer commandBuffer, const etna::Image& image)
{
  const auto extent = image.getExtent();
  vk::Offset3D sourceSize{static_cast<int32_t>(extent.width), static_cast<int32_t>(extent.height), 1};

  for (uint32_t mip = 1; mip < image.getMipLevelCount(); ++mip)
  {
    etna::set_state(
      commandBuffer,
      image.get(),
      vk::PipelineStageFlagBits2::eBlit,
      vk::AccessFlagBits2::eTransferRead | vk::AccessFlagBits2::eTransferWrite,
      vk::ImageLayout::eGeneral,
      vk::ImageAspectFlagBits::eColor,
      ForceSetState::eTrue);
    etna::flush_barriers(commandBuffer);

    const vk::Offset3D targetSize{
      std::max(1, sourceSize.x / 2), std::max(1, sourceSize.y / 2), 1};
    const vk::ImageBlit region{
      .srcSubresource = {vk::ImageAspectFlagBits::eColor, mip - 1, 0, 1},
      .srcOffsets = std::array{vk::Offset3D{}, sourceSize},
      .dstSubresource = {vk::ImageAspectFlagBits::eColor, mip, 0, 1},
      .dstOffsets = std::array{vk::Offset3D{}, targetSize},
    };
    commandBuffer.blitImage(
      image.get(),
      vk::ImageLayout::eGeneral,
      image.get(),
      vk::ImageLayout::eGeneral,
      1,
      &region,
      vk::Filter::eLinear);
    sourceSize = targetSize;
  }

  etna::set_state(
    commandBuffer,
    image.get(),
    vk::PipelineStageFlagBits2::eFragmentShader,
    vk::AccessFlagBits2::eShaderSampledRead,
    vk::ImageLayout::eShaderReadOnlyOptimal,
    vk::ImageAspectFlagBits::eColor);
}

uint32_t hashBits(int x, int y, uint32_t salt)
{
  uint32_t value = static_cast<uint32_t>(x) * 374761393u;
  value += static_cast<uint32_t>(y) * 668265263u + salt * 2246822519u;
  value = (value ^ (value >> 13u)) * 1274126177u;
  return value ^ (value >> 16u);
}

float hash01(int x, int y, uint32_t salt)
{
  return static_cast<float>(hashBits(x, y, salt) & 0x00ffffffu) /
    static_cast<float>(0x01000000u);
}

float fract(float value)
{
  return value - std::floor(value);
}

float smoothStep(float edge0, float edge1, float value)
{
  float t = std::clamp((value - edge0) / (edge1 - edge0), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

std::vector<uint8_t> rgbaPixels(const tinygltf::Image& image)
{
  if (image.bits != 8 || image.pixel_type != TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE)
    throw std::runtime_error("Only 8-bit rock textures are supported");

  const auto pixelCount = static_cast<size_t>(image.width) * static_cast<size_t>(image.height);
  std::vector<uint8_t> result(pixelCount * 4);

  for (size_t pixel = 0; pixel < pixelCount; ++pixel)
  {
    const size_t source = pixel * static_cast<size_t>(image.component);
    const size_t target = pixel * 4;
    result[target + 0] = image.image[source + 0];
    result[target + 1] = image.component > 1 ? image.image[source + 1] : image.image[source + 0];
    result[target + 2] = image.component > 2 ? image.image[source + 2] : image.image[source + 0];
    result[target + 3] = image.component > 3 ? image.image[source + 3] : 255;
  }

  return result;
}

const std::byte* accessorData(const tinygltf::Model& model, const tinygltf::Accessor& accessor)
{
  const auto& view = model.bufferViews.at(static_cast<size_t>(accessor.bufferView));
  const auto& buffer = model.buffers.at(static_cast<size_t>(view.buffer));
  return reinterpret_cast<const std::byte*>(buffer.data.data()) + view.byteOffset +
    accessor.byteOffset;
}

size_t accessorStride(const tinygltf::Model& model, const tinygltf::Accessor& accessor)
{
  const auto& view = model.bufferViews.at(static_cast<size_t>(accessor.bufferView));
  const int stride = accessor.ByteStride(view);
  if (stride <= 0)
    throw std::runtime_error("Invalid glTF accessor stride");
  return static_cast<size_t>(stride);
}
}

void WorldRenderer::allocateResources(glm::uvec2 newResolution)
{
  resolution = newResolution;
  depthImage = etna::get_context().createImage(etna::Image::CreateInfo{
    .extent = vk::Extent3D{resolution.x, resolution.y, 1},
    .name = "scene_depth",
    .format = DepthFormat,
    .imageUsage = vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eSampled,
  });
  allocateGBuffer();
  profileSamples = {};
  if (profileQueries)
    profileQueries->iterate([](ProfileQueries& queries) { queries.pending = false; });

  if (!initialized)
    initializeTerrain();
}

void WorldRenderer::allocateGBuffer()
{
  auto makeImage = [this](const char* name) {
    return etna::get_context().createImage(etna::Image::CreateInfo{
      .extent = vk::Extent3D{resolution.x, resolution.y, 1},
      .name = name,
      .format = gBufferFormat(compactGBuffer),
    });
  };
  geometryBuffer = {makeImage("geometry_albedo_ao"), makeImage("geometry_normal_material")};
  decalBuffer = {makeImage("decal_albedo_ao"), makeImage("decal_normal_material")};
}

void WorldRenderer::updateGBufferFormat()
{
  if (compactGBuffer == requestedCompactGBuffer)
    return;

  ETNA_CHECK_VK_RESULT(etna::get_context().getDevice().waitIdle());
  compactGBuffer = requestedCompactGBuffer;
  allocateGBuffer();
  setupGBufferPipelines();
}

void WorldRenderer::initializeTerrain()
{
  auto& context = etna::get_context();
  heightMap = context.createImage(etna::Image::CreateInfo{
    .extent = vk::Extent3D{HeightMapSize, HeightMapSize, 1},
    .name = "terrain_height_map",
    .format = vk::Format::eR32Sfloat,
    .imageUsage = vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled,
  });
  heightSampler = etna::Sampler(etna::Sampler::CreateInfo{
    .filter = vk::Filter::eLinear,
    .addressMode = vk::SamplerAddressMode::eClampToEdge,
    .name = "terrain_height_sampler",
  });
  materialSampler = etna::Sampler(etna::Sampler::CreateInfo{
    .filter = vk::Filter::eLinear,
    .addressMode = vk::SamplerAddressMode::eRepeat,
    .name = "terrain_material_sampler",
  });
  gBufferSampler = etna::Sampler(etna::Sampler::CreateInfo{
    .filter = vk::Filter::eNearest,
    .addressMode = vk::SamplerAddressMode::eClampToEdge,
    .name = "g_buffer_sampler",
  });
  decalSampler = etna::Sampler(etna::Sampler::CreateInfo{
    .filter = vk::Filter::eLinear,
    .addressMode = vk::SamplerAddressMode::eClampToEdge,
    .name = "decal_sampler",
  });
  uniformBuffers.emplace(context.getMainWorkCount(), [&context](std::size_t) {
    return context.createBuffer(etna::Buffer::CreateInfo{
      .size = sizeof(Uniforms),
      .bufferUsage = vk::BufferUsageFlagBits::eUniformBuffer,
      .memoryUsage = VMA_MEMORY_USAGE_AUTO,
      .allocationCreate =
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
        VMA_ALLOCATION_CREATE_MAPPED_BIT,
      .name = "terrain_uniforms",
    });
  });

  createGrid();
  createMaterialTextures();
  createRockResources();
  createDecalTextures();
  initializeProfiling();
  initialized = true;
}

void WorldRenderer::createGrid()
{
  std::vector<Vertex> vertices;
  std::vector<uint32_t> indices;
  vertices.reserve((GridCells + 1) * (GridCells + 1));
  indices.reserve(GridCells * GridCells * 6);

  for (uint32_t z = 0; z <= GridCells; ++z)
  {
    for (uint32_t x = 0; x <= GridCells; ++x)
    {
      glm::vec2 uv{
        static_cast<float>(x) / static_cast<float>(GridCells),
        static_cast<float>(z) / static_cast<float>(GridCells),
      };
      vertices.push_back(Vertex{.position = uv - 0.5f, .uv = uv});
    }
  }

  for (uint32_t z = 0; z < GridCells; ++z)
  {
    for (uint32_t x = 0; x < GridCells; ++x)
    {
      uint32_t a = z * (GridCells + 1) + x;
      uint32_t b = a + 1;
      uint32_t c = a + GridCells + 1;
      uint32_t d = c + 1;
      indices.insert(indices.end(), {a, c, b, b, c, d});
    }
  }

  auto& context = etna::get_context();
  vertexBuffer = context.createBuffer(etna::Buffer::CreateInfo{
    .size = vertices.size() * sizeof(Vertex),
    .bufferUsage = vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eVertexBuffer,
    .memoryUsage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
    .name = "terrain_vertices",
  });
  indexBuffer = context.createBuffer(etna::Buffer::CreateInfo{
    .size = indices.size() * sizeof(uint32_t),
    .bufferUsage = vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eIndexBuffer,
    .memoryUsage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
    .name = "terrain_indices",
  });

  auto commands = context.createOneShotCmdMgr();
  etna::BlockingTransferHelper transfer({.stagingSize = 4 * 1024 * 1024});
  transfer.uploadBuffer<Vertex>(*commands, vertexBuffer, 0, std::span<const Vertex>{vertices});
  transfer.uploadBuffer<uint32_t>(
    *commands, indexBuffer, 0, std::span<const uint32_t>{indices});
  indexCount = static_cast<uint32_t>(indices.size());
}

void WorldRenderer::createMaterialTextures()
{
  auto& context = etna::get_context();
  albedoMaps = context.createImage(etna::Image::CreateInfo{
    .extent = vk::Extent3D{MaterialSize, MaterialSize, 1},
    .name = "terrain_albedo_maps",
    .format = vk::Format::eR8G8B8A8Srgb,
    .imageUsage = vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled,
    .layers = MaterialCount,
  });
  roughnessMaps = context.createImage(etna::Image::CreateInfo{
    .extent = vk::Extent3D{MaterialSize, MaterialSize, 1},
    .name = "terrain_roughness_maps",
    .format = vk::Format::eR8Unorm,
    .imageUsage = vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled,
    .layers = MaterialCount,
  });
  detailHeightMaps = context.createImage(etna::Image::CreateInfo{
    .extent = vk::Extent3D{MaterialSize, MaterialSize, 1},
    .name = "terrain_detail_height_maps",
    .format = vk::Format::eR8Unorm,
    .imageUsage = vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled,
    .layers = MaterialCount,
  });

  constexpr std::array<glm::vec3, MaterialCount> colors{
    glm::vec3{0.67f, 0.52f, 0.30f},
    glm::vec3{0.16f, 0.36f, 0.10f},
    glm::vec3{0.32f, 0.30f, 0.28f},
    glm::vec3{0.88f, 0.91f, 0.94f},
  };
  constexpr std::array<float, MaterialCount> roughness{0.82f, 0.78f, 0.9f, 0.48f};

  auto commands = context.createOneShotCmdMgr();
  etna::BlockingTransferHelper transfer({.stagingSize = 256 * 1024});

  for (uint32_t layer = 0; layer < MaterialCount; ++layer)
  {
    std::vector<uint8_t> albedo(MaterialSize * MaterialSize * 4);
    std::vector<uint8_t> rough(MaterialSize * MaterialSize);
    std::vector<uint8_t> height(MaterialSize * MaterialSize);

    for (uint32_t y = 0; y < MaterialSize; ++y)
    {
      for (uint32_t x = 0; x < MaterialSize; ++x)
      {
        uint32_t pixel = y * MaterialSize + x;
        float noiseValue = randomValue(x, y, layer);
        float wave = 0.5f + 0.5f * std::sin(
          static_cast<float>(x) * (0.28f + 0.05f * static_cast<float>(layer)) +
          static_cast<float>(y) * 0.19f);
        float colorScale = 0.82f + 0.28f * noiseValue;

        for (uint32_t channel = 0; channel < 3; ++channel)
        {
          float value = std::clamp(colors[layer][channel] * colorScale, 0.0f, 1.0f);
          albedo[pixel * 4 + channel] = static_cast<uint8_t>(value * 255.0f);
        }
        albedo[pixel * 4 + 3] = 255;
        rough[pixel] = static_cast<uint8_t>(
          std::clamp(roughness[layer] + (noiseValue - 0.5f) * 0.12f, 0.0f, 1.0f) * 255.0f);
        height[pixel] = static_cast<uint8_t>(
          std::clamp(0.65f * noiseValue + 0.35f * wave, 0.0f, 1.0f) * 255.0f);
      }
    }

    transfer.uploadImage(*commands, albedoMaps, 0, layer, asBytes(albedo));
    transfer.uploadImage(*commands, roughnessMaps, 0, layer, asBytes(rough));
    transfer.uploadImage(*commands, detailHeightMaps, 0, layer, asBytes(height));
  }
}

void WorldRenderer::createRockResources()
{
  auto& context = etna::get_context();
  rockSampler = etna::Sampler(etna::Sampler::CreateInfo{
    .filter = vk::Filter::eLinear,
    .addressMode = vk::SamplerAddressMode::eRepeat,
    .name = "rock_sampler",
  });

  for (uint32_t modelIndex = 0; modelIndex < rockInstanceBuffers.size(); ++modelIndex)
  {
    rockInstanceBuffers[modelIndex].emplace(
      context.getMainWorkCount(),
      [&context, modelIndex](std::size_t) {
        return context.createBuffer(etna::Buffer::CreateInfo{
          .size = MaxRockInstances * sizeof(RockInstance),
          .bufferUsage = vk::BufferUsageFlagBits::eStorageBuffer,
          .memoryUsage = VMA_MEMORY_USAGE_AUTO,
          .allocationCreate =
            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
            VMA_ALLOCATION_CREATE_MAPPED_BIT,
          .name = modelIndex == 0 ? "boulder_instances" : "rock_instances",
        });
      });
  }

  loadRockModel(
    0,
    GRAPHICS_COURSE_RESOURCES_ROOT "/scenes/rocks/boulder_01/boulder_01_1k.gltf");
  loadRockModel(1, GRAPHICS_COURSE_RESOURCES_ROOT "/scenes/rocks/rock_09/rock_09_1k.gltf");
}

void WorldRenderer::createDecalTextures()
{
  auto makeTexture = [](const char* name, vk::Format format) {
    return etna::get_context().createImage(etna::Image::CreateInfo{
      .extent = vk::Extent3D{DecalTextureSize, DecalTextureSize, 1},
      .name = name,
      .format = format,
      .imageUsage = vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eTransferSrc |
        vk::ImageUsageFlagBits::eSampled,
      .mipLevels = std::bit_width(DecalTextureSize),
    });
  };
  decalAlbedoMap = makeTexture("decal_albedo_map", vk::Format::eR8G8B8A8Srgb);
  decalNormalRoughnessMap = makeTexture("decal_material_map", vk::Format::eR8G8B8A8Unorm);

  auto relief = [](glm::vec2 p) {
    float folds = std::sin(19.0f * p.x + 5.0f * std::sin(9.0f * p.y));
    float grit = std::sin(47.0f * p.x - 26.0f * p.y) * std::cos(38.0f * p.y + 13.0f * p.x);
    return 0.65f * folds + 0.35f * grit;
  };
  auto byte = [](float value) {
    return static_cast<uint8_t>(std::lround(255.0f * std::clamp(value, 0.0f, 1.0f)));
  };
  std::vector<uint8_t> albedo(DecalTextureSize * DecalTextureSize * 4);
  std::vector<uint8_t> material(albedo.size());
  constexpr float step = 2.0f / DecalTextureSize;
  for (uint32_t y = 0; y < DecalTextureSize; ++y)
  {
    for (uint32_t x = 0; x < DecalTextureSize; ++x)
    {
      glm::vec2 p = (glm::vec2(x, y) + 0.5f) * step - 1.0f;
      float angle = std::atan2(p.y, p.x);
      float edge = glm::length(p) + 0.08f * std::sin(angle * 5.0f) +
        0.06f * std::cos(angle * 9.0f);
      float noiseValue = randomValue(x, y, 4);
      float height = relief(p);
      float opacity = (1.0f - smoothStep(0.65f, 0.97f, edge)) * (0.8f + 0.2f * noiseValue);
      float shade = 0.66f + 0.12f * height + 0.12f * noiseValue;
      float dx = relief(p + glm::vec2(step, 0.0f)) - relief(p - glm::vec2(step, 0.0f));
      float dy = relief(p + glm::vec2(0.0f, step)) - relief(p - glm::vec2(0.0f, step));
      glm::vec3 normal = glm::normalize(glm::vec3(-dx, -dy, 1.0f));
      size_t pixel = (static_cast<size_t>(y) * DecalTextureSize + x) * 4;
      albedo[pixel] = byte(shade);
      albedo[pixel + 1] = byte(shade * 0.89f);
      albedo[pixel + 2] = byte(shade * 0.72f);
      albedo[pixel + 3] = byte(opacity);
      material[pixel] = byte(normal.x * 0.5f + 0.5f);
      material[pixel + 1] = byte(normal.y * 0.5f + 0.5f);
      material[pixel + 2] = byte(normal.z * 0.5f + 0.5f);
      material[pixel + 3] = byte(0.28f + 0.17f * height + 0.15f * noiseValue);
    }
  }

  auto commands = etna::get_context().createOneShotCmdMgr();
  etna::BlockingTransferHelper transfer({.stagingSize = 256 * 1024});
  transfer.uploadImage(*commands, decalAlbedoMap, 0, 0, asBytes(albedo));
  transfer.uploadImage(*commands, decalNormalRoughnessMap, 0, 0, asBytes(material));
  const auto commandBuffer = commands->start();
  ETNA_CHECK_VK_RESULT(commandBuffer.begin(vk::CommandBufferBeginInfo{}));
  generateMipmaps(commandBuffer, decalAlbedoMap);
  generateMipmaps(commandBuffer, decalNormalRoughnessMap);
  etna::flush_barriers(commandBuffer);
  ETNA_CHECK_VK_RESULT(commandBuffer.end());
  commands->submitAndWait(commandBuffer);
}

void WorldRenderer::updateDecals()
{
  struct Placement
  {
    glm::vec2 center;
    glm::vec2 halfExtent;
    float angle;
    glm::vec3 tint;
  };
  constexpr std::array<Placement, 3> placements{{
    {{-8.0f, 10.0f}, {6.5f, 4.5f}, 0.35f, {0.72f, 0.27f, 0.18f}},
    {{9.0f, 23.0f}, {6.0f, 4.0f}, -0.5f, {0.30f, 0.48f, 0.73f}},
    {{10.0f, -8.0f}, {7.0f, 4.0f}, 0.75f, {0.85f, 0.64f, 0.25f}},
  }};

  for (size_t i = 0; i < placements.size(); ++i)
  {
    const Placement& placement = placements[i];
    float height = sampleTerrainHeight(placement.center.x, placement.center.y) * uniforms.terrainParams.y;
    glm::mat4 transform = glm::translate(
      glm::mat4(1.0f), glm::vec3(placement.center.x, height, placement.center.y));
    transform = glm::rotate(transform, placement.angle, glm::vec3(0.0f, 1.0f, 0.0f));
    transform = glm::scale(transform, glm::vec3(
      placement.halfExtent.x, 1.5f + 0.18f * uniforms.terrainParams.y, placement.halfExtent.y));
    uniforms.decals[i] = {glm::inverse(transform), glm::vec4(placement.tint, 1.0f)};
  }
}

void WorldRenderer::loadRockModel(uint32_t modelIndex, const std::filesystem::path& path)
{
  tinygltf::TinyGLTF loader;
  tinygltf::Model gltf;
  std::string error;
  std::string warning;

  if (!loader.LoadASCIIFromFile(&gltf, &error, &warning, path.string()))
    throw std::runtime_error("Failed to load " + path.string() + ": " + error);
  if (!warning.empty())
    spdlog::warn("glTF {}: {}", path.string(), warning);
  if (gltf.meshes.empty() || gltf.meshes.front().primitives.empty())
    throw std::runtime_error("Rock glTF has no mesh: " + path.string());

  const auto& primitive = gltf.meshes.front().primitives.front();
  const auto positionIt = primitive.attributes.find("POSITION");
  const auto normalIt = primitive.attributes.find("NORMAL");
  const auto uvIt = primitive.attributes.find("TEXCOORD_0");
  if (
    positionIt == primitive.attributes.end() || normalIt == primitive.attributes.end() ||
    uvIt == primitive.attributes.end() || primitive.indices < 0)
    throw std::runtime_error("Rock glTF is missing required vertex data: " + path.string());

  const auto& positionAccessor = gltf.accessors.at(static_cast<size_t>(positionIt->second));
  const auto& normalAccessor = gltf.accessors.at(static_cast<size_t>(normalIt->second));
  const auto& uvAccessor = gltf.accessors.at(static_cast<size_t>(uvIt->second));
  const auto& indexAccessor = gltf.accessors.at(static_cast<size_t>(primitive.indices));
  if (
    positionAccessor.componentType != TINYGLTF_COMPONENT_TYPE_FLOAT ||
    normalAccessor.componentType != TINYGLTF_COMPONENT_TYPE_FLOAT ||
    uvAccessor.componentType != TINYGLTF_COMPONENT_TYPE_FLOAT)
    throw std::runtime_error("Rock glTF uses an unsupported vertex format: " + path.string());

  const std::byte* positions = accessorData(gltf, positionAccessor);
  const std::byte* normals = accessorData(gltf, normalAccessor);
  const std::byte* uvs = accessorData(gltf, uvAccessor);
  const size_t positionStride = accessorStride(gltf, positionAccessor);
  const size_t normalStride = accessorStride(gltf, normalAccessor);
  const size_t uvStride = accessorStride(gltf, uvAccessor);

  std::vector<RockVertex> vertices(positionAccessor.count);
  float minY = std::numeric_limits<float>::max();
  float maxY = std::numeric_limits<float>::lowest();
  for (size_t vertexIndex = 0; vertexIndex < vertices.size(); ++vertexIndex)
  {
    std::memcpy(&vertices[vertexIndex].position, positions, sizeof(glm::vec3));
    std::memcpy(&vertices[vertexIndex].normal, normals, sizeof(glm::vec3));
    std::memcpy(&vertices[vertexIndex].uv, uvs, sizeof(glm::vec2));
    minY = std::min(minY, vertices[vertexIndex].position.y);
    maxY = std::max(maxY, vertices[vertexIndex].position.y);
    positions += positionStride;
    normals += normalStride;
    uvs += uvStride;
  }

  const std::byte* sourceIndices = accessorData(gltf, indexAccessor);
  const size_t indexStride = accessorStride(gltf, indexAccessor);
  std::vector<uint32_t> indices(indexAccessor.count);
  for (size_t index = 0; index < indices.size(); ++index)
  {
    if (indexAccessor.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT)
    {
      uint16_t value = 0;
      std::memcpy(&value, sourceIndices, sizeof(value));
      indices[index] = value;
    }
    else if (indexAccessor.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT)
    {
      std::memcpy(&indices[index], sourceIndices, sizeof(uint32_t));
    }
    else if (indexAccessor.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE)
    {
      uint8_t value = 0;
      std::memcpy(&value, sourceIndices, sizeof(value));
      indices[index] = value;
    }
    else
    {
      throw std::runtime_error("Rock glTF uses an unsupported index format: " + path.string());
    }
    sourceIndices += indexStride;
  }

  RockModel& model = rockModels.at(modelIndex);
  auto& context = etna::get_context();
  model.vertexBuffer = context.createBuffer(etna::Buffer::CreateInfo{
    .size = vertices.size() * sizeof(RockVertex),
    .bufferUsage = vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eVertexBuffer,
    .memoryUsage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
    .name = modelIndex == 0 ? "boulder_vertices" : "rock_vertices",
  });
  model.indexBuffer = context.createBuffer(etna::Buffer::CreateInfo{
    .size = indices.size() * sizeof(uint32_t),
    .bufferUsage = vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eIndexBuffer,
    .memoryUsage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
    .name = modelIndex == 0 ? "boulder_indices" : "rock_indices",
  });

  auto commands = context.createOneShotCmdMgr();
  etna::BlockingTransferHelper transfer({.stagingSize = 4 * 1024 * 1024});
  transfer.uploadBuffer<RockVertex>(*commands, model.vertexBuffer, 0, vertices);
  transfer.uploadBuffer<uint32_t>(*commands, model.indexBuffer, 0, indices);

  if (gltf.materials.empty())
    throw std::runtime_error("Rock glTF has no material: " + path.string());
  const auto& material = gltf.materials.front();
  const int albedoTexture = material.pbrMetallicRoughness.baseColorTexture.index;
  const int normalTexture = material.normalTexture.index;
  const int armTexture = material.pbrMetallicRoughness.metallicRoughnessTexture.index;
  if (albedoTexture < 0 || normalTexture < 0 || armTexture < 0)
    throw std::runtime_error("Rock glTF has incomplete PBR textures: " + path.string());

  auto imageForTexture = [&gltf](int textureIndex) -> const tinygltf::Image& {
    const auto& texture = gltf.textures.at(static_cast<size_t>(textureIndex));
    return gltf.images.at(static_cast<size_t>(texture.source));
  };
  auto uploadTexture = [&context, &commands, &transfer](
                         const tinygltf::Image& image,
                         vk::Format format,
                         const char* name) {
    std::vector<uint8_t> pixels = rgbaPixels(image);
    const vk::Extent3D extent{
      static_cast<uint32_t>(image.width), static_cast<uint32_t>(image.height), 1};
    etna::Image texture = context.createImage(etna::Image::CreateInfo{
      .extent = extent,
      .name = name,
      .format = format,
      .imageUsage = vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst |
        vk::ImageUsageFlagBits::eSampled,
      .mipLevels = static_cast<std::size_t>(std::bit_width(std::max(extent.width, extent.height))),
    });
    transfer.uploadImage(*commands, texture, 0, 0, asBytes(pixels));
    return texture;
  };

  model.albedo = uploadTexture(
    imageForTexture(albedoTexture),
    vk::Format::eR8G8B8A8Srgb,
    modelIndex == 0 ? "boulder_albedo" : "rock_albedo");
  model.normal = uploadTexture(
    imageForTexture(normalTexture),
    vk::Format::eR8G8B8A8Unorm,
    modelIndex == 0 ? "boulder_normal" : "rock_normal");
  model.arm = uploadTexture(
    imageForTexture(armTexture),
    vk::Format::eR8G8B8A8Unorm,
    modelIndex == 0 ? "boulder_arm" : "rock_arm");

  const auto commandBuffer = commands->start();
  ETNA_CHECK_VK_RESULT(commandBuffer.begin(vk::CommandBufferBeginInfo{}));
  generateMipmaps(commandBuffer, model.albedo);
  generateMipmaps(commandBuffer, model.normal);
  generateMipmaps(commandBuffer, model.arm);
  etna::flush_barriers(commandBuffer);
  ETNA_CHECK_VK_RESULT(commandBuffer.end());
  commands->submitAndWait(commandBuffer);

  model.indexCount = static_cast<uint32_t>(indices.size());
  model.minY = minY;
  model.normalizationScale = 1.0f / std::max(maxY - minY, 0.001f);
}

void WorldRenderer::loadShaders()
{
  etna::create_program("terrain_height", {DEFERRED_SHADERS_ROOT "heightmap.comp.spv"});
  etna::create_program("terrain_depth", {DEFERRED_SHADERS_ROOT "terrain.vert.spv"});
  etna::create_program("rock_depth", {DEFERRED_SHADERS_ROOT "rock.vert.spv"});
  etna::create_program(
    "terrain_surface",
    {DEFERRED_SHADERS_ROOT "terrain.vert.spv", DEFERRED_SHADERS_ROOT "terrain.frag.spv"});
  etna::create_program(
    "rock_surface",
    {DEFERRED_SHADERS_ROOT "rock.vert.spv", DEFERRED_SHADERS_ROOT "rock.frag.spv"});
  etna::create_program(
    "projective_decals",
    {DEFERRED_SHADERS_ROOT "fullscreen.vert.spv", DEFERRED_SHADERS_ROOT "decal.frag.spv"});
  etna::create_program(
    "deferred_lighting",
    {DEFERRED_SHADERS_ROOT "fullscreen.vert.spv", DEFERRED_SHADERS_ROOT "lighting.frag.spv"});
}

void WorldRenderer::setupPipelines(vk::Format swapchainFormat)
{
  auto& pipelines = etna::get_context().getPipelineManager();
  heightPipeline = pipelines.createComputePipeline("terrain_height", {});
  depthPipelines = createGeometryPipelines(true);
  setupGBufferPipelines();
  lightingPipeline = pipelines.createGraphicsPipeline("deferred_lighting", {
    .depthConfig = {},
    .fragmentShaderOutput = {.colorAttachmentFormats = {swapchainFormat}},
  });
}

void WorldRenderer::setupGBufferPipelines()
{
  geometryPipelines = createGeometryPipelines(false);
  const auto format = gBufferFormat(compactGBuffer);
  etna::GraphicsPipeline::CreateInfo info{
    .depthConfig = {},
    .fragmentShaderOutput = {.colorAttachmentFormats = {format, format}},
  };
  info.blendingConfig.attachments.resize(2, info.blendingConfig.attachments.front());
  decalPipeline = etna::get_context().getPipelineManager().createGraphicsPipeline(
    "projective_decals", info);
}

WorldRenderer::GeometryPipelines WorldRenderer::createGeometryPipelines(bool depthOnly)
{
  auto& pipelines = etna::get_context().getPipelineManager();
  etna::GraphicsPipeline::CreateInfo info{
    .depthConfig = {
      .depthTestEnable = vk::True,
      .depthWriteEnable = depthOnly ? vk::True : vk::False,
      .depthCompareOp = depthOnly ? vk::CompareOp::eLess : vk::CompareOp::eEqual,
      .maxDepthBounds = 1.0f,
    },
    .fragmentShaderOutput = {.depthAttachmentFormat = DepthFormat},
  };
  if (depthOnly)
    info.blendingConfig.attachments.clear();
  else
  {
    auto format = gBufferFormat(compactGBuffer);
    info.fragmentShaderOutput.colorAttachmentFormats = {format, format};
    info.blendingConfig.attachments.resize(2, info.blendingConfig.attachments.front());
  }
  info.vertexShaderInput.bindings = {etna::VertexShaderInputDescription::Binding{
    .byteStreamDescription = {
      .stride = sizeof(Vertex),
      .attributes = {
        {.format = vk::Format::eR32G32Sfloat, .offset = offsetof(Vertex, position)},
        {.format = vk::Format::eR32G32Sfloat, .offset = offsetof(Vertex, uv)},
      },
    },
  }};
  auto terrain = pipelines.createGraphicsPipeline(depthOnly ? "terrain_depth" : "terrain_surface", info);

  info.vertexShaderInput.bindings = {etna::VertexShaderInputDescription::Binding{
    .byteStreamDescription = {
      .stride = sizeof(RockVertex),
      .attributes = {
        {.format = vk::Format::eR32G32B32Sfloat, .offset = offsetof(RockVertex, position)},
        {.format = vk::Format::eR32G32B32Sfloat, .offset = offsetof(RockVertex, normal)},
        {.format = vk::Format::eR32G32Sfloat, .offset = offsetof(RockVertex, uv)},
      },
    },
  }};
  auto rocks = pipelines.createGraphicsPipeline(depthOnly ? "rock_depth" : "rock_surface", info);
  return {std::move(terrain), std::move(rocks)};
}

void WorldRenderer::update(const FramePacket& packet)
{
  float aspect = static_cast<float>(resolution.x) / static_cast<float>(resolution.y);
  uniforms.projView = packet.camera.projTm(aspect) * packet.camera.viewTm();
  uniforms.inverseProjView = glm::inverse(uniforms.projView);
  uniforms.cameraPosition = glm::vec4(packet.camera.position, 1.0f);
}

float WorldRenderer::sampleTerrainHeight(float worldX, float worldZ) const
{
  const glm::vec2 point{
    2.0f * worldX / uniforms.terrainParams.x,
    2.0f * worldZ / uniforms.terrainParams.x,
  };

  auto hash = [this](glm::vec2 position) {
    position.x = fract(position.x * 123.34f);
    position.y = fract(position.y * 456.21f);
    const float offset = glm::dot(
      position,
      position + glm::vec2(45.32f + static_cast<float>(noise.seed)));
    position += glm::vec2(offset);
    return fract(position.x * position.y);
  };
  auto valueNoise = [&hash](glm::vec2 position) {
    const glm::vec2 cell = glm::floor(position);
    const glm::vec2 local = position - cell;
    const glm::vec2 blend = local * local * (3.0f - 2.0f * local);
    const float a = hash(cell);
    const float b = hash(cell + glm::vec2(1.0f, 0.0f));
    const float c = hash(cell + glm::vec2(0.0f, 1.0f));
    const float d = hash(cell + glm::vec2(1.0f, 1.0f));
    return glm::mix(glm::mix(a, b, blend.x), glm::mix(c, d, blend.x), blend.y);
  };

  float value = 0.0f;
  float weight = 1.0f;
  float weightSum = 0.0f;
  float frequency = noise.frequency;
  for (int octave = 0; octave < noise.octaves; ++octave)
  {
    value += valueNoise(point * frequency) * weight;
    weightSum += weight;
    frequency *= noise.lacunarity;
    weight *= noise.gain;
  }
  value /= std::max(weightSum, 0.0001f);

  const float radial = smoothStep(noise.radius, noise.radius + noise.falloff, glm::length(point));
  value = value * noise.amplitude - radial;
  return std::clamp(
    (value - noise.seaLevel) / std::max(1.0f - noise.seaLevel, 0.001f),
    0.0f,
    1.0f);
}

bool WorldRenderer::isInsideFrustum(const glm::vec3& position) const
{
  const glm::vec4 clip = uniforms.projView * glm::vec4(position, 1.0f);
  if (clip.w <= 0.0f)
    return false;

  const glm::vec3 ndc = glm::vec3(clip) / clip.w;
  constexpr float margin = 0.08f;
  return ndc.x >= -1.0f - margin && ndc.x <= 1.0f + margin &&
    ndc.y >= -1.0f - margin && ndc.y <= 1.0f + margin &&
    ndc.z >= -margin && ndc.z <= 1.0f + margin;
}

void WorldRenderer::updateVisibleRocks()
{
  for (auto& instances : visibleRocks)
  {
    instances.clear();
    instances.reserve(512);
  }

  const glm::vec3 camera = glm::vec3(uniforms.cameraPosition);
  const float terrainHalfSize = uniforms.terrainParams.x * 0.5f;
  const int terrainMinCell = static_cast<int>(std::floor(-terrainHalfSize / RockCellSize));
  const int terrainMaxCell = static_cast<int>(std::ceil(terrainHalfSize / RockCellSize));
  const int minCellX = std::max(
    terrainMinCell,
    static_cast<int>(std::floor((camera.x - rockSettings.drawDistance) / RockCellSize)));
  const int maxCellX = std::min(
    terrainMaxCell,
    static_cast<int>(std::ceil((camera.x + rockSettings.drawDistance) / RockCellSize)));
  const int minCellZ = std::max(
    terrainMinCell,
    static_cast<int>(std::floor((camera.z - rockSettings.drawDistance) / RockCellSize)));
  const int maxCellZ = std::min(
    terrainMaxCell,
    static_cast<int>(std::ceil((camera.z + rockSettings.drawDistance) / RockCellSize)));

  for (int cellZ = minCellZ; cellZ <= maxCellZ; ++cellZ)
  {
    for (int cellX = minCellX; cellX <= maxCellX; ++cellX)
    {
      const float worldX = (static_cast<float>(cellX) + hash01(cellX, cellZ, 0)) * RockCellSize;
      const float worldZ = (static_cast<float>(cellZ) + hash01(cellX, cellZ, 1)) * RockCellSize;
      if (
        worldX < -terrainHalfSize || worldX > terrainHalfSize || worldZ < -terrainHalfSize ||
        worldZ > terrainHalfSize)
        continue;

      const float height = sampleTerrainHeight(worldX, worldZ);
      const float aboveBeach = smoothStep(0.08f, 0.28f, height);
      const float belowSnow = 1.0f - smoothStep(0.72f, 0.92f, height);
      const float placementChance = rockSettings.density * aboveBeach * belowSnow;
      if (hash01(cellX, cellZ, 2) > placementChance)
        continue;

      const glm::vec2 cameraOffset{worldX - camera.x, worldZ - camera.z};
      if (glm::length(cameraOffset) > rockSettings.drawDistance)
        continue;

      const uint32_t modelIndex = hash01(cellX, cellZ, 3) < 0.5f ? 0u : 1u;
      auto& instances = visibleRocks[modelIndex];
      if (instances.size() >= MaxRockInstances)
        continue;

      const float randomScale = glm::mix(
        rockSettings.minScale,
        rockSettings.maxScale,
        hash01(cellX, cellZ, 4));
      const RockModel& model = rockModels[modelIndex];
      const float modelScale = randomScale * model.normalizationScale;
      const float groundY = height * uniforms.terrainParams.y;
      const glm::vec3 center{worldX, groundY + randomScale * 0.5f, worldZ};
      if (!isInsideFrustum(center))
        continue;

      glm::mat4 transform = glm::translate(
        glm::mat4(1.0f),
        glm::vec3(worldX, groundY - model.minY * modelScale, worldZ));
      transform = glm::rotate(
        transform,
        hash01(cellX, cellZ, 5) * 6.28318530718f,
        glm::vec3(0.0f, 1.0f, 0.0f));
      transform = glm::scale(transform, glm::vec3(modelScale));

      const float tint = 0.86f + 0.25f * hash01(cellX, cellZ, 6);
      instances.push_back(RockInstance{
        .transform = transform,
        .color = glm::vec4(tint, tint * 0.98f, tint * 0.94f, 1.0f),
      });
    }
  }
}

void WorldRenderer::drawGui()
{
  ImGui::SetNextWindowPos({12.0f, 12.0f}, ImGuiCond_FirstUseEver);
  ImGui::SetNextWindowSize({410.0f, 0.0f}, ImGuiCond_FirstUseEver);
  ImGui::Begin("Deferred shading", nullptr, ImGuiWindowFlags_AlwaysAutoResize);
  ImGui::Checkbox("Compact G-buffer", &requestedCompactGBuffer);
  ImGui::Text("G-buffer: %d bytes/pixel including depth", requestedCompactGBuffer ? 12 : 36);
  if (ImGui::CollapsingHeader("GPU timings", ImGuiTreeNodeFlags_DefaultOpen))
  {
    if (!profileQueries)
      ImGui::TextUnformatted("GPU timestamps unavailable");
    else
    {
      ImGui::TextUnformatted("Mean ms: geometry / decals / lighting / total");
      for (size_t i = 0; i < profileSamples.size(); ++i)
      {
        const ProfileSamples& samples = profileSamples[i];
        const char* label = i == 0 ? "Compact" : "Float32";
        if (samples.count == 0)
          ImGui::Text("%s: waiting for samples", label);
        else
        {
          glm::dvec3 mean = samples.sum / static_cast<double>(samples.count);
          ImGui::Text("%s (%zu): %.3f / %.3f / %.3f / %.3f", label, samples.count,
            mean.x, mean.y, mean.z, mean.x + mean.y + mean.z);
        }
      }
    }
  }

  if (ImGui::CollapsingHeader("Decals", ImGuiTreeNodeFlags_DefaultOpen))
  {
    ImGui::Checkbox("Enable decals", &decalsEnabled);
    ImGui::SliderFloat("Opacity", &uniforms.decalInfluence.x, 0.0f, 1.0f);
    ImGui::SliderFloat("Albedo influence", &uniforms.decalInfluence.y, 0.0f, 1.0f);
    ImGui::SliderFloat("Normal influence", &uniforms.decalInfluence.z, 0.0f, 1.0f);
    ImGui::SliderFloat("Roughness influence", &uniforms.decalInfluence.w, 0.0f, 1.0f);
  }
  if (ImGui::CollapsingHeader("Terrain, rocks and light"))
  {
    ImGui::SliderFloat("Frequency", &pendingNoise.frequency, 0.5f, 8.0f);
    ImGui::SliderInt("Octaves", &pendingNoise.octaves, 1, 10);
    ImGui::SliderFloat("Lacunarity", &pendingNoise.lacunarity, 1.2f, 3.5f);
    ImGui::SliderFloat("Gain", &pendingNoise.gain, 0.2f, 0.8f);
    ImGui::SliderInt("Seed", &pendingNoise.seed, 0, 1000);
    ImGui::SliderFloat("Island radius", &pendingNoise.radius, 0.2f, 0.9f);
    ImGui::SliderFloat("Island falloff", &pendingNoise.falloff, 0.05f, 0.8f);
    ImGui::SliderFloat("Sea level", &pendingNoise.seaLevel, 0.0f, 0.6f);

    if (ImGui::Button("Regenerate"))
    {
      noise = pendingNoise;
      regenerate = true;
    }

    ImGui::Separator();
    ImGui::SliderFloat("Height", &uniforms.terrainParams.y, 2.0f, 30.0f);
    ImGui::SliderFloat("Texture scale", &uniforms.terrainParams.z, 0.03f, 0.5f);
    ImGui::SliderFloat("Detail strength", &uniforms.terrainParams.w, 0.0f, 4.0f);
    ImGui::SliderFloat("Sand level", &uniforms.materialLevels.x, 0.05f, 0.4f);
    ImGui::SliderFloat("Rock level", &uniforms.materialLevels.y, 0.25f, 0.7f);
    ImGui::SliderFloat("Snow level", &uniforms.materialLevels.z, 0.5f, 0.95f);
    ImGui::SliderFloat("Blend", &uniforms.materialLevels.w, 0.01f, 0.15f);

    uniforms.materialLevels.y = std::max(
      uniforms.materialLevels.y, uniforms.materialLevels.x + 0.03f);
    uniforms.materialLevels.z = std::max(
      uniforms.materialLevels.z, uniforms.materialLevels.y + 0.03f);

    ImGui::Separator();
    ImGui::SliderFloat("Rock density", &rockSettings.density, 0.0f, 1.0f);
    ImGui::SliderFloat("Rock draw distance", &rockSettings.drawDistance, 5.0f, 80.0f);
    ImGui::SliderFloat("Minimum rock size", &rockSettings.minScale, 0.2f, 2.5f);
    ImGui::SliderFloat("Maximum rock size", &rockSettings.maxScale, 0.3f, 4.0f);
    rockSettings.maxScale = std::max(rockSettings.maxScale, rockSettings.minScale);
    ImGui::Separator();
    ImGui::SliderFloat3("Light direction", &uniforms.lightDirectionIntensity.x, -1.0f, 1.0f);
    ImGui::SliderFloat("Light intensity", &uniforms.lightDirectionIntensity.w, 0.1f, 8.0f);
    ImGui::ColorEdit3("Light color", &uniforms.lightColorAmbient.x);
    ImGui::SliderFloat("Ambient", &uniforms.lightColorAmbient.w, 0.0f, 0.4f);
    ImGui::Text("WASD, Q/E, Shift, right mouse");
    ImGui::Text("%.1f FPS", ImGui::GetIO().Framerate);
  }
  updateVisibleRocks();
  ImGui::Text(
    "Visible: %zu boulders, %zu rocks",
    visibleRocks[0].size(),
    visibleRocks[1].size());

  ImGui::End();
}

void WorldRenderer::render(
  vk::CommandBuffer commandBuffer, vk::Image target, vk::ImageView targetView)
{
  if (regenerate)
  {
    const auto program = etna::get_shader_program("terrain_height");
    auto set = etna::create_descriptor_set(
      program.getDescriptorLayoutId(0),
      commandBuffer,
      {etna::Binding{
        0,
        heightMap.genBinding(vk::Sampler{}, vk::ImageLayout::eGeneral)}});

    commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, heightPipeline.getVkPipeline());
    commandBuffer.bindDescriptorSets(
      vk::PipelineBindPoint::eCompute,
      heightPipeline.getVkPipelineLayout(),
      0,
      {set.getVkSet()},
      {});
    commandBuffer.pushConstants(
      heightPipeline.getVkPipelineLayout(),
      vk::ShaderStageFlagBits::eCompute,
      0,
      sizeof(NoiseParams),
      &noise);
    etna::flush_barriers(commandBuffer);
    commandBuffer.dispatch(HeightMapSize / 16, HeightMapSize / 16, 1);
    regenerate = false;
  }

  updateDecals();
  etna::Buffer& uniformBuffer = uniformBuffers->get();
  std::memcpy(uniformBuffer.data(), &uniforms, sizeof(Uniforms));
  for (size_t i = 0; i < visibleRocks.size(); ++i)
  {
    if (!visibleRocks[i].empty())
    {
      std::memcpy(rockInstanceBuffers[i]->get().data(), visibleRocks[i].data(),
        visibleRocks[i].size() * sizeof(RockInstance));
    }
  }

  vk::QueryPool queries = beginProfiling(commandBuffer);
  renderGeometry(commandBuffer, uniformBuffer, true);
  if (queries)
    commandBuffer.writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, queries, 0);

  renderGeometry(commandBuffer, uniformBuffer, false);
  if (queries)
    commandBuffer.writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, queries, 1);

  const bool applyDecals = decalsEnabled && uniforms.decalInfluence.x > 0.0f;
  if (applyDecals)
    renderFullscreen(commandBuffer, uniformBuffer, geometryBuffer, {}, {}, true);
  if (queries)
    commandBuffer.writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, queries, 2);

  renderFullscreen(commandBuffer, uniformBuffer, applyDecals ? decalBuffer : geometryBuffer,
    target, targetView, false);
  if (queries)
    commandBuffer.writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, queries, 3);
}

void WorldRenderer::renderGeometry(
  vk::CommandBuffer commandBuffer, const etna::Buffer& uniformBuffer, bool depthOnly)
{
  const GeometryPipelines& pipelines = depthOnly ? depthPipelines : geometryPipelines;
  const auto terrainProgram = etna::get_shader_program(depthOnly ? "terrain_depth" : "terrain_surface");
  std::vector<etna::Binding> terrainBindings{
    {0, uniformBuffer.genBinding()},
    {1, heightMap.genBinding(heightSampler.get(), ShaderRead)},
  };
  if (!depthOnly)
  {
    etna::Image::ViewParams arrayView{.type = vk::ImageViewType::e2DArray};
    terrainBindings.push_back({2, albedoMaps.genBinding(materialSampler.get(), ShaderRead, arrayView)});
    terrainBindings.push_back({3, roughnessMaps.genBinding(materialSampler.get(), ShaderRead, arrayView)});
    terrainBindings.push_back({4, detailHeightMaps.genBinding(materialSampler.get(), ShaderRead, arrayView)});
  }
  const auto terrainSet = etna::create_descriptor_set(
    terrainProgram.getDescriptorLayoutId(0), commandBuffer, std::move(terrainBindings));

  const auto rockProgram = etna::get_shader_program(depthOnly ? "rock_depth" : "rock_surface");
  std::array<vk::DescriptorSet, 2> rockSets{};
  for (size_t i = 0; i < rockModels.size(); ++i)
  {
    if (visibleRocks[i].empty())
      continue;

    std::vector<etna::Binding> bindings{{0, uniformBuffer.genBinding()}};
    if (!depthOnly)
    {
      const RockModel& model = rockModels[i];
      bindings.push_back({1, model.albedo.genBinding(rockSampler.get(), ShaderRead)});
      bindings.push_back({2, model.normal.genBinding(rockSampler.get(), ShaderRead)});
      bindings.push_back({3, model.arm.genBinding(rockSampler.get(), ShaderRead)});
    }
    bindings.push_back({4, rockInstanceBuffers[i]->get().genBinding()});
    rockSets[i] = etna::create_descriptor_set(rockProgram.getDescriptorLayoutId(0), commandBuffer,
      std::move(bindings)).getVkSet();
  }

  std::vector<etna::RenderTargetState::AttachmentParams> colors;
  if (!depthOnly)
    colors = {colorAttachment(geometryBuffer.albedoAo), colorAttachment(geometryBuffer.normalMaterial)};
  etna::RenderTargetState targets(commandBuffer, {{0, 0}, {resolution.x, resolution.y}}, colors, {
    .image = depthImage.get(),
    .view = depthImage.getView({}),
    .loadOp = depthOnly ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad,
    .storeOp = depthOnly ? vk::AttachmentStoreOp::eStore : vk::AttachmentStoreOp::eNone,
  });

  commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, pipelines.terrain.getVkPipeline());
  commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics,
    pipelines.terrain.getVkPipelineLayout(), 0, {terrainSet.getVkSet()}, {});
  commandBuffer.bindVertexBuffers(0, {vertexBuffer.get()}, {0});
  commandBuffer.bindIndexBuffer(indexBuffer.get(), 0, vk::IndexType::eUint32);
  commandBuffer.drawIndexed(indexCount, 1, 0, 0, 0);

  commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, pipelines.rocks.getVkPipeline());
  for (size_t i = 0; i < rockModels.size(); ++i)
  {
    if (!rockSets[i])
      continue;

    const RockModel& model = rockModels[i];
    commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics,
      pipelines.rocks.getVkPipelineLayout(), 0, {rockSets[i]}, {});
    commandBuffer.bindVertexBuffers(0, {model.vertexBuffer.get()}, {0});
    commandBuffer.bindIndexBuffer(model.indexBuffer.get(), 0, vk::IndexType::eUint32);
    commandBuffer.drawIndexed(model.indexCount, static_cast<uint32_t>(visibleRocks[i].size()), 0, 0, 0);
  }
}

void WorldRenderer::renderFullscreen(
  vk::CommandBuffer commandBuffer,
  const etna::Buffer& uniformBuffer,
  const GBuffer& input,
  vk::Image target,
  vk::ImageView targetView,
  bool applyDecals)
{
  const auto program = etna::get_shader_program(applyDecals ? "projective_decals" : "deferred_lighting");
  const auto& pipeline = applyDecals ? decalPipeline : lightingPipeline;
  std::vector<etna::Binding> bindings{
    {0, uniformBuffer.genBinding()},
    {1, input.albedoAo.genBinding(gBufferSampler.get(), ShaderRead)},
    {2, input.normalMaterial.genBinding(gBufferSampler.get(), ShaderRead)},
    {3, depthImage.genBinding(gBufferSampler.get(), DepthRead)},
  };
  std::vector<etna::RenderTargetState::AttachmentParams> colors;
  if (applyDecals)
  {
    bindings.push_back({4, decalAlbedoMap.genBinding(decalSampler.get(), ShaderRead)});
    bindings.push_back({5, decalNormalRoughnessMap.genBinding(decalSampler.get(), ShaderRead)});
    colors = {colorAttachment(decalBuffer.albedoAo), colorAttachment(decalBuffer.normalMaterial)};
  }
  else
    colors = {{.image = target, .view = targetView, .loadOp = vk::AttachmentLoadOp::eDontCare}};

  const auto set = etna::create_descriptor_set(
    program.getDescriptorLayoutId(0), commandBuffer, std::move(bindings));
  etna::RenderTargetState targets(commandBuffer, {{0, 0}, {resolution.x, resolution.y}}, colors, {});
  commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline.getVkPipeline());
  commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics,
    pipeline.getVkPipelineLayout(), 0, {set.getVkSet()}, {});
  commandBuffer.draw(3, 1, 0, 0);
}

void WorldRenderer::initializeProfiling()
{
  auto& context = etna::get_context();
  auto device = context.getPhysicalDevice();
  timestampBits = device.getQueueFamilyProperties()[context.getQueueFamilyIdx()].timestampValidBits;
  if (timestampBits == 0)
    return;

  timestampPeriod = device.getProperties().limits.timestampPeriod;
  profileQueries.emplace(context.getMainWorkCount(), [&context](size_t) {
    return ProfileQueries{etna::unwrap_vk_result(context.getDevice().createQueryPoolUnique({
      .queryType = vk::QueryType::eTimestamp,
      .queryCount = TimestampCount,
    }))};
  });
}

vk::QueryPool WorldRenderer::beginProfiling(vk::CommandBuffer commandBuffer)
{
  if (!profileQueries)
    return {};

  auto& queries = profileQueries->get();
  std::array<uint64_t, TimestampCount> timestamps{};
  auto pool = queries.pool.get();
  if (queries.pending && etna::get_context().getDevice().getQueryPoolResults(
        pool, 0, TimestampCount, sizeof(timestamps), timestamps.data(), sizeof(uint64_t),
        vk::QueryResultFlagBits::e64) == vk::Result::eSuccess)
  {
    const uint64_t mask = std::numeric_limits<uint64_t>::max() >> (64 - timestampBits);
    glm::dvec3 duration;
    for (int i = 0; i < duration.length(); ++i)
    {
      uint64_t ticks = (timestamps[i + 1] - timestamps[i]) & mask;
      duration[i] = static_cast<double>(ticks) * timestampPeriod / 1e6;
    }

    auto& samples = profileSamples[queries.compact ? 0 : 1];
    if (samples.count == samples.samples.size())
      samples.sum -= samples.samples[samples.next];
    else
      ++samples.count;
    samples.sum += duration;
    samples.samples[samples.next] = duration;
    samples.next = (samples.next + 1) % samples.samples.size();
  }
  commandBuffer.resetQueryPool(pool, 0, TimestampCount);
  queries.pending = true;
  queries.compact = compactGBuffer;
  return pool;
}
