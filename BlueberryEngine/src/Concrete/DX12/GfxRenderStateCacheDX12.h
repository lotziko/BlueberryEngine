#pragma once

#include "Blueberry\Core\Base.h"
#include "Blueberry\Graphics\Enums.h"
#include "..\..\Blueberry\Graphics\GfxRenderStateCache.h"
#include "Concrete\Windows\ComPtr.h"
#include "Concrete\DX12\DX12.h"

namespace Blueberry
{
#pragma pack(push, 1)
	struct GfxTargetInfoDX12
	{
		DXGI_FORMAT renderTargetFormats[6] = {};
		UINT renderTargetCount;
		DXGI_FORMAT depthStencilFormat;
		UINT sampleCount;
		UINT sampleQuality;
	};

	struct GfxPipelineStateKeyDX12
	{
		ObjectId shaderId;
		size_t updateCount;
		GfxPassData passData;
		uint32_t meshLayoutCrc;
		GfxTargetInfoDX12 targetInfo;
		Topology topology;
		uint32_t depthBias;
		float slopeDepthBias;
		bool isCounterClockwise;
		bool isSolid;

		bool operator==(const GfxPipelineStateKeyDX12& other) const;
		bool operator!=(const GfxPipelineStateKeyDX12& other) const;
	};

	struct GfxBindingStateKeyDX12
	{
		uint64_t keywordsMask; // global + material
		uint64_t passId;
		ObjectId shaderId;
		ObjectId materialId;
		uint32_t meshLayoutCrc;
		GfxTargetInfoDX12 targetInfo;
		Topology topology;
		uint32_t depthBias;
		float slopeDepthBias;
		bool isCounterClockwise;
		bool isSolid;

		bool operator==(const GfxBindingStateKeyDX12& other) const;
		bool operator!=(const GfxBindingStateKeyDX12& other) const;
	};
#pragma pack(pop)
}

template <>
struct std::hash<Blueberry::GfxPipelineStateKeyDX12>
{
	size_t operator()(const Blueberry::GfxPipelineStateKeyDX12& key) const
	{
		return std::hash<uint64_t>()(key.shaderId) ^ (std::hash<size_t>()(key.updateCount) << 1) ^ (std::hash<uint32_t>()(key.meshLayoutCrc) << 2) ^ (std::hash<Blueberry::Topology>()(key.topology) << 3) ^ (std::hash<bool>()(key.isCounterClockwise) << 4) ^ (std::hash<bool>()(key.isSolid) << 5);
	}
};

template <>
struct std::hash<Blueberry::GfxBindingStateKeyDX12>
{
	size_t operator()(const Blueberry::GfxBindingStateKeyDX12& key) const
	{
		return std::hash<uint64_t>()(key.keywordsMask) ^ (std::hash<uint64_t>()(key.passId) << 1 ^ (std::hash<uint32_t>()(key.materialId) << 2));
	}
};

namespace Blueberry
{
	class Material;
	class VertexLayout;
	class GfxDeviceDX12;
	class GfxBufferDX12;

	struct GfxRenderStateDX12
	{
		ID3D12PipelineState* pipelineState;

		D3D12_CPU_DESCRIPTOR_HANDLE vertexShaderResourceViews[32];
		uint8_t vertexSamplers[16];
		D3D12_CPU_DESCRIPTOR_HANDLE pixelShaderResourceViews[32];
		uint8_t pixelSamplers[16];

		D3D12_CPU_DESCRIPTOR_HANDLE vertexConstantBuffers[8];
		D3D12_CPU_DESCRIPTOR_HANDLE geometryConstantBuffers[8];
		D3D12_CPU_DESCRIPTOR_HANDLE pixelConstantBuffers[8];

		UINT vertexShaderResourceViewsCount;
		UINT vertexSamplersCount;
		UINT pixelShaderResourceViewsCount;
		UINT pixelSamplersCount;
		UINT vertexConstantBuffersCount;
		UINT geometryConstantBuffersCount;
		UINT pixelConstantBuffersCount;

		bool isValid;
	};

	struct GfxTextureBindingDX12
	{
		uint32_t bindingIndex;
		bool isGlobal;
		uint8_t srvSlot;
		uint8_t samplerSlot;
	};

	struct GfxBufferBindingDX12
	{
		uint32_t bindingIndex;
		bool isGlobal;
		uint8_t bufferSlot;
		uint8_t srvSlot;
	};

	struct GfxStaticSamplerBindingDX12
	{
		uint8_t sampler;
		uint8_t slotIndex;
	};

	struct GfxFieldBindingDX12
	{
		size_t id;
		uint32_t offset;
	};

	struct GfxBindlessTextureBindingDX12
	{
		uint32_t bindingIndex;
		uint32_t srvOffset;
		uint32_t samplerOffset;
	};

	struct GfxPerMaterialBindingDX12
	{
		uint8_t bufferSlot;
		GfxBufferDX12* buffer;
		List<GfxFieldBindingDX12> fields;
		List<GfxBindlessTextureBindingDX12> bindlessTextures;
	};

	struct GfxBindingStateDX12
	{
		ID3D12PipelineState* pipelineState;

		List<GfxTextureBindingDX12> vertexTextures;
		List<GfxTextureBindingDX12> pixelTextures;

		List<GfxBufferBindingDX12> vertexBuffers;
		List<GfxBufferBindingDX12> geometryBuffers;
		List<GfxBufferBindingDX12> pixelBuffers;

		List<GfxStaticSamplerBindingDX12> vertexStaticSamplers;
		List<GfxStaticSamplerBindingDX12> pixelStaticSamplers;

		GfxPerMaterialBindingDX12 pixelPerMaterial;

		uint32_t pipelineStateCrc = 0;
		uint32_t propertiesCrc = 0;
		bool isValid = true;
	};

	class GfxRenderStateCacheDX12 : GfxRenderStateCache
	{
	public:
		GfxRenderStateCacheDX12() = default;
		GfxRenderStateCacheDX12(GfxDeviceDX12* device);
		~GfxRenderStateCacheDX12() = default;

		GfxRenderStateDX12 GetRenderState(Material* material, uint64_t passId, VertexLayout* meshLayout, GfxTargetInfoDX12& targetInfo, Topology topology, uint32_t depthBias, float slopeDepthBias, bool isCounterClockwise, bool isSolid);
	
	private:
		void FillRenderState(Material* material, GfxRenderStateDX12& renderState, GfxBindingStateDX12& bindingState);

	private:
		GfxDeviceDX12* m_Device;
		Dictionary<GfxPipelineStateKeyDX12, ComPtr<ID3D12PipelineState>> m_PipelineStates;
		Dictionary<GfxBindingStateKeyDX12, GfxBindingStateDX12> m_BindingStates;
	};
}