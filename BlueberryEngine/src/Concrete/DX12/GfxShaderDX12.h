#pragma once

#include "..\..\Blueberry\Graphics\GfxShader.h"
#include "Blueberry\Graphics\Enums.h"
#include "Blueberry\Graphics\VertexLayout.h"
#include "Concrete\Windows\ComPtr.h"
#include "Concrete\DX12\DX12.h"

namespace Blueberry
{
	template<typename BaseType>
	class GfxShaderDX12 : public BaseType
	{
	protected:
		struct ConstantBufferSlot
		{
			size_t id;
			uint8_t cbvIndex;
		};

		struct TextureSRVSamplerSlot
		{
			size_t id;
			uint8_t srvIndex;
			uint8_t samplerIndex;
		};

		struct StaticSamplerSlot
		{
			FilterMode filterMode;
			WrapMode wrapMode;
			uint8_t samplerIndex;
		};

		struct BufferSRVSlot
		{
			size_t id;
			uint8_t srvIndex;
		};

		ByteData m_Blob;
		List<ConstantBufferSlot> m_ConstantBufferSlots = {};
		List<TextureSRVSamplerSlot> m_TextureSRVSamplerSlots = {};
		List<StaticSamplerSlot> m_StaticSamplerSlots = {};
		List<BufferSRVSlot> m_BufferSRVSlots = {};

		friend class GfxDeviceDX12;
		friend class GfxRenderStateCacheDX12;
	};

	class GfxVertexShaderDX12 : public GfxShaderDX12<GfxVertexShader>
	{
	public:
		bool Initialize(ID3D12Device* device, const ByteData& vertexData);

	private:
		List<D3D12_INPUT_ELEMENT_DESC> m_InputElementDescs;
		List<String> m_SemanticNames;
		uint8_t m_LayoutIndices[VERTEX_ATTRIBUTE_COUNT];
		uint32_t m_Crc;

		friend class GfxDeviceDX12;
		friend class GfxRenderStateCacheDX12;
	};

	class GfxGeometryShaderDX12 : public GfxShaderDX12<GfxGeometryShader>
	{
	public:
		bool Initialize(ID3D12Device* device, const ByteData& geometryData);

		friend class GfxDeviceDX12;
		friend class GfxRenderStateCacheDX12;
	};

	class GfxFragmentShaderDX12 : public GfxShaderDX12<GfxFragmentShader>
	{
	public:
		bool Initialize(ID3D12Device* device, const ByteData& fragmentData);

	private:
		struct FieldSlot
		{
			size_t id;
			UINT offset;
		};

		struct BindlessTextureSRVSamplerSlot
		{
			size_t id;
			UINT srvOffset;
			UINT samplerOffset;
		};

		List<FieldSlot> m_FieldSlots = {};
		List<BindlessTextureSRVSamplerSlot> m_BindlessTextureSRVSamplerSlots = {};
		uint8_t m_PerMaterialDataCbvIndex = UINT8_MAX;

		friend class GfxDeviceDX12;
		friend class GfxRenderStateCacheDX12;
	};
}