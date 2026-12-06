#pragma once

#include "..\..\Blueberry\Graphics\GfxShader.h"
#include "Blueberry\Graphics\Enums.h"
#include "Blueberry\Graphics\VertexLayout.h"
#include "Concrete\Windows\ComPtr.h"
#include "Concrete\DX11\DX11.h"

namespace Blueberry
{
	template<typename BaseType, typename ShaderType>
	class GfxShaderDX11 : public BaseType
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

		ComPtr<ShaderType> m_Shader = nullptr;
		List<ConstantBufferSlot> m_ConstantBufferSlots = {};
		List<TextureSRVSamplerSlot> m_TextureSRVSamplerSlots = {};
		List<StaticSamplerSlot> m_StaticSamplerSlots = {};
		List<BufferSRVSlot> m_BufferSRVSlots = {};

		friend class GfxDeviceDX11;
		friend class GfxRenderStateCacheDX11;
	};

	class GfxVertexShaderDX11 : public GfxShaderDX11<GfxVertexShader, ID3D11VertexShader>
	{
	public:
		bool Initialize(ID3D11Device* device, const ByteData& vertexData);

	private:
		ID3D11InputLayout* CreateLayout();

		ID3D11Device* m_Device;
		List<D3D11_INPUT_ELEMENT_DESC> m_InputElementDescs;
		List<String> m_SemanticNames;
		ByteData m_Blob;
		uint8_t m_LayoutIndices[VERTEX_ATTRIBUTE_COUNT];
		uint32_t m_Crc;

		friend class GfxDeviceDX11;
		friend class GfxRenderStateCacheDX11;
	};

	class GfxGeometryShaderDX11 : public GfxShaderDX11<GfxGeometryShader, ID3D11GeometryShader>
	{
	public:
		bool Initialize(ID3D11Device* device, const ByteData& geometryData);

		friend class GfxDeviceDX11;
		friend class GfxRenderStateCacheDX11;
	};

	class GfxFragmentShaderDX11 : public GfxShaderDX11<GfxFragmentShader, ID3D11PixelShader>
	{
	public:
		bool Initialize(ID3D11Device* device, const ByteData& fragmentData);

	private:
		struct FieldSlot
		{
			size_t id;
			UINT offset;
		};

		List<FieldSlot> m_FieldSlots = {};
		uint8_t m_PerMaterialDataCbvIndex = UINT8_MAX;

		friend class GfxDeviceDX11;
		friend class GfxRenderStateCacheDX11;
	};
}