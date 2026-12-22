#include "GfxRenderStateCacheDX12.h"

#include "Blueberry\Graphics\Shader.h"
#include "Blueberry\Graphics\Material.h"
#include "Blueberry\Graphics\VertexLayout.h"

#include "GfxDeviceDX12.h"
#include "GfxShaderDX12.h"
#include "GfxTextureDX12.h"
#include "GfxBufferDX12.h"

namespace Blueberry
{
	static GfxRenderStateDX12 s_DefaultRenderState = {};

	bool GfxPipelineStateKeyDX12::operator==(const GfxPipelineStateKeyDX12& other) const
	{
		return memcmp(this, &other, sizeof(GfxPipelineStateKeyDX12)) == 0;
	}

	bool GfxPipelineStateKeyDX12::operator!=(const GfxPipelineStateKeyDX12& other) const
	{
		return memcmp(this, &other, sizeof(GfxPipelineStateKeyDX12)) != 0;
	}

	bool GfxBindingStateKeyDX12::operator==(const GfxBindingStateKeyDX12& other) const
	{
		return memcmp(this, &other, sizeof(GfxBindingStateKeyDX12)) == 0;
	}

	bool GfxBindingStateKeyDX12::operator!=(const GfxBindingStateKeyDX12& other) const
	{
		return memcmp(this, &other, sizeof(GfxBindingStateKeyDX12)) != 0;
	}

	GfxRenderStateCacheDX12::GfxRenderStateCacheDX12(GfxDeviceDX12* device) : m_Device(device)
	{
		std::fill_n(s_DefaultRenderState.vertexConstantBuffers, _countof(s_DefaultRenderState.vertexConstantBuffers), device->m_EmptyCbv.GetCPU());
		std::fill_n(s_DefaultRenderState.vertexShaderResourceViews, _countof(s_DefaultRenderState.vertexShaderResourceViews), device->m_EmptySrv.GetCPU());
		std::fill_n(s_DefaultRenderState.geometryConstantBuffers, _countof(s_DefaultRenderState.geometryConstantBuffers), device->m_EmptyCbv.GetCPU());
		std::fill_n(s_DefaultRenderState.pixelConstantBuffers, _countof(s_DefaultRenderState.pixelConstantBuffers), device->m_EmptyCbv.GetCPU());
		std::fill_n(s_DefaultRenderState.pixelShaderResourceViews, _countof(s_DefaultRenderState.pixelShaderResourceViews), device->m_EmptySrv.GetCPU());
	}

	D3D12_BLEND GetBlend(BlendMode blend)
	{
		switch (blend)
		{
		case BlendMode::Zero: return D3D12_BLEND_ZERO;
		case BlendMode::One: return D3D12_BLEND_ONE;
		case BlendMode::SrcColor: return D3D12_BLEND_SRC_COLOR;
		case BlendMode::OneMinusSrcColor: return D3D12_BLEND_INV_SRC_COLOR;
		case BlendMode::SrcAlpha: return D3D12_BLEND_SRC_ALPHA;
		case BlendMode::OneMinusSrcAlpha: return D3D12_BLEND_INV_SRC_ALPHA;
		case BlendMode::DstColor: return D3D12_BLEND_DEST_COLOR;
		case BlendMode::OneMinusDstColor: return D3D12_BLEND_INV_DEST_COLOR;
		case BlendMode::DstAlpha: return D3D12_BLEND_DEST_ALPHA;
		case BlendMode::OneMinusDstAlpha: return D3D12_BLEND_INV_DEST_ALPHA;
		default: return D3D12_BLEND_ONE;
		}
	}

	D3D12_PRIMITIVE_TOPOLOGY_TYPE GetPrimitiveTopology(Topology topology)
	{
		switch (topology)
		{
		case Topology::Unknown: return D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED;
		case Topology::PointList: return D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT;
		case Topology::LineList: return D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE;
		case Topology::LineStrip: return D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE;
		case Topology::TriangleList: return D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
		default: return D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED;
		}
	}

	GfxRenderStateDX12 GfxRenderStateCacheDX12::GetRenderState(Material* material, uint64_t passId, VertexLayout* meshLayout, GfxTargetInfoDX12& targetInfo, Topology topology, uint32_t depthBias, float slopeDepthBias, bool isCounterClockwise, bool isSolid)
	{
		uint64_t keywordMask = static_cast<uint64_t>(Shader::GetActiveKeywordsMask()) | (static_cast<uint64_t>(material->GetActiveKeywordsMask()) << 32);
		Shader* shader = material->GetShader();
		ObjectId shaderObjectId = shader->GetObjectId();
		ObjectId materialObjectId = material->GetObjectId();
		uint32_t meshLayoutCrc = meshLayout->GetCrc();
		uint32_t pipelineStateCrc = material->GetPipelineStateCRC();

		GfxRenderStateDX12 renderState = s_DefaultRenderState;
		GfxBindingStateKeyDX12 key = { keywordMask, passId, shaderObjectId, materialObjectId, meshLayoutCrc, targetInfo, topology, depthBias, slopeDepthBias, isCounterClockwise, isSolid  };

		auto it = m_BindingStates.find(key);
		if (it != m_BindingStates.end() && it->second.pipelineStateCrc == pipelineStateCrc)
		{
			FillRenderState(material, renderState, it->second);
		}
		else
		{
			// Can skip this part if only pipeline state has changed in material without shader change/recompilation but it is a rare case
			GfxPassData passData = GetPassData(material, passId);

			if (!passData.isValid)
			{
				renderState.isValid = false;
				return renderState;
			}

			auto dxVertexShader = static_cast<GfxVertexShaderDX12*>(passData.vertexShader);
			auto dxGeometryShader = static_cast<GfxGeometryShaderDX12*>(passData.geometryShader);
			auto dxFragmentShader = static_cast<GfxFragmentShaderDX12*>(passData.fragmentShader);

			GfxBindingStateDX12 bindingState = {};
			List<size_t> usedTextures = {};

			// Vertex global constant buffers
			for (auto it = dxVertexShader->m_ConstantBufferSlots.begin(); it != dxVertexShader->m_ConstantBufferSlots.end(); it++)
			{
				uint32_t offset = 0;
				for (auto it1 = m_Device->m_BindedBuffers.begin(); it1 < m_Device->m_BindedBuffers.end(); ++it1, ++offset)
				{
					if (it1->id == it->id)
					{
						bindingState.vertexBuffers.push_back({ offset, true, it->cbvIndex, UINT8_MAX });
						break;
					}
				}
			}

			// Vertex global structured buffers
			for (auto it = dxVertexShader->m_BufferSRVSlots.begin(); it != dxVertexShader->m_BufferSRVSlots.end(); it++)
			{
				uint32_t offset = 0;
				for (auto it1 = m_Device->m_BindedBuffers.begin(); it1 < m_Device->m_BindedBuffers.end(); ++it1, ++offset)
				{
					if (it1->id == it->id)
					{
						bindingState.vertexBuffers.push_back({ offset, true, UINT8_MAX, it->srvIndex });
						break;
					}
				}
			}

			// Vertex material textures
			for (auto it = dxVertexShader->m_TextureSRVSamplerSlots.begin(); it != dxVertexShader->m_TextureSRVSamplerSlots.end(); it++)
			{
				uint32_t offset = GetTextureSlot(material, it->id);
				if (offset != UINT32_MAX)
				{
					usedTextures.push_back(it->id);
					bindingState.vertexTextures.push_back({ offset, false, it->srvIndex, it->samplerIndex != 255 ? it->samplerIndex : UINT8_MAX });
				}
			}

			// Vertex global textures
			for (auto it = dxVertexShader->m_TextureSRVSamplerSlots.begin(); it != dxVertexShader->m_TextureSRVSamplerSlots.end(); it++)
			{
				uint32_t offset = 0;
				for (auto it1 = m_Device->m_BindedTextures.begin(); it1 < m_Device->m_BindedTextures.end(); ++it1, ++offset)
				{
					if (it1->id == it->id)
					{
						if (std::find(usedTextures.begin(), usedTextures.end(), it1->id) == usedTextures.end())
						{
							bindingState.vertexTextures.push_back({ offset, true, it->srvIndex, it->samplerIndex != 255 ? it->samplerIndex : UINT8_MAX });
						}
						break;
					}
				}
			}
			usedTextures.clear();

			if (dxGeometryShader != nullptr)
			{
				// Geometry global constant buffers
				for (auto it = dxGeometryShader->m_ConstantBufferSlots.begin(); it != dxGeometryShader->m_ConstantBufferSlots.end(); it++)
				{
					uint32_t offset = 0;
					for (auto it1 = m_Device->m_BindedBuffers.begin(); it1 < m_Device->m_BindedBuffers.end(); ++it1, ++offset)
					{
						if (it1->id == it->id)
						{
							bindingState.geometryBuffers.push_back({ offset, true, it->cbvIndex, UINT8_MAX });
							break;
						}
					}
				}
			}

			// Fragment global constant buffers
			for (auto it = dxFragmentShader->m_ConstantBufferSlots.begin(); it != dxFragmentShader->m_ConstantBufferSlots.end(); it++)
			{
				uint32_t offset = 0;
				for (auto it1 = m_Device->m_BindedBuffers.begin(); it1 < m_Device->m_BindedBuffers.end(); ++it1, ++offset)
				{
					if (it1->id == it->id)
					{
						bindingState.pixelBuffers.push_back({ offset, true, it->cbvIndex, UINT8_MAX });
						break;
					}
				}
			}

			// Fragment global structured buffers
			for (auto it = dxFragmentShader->m_BufferSRVSlots.begin(); it != dxFragmentShader->m_BufferSRVSlots.end(); it++)
			{
				uint32_t offset = 0;
				for (auto it1 = m_Device->m_BindedBuffers.begin(); it1 < m_Device->m_BindedBuffers.end(); ++it1, ++offset)
				{
					if (it1->id == it->id)
					{
						bindingState.pixelBuffers.push_back({ offset, true, UINT8_MAX, it->srvIndex });
						break;
					}
				}
			}

			// Fragment material textures
			for (auto it = dxFragmentShader->m_TextureSRVSamplerSlots.begin(); it != dxFragmentShader->m_TextureSRVSamplerSlots.end(); it++)
			{
				if (it->srvIndex == UINT8_MAX)
				{
					continue;
				}
				uint32_t offset = GetTextureSlot(material, it->id);
				if (offset != UINT32_MAX)
				{
					usedTextures.push_back(it->id);
					bindingState.pixelTextures.push_back({ offset, false, it->srvIndex, it->samplerIndex != 255 ? it->samplerIndex : UINT8_MAX });
				}
			}

			// Fragment per material data
			if (dxFragmentShader->m_PerMaterialDataCbvIndex != UINT8_MAX)
			{
				bindingState.pixelPerMaterial.bufferSlot = dxFragmentShader->m_PerMaterialDataCbvIndex;
				bindingState.pixelPerMaterial.buffer = static_cast<GfxBufferDX12*>(material->GetPerMaterialDataBuffer());

				for (auto it = dxFragmentShader->m_FieldSlots.begin(); it != dxFragmentShader->m_FieldSlots.end(); it++)	// TODO store type
				{
					bindingState.pixelPerMaterial.fields.push_back({ it->id, it->offset });
				}

				for (auto it = dxFragmentShader->m_BindlessTextureSRVSamplerSlots.begin(); it != dxFragmentShader->m_BindlessTextureSRVSamplerSlots.end(); it++)
				{
					if (it->srvOffset == UINT_MAX)
					{
						continue;
					}
					uint32_t offset = GetTextureSlot(material, it->id);	// TODO need to handle texture deletion
					if (offset != UINT32_MAX)
					{
						usedTextures.push_back(it->id);
						bindingState.pixelPerMaterial.bindlessTextures.push_back({ offset, it->srvOffset, it->samplerOffset != UINT_MAX ? it->samplerOffset : UINT_MAX });
					}
				}
			}

			// Fragment global textures
			for (auto it = dxFragmentShader->m_TextureSRVSamplerSlots.begin(); it != dxFragmentShader->m_TextureSRVSamplerSlots.end(); it++)
			{
				if (it->srvIndex == UINT8_MAX)
				{
					continue;
				}
				uint32_t offset = 0;
				for (auto it1 = m_Device->m_BindedTextures.begin(); it1 < m_Device->m_BindedTextures.end(); ++it1, ++offset)
				{
					if (it1->id == it->id)
					{
						if (std::find(usedTextures.begin(), usedTextures.end(), it1->id) == usedTextures.end())
						{
							bindingState.pixelTextures.push_back({ offset, true, it->srvIndex, it->samplerIndex != 255 ? it->samplerIndex : UINT8_MAX });
						}
						break;
					}
				}
			}

			// Vertex static samplers
			for (auto it = dxVertexShader->m_StaticSamplerSlots.begin(); it != dxVertexShader->m_StaticSamplerSlots.end(); it++)
			{
				bindingState.vertexStaticSamplers.push_back({ static_cast<uint8_t>(m_Device->GetSampler(it->wrapMode, it->filterMode)), it->samplerIndex });
			}

			// Fragment static samplers
			for (auto it = dxFragmentShader->m_StaticSamplerSlots.begin(); it != dxFragmentShader->m_StaticSamplerSlots.end(); it++)
			{
				bindingState.pixelStaticSamplers.push_back({ static_cast<uint8_t>(m_Device->GetSampler(it->wrapMode, it->filterMode)), it->samplerIndex });
			}

			GfxPipelineStateKeyDX12 pKey = { shaderObjectId, shader->GetChangesCount(), passData, meshLayoutCrc, targetInfo, topology, depthBias, slopeDepthBias, isCounterClockwise, isSolid };
			
			auto pIt = m_PipelineStates.find(pKey);
			if (pIt != m_PipelineStates.end())
			{
				bindingState.pipelineState = pIt->second.Get();
			}
			else
			{
				ComPtr<ID3D12PipelineState> pipelineState;
				D3D12_GRAPHICS_PIPELINE_STATE_DESC pipelineStateDesc = {};
				pipelineStateDesc.pRootSignature = m_Device->GetGraphicsRootSignature();
				pipelineStateDesc.VS.pShaderBytecode = dxVertexShader->m_Blob.data();
				pipelineStateDesc.VS.BytecodeLength = dxVertexShader->m_Blob.size();
				pipelineStateDesc.PS.pShaderBytecode = dxFragmentShader->m_Blob.data();
				pipelineStateDesc.PS.BytecodeLength = dxFragmentShader->m_Blob.size();
				if (dxGeometryShader != nullptr)
				{
					pipelineStateDesc.GS.pShaderBytecode = dxGeometryShader->m_Blob.data();
					pipelineStateDesc.GS.BytecodeLength = dxGeometryShader->m_Blob.size();
				}
				pipelineStateDesc.SampleMask = UINT_MAX;
				pipelineStateDesc.PrimitiveTopologyType = GetPrimitiveTopology(topology);
				pipelineStateDesc.NumRenderTargets = targetInfo.renderTargetCount;
				for (UINT i = 0; i < targetInfo.renderTargetCount; ++i)
				{
					pipelineStateDesc.RTVFormats[i] = targetInfo.renderTargetFormats[i];
				}
				pipelineStateDesc.DSVFormat = targetInfo.depthStencilFormat;
				pipelineStateDesc.SampleDesc.Count = targetInfo.sampleCount;
				pipelineStateDesc.SampleDesc.Quality = targetInfo.sampleQuality;
				pipelineStateDesc.NodeMask = 1;
				pipelineStateDesc.Flags = D3D12_PIPELINE_STATE_FLAG_NONE;

				for (uint32_t i = 0; i < RENDERABLE_VERTEX_ATTRIBUTE_COUNT; ++i)
				{
					uint32_t offset = meshLayout->GetOffset(i);
					uint8_t index = dxVertexShader->m_LayoutIndices[i];
					if (index != UINT8_MAX)
					{
						dxVertexShader->m_InputElementDescs[index].AlignedByteOffset = offset;
					}
				}

				D3D12_INPUT_LAYOUT_DESC& inputLayoutDesc = pipelineStateDesc.InputLayout;
				inputLayoutDesc.pInputElementDescs = dxVertexShader->m_InputElementDescs.data();
				inputLayoutDesc.NumElements = static_cast<UINT>(dxVertexShader->m_InputElementDescs.size());

				bool hasRenderTarget = targetInfo.renderTargetCount > 0;
				bool hasDepthStencil = targetInfo.depthStencilFormat != DXGI_FORMAT_UNKNOWN;

				D3D12_BLEND_DESC& blendDesc = pipelineStateDesc.BlendState;
				blendDesc.AlphaToCoverageEnable = false;
				blendDesc.IndependentBlendEnable = false;
				blendDesc.RenderTarget[0].BlendEnable = hasRenderTarget;
				blendDesc.RenderTarget[0].SrcBlend = GetBlend(passData.blendSrcColor);
				blendDesc.RenderTarget[0].DestBlend = GetBlend(passData.blendDstColor);
				blendDesc.RenderTarget[0].BlendOp = D3D12_BLEND_OP_ADD;
				blendDesc.RenderTarget[0].SrcBlendAlpha = GetBlend(passData.blendSrcAlpha);
				blendDesc.RenderTarget[0].DestBlendAlpha = GetBlend(passData.blendDstAlpha);
				blendDesc.RenderTarget[0].BlendOpAlpha = D3D12_BLEND_OP_ADD;
				blendDesc.RenderTarget[0].RenderTargetWriteMask = hasRenderTarget ? D3D12_COLOR_WRITE_ENABLE_ALL : 0;

				D3D12_RASTERIZER_DESC& rasterizerDesc = pipelineStateDesc.RasterizerState;
				rasterizerDesc.FillMode = isSolid ? D3D12_FILL_MODE_SOLID : D3D12_FILL_MODE_WIREFRAME;
				rasterizerDesc.CullMode = static_cast<D3D12_CULL_MODE>(static_cast<uint32_t>(passData.cullMode) + 1);;
				rasterizerDesc.FrontCounterClockwise = isCounterClockwise;
				rasterizerDesc.DepthBias = depthBias;
				rasterizerDesc.DepthBiasClamp = D3D12_DEFAULT_DEPTH_BIAS_CLAMP;
				rasterizerDesc.SlopeScaledDepthBias = slopeDepthBias;
				rasterizerDesc.MultisampleEnable = true;
				rasterizerDesc.AntialiasedLineEnable = true;
				rasterizerDesc.ForcedSampleCount = 0;
				rasterizerDesc.ConservativeRaster = D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF;

				D3D12_DEPTH_STENCIL_DESC& depthStencilDesc = pipelineStateDesc.DepthStencilState;
				depthStencilDesc.DepthEnable = hasDepthStencil;
				depthStencilDesc.DepthWriteMask = passData.zWrite == ZWrite::On ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
				depthStencilDesc.DepthFunc = static_cast<D3D12_COMPARISON_FUNC>(static_cast<uint32_t>(passData.zTest) + 1);
				depthStencilDesc.StencilEnable = false;
				depthStencilDesc.FrontFace.StencilFailOp = D3D12_STENCIL_OP_KEEP;
				depthStencilDesc.FrontFace.StencilFunc = D3D12_COMPARISON_FUNC_ALWAYS;
				depthStencilDesc.BackFace = depthStencilDesc.FrontFace;

				HRESULT hr = m_Device->m_Device->CreateGraphicsPipelineState(&pipelineStateDesc, IID_PPV_ARGS(&pipelineState));
				if (SUCCEEDED(hr))
				{
					bindingState.pipelineState = pipelineState.Get();
					m_PipelineStates.insert_or_assign(pKey, pipelineState);
				}
			}
			if (bindingState.pipelineState == nullptr)
			{
				bindingState.isValid = false;
			}
			bindingState.pipelineStateCrc = pipelineStateCrc;
			FillRenderState(material, renderState, bindingState);
			m_BindingStates.insert_or_assign(key, std::move(bindingState));
		}
		return renderState;
	}

	void GfxRenderStateCacheDX12::FillRenderState(Material* material, GfxRenderStateDX12& renderState, GfxBindingStateDX12& bindingState)
	{
		renderState.pipelineState = bindingState.pipelineState;

		for (auto& buffer : bindingState.vertexBuffers)
		{
			GfxBufferDX12* dxBuffer = GfxBufferDX12::Get(m_Device->m_BindedBuffers[buffer.bindingIndex].index);
			if (buffer.bufferSlot != UINT8_MAX)
			{
				dxBuffer->SetState(D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
				renderState.vertexConstantBuffers[buffer.bufferSlot] = dxBuffer->GetConstantBufferView().GetCPU();
				renderState.vertexConstantBuffersCount = std::max(renderState.vertexConstantBuffersCount, buffer.bufferSlot + 1u);
			}
			if (buffer.srvSlot != UINT8_MAX)
			{
				dxBuffer->SetState(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
				renderState.vertexShaderResourceViews[buffer.srvSlot] = dxBuffer->GetShaderResourceView().GetCPU();
				renderState.vertexShaderResourceViewsCount = std::max(renderState.vertexShaderResourceViewsCount, buffer.srvSlot + 1u);
			}
		}

		for (auto& buffer : bindingState.geometryBuffers)
		{
			GfxBufferDX12* dxBuffer = GfxBufferDX12::Get(m_Device->m_BindedBuffers[buffer.bindingIndex].index);
			if (buffer.bufferSlot != UINT8_MAX)
			{
				dxBuffer->SetState(D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
				renderState.geometryConstantBuffers[buffer.bufferSlot] = dxBuffer->GetConstantBufferView().GetCPU();
				renderState.geometryConstantBuffersCount = std::max(renderState.geometryConstantBuffersCount, buffer.bufferSlot + 1u);
			}
			if (buffer.srvSlot != UINT8_MAX)
			{
				//dxBuffer->SetState(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
				//renderState.geometryShaderResourceViews[buffer.srvSlot] = dxBuffer->GetShaderResourceView().GetCPU();
				//renderState.geometryShaderResourceViewsCount = std::max(renderState.geometryShaderResourceViewsCount, buffer.srvSlot);
			}
		}

		for (auto& buffer : bindingState.pixelBuffers)
		{
			GfxBufferDX12* dxBuffer = GfxBufferDX12::Get(m_Device->m_BindedBuffers[buffer.bindingIndex].index);
			if (buffer.bufferSlot != UINT8_MAX)
			{
				dxBuffer->SetState(D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
				renderState.pixelConstantBuffers[buffer.bufferSlot] = dxBuffer->GetConstantBufferView().GetCPU();
				renderState.pixelConstantBuffersCount = std::max(renderState.pixelConstantBuffersCount, buffer.bufferSlot + 1u);
			}
			if (buffer.srvSlot != UINT8_MAX)
			{
				dxBuffer->SetState(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
				renderState.pixelShaderResourceViews[buffer.srvSlot] = dxBuffer->GetShaderResourceView().GetCPU();
				renderState.pixelShaderResourceViewsCount = std::max(renderState.pixelShaderResourceViewsCount, buffer.srvSlot + 1u);
			}
		}

		for (auto& texture : bindingState.vertexTextures)
		{
			uint32_t mip;
			uint32_t index;
			if (texture.isGlobal)
			{
				auto& bindedTexture = m_Device->m_BindedTextures[texture.bindingIndex];
				mip = bindedTexture.mip;
				index = bindedTexture.index;
			}
			else
			{
				mip = UINT32_MAX;
				index = GetTextureIndex(material, texture.bindingIndex);
			}
			GfxTextureDX12* dxTexture = GfxTextureDX12::Get(index);
			if (dxTexture == nullptr)
			{
				BB_ERROR("Texture is missing.");
				continue;
			}
			dxTexture->SetState(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, mip);
			renderState.vertexShaderResourceViews[texture.srvSlot] = mip == UINT32_MAX ? dxTexture->GetShaderResourceView().GetCPU() : dxTexture->GetShaderResourceView(0, mip).GetCPU();
			renderState.vertexShaderResourceViewsCount = std::max(renderState.vertexShaderResourceViewsCount, texture.srvSlot + 1u);
			if (texture.samplerSlot != UINT8_MAX)
			{
				uint8_t sampler = dxTexture->GetSampler();
				if (sampler == UINT8_MAX)
				{
					sampler = m_Device->GetSampler(dxTexture->GetWrapMode(), dxTexture->GetFilterMode());
					dxTexture->SetSampler(sampler);
				}
				renderState.vertexSamplers[texture.samplerSlot] = sampler;
				renderState.vertexSamplersCount = std::max(renderState.vertexSamplersCount, texture.samplerSlot + 1u);
			}
		}

		for (auto& texture : bindingState.pixelTextures)
		{
			uint32_t mip;
			uint32_t index;
			if (texture.isGlobal)
			{
				auto& bindedTexture = m_Device->m_BindedTextures[texture.bindingIndex];
				mip = bindedTexture.mip;
				index = bindedTexture.index;
			}
			else
			{
				mip = UINT32_MAX;
				index = GetTextureIndex(material, texture.bindingIndex);
			}
			GfxTextureDX12* dxTexture = GfxTextureDX12::Get(index);
			if (dxTexture == nullptr)
			{
				BB_ERROR("Texture is missing.");
				continue;
			}
			dxTexture->SetState(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, mip);
			renderState.pixelShaderResourceViews[texture.srvSlot] = mip == UINT32_MAX ? dxTexture->GetShaderResourceView().GetCPU() : dxTexture->GetShaderResourceView(0, mip).GetCPU();
			renderState.pixelShaderResourceViewsCount = std::max(renderState.pixelShaderResourceViewsCount, texture.srvSlot + 1u);
			if (texture.samplerSlot != UINT8_MAX)
			{
				uint8_t sampler = dxTexture->GetSampler();
				if (sampler == UINT8_MAX)
				{
					sampler = m_Device->GetSampler(dxTexture->GetWrapMode(), dxTexture->GetFilterMode());
					dxTexture->SetSampler(sampler);
				}
				renderState.pixelSamplers[texture.samplerSlot] = sampler;
				renderState.pixelSamplersCount = std::max(renderState.pixelSamplersCount, texture.samplerSlot + 1u);
			}
		}

		if (bindingState.pixelPerMaterial.buffer != nullptr)
		{
			if (material->GetPropertiesCRC() != bindingState.propertiesCrc)
			{
				uint8_t perMaterialData[sizeof(Vector4) * 32] = {};
				for (auto& field : bindingState.pixelPerMaterial.fields)
				{
					float value = material->GetFloat(field.id);
					memcpy(perMaterialData + field.offset, &value, sizeof(float));
				}
				for (auto& texture : bindingState.pixelPerMaterial.bindlessTextures)
				{
					GfxTextureDX12* dxTexture = GfxTextureDX12::Get(GetTextureIndex(material, texture.bindingIndex));
					if (dxTexture == nullptr)
					{
						BB_ERROR("Texture is missing.");
						continue;
					}

					dxTexture->SetState(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
					perMaterialData[texture.srvOffset] = dxTexture->GetRingShaderResourceView().GetIndex();

					if (texture.samplerOffset != UINT_MAX)
					{
						uint8_t sampler = dxTexture->GetSampler();
						if (sampler == UINT8_MAX)
						{
							sampler = m_Device->GetSampler(dxTexture->GetWrapMode(), dxTexture->GetFilterMode());
							dxTexture->SetSampler(sampler);
						}
						perMaterialData[texture.samplerOffset] = sampler;
					}
				}
				bindingState.pixelPerMaterial.buffer->SetData(perMaterialData, sizeof(Vector4) * 32);
				bindingState.propertiesCrc = material->GetPropertiesCRC();
			}
			renderState.pixelConstantBuffers[bindingState.pixelPerMaterial.bufferSlot] = bindingState.pixelPerMaterial.buffer->GetConstantBufferView().GetCPU();
			renderState.pixelConstantBuffersCount = std::max(renderState.pixelConstantBuffersCount, bindingState.pixelPerMaterial.bufferSlot + 1u);
		}

		for (auto& binding : bindingState.vertexStaticSamplers)
		{
			renderState.vertexSamplers[binding.slotIndex] = binding.sampler;
		}

		for (auto& binding : bindingState.pixelStaticSamplers)
		{
			renderState.pixelSamplers[binding.slotIndex] = binding.sampler;
		}

		renderState.isValid = bindingState.isValid;
	}
}