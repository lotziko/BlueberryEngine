#include "GfxRenderStateCache.h"

#include "Blueberry\Graphics\Material.h"

namespace Blueberry
{
	GfxPassData GfxRenderStateCache::GetPassData(Material* material, uint64_t passId)
	{
		GfxPassData data = {};
		Shader* shader = material->GetShader();
		auto& shaderData = shader->GetData();
		if (passId > 32)
		{
			passId = shaderData.FindPassIndex(passId);
		}
		if (passId >= 0 && passId < shaderData.GetPassCount())
		{
			auto& shaderPass = shaderData.GetPass(passId);
			uint32_t vertexFlags = 0;
			uint32_t fragmentFlags = 0;
			const List<String>& vertexKeywords = shaderPass.GetVertexKeywords();
			const List<String>& fragmentKeywords = shaderPass.GetFragmentKeywords();

			if (material->m_ActiveKeywords.size() > 0)
			{
				for (auto& keyword : material->m_ActiveKeywords)
				{
					for (int i = 0; i < vertexKeywords.size(); ++i)
					{
						if (vertexKeywords[i] == keyword)
						{
							vertexFlags |= 1 << i;
						}
					}
					for (int i = 0; i < fragmentKeywords.size(); ++i)
					{
						if (fragmentKeywords[i] == keyword)
						{
							fragmentFlags |= 1 << i;
						}
					}
				}
			}
			if (Shader::s_ActiveKeywords.size() > 0)
			{
				for (size_t i = 0; i < vertexKeywords.size(); ++i)
				{
					size_t id = TO_HASH(vertexKeywords[i]);
					for (size_t j = 0; j < Shader::s_ActiveKeywords.size(); ++j)
					{
						if (Shader::s_ActiveKeywords[j] == id)
						{
							vertexFlags |= 1 << i;
							break;
						}
					}
				}
				for (size_t i = 0; i < fragmentKeywords.size(); ++i)
				{
					size_t id = TO_HASH(fragmentKeywords[i]);
					for (size_t j = 0; j < Shader::s_ActiveKeywords.size(); ++j)
					{
						if (Shader::s_ActiveKeywords[j] == id)
						{
							fragmentFlags |= 1 << i;
							break;
						}
					}
				}
			}
			const ShaderVariant variant = shader->GetVariant(vertexFlags, fragmentFlags, passId);
			data.vertexShader = variant.vertexShader;
			data.geometryShader = variant.geometryShader;
			data.fragmentShader = variant.fragmentShader;
			data.cullMode = material->m_Overrides[0] == 0 ? shaderPass.GetCullMode() : static_cast<CullMode>(material->m_Overrides[0] - 1);
			data.blendSrcColor = material->m_Overrides[1] == 0 ? shaderPass.GetBlendSrcColor() : static_cast<BlendMode>(material->m_Overrides[1] - 1);
			data.blendSrcAlpha = material->m_Overrides[2] == 0 ? shaderPass.GetBlendSrcAlpha() : static_cast<BlendMode>(material->m_Overrides[2] - 1);
			data.blendDstColor = material->m_Overrides[3] == 0 ? shaderPass.GetBlendDstColor() : static_cast<BlendMode>(material->m_Overrides[3] - 1);
			data.blendDstAlpha = material->m_Overrides[4] == 0 ? shaderPass.GetBlendDstAlpha() : static_cast<BlendMode>(material->m_Overrides[4] - 1);
			data.zTest = material->m_Overrides[6] == 0 ? shaderPass.GetZTest() : static_cast<ZTest>(material->m_Overrides[6] - 1);
			data.zWrite = material->m_Overrides[7] == 0 ? shaderPass.GetZWrite() : static_cast<ZWrite>(material->m_Overrides[7] - 1);
			data.isValid = true;
		}
		else
		{
			data.isValid = false;
		}
		return data;
	}

	uint32_t GfxRenderStateCache::GetTextureSlot(Material* material, size_t id) const
	{
		for (size_t i = 0; i < material->m_BindedTextures.size(); ++i)
		{
			if (material->m_BindedTextures[i].id == id)
			{
				return static_cast<uint32_t>(i);
			}
		}
		return UINT32_MAX;
	}

	uint32_t GfxRenderStateCache::GetTextureIndex(Material* material, uint32_t slotIndex) const
	{
		return material->m_BindedTextures[slotIndex].index;
	}
}