#include "Blueberry\Graphics\Material.h"

#include "Blueberry\Graphics\Shader.h"
#include "Blueberry\Graphics\Texture.h"
#include "Blueberry\Graphics\Texture2D.h"
#include "Blueberry\Graphics\GfxTexture.h"
#include "Blueberry\Graphics\GfxDevice.h"
#include "Blueberry\Graphics\DefaultTextures.h"
#include "Blueberry\Core\ClassDB.h"
#include "Blueberry\Tools\CRCHelper.h"

namespace Blueberry
{
	DATA_DEFINITION(TextureData)
	{
		DEFINE_FIELD(TextureData, m_Name, BindingType::String, FieldOptions())
		DEFINE_FIELD(TextureData, m_Texture, BindingType::ObjectPtr, FieldOptions().SetObjectType(&Texture::Type))
	}

	DATA_DEFINITION(IntegerData)
	{
		DEFINE_FIELD(IntegerData, m_Name, BindingType::String, FieldOptions())
		DEFINE_FIELD(IntegerData, m_Value, BindingType::Int, FieldOptions())
	}

	DATA_DEFINITION(FloatData)
	{
		DEFINE_FIELD(FloatData, m_Name, BindingType::String, FieldOptions())
		DEFINE_FIELD(FloatData, m_Value, BindingType::Float, FieldOptions())
	}

	OBJECT_DEFINITION(Material, Object)
	{
		DEFINE_BASE_FIELDS(Material, Object)
		DEFINE_FIELD(Material, m_Shader, BindingType::ObjectPtr, FieldOptions().SetObjectType(&Shader::Type))
		DEFINE_FIELD(Material, m_Textures, BindingType::DataList, FieldOptions().SetObjectType(&TextureData::Type))
		DEFINE_FIELD(Material, m_Integers, BindingType::DataList, FieldOptions().SetObjectType(&IntegerData::Type))
		DEFINE_FIELD(Material, m_Floats, BindingType::DataList, FieldOptions().SetObjectType(&FloatData::Type))
		DEFINE_FIELD(Material, m_ActiveKeywords, BindingType::StringList, FieldOptions())
		DEFINE_FIELD(Material, m_RenderingMode, BindingType::Enum, FieldOptions().SetEnumHint("Opaque,AlphaClip,Transparent,Additive"))
	}

	const String& TextureData::GetName()
	{
		return m_Name;
	}

	void TextureData::SetName(const String& name)
	{
		m_Name = name;
	}

	Texture* TextureData::GetTexture()
	{
		return m_Texture.Get();
	}

	void TextureData::SetTexture(Texture* texture)
	{
		m_Texture = texture;
	}

	const String& IntegerData::GetName()
	{
		return m_Name;
	}

	void IntegerData::SetName(const String& name)
	{
		m_Name = name;
	}

	int32_t IntegerData::GetValue()
	{
		return m_Value;
	}

	void IntegerData::SetValue(int32_t value)
	{
		m_Value = value;
	}

	const String& FloatData::GetName()
	{
		return m_Name;
	}

	void FloatData::SetName(const String& name)
	{
		m_Name = name;
	}

	float FloatData::GetValue()
	{
		return m_Value;
	}

	void FloatData::SetValue(float value)
	{
		m_Value = value;
	}

	void Material::OnPropertiesChanged()
	{
		Apply();
	}

	Material* Material::Create(Shader* shader)
	{
		Material* material = Object::Create<Material>();
		material->SetShader(shader);
		return material;
	}

	Shader* Material::GetShader()
	{
		return m_Shader.Get();
	}

	void Material::SetShader(Shader* shader)
	{
		if (m_Shader != shader)
		{
			if (m_Shader.IsValid())
			{
				m_Shader->m_Dependencies.erase(m_ObjectId);
			}
			m_Shader = shader;
			Apply();
			if (m_Shader.IsValid())
			{
				m_Shader->m_Dependencies.emplace(m_ObjectId);
			}
		}
	}

	const ShaderData* Material::GetShaderData()
	{
		if (m_Shader.IsValid())
		{
			return &m_Shader.Get()->GetData();
		}
		return nullptr;
	}

	List<TextureData>& Material::GetTextureDatas()
	{
		return m_Textures;
	}

	void Material::AddTextureData(const TextureData& data)
	{
		m_Textures.push_back(data);
		FillData();
	}

	void Material::AddFloatData(const FloatData& data)
	{
		m_Floats.push_back(data);
		FillData();
	}

	void Material::AddIntegerData(const IntegerData& data)
	{
		m_Integers.push_back(data);
		FillData();
	}

	bool Material::HasKeyword(const String& keyword) const
	{
		return std::find(m_ActiveKeywords.begin(), m_ActiveKeywords.end(), keyword) != m_ActiveKeywords.end();
	}

	void Material::SetKeyword(const String& keyword, bool enabled)
	{
		auto it = std::find(m_ActiveKeywords.begin(), m_ActiveKeywords.end(), keyword);
		if (it != m_ActiveKeywords.end() && !enabled)
		{
			m_ActiveKeywords.erase(it);
		}
		else if (enabled)
		{
			m_ActiveKeywords.push_back(keyword);
		}
		m_ActiveKeywordsMask = UINT32_MAX;
	}

	uint32_t Material::GetActiveKeywordsMask()
	{
		if (m_ActiveKeywordsMask == UINT32_MAX)
		{
			CalculateKeywordMask();
		}
		return m_ActiveKeywordsMask;
	}

	RenderingMode Material::GetRenderingMode() const
	{
		return m_RenderingMode;
	}

	void Material::SetRenderingMode(RenderingMode renderingMode)
	{
		m_RenderingMode = renderingMode;
	}

	bool Material::HasProperty(const String& name)
	{
		for (auto& textureData : m_Textures)
		{
			if (textureData.m_Name == name)
			{
				return true;
			}
		}
		for (auto& integerData : m_Integers)
		{
			if (integerData.m_Name == name)
			{
				return true;
			}
		}
		for (auto& floatData : m_Floats)
		{
			if (floatData.m_Name == name)
			{
				return true;
			}
		}
		return false;
	}

	Texture* Material::GetTexture(size_t id)
	{
		if (m_IsPropertiesDirty)
		{
			Apply();
		}

		for (auto& binding : m_BindedTextures)
		{
			if (binding.id == id)
			{
				return static_cast<Texture*>(ObjectDB::GetObject(binding.objectId));
			}
		}
		return nullptr;
	}

	Texture* Material::GetTexture(const String& name)
	{
		return GetTexture(TO_HASH(name));
	}

	void Material::SetTexture(size_t id, Texture* texture)
	{
		ApplyTextureBinding(id, texture);
	}

	void Material::SetTexture(const String& name, Texture* texture)
	{
		SetTexture(TO_HASH(name), texture);
	}

	int32_t Material::GetInteger(size_t id)
	{
		if (m_IsPropertiesDirty)
		{
			Apply();
		}

		for(auto& binding : m_BindedIntegers)
		{
			if (binding.id == id)
			{
				return binding.value;
			}
		}
		return 0;
	}

	int32_t Material::GetInteger(const String& name)
	{
		return GetInteger(TO_HASH(name));
	}

	void Material::SetInteger(size_t id, int32_t value)
	{
		ApplyIntegerBinding(id, value);
	}

	void Material::SetInteger(const String& name, int32_t value)
	{
		SetInteger(TO_HASH(name), value);
	}

	float Material::GetFloat(size_t id)
	{
		if (m_IsPropertiesDirty)
		{
			Apply();
		}
		
		for (auto& binding : m_BindedFloats)
		{
			if (binding.id == id)
			{
				return binding.value;
			}
		}
		return 0.0f;
	}

	float Material::GetFloat(const String& name)
	{
		return GetFloat(TO_HASH(name));
	}

	void Material::SetFloat(size_t id, float value)
	{
		ApplyFloatBinding(id, value);
	}

	void Material::SetFloat(const String& name, float value)
	{
		SetFloat(TO_HASH(name), value);
	}

	uint32_t Material::GetPropertiesCRC()
	{
		if (m_IsPropertiesDirty)
		{
			Apply();
		}

		if (m_PropertiesCrc == UINT32_MAX)
		{
			m_PropertiesCrc = 0;
			for (auto& binding : m_BindedTextures)
			{
				m_PropertiesCrc = CRCHelper::Calculate(binding.index, m_PropertiesCrc);
			}
			for (auto& binding : m_BindedFloats)
			{
				m_PropertiesCrc = CRCHelper::Calculate(binding.value, m_PropertiesCrc);
			}
			for (auto& binding : m_BindedIntegers)
			{
				if (binding.override == ShaderOverride::None)
				{
					m_PropertiesCrc = CRCHelper::Calculate(binding.value, m_PropertiesCrc);
				}
			}
		}
		return m_PropertiesCrc;
	}

	uint32_t Material::GetPipelineStateCRC()
	{
		if (m_IsPropertiesDirty)
		{
			Apply();
		}

		if (m_PipelineStateCrc == UINT32_MAX)
		{
			m_PipelineStateCrc = 0;
			m_PipelineStateCrc = CRCHelper::Calculate(m_Shader->m_ObjectId, m_PipelineStateCrc);
			m_PipelineStateCrc = CRCHelper::Calculate(m_Shader->m_UpdateCount, m_PipelineStateCrc);
			m_PipelineStateCrc = CRCHelper::Calculate(m_Overrides.data(), m_Overrides.size() * sizeof(int32_t), m_PipelineStateCrc);
		}
		return m_PipelineStateCrc;
	}

	GfxBuffer* Material::GetPerMaterialDataBuffer()
	{
		if (m_PerMaterialDataBuffer == nullptr)
		{
			BufferProperties bufferProperties = {};
			bufferProperties.elementCount = 32;
			bufferProperties.elementSize = sizeof(Vector4);
			bufferProperties.usageFlags = BufferUsageFlags::ConstantBuffer;

			GfxDevice::CreateBuffer(bufferProperties, m_PerMaterialDataBuffer);
		}
		return m_PerMaterialDataBuffer;
	}

	void Material::Apply()
	{
		if (m_Shader.IsValid())
		{
			m_Shader->m_Dependencies.emplace(m_ObjectId);
			m_IsPropertiesDirty = false;
		}
		FillData();
		m_PipelineStateCrc = UINT32_MAX;
		m_ActiveKeywordsMask = UINT32_MAX;
	}

	void Material::OnNotify(void* args)
	{
		Object* caller = static_cast<Object*>(args);
		if (caller->IsClassType(Texture::Type))
		{
			ObjectId objectId = caller->GetObjectId();
			Texture* texture = static_cast<Texture*>(caller);
			for (auto& binding : m_BindedTextures)
			{
				if (binding.objectId == objectId)
				{
					binding.index = texture->Get()->GetIndex();
					m_PropertiesCrc = UINT32_MAX;
					return;
				}
			}
		}
		else
		{
			m_PipelineStateCrc = UINT32_MAX;
			m_IsPropertiesDirty = true;
		}
	}

	void Material::FillData()
	{
		memset(m_Overrides.data(), 0, m_Overrides.size() * sizeof(int32_t));
		// TODO do this only if something with shader changed
		if (m_Shader.IsValid())
		{
			for (auto& property : m_Shader->GetData().GetProperties())
			{
				PropertyData::PropertyType type = property.GetType();
				if (type == PropertyData::PropertyType::Float)
				{
					size_t id = TO_HASH(property.GetName());
					ApplyFloatBinding(id, property.GetDefaultFloatValue());
				}
				else if (type == PropertyData::PropertyType::Integer)
				{
					size_t id = TO_HASH(property.GetName());
					ApplyIntegerBinding(id, property.GetDefaultIntegerValue());
				}
				else if (type == PropertyData::PropertyType::Texture)
				{
					size_t id = TO_HASH(property.GetName());
					Texture* texture = DefaultTextures::GetTexture(property.GetDefaultTextureName(), property.GetTextureDimension());
					if (texture != nullptr)
					{
						ApplyTextureBinding(id, texture);
					}
				}
			}
		}
		for (auto const& textureData : m_Textures)
		{
			if (textureData.m_Texture.IsValid())
			{
				size_t key = TO_HASH(textureData.m_Name);
				Texture* texture = textureData.m_Texture.Get();
				ApplyTextureBinding(key, texture);
				if (texture->GetState() == ObjectState::Default)
				{
					texture->m_Dependencies.emplace(m_ObjectId);
				}
			}
		}
		for (auto const& integerData : m_Integers)
		{
			size_t key = TO_HASH(integerData.m_Name);
			int32_t value = integerData.m_Value;
			ApplyIntegerBinding(key, value);
		}
		for (auto const& floatData : m_Floats)
		{
			size_t key = TO_HASH(floatData.m_Name);
			float value = floatData.m_Value;
			ApplyFloatBinding(key, value);
		}
	}

	void Material::CalculateKeywordMask()
	{
		m_ActiveKeywordsMask = 0;
		for (auto& keyword : m_ActiveKeywords)
		{
			m_ActiveKeywordsMask |= m_Shader->m_LocalKeywords.GetMask(TO_HASH(keyword));
		}
	}

	void Material::ApplyTextureBinding(size_t id, Texture* texture)
	{
		for (auto& binding : m_BindedTextures)
		{
			if (binding.id == id)
			{
				binding.objectId = texture->GetObjectId();
				binding.index = texture->Get()->GetIndex();
				m_PropertiesCrc = UINT32_MAX;
				return;
			}
		}
		m_BindedTextures.push_back({ id, texture->GetObjectId(), texture->Get()->GetIndex() });
	}

	void Material::ApplyIntegerBinding(size_t id, int32_t value)
	{
		for (auto& binding : m_BindedIntegers)
		{
			if (binding.id == id)
			{
				binding.value = value;
				if (binding.override != ShaderOverride::None)
				{
					SetOverrideValue(binding.override, value + 1);
					m_PipelineStateCrc = UINT32_MAX;
				}
				else
				{
					m_PropertiesCrc = UINT32_MAX;
				}
				return;
			}
		}
		ShaderOverride override = m_Shader->GetOverride(id);
		if (override != ShaderOverride::None)
		{
			SetOverrideValue(override, value + 1);
			m_PipelineStateCrc = UINT32_MAX;
		}
		else
		{
			m_PropertiesCrc = UINT32_MAX;
		}
		m_BindedIntegers.push_back({ id, value, override });
	}

	void Material::ApplyFloatBinding(size_t id, float value)
	{
		m_PropertiesCrc = UINT32_MAX;
		for (auto& binding : m_BindedFloats)
		{
			if (binding.id == id)
			{
				binding.value = value;
				return;
			}
		}
		m_BindedFloats.push_back({ id, value });
	}

	void Material::SetOverrideValue(ShaderOverride shaderOverride, int32_t value)
	{
		const int32_t mask = static_cast<int32_t>(shaderOverride);
		for (size_t i = 0; i < 8; ++i)
		{
			if ((mask & (1u << i)) != 0)
			{
				m_Overrides[i] = value;
			}
		}
	}
}