#include "Blueberry\Graphics\Shader.h"

#include "Blueberry\Core\ObjectDB.h"
#include "Blueberry\Core\NotifyableInterface.h"
#include "Blueberry\Core\ClassDB.h"
#include "Blueberry\Graphics\GfxDevice.h"
#include "..\Graphics\GfxShader.h"
#include "Blueberry\Graphics\DefaultTextures.h"

namespace Blueberry
{
	DATA_DEFINITION(PropertyData)
	{
		DEFINE_FIELD(PropertyData, m_Name, BindingType::String, FieldOptions())
		DEFINE_FIELD(PropertyData, m_Type, BindingType::Enum, FieldOptions())
		DEFINE_FIELD(PropertyData, m_DefaultTextureName, BindingType::String, FieldOptions())
		DEFINE_FIELD(PropertyData, m_TextureDimension, BindingType::Enum, FieldOptions())
		DEFINE_FIELD(PropertyData, m_DefaultIntegerValue, BindingType::Int, FieldOptions())
		DEFINE_FIELD(PropertyData, m_DefaultVectorValue, BindingType::Vector4, FieldOptions())
		DEFINE_FIELD(PropertyData, m_ShaderOverride, BindingType::Enum, FieldOptions())
	}

	DATA_DEFINITION(PassData)
	{
		DEFINE_FIELD(PassData, m_Name, BindingType::String, FieldOptions())
		DEFINE_FIELD(PassData, m_CullMode, BindingType::Enum, FieldOptions())
		DEFINE_FIELD(PassData, m_SrcBlendColor, BindingType::Enum, FieldOptions())
		DEFINE_FIELD(PassData, m_SrcBlendAlpha, BindingType::Enum, FieldOptions())
		DEFINE_FIELD(PassData, m_DstBlendColor, BindingType::Enum, FieldOptions())
		DEFINE_FIELD(PassData, m_DstBlendAlpha, BindingType::Enum, FieldOptions())
		DEFINE_FIELD(PassData, m_BlendOperation, BindingType::Enum, FieldOptions())
		DEFINE_FIELD(PassData, m_ZTest, BindingType::Enum, FieldOptions())
		DEFINE_FIELD(PassData, m_ZWrite, BindingType::Enum, FieldOptions())
		DEFINE_FIELD(PassData, m_VertexKeywords, BindingType::StringList, FieldOptions())
		DEFINE_FIELD(PassData, m_FragmentKeywords, BindingType::StringList, FieldOptions())
		DEFINE_FIELD(PassData, m_VertexOffset, BindingType::Int, FieldOptions())
		DEFINE_FIELD(PassData, m_GeometryOffset, BindingType::Int, FieldOptions())
		DEFINE_FIELD(PassData, m_FragmentOffset, BindingType::Int, FieldOptions())
	}

	DATA_DEFINITION(ShaderData)
	{
		DEFINE_FIELD(ShaderData, m_Passes, BindingType::DataList, FieldOptions().SetObjectType(&PassData::Type))
		DEFINE_FIELD(ShaderData, m_Properties, BindingType::DataList, FieldOptions().SetObjectType(&PropertyData::Type))
	}

	OBJECT_DEFINITION(Shader, Object)
	{
		DEFINE_BASE_FIELDS(Shader, Object)
		DEFINE_FIELD(Shader, m_Data, BindingType::Data, FieldOptions().SetObjectType(&ShaderData::Type).SetVisibility(VisibilityType::Hidden))
	}

	List<size_t> Shader::s_ActiveKeywords = {};
	uint32_t Shader::s_ActiveKeywordsMask = 0;
	KeywordDB Shader::s_GlobalKeywords = {};

	const uint32_t KeywordDB::GetMask(size_t id)
	{
		for (size_t i = 0; i < m_KeywordMask.size(); ++i)
		{
			auto& pair = m_KeywordMask[i];
			if (pair.first == id)
			{
				return pair.second;
			}
		}
		uint32_t mask = m_MaxMask;
		m_MaxMask = m_MaxMask << 1;
		m_KeywordMask.push_back({ id, mask });
		return mask;
	}

	const String& PropertyData::GetName() const
	{
		return m_Name;
	}

	void PropertyData::SetName(const String& name)
	{
		m_Name = name;
	}

	PropertyData::PropertyType PropertyData::GetType() const
	{
		return m_Type;
	}

	void PropertyData::SetType(PropertyType type)
	{
		m_Type = type;
	}

	const String& PropertyData::GetDefaultTextureName() const
	{
		return m_DefaultTextureName;
	}

	void PropertyData::SetDefaultTextureName(const String& name)
	{
		m_DefaultTextureName = name;
	}

	TextureDimension PropertyData::GetTextureDimension() const
	{
		return m_TextureDimension;
	}

	void PropertyData::SetTextureDimension(TextureDimension dimension)
	{
		m_TextureDimension = dimension;
	}

	int32_t PropertyData::GetDefaultIntegerValue() const
	{
		return m_DefaultIntegerValue;
	}

	void PropertyData::SetDefaultIntegerValue(int32_t value)
	{
		m_DefaultIntegerValue = value;
	}

	float PropertyData::GetDefaultFloatValue() const
	{
		return m_DefaultVectorValue.x;
	}

	void PropertyData::SetDefaultFloatValue(float value)
	{
		m_DefaultVectorValue.x = value;
	}

	ShaderOverride PropertyData::GetShaderOverride() const
	{
		return m_ShaderOverride;
	}

	void PropertyData::SetShaderOverride(ShaderOverride shaderOverride)
	{
		m_ShaderOverride = shaderOverride;
	}

	const String& PassData::GetName() const
	{
		return m_Name;
	}

	void PassData::SetName(const String& name)
	{
		m_Name = name;
		m_NameHash = 0;
	}

	const size_t& PassData::GetNameHash() const
	{
		return m_NameHash;
	}

	void PassData::CalculateNameHash()
	{
		m_NameHash = TO_HASH(m_Name);
	}

	CullMode PassData::GetCullMode() const
	{
		return m_CullMode;
	}

	void PassData::SetCullMode(CullMode cullMode)
	{
		m_CullMode = cullMode;
	}

	BlendMode PassData::GetBlendSrcColor() const
	{
		return m_SrcBlendColor;
	}

	BlendMode PassData::GetBlendSrcAlpha() const
	{
		return m_SrcBlendAlpha;
	}

	void PassData::SetBlendSrc(BlendMode blendSrc)
	{
		m_SrcBlendColor = blendSrc;
		m_SrcBlendAlpha = blendSrc;
	}

	void PassData::SetBlendSrc(BlendMode blendSrcColor, BlendMode blendSrcAlpha)
	{
		m_SrcBlendColor = blendSrcColor;
		m_SrcBlendAlpha = blendSrcAlpha;
	}

	BlendMode PassData::GetBlendDstColor() const
	{
		return m_DstBlendColor;
	}

	BlendMode PassData::GetBlendDstAlpha() const
	{
		return m_DstBlendAlpha;
	}

	void PassData::SetBlendDst(BlendMode blendDst)
	{
		m_DstBlendColor = blendDst;
		m_DstBlendAlpha = blendDst;
	}

	void PassData::SetBlendDst(BlendMode blendDstColor, BlendMode blendDstAlpha)
	{
		m_DstBlendColor = blendDstColor;
		m_DstBlendAlpha = blendDstAlpha;
	}

	BlendOperation PassData::GetBlendOperation() const
	{
		return m_BlendOperation;
	}

	void PassData::SetBlendOperation(BlendOperation blendOperation)
	{
		m_BlendOperation = blendOperation;
	}

	ZTest PassData::GetZTest() const
	{
		return m_ZTest;
	}

	void PassData::SetZTest(ZTest zTest)
	{
		m_ZTest = zTest;
	}

	ZWrite PassData::GetZWrite() const
	{
		return m_ZWrite;
	}

	void PassData::SetZWrite(ZWrite zWrite)
	{
		m_ZWrite = zWrite;
	}

	const List<String>& PassData::GetVertexKeywords() const
	{
		return m_VertexKeywords;
	}

	void PassData::SetVertexKeywords(const List<String>& keywords)
	{
		m_VertexKeywords = keywords;
	}

	const List<String>& PassData::GetFragmentKeywords() const
	{
		return m_FragmentKeywords;
	}

	void PassData::SetFragmentKeywords(const List<String>& keywords)
	{
		m_FragmentKeywords = keywords;
	}

	uint32_t PassData::GetVertexOffset() const
	{
		return m_VertexOffset;
	}

	void PassData::SetVertexOffset(uint32_t offset)
	{
		m_VertexOffset = offset;
	}

	uint32_t PassData::GetGeometryOffset() const
	{
		return m_GeometryOffset;
	}

	void PassData::SetGeometryOffset(uint32_t offset)
	{
		m_GeometryOffset = offset;
	}

	uint32_t PassData::GetFragmentOffset() const
	{
		return m_FragmentOffset;
	}

	void PassData::SetFragmentOffset(uint32_t offset)
	{
		m_FragmentOffset = offset;
	}

	void ShaderData::Initialize()
	{
		for (auto& pass : m_Passes)
		{
			pass.CalculateNameHash();
		}
		m_Overrides.clear();
		for (auto& property : m_Properties)
		{
			ShaderOverride override = property.GetShaderOverride();
			if (override != ShaderOverride::None)
			{
				m_Overrides.push_back({ TO_HASH(property.GetName()), override });
			}
		}
	}

	const PassData& ShaderData::GetPass(size_t index) const
	{
		return m_Passes[index];
	}

	const size_t ShaderData::FindPassIndex(size_t passId) const
	{
		for (size_t i = 0; i < m_Passes.size(); ++i)
		{
			if (m_Passes[i].GetNameHash() == passId)
			{
				return i;
			}
		}
		return UINT64_MAX;
	}

	const size_t ShaderData::GetPassCount() const
	{
		return m_Passes.size();
	}

	void ShaderData::SetPasses(const List<PassData>& passes)
	{
		m_Passes = passes;
	}

	const List<PropertyData>& ShaderData::GetProperties() const
	{
		return m_Properties;
	}

	PropertyData& ShaderData::GetProperty(const String& name)
	{
		for (auto& property : m_Properties)
		{
			if (property.GetName() == name)
			{
				return property;
			}
		}
		BB_ERROR("Property " << name << " was not found.")
		return PropertyData();
	}

	const PropertyData& ShaderData::GetProperty(const String& name) const
	{
		for (auto& property : m_Properties)
		{
			if (property.GetName() == name)
			{
				return property;
			}
		}
		BB_ERROR("Property " << name << " was not found.")
		return PropertyData();
	}

	bool ShaderData::HasProperty(const String& name) const
	{
		for (auto& property : m_Properties)
		{
			if (property.GetName() == name)
			{
				return true;
			}
		}
		return false;
	}

	void ShaderData::SetProperties(const List<PropertyData>& properties)
	{
		m_Properties = properties;
	}

	ShaderOverride ShaderData::GetOverride(size_t id)
	{
		for (auto& pair : m_Overrides)
		{
			if (pair.first == id)
			{
				return pair.second;
			}
		}
		return ShaderOverride::None;
	}

	Shader::~Shader()
	{
		for (auto& shader : m_VertexShaders)
		{
			delete shader;
		}
		m_VertexShaders.clear();
		for (auto& shader : m_GeometryShaders)
		{
			delete shader;
		}
		m_GeometryShaders.clear();
		for (auto& shader : m_FragmentShaders)
		{
			delete shader;
		}
		m_FragmentShaders.clear();
	}

	const ShaderData& Shader::GetData() const
	{
		return m_Data;
	}

	void Shader::Initialize(const VariantsData& variantsData)
	{
		if (m_VertexShaders.size() > 0)
		{
			for (auto it = m_VertexShaders.begin(); it < m_VertexShaders.end(); ++it)
			{
				delete *it;
			}
			m_VertexShaders.clear();
		}
		if (m_GeometryShaders.size() > 0)
		{
			for (auto it = m_GeometryShaders.begin(); it < m_GeometryShaders.end(); ++it)
			{
				delete *it;
			}
			m_GeometryShaders.clear();
		}
		if (m_FragmentShaders.size() > 0)
		{
			for (auto it = m_FragmentShaders.begin(); it < m_FragmentShaders.end(); ++it)
			{
				delete *it;
			}
			m_FragmentShaders.clear();
		}
		if (m_PassesOffsets.size() > 0)
		{
			m_PassesOffsets.clear();
		}

		size_t vertexShadersCount = variantsData.vertexShaderIndices.size();
		m_VertexShaders.resize(vertexShadersCount);
		for (size_t i = 0; i < vertexShadersCount; ++i)
		{
			GfxVertexShader* vertexShader;
			const ByteData& data = variantsData.shaders[variantsData.vertexShaderIndices[i]];
			GfxDevice::CreateVertexShader(data, vertexShader);
			m_VertexShaders[i] = vertexShader;
		}

		size_t geometryShadersCount = variantsData.geometryShaderIndices.size();
		m_GeometryShaders.resize(geometryShadersCount);
		for (size_t i = 0; i < geometryShadersCount; ++i)
		{
			GfxGeometryShader* geometryShader = nullptr;
			uint32_t index = variantsData.geometryShaderIndices[i];
			if (index != -1)
			{
				const ByteData& data = variantsData.shaders[index];
				GfxDevice::CreateGeometryShader(data, geometryShader);
			}
			m_GeometryShaders[i] = geometryShader;
		}

		size_t fragmentShadersCount = variantsData.fragmentShaderIndices.size();
		m_FragmentShaders.resize(fragmentShadersCount);
		for (size_t i = 0; i < fragmentShadersCount; ++i)
		{
			GfxFragmentShader* fragmentShader;
			const ByteData& data = variantsData.shaders[variantsData.fragmentShaderIndices[i]];
			GfxDevice::CreateFragmentShader(data, fragmentShader);
			m_FragmentShaders[i] = fragmentShader;
		}
		IncrementUpdateCount();
		m_Data.Initialize();
	}

	void Shader::Initialize(const VariantsData& variantsData, const ShaderData& data)
	{
		m_Data = data;
		Initialize(variantsData);
	}

	Shader* Shader::Create(const VariantsData& variantsData, const ShaderData& shaderData)
	{
		Shader* shader = Object::Create<Shader>();
		shader->Initialize(variantsData, shaderData);
		return shader;
	}

	void Shader::SetKeyword(size_t id, bool enabled)
	{
		if (enabled)
		{
			for (size_t i = 0; i < s_ActiveKeywords.size(); ++i)
			{
				if (s_ActiveKeywords[i] == id)
				{
					return;
				}
			}
			s_ActiveKeywords.push_back(id);
		}
		else
		{
			bool keywordFound = false;
			for (size_t i = 0; i < s_ActiveKeywords.size(); ++i)
			{
				if (s_ActiveKeywords[i] == id)
				{
					s_ActiveKeywords.erase(s_ActiveKeywords.begin() + i);
					keywordFound = true;
					break;
				}
			}
			if (!keywordFound)
			{
				return;
			}
		}
		s_ActiveKeywordsMask = 0;
		for (auto keyword : s_ActiveKeywords)
		{
			s_ActiveKeywordsMask |= s_GlobalKeywords.GetMask(keyword);
		}
	}

	uint32_t Shader::GetActiveKeywordsMask()
	{
		return s_ActiveKeywordsMask;
	}

	const ShaderVariant Shader::GetVariant(uint32_t vertexKeywordFlags, uint32_t fragmentKeywordFlags, size_t index)
	{
		if (m_PassesOffsets.size() == 0)
		{
			m_PassesOffsets.resize(m_Data.GetPassCount());
			for (uint32_t i = 0; i < m_PassesOffsets.size(); ++i)
			{
				auto& passData = m_Data.GetPass(i);
				m_PassesOffsets[i] = std::make_tuple(passData.GetVertexOffset(), passData.GetGeometryOffset(), passData.GetFragmentOffset());
			}
		}

		auto& offsets = m_PassesOffsets[index];
		return { m_VertexShaders[std::get<0>(offsets) + vertexKeywordFlags], m_GeometryShaders[std::get<1>(offsets)], m_FragmentShaders[std::get<2>(offsets) + fragmentKeywordFlags] };
	}

	ShaderOverride Shader::GetOverride(size_t id)
	{
		return m_Data.GetOverride(id);
	}

	void Shader::IncrementUpdateCount()
	{
		++m_UpdateCount;
		for (auto dependency : m_Dependencies)
		{
			Object* object = ObjectDB::GetObject(dependency);
			if (object != nullptr)
			{
				dynamic_cast<NotifyableInterface*>(object)->OnNotify(static_cast<Object*>(this));
			}
		}
	}
}