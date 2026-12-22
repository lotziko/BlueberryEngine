#pragma once

#include "Blueberry\Core\Base.h"
#include "Blueberry\Core\Object.h"
#include "Blueberry\Graphics\Enums.h"

namespace Blueberry
{
	class GfxShader;
	class GfxVertexShader;
	class GfxGeometryShader;
	class GfxFragmentShader;

	class KeywordDB
	{
	public:
		KeywordDB() = default;
		virtual ~KeywordDB() = default;

		const uint32_t GetMask(size_t id);

	private:
		List<std::pair<size_t, uint32_t>> m_KeywordMask = {};
		uint32_t m_MaxMask = 1;
	};

	enum class ShaderOverride
	{
		None = 0,
		CullMode = 1,
		SrcBlendColor = 2,
		SrcBlendAlpha = 4,
		DstBlendColor = 8,
		DstBlendAlpha = 16,
		BlendOperation = 32,
		ZTest = 64,
		ZWrite = 128
	};

	inline ShaderOverride operator|(ShaderOverride lhs, ShaderOverride rhs)
	{
		return static_cast<ShaderOverride>(static_cast<int32_t>(lhs) | static_cast<int32_t>(rhs));
	}

	inline ShaderOverride operator&(ShaderOverride lhs, ShaderOverride rhs)
	{
		return static_cast<ShaderOverride>(static_cast<int32_t>(lhs) & static_cast<int32_t>(rhs));
	}

	class BB_API PropertyData : public Data
	{
		DATA_DECLARATION(PropertyData)

	public:
		enum class PropertyType
		{
			Texture,
			Float,
			Integer,
			Vector,
			Color,
		};

	public:
		PropertyData() = default;
		virtual ~PropertyData() = default;

		const String& GetName() const;
		void SetName(const String& name);

		PropertyType GetType() const;
		void SetType(PropertyType type);

		const String& GetDefaultTextureName() const;
		void SetDefaultTextureName(const String& name);

		TextureDimension GetTextureDimension() const;
		void SetTextureDimension(TextureDimension dimension);

		int32_t GetDefaultIntegerValue() const;
		void SetDefaultIntegerValue(int32_t value);

		float GetDefaultFloatValue() const;
		void SetDefaultFloatValue(float value);

		ShaderOverride GetShaderOverride() const;
		void SetShaderOverride(ShaderOverride shaderOverride);

	private:
		String m_Name;
		PropertyType m_Type = PropertyType::Float;

		String m_DefaultTextureName;
		TextureDimension m_TextureDimension = TextureDimension::Texture2D;
		int32_t m_DefaultIntegerValue = 0;
		Vector4 m_DefaultVectorValue = Vector4::Zero;
		ShaderOverride m_ShaderOverride = ShaderOverride::None;
	};

	class BB_API PassData : public Data
	{
		DATA_DECLARATION(PassData)

	public:
		PassData() = default;
		virtual ~PassData() = default;

		const String& GetName() const;
		void SetName(const String& name);

		const size_t& GetNameHash() const;
		void CalculateNameHash();

		CullMode GetCullMode() const;
		void SetCullMode(CullMode cullMode);

		BlendMode GetBlendSrcColor() const;
		BlendMode GetBlendSrcAlpha() const;
		void SetBlendSrc(BlendMode blendSrc);
		void SetBlendSrc(BlendMode blendSrcColor, BlendMode blendSrcAlpha);

		BlendMode GetBlendDstColor() const;
		BlendMode GetBlendDstAlpha() const;
		void SetBlendDst(BlendMode blendDst);
		void SetBlendDst(BlendMode blendDstColor, BlendMode blendDstAlpha);

		BlendOperation GetBlendOperation() const;
		void SetBlendOperation(BlendOperation blendOperation);

		ZTest GetZTest() const;
		void SetZTest(ZTest zTest);

		ZWrite GetZWrite() const;
		void SetZWrite(ZWrite zWrite);

		const List<String>& GetVertexKeywords() const;
		void SetVertexKeywords(const List<String>& keywords);

		const List<String>& GetFragmentKeywords() const;
		void SetFragmentKeywords(const List<String>& keywords);

		uint32_t GetVertexOffset() const;
		void SetVertexOffset(uint32_t offset);

		uint32_t GetGeometryOffset() const;
		void SetGeometryOffset(uint32_t offset);

		uint32_t GetFragmentOffset() const;
		void SetFragmentOffset(uint32_t offset);

	private:
		String m_Name;
		size_t m_NameHash = 0;
		CullMode m_CullMode = CullMode::Front;
		BlendMode m_SrcBlendColor = BlendMode::One;
		BlendMode m_DstBlendColor = BlendMode::Zero;
		BlendMode m_SrcBlendAlpha = BlendMode::One;
		BlendMode m_DstBlendAlpha = BlendMode::Zero;
		BlendOperation m_BlendOperation = BlendOperation::Add;
		ZTest m_ZTest = ZTest::LessEqual;
		ZWrite m_ZWrite = ZWrite::On;
		size_t m_OverrideNameHashes[8];
		List<String> m_VertexKeywords;
		List<String> m_FragmentKeywords;
		uint32_t m_VertexOffset = 0;
		uint32_t m_GeometryOffset = 0;
		uint32_t m_FragmentOffset = 0;
	};

	class Texture2D;

	class BB_API ShaderData : public Data
	{
		DATA_DECLARATION(ShaderData)

	public:
		ShaderData() = default;
		virtual ~ShaderData() = default;

		void Initialize();

		const PassData& GetPass(size_t index) const;
		const size_t FindPassIndex(size_t passId) const;
		const size_t GetPassCount() const;
		void SetPasses(const List<PassData>& passes);

		const List<PropertyData>& GetProperties() const;
		PropertyData& GetProperty(const String& name);
		const PropertyData& GetProperty(const String& name) const;
		bool HasProperty(const String& name) const;
		void SetProperties(const List<PropertyData>& properties);

		ShaderOverride GetOverride(size_t id);

	private:
		List<PassData> m_Passes;
		List<PropertyData> m_Properties;

		List<std::pair<size_t, ShaderOverride>> m_Overrides;
	};

	struct VariantsData
	{
		List<uint32_t> vertexShaderIndices;
		List<uint32_t> geometryShaderIndices;
		List<uint32_t> fragmentShaderIndices;

		List<ByteData> shaders;
	};

	struct ShaderVariant
	{
		GfxVertexShader* vertexShader;
		GfxGeometryShader* geometryShader;
		GfxFragmentShader* fragmentShader;
	};

	class BB_API Shader : public Object
	{
		OBJECT_DECLARATION(Shader)

	public:

		Shader() = default;
		virtual ~Shader();

		const ShaderData& GetData() const;

		void Initialize(const VariantsData& variantsData);
		void Initialize(const VariantsData& variantsData, const ShaderData& data);

		static Shader* Create(const VariantsData& variantsData, const ShaderData& shaderData);

		static void SetKeyword(size_t id, bool enabled);
		static uint32_t GetActiveKeywordsMask();

	private:
		const ShaderVariant GetVariant(uint32_t vertexKeywordFlags, uint32_t fragmentKeywordFlags, size_t index);
		ShaderOverride GetOverride(size_t id);
		void IncrementUpdateCount();

	private:
		ShaderData m_Data;

		List<GfxVertexShader*> m_VertexShaders;
		List<GfxGeometryShader*> m_GeometryShaders;
		List<GfxFragmentShader*> m_FragmentShaders;
		List<std::tuple<uint32_t, uint32_t, uint32_t>> m_PassesOffsets;
		KeywordDB m_LocalKeywords = {};
		uint32_t m_UpdateCount = 0;
		HashSet<ObjectId> m_Dependencies;

		static List<size_t> s_ActiveKeywords;
		static uint32_t s_ActiveKeywordsMask;
		static KeywordDB s_GlobalKeywords;

		friend struct GfxDrawingOperation;
		friend class Material;
		friend class GfxRenderStateCache;
	};
}