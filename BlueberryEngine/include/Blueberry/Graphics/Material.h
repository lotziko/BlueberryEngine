#pragma once

#include "Blueberry\Core\ObjectPtr.h"
#include "Blueberry\Core\NotifyableInterface.h"
#include "Blueberry\Graphics\Shader.h"

namespace Blueberry
{
	class Texture;
	class GfxTexture;
	class GfxBuffer;
	
	class BB_API TextureData : public Data
	{
		DATA_DECLARATION(TextureData)

	public:
		const String& GetName();
		void SetName(const String& name);

		Texture* GetTexture();
		void SetTexture(Texture* texture);

	private:
		String m_Name;
		ObjectPtr<Texture> m_Texture;

		friend class Material;
	};

	class BB_API IntegerData : public Data
	{
		DATA_DECLARATION(IntegerData)

	public:
		const String& GetName();
		void SetName(const String& name);

		int32_t GetValue();
		void SetValue(int32_t value);

	private:
		String m_Name;
		int32_t m_Value = 0;

		friend class Material;
	};

	class BB_API FloatData : public Data
	{
		DATA_DECLARATION(FloatData)

	public:
		const String& GetName();
		void SetName(const String& name);

		float GetValue();
		void SetValue(float value);

	private:
		String m_Name;
		float m_Value = 0;

		friend class Material;
	};

	// New material properties will appear here after saving them in the inspector and calling update
	class BB_API Material : public Object, public NotifyableInterface
	{
		OBJECT_DECLARATION(Material)

	public:
		Material() = default;
		virtual ~Material() = default;

		virtual void OnPropertiesChanged() final;

		static Material* Create(Shader* shader);

		Shader* GetShader();
		void SetShader(Shader* shader);

		const ShaderData* GetShaderData();
		List<TextureData>& GetTextureDatas();
		void AddTextureData(const TextureData& data);
		void AddFloatData(const FloatData& data);
		void AddIntegerData(const IntegerData& data);

		bool HasKeyword(const String& keyword) const;
		void SetKeyword(const String& keyword, bool enabled);
		uint32_t GetActiveKeywordsMask();

		RenderingMode GetRenderingMode() const;
		void SetRenderingMode(RenderingMode renderingMode);

		bool HasProperty(const String& name);

		Texture* GetTexture(size_t id);
		Texture* GetTexture(const String& name);
		void SetTexture(size_t id, Texture* texture);
		void SetTexture(const String& name, Texture* texture);

		int32_t GetInteger(size_t id);
		int32_t GetInteger(const String& name);
		void SetInteger(size_t id, int32_t value);
		void SetInteger(const String& name, int32_t value);

		float GetFloat(size_t id);
		float GetFloat(const String& name);
		void SetFloat(size_t id, float value);
		void SetFloat(const String& name, float value);

		uint32_t GetPropertiesCRC();
		uint32_t GetPipelineStateCRC();

		GfxBuffer* GetPerMaterialDataBuffer();

		void Apply();

		virtual void OnNotify(void* args) final;

	private:
		void FillData();
		void CalculateKeywordMask();
		void ApplyTextureBinding(size_t id, Texture* texture);
		void ApplyIntegerBinding(size_t id, int32_t value);
		void ApplyFloatBinding(size_t id, float value);
		void SetOverrideValue(ShaderOverride shaderOverride, int32_t value);

	private:
		ObjectPtr<Shader> m_Shader;
		List<TextureData> m_Textures;
		List<IntegerData> m_Integers;
		List<FloatData> m_Floats;
		List<String> m_ActiveKeywords;
		RenderingMode m_RenderingMode = RenderingMode::Opaque;
		Array<int32_t, 8> m_Overrides;

		struct TextureBinding
		{
			size_t id;
			ObjectId objectId;
			uint32_t index;
		};

		struct IntegerBinding
		{
			size_t id;
			int32_t value;
			ShaderOverride override = ShaderOverride::None;
		};

		struct FloatBinding
		{
			size_t id;
			float value;
		};

		List<TextureBinding> m_BindedTextures;
		List<IntegerBinding> m_BindedIntegers;
		List<FloatBinding> m_BindedFloats;

		uint32_t m_PropertiesCrc = UINT32_MAX;
		uint32_t m_PipelineStateCrc = UINT32_MAX;
		uint32_t m_ActiveKeywordsMask = UINT32_MAX;
		bool m_IsPropertiesDirty = true;

		GfxBuffer* m_PerMaterialDataBuffer;

		friend struct GfxDrawingOperation;
		friend class GfxRenderStateCache;
	};
}