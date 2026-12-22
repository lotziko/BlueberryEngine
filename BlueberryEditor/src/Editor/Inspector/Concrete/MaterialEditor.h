#pragma once

#include "Editor\Inspector\ObjectEditor.h"

namespace Blueberry
{
	class GfxTexture;

	class MaterialEditor : public ObjectEditor
	{
	public:
		virtual ~MaterialEditor() = default;

		virtual void OnEnable() override;
		virtual void OnDrawInspector() override;

	private:
		void GatherProperties();
		bool GetProperty(const String& name, SerializedProperty& valueProperty);
		void SetKeyword(const String& name, bool enabled);

		static GfxTexture* s_RenderTexture;

		struct MaterialPropertyData
		{
			String name;
			String displayName;
			bool isVisible;
			SerializedProperty valueProperty;
		};

		SerializedProperty m_ShaderProperty;
		List<MaterialPropertyData> m_MaterialProperties;
		SerializedProperty m_ActiveKeywordsProperty;
		SerializedProperty m_RenderingModeProperty;
	};
}