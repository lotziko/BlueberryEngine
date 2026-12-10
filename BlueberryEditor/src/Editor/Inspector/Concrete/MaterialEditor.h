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

		static GfxTexture* s_RenderTexture;

		struct MaterialPropertyData
		{
			String displayName;
			SerializedProperty valueProperty;
		};

		SerializedProperty m_ShaderProperty;
		List<MaterialPropertyData> m_MaterialProperties;
		SerializedProperty m_RenderQueueProperty;
	};
}