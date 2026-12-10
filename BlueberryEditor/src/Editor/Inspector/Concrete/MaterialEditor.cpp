#include "MaterialEditor.h"

#include "Blueberry\Graphics\Shader.h"
#include "Blueberry\Graphics\Material.h"
#include "Blueberry\Graphics\Texture.h"
#include "Blueberry\Graphics\Texture2D.h"
#include "Blueberry\Graphics\TextureCube.h"
#include "Blueberry\Graphics\GfxTexture.h"
#include "Blueberry\Graphics\GfxTexturePool.h"
#include "Blueberry\Tools\StringHelper.h"
#include "Editor\Assets\AssetDB.h"
#include "Editor\Assets\ThumbnailCache.h"
#include "Editor\Misc\ImGuiHelper.h"
#include "Editor\Preview\MaterialPreview.h"
#include "Editor\Panels\Scene\SceneArea.h"

#include <imgui\imgui.h>

namespace Blueberry
{
	GfxTexture* MaterialEditor::s_RenderTexture = nullptr;

	void MaterialEditor::OnEnable()
	{
		if (s_RenderTexture == nullptr)
		{
			s_RenderTexture = GfxTexturePool::Get(512, 512, 1, TextureUsageFlags::RenderTarget);
		}

		m_ShaderProperty = m_SerializedObject->FindProperty("m_Shader");
		m_RenderQueueProperty = m_SerializedObject->FindProperty("m_RenderQueue");
		GatherProperties();
	}

	void MaterialEditor::OnDrawInspector()
	{
		if (m_SerializedObject->UpdateIfNeeded())
		{
			GatherProperties();
		}

		if (ImGui::Property(&m_ShaderProperty, "Shader"))
		{
			m_SerializedObject->ApplyModifiedProperties();
			GatherProperties();
		}

		for (auto& materialProperty : m_MaterialProperties)
		{
			ImGui::Property(&materialProperty.valueProperty, materialProperty.displayName.c_str());
		}

		ImGui::Property(&m_RenderQueueProperty, "Render Queue");

		m_SerializedObject->ApplyModifiedProperties();

		if (ImGui::Button("Save"))
		{
			for (Object* object : m_SerializedObject->GetTargets())
			{
				AssetDB::SetDirty(object);
			}
			AssetDB::SaveAssets();
			AssetDB::Refresh();
		}

		static MaterialPreview preview;
		preview.Draw(static_cast<Material*>(m_SerializedObject->GetTarget()), s_RenderTexture);

		ImVec2 size = ImGui::GetContentRegionAvail();
		ImGui::Image(reinterpret_cast<ImTextureID>(s_RenderTexture->GetHandle()), ImVec2(size.x, (s_RenderTexture->GetHeight() * size.x) / static_cast<float>(s_RenderTexture->GetWidth())));
	}

	void MaterialEditor::GatherProperties()
	{
		bool requireUpdate = false;
		for (Object* object : m_SerializedObject->GetTargets())
		{
			Material* material = static_cast<Material*>(object);
			Shader* shader = material->GetShader();
			if (shader != nullptr)
			{
				auto& data = shader->GetData();
				for (auto const& propertyData : data.GetProperties())
				{
					const String& propertyName = propertyData.GetName();
					if (!material->HasProperty(propertyName))
					{
						switch (propertyData.GetType())
						{
						case PropertyData::PropertyType::Texture:
						{
							TextureData textureProperty = {};
							textureProperty.SetName(propertyName);
							material->AddTextureData(textureProperty);
						}
						break;
						case PropertyData::PropertyType::Float:
						{
							FloatData floatProperty = {};
							floatProperty.SetName(propertyName);
							floatProperty.SetValue(propertyData.GetDefaultFloatValue());
							material->AddFloatData(floatProperty);
						}
						break;
						case PropertyData::PropertyType::Integer:
						{
							IntegerData integerProperty = {};
							integerProperty.SetName(propertyName);
							integerProperty.SetValue(propertyData.GetDefaultIntegerValue());
							material->AddIntegerData(integerProperty);
						}
						break;
						}
						requireUpdate = true;
					}
				}
			}
		}
		if (requireUpdate)
		{
			m_SerializedObject->Update();
		}

		m_MaterialProperties.clear();
		Material* material = static_cast<Material*>(m_SerializedObject->GetTarget());
		Shader* shader = material->GetShader();
		auto& data = shader->GetData();

		SerializedProperty texturesProperty = m_SerializedObject->FindProperty("m_Textures");
		for (uint32_t i = 0; i < texturesProperty.GetListSize(); ++i)
		{
			SerializedProperty textureProperty = texturesProperty.GetListElement(i);
			SerializedProperty nameProperty = textureProperty.FindProperty("m_Name");
			auto& name = nameProperty.GetString();
			if (data.HasProperty(name))
			{
				m_MaterialProperties.push_back({ StringHelper::ToDisplayName(name), textureProperty.FindProperty("m_Texture") });
			}
		}

		SerializedProperty floatsProperty = m_SerializedObject->FindProperty("m_Floats");
		for (uint32_t i = 0; i < floatsProperty.GetListSize(); ++i)
		{
			SerializedProperty floatProperty = floatsProperty.GetListElement(i);
			SerializedProperty nameProperty = floatProperty.FindProperty("m_Name");
			auto& name = nameProperty.GetString();
			if (data.HasProperty(name))
			{
				m_MaterialProperties.push_back({ StringHelper::ToDisplayName(name), floatProperty.FindProperty("m_Value")});
			}
		}

		SerializedProperty integersProperty = m_SerializedObject->FindProperty("m_Integers");
		for (uint32_t i = 0; i < integersProperty.GetListSize(); ++i)
		{
			SerializedProperty integerProperty = integersProperty.GetListElement(i);
			SerializedProperty nameProperty = integerProperty.FindProperty("m_Name");
			auto& name = nameProperty.GetString();
			if (data.HasProperty(name))
			{
				m_MaterialProperties.push_back({ StringHelper::ToDisplayName(name), integerProperty.FindProperty("m_Value") });
			}
		}
	}
}