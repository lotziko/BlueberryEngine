#include "MaterialEditor.h"

#include "Blueberry\Graphics\Material.h"
#include "Blueberry\Graphics\Texture.h"
#include "Blueberry\Graphics\Texture2D.h"
#include "Blueberry\Graphics\TextureCube.h"
#include "Blueberry\Graphics\GfxTexture.h"
#include "Blueberry\Graphics\GfxTexturePool.h"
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

		// Gather here properties that are on material and on shader into list

		bool requireUpdate = false;
		for (Object* object : m_SerializedObject->GetTargets())
		{
			Material* material = static_cast<Material*>(object);
			Shader* shader = material->GetShader();
			if (shader != nullptr)
			{
				auto& data = shader->GetData();
				auto& textureDatas = material->GetTextureDatas();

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

		m_ShaderProperty = m_SerializedObject->FindProperty("m_Shader");
		m_TexturesProperty = m_SerializedObject->FindProperty("m_Textures");
		m_FloatsProperty = m_SerializedObject->FindProperty("m_Floats");
		m_RenderQueueProperty = m_SerializedObject->FindProperty("m_RenderQueue");
	}

	void MaterialEditor::OnDrawInspector()
	{
		m_SerializedObject->UpdateIfNeeded();

		ImGui::Property(&m_ShaderProperty, "Shader");

		for (uint32_t i = 0; i < m_TexturesProperty.GetListSize(); ++i)
		{
			SerializedProperty textureDataProperty = m_TexturesProperty.GetListElement(i);
			SerializedProperty nameProperty = textureDataProperty.FindProperty("m_Name");
			SerializedProperty textureProperty = textureDataProperty.FindProperty("m_Texture");
			ImGui::Property(&textureProperty, nameProperty.GetString().c_str());
		}

		for (uint32_t i = 0; i < m_FloatsProperty.GetListSize(); ++i)
		{
			SerializedProperty floatDataProperty = m_FloatsProperty.GetListElement(i);
			SerializedProperty nameProperty = floatDataProperty.FindProperty("m_Name");
			SerializedProperty valueProperty = floatDataProperty.FindProperty("m_Value");
			ImGui::Property(&valueProperty, nameProperty.GetString().c_str());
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
}