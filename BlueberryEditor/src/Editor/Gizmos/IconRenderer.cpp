#include "IconRenderer.h"

#include "Editor\EditorSceneManager.h"
#include "Editor\Inspector\ObjectEditor.h"
#include "Editor\Inspector\ObjectEditorDB.h"
#include "Editor\Events\SceneEvents.h"

#include "Blueberry\Scene\Scene.h"
#include "Blueberry\Graphics\Buffers\PerDrawDataConstantBuffer.h"
#include "Blueberry\Graphics\GfxDevice.h"
#include "Blueberry\Graphics\StandardMeshes.h"
#include "Blueberry\Graphics\Shader.h"
#include "Blueberry\Graphics\Material.h"
#include "Blueberry\Graphics\Texture.h"
#include "Blueberry\Assets\AssetLoader.h"
#include "Blueberry\Scene\Components\Light.h"
#include "Blueberry\Scene\Components\Camera.h"
#include "Blueberry\Scene\Components\Transform.h"

namespace Blueberry
{
	Shader* IconRenderer::s_IconShader = nullptr;
	Dictionary<ObjectId, Material*> IconRenderer::s_IconMaterials = {};
	List<IconRenderer::IconInfo> IconRenderer::s_IconsCache = {};
	uint32_t IconRenderer::s_SceneIndex = UINT32_MAX;

	bool IconRenderer::Initialize()
	{
		Shader* iconShader = static_cast<Shader*>(AssetLoader::Load("assets/shaders/Icon.shader"));
		if (iconShader == nullptr)
		{
			BB_ERROR("Failed to load icon shader.")
			return false;
		}
		s_IconShader = iconShader;
		SceneEvents::GetSceneLoaded().AddCallback<&IconRenderer::ClearCache>();
		SceneEvents::GetEntityCreated().AddCallback<&IconRenderer::ClearCache>();
		SceneEvents::GetEntityDestroyed().AddCallback<&IconRenderer::ClearCache>();
		SceneEvents::GetEntityUpdated().AddCallback<&IconRenderer::ClearCache>();
		return true;
	}

	void IconRenderer::Shutdown()
	{
		SceneEvents::GetSceneLoaded().RemoveCallback<&IconRenderer::ClearCache>();
		SceneEvents::GetEntityCreated().RemoveCallback<&IconRenderer::ClearCache>();
		SceneEvents::GetEntityDestroyed().RemoveCallback<&IconRenderer::ClearCache>();
		SceneEvents::GetEntityUpdated().RemoveCallback<&IconRenderer::ClearCache>();
		for (auto& pair : s_IconMaterials)
		{
			Material::Destroy(pair.second);
		}
		s_IconMaterials.clear();
	}

	bool CompareOperations(const IconRenderer::IconInfo& i1, const IconRenderer::IconInfo& i2)
	{
		return i1.distanceToCamera > i2.distanceToCamera;
	}

	void IconRenderer::Draw(Scene* scene, Camera* camera)
	{
		uint32_t sceneIndex = scene->GetIndex();
		if (s_SceneIndex != sceneIndex)
		{
			ClearCache();
			s_SceneIndex = sceneIndex;
		}
		if (s_IconsCache.size() == 0)
		{
			GenerateCache(scene);
		}
		Vector3 cameraPosition = camera->GetTransform()->GetPosition();
		for (auto& info : s_IconsCache)
		{
			info.distanceToCamera = Vector3::DistanceSquared(cameraPosition, info.transform->GetPosition());
		}
		std::sort(s_IconsCache.begin(), s_IconsCache.end(), CompareOperations);

		Vector3 cameraDirection = Vector3::Transform(Vector3::Forward, camera->GetTransform()->GetRotation());

		for (auto& info : s_IconsCache)
		{
			if (!info.component.IsValid())
			{
				ClearCache();
				return;
			}

			if (info.component->GetEntity()->IsActiveInHierarchy())
			{
				Vector3 position = info.transform->GetPosition();
				Matrix modelMatrix = Matrix::CreateScale(-0.75f, 0.75f, 0.75f) * Matrix::CreateBillboard(position, position + cameraDirection, Vector3(0, 1, 0));

				Texture* icon = info.editor->GetIcon(info.component.Get());
				if (icon != nullptr)
				{
					ObjectId iconId = icon->GetObjectId();
					Material* material;
					auto it = s_IconMaterials.find(iconId);
					if (it != s_IconMaterials.end())
					{
						material = it->second;
					}
					else
					{
						material = Material::Create(s_IconShader);
						material->SetTexture("_BaseMap", icon);
						s_IconMaterials.insert_or_assign(iconId, material);
					}
					PerDrawDataConstantBuffer::BindData(modelMatrix);
					GfxDevice::Draw(GfxDrawingOperation(StandardMeshes::GetFullscreen(), material, 0));
					GfxDevice::Draw(GfxDrawingOperation(StandardMeshes::GetFullscreen(), material, 1));
				}
			}
		}
	}

	void IconRenderer::ClearCache()
	{
		s_IconsCache.clear();
	}

	void IconRenderer::GenerateCache(Scene* scene)
	{
		for (auto& pair : scene->GetEntities())
		{
			Entity* entity = pair.second.Get();
			for (uint32_t i = 0; i < entity->GetComponentCount(); ++i)
			{
				Component* component = entity->GetComponentAt(i);
				ObjectEditor* editor = ObjectEditor::GetDefaultEditor(component);
				if (editor != nullptr)
				{
					if (editor->GetIcon(component) != nullptr)
					{
						IconInfo info;
						info.transform = entity->GetTransform();
						info.component = component;
						info.editor = editor;
						s_IconsCache.push_back(std::move(info));
					}
				}
			}
		}
	}
}
