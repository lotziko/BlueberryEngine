#pragma once

#include "Blueberry\Core\ObjectPtr.h"

namespace Blueberry
{
	class Scene;
	class Camera;
	class Shader;
	class Material;
	class Transform;
	class Component;
	class ObjectEditor;

	class IconRenderer
	{
	public:
		struct IconInfo
		{
			ObjectPtr<Transform> transform;
			ObjectPtr<Component> component;
			ObjectEditor* editor;
			float distanceToCamera;
		};

	public:
		static bool Initialize();
		static void Shutdown();
		static void Draw(Scene* scene, Camera* camera);

	private:
		static void ClearCache();
		static void GenerateCache(Scene* scene);

	private:
		static List<IconInfo> s_IconsCache;
		static Shader* s_IconShader;
		static Dictionary<ObjectId, Material*> s_IconMaterials;
		static uint32_t s_SceneIndex;
	};
}