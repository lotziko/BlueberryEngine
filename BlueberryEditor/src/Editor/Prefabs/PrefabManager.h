#pragma once

#include "Blueberry\Core\Base.h"
#include "Blueberry\Core\Object.h"
#include "Blueberry\Core\Variant.h"

namespace Blueberry
{
	class PrefabInstance;
	class Entity;
	class Component;
	class Transform;

	class PrefabManager
	{
	public:
		static bool IsPrefabInstanceRoot(Entity* entity);
		static bool IsPartOfPrefabInstance(Object* object);
		static bool IsPartOfPrefabInstance(const ObjectId& objectId);
		static PrefabInstance* GetInstance(Object* object);
		static PrefabInstance* GetInstance(const ObjectId& objectId);
		static PrefabInstance* CreateInstance(PrefabInstance* source);
		static PrefabInstance* CloneInstance(PrefabInstance* source);
		static Object* GetCorrespondingPrefabObject(Object* object);
		static std::pair<FileId, FileId> GetRemapping(Object* object);

		static void CreatePrefab(const String& path, Entity* entity);
		static void UnpackPrefabInstance(Entity* entity);
		static void AddModification(Object* object, const String& path, const Variant& value);
		static void RemoveModification(Object* object, const String& path);
		static bool HasModification(Object* object, const String& path);
		static void SetParent(Entity* entity, Transform* parent);
		static void RemoveParent(Entity* entity);
		static void AddComponent(Entity* entity, Component* component);
		static void RemoveComponent(Component* component);
		static bool IsPrefabChild(Entity* entity);
		static bool IsOverridable(Object* object);

	private:
		static void InitializeHierarchy(PrefabInstance* instance);
		static void InitializeContext(PrefabInstance* instance);
		static void InitializeChildContext(PrefabInstance* instance, Guid guid, Transform* child);

	private:
		static Dictionary<ObjectId, ObjectId> s_RootToPrefabInstance;
		static Dictionary<ObjectId, ObjectId> s_ObjectToPrefabInstance;
		static Dictionary<ObjectId, ObjectId> s_ObjectToPrefabObject;
		static Dictionary<ObjectId, std::pair<FileId, FileId>> s_FileIdRemapping;

		friend class PrefabInstance;
	};
}