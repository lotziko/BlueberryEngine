#include "EntityEditor.h"

#include "Blueberry\Scene\Entity.h"
#include "Blueberry\Scene\Components\Component.h"
#include "Blueberry\Scene\Components\Transform.h"

#include "Blueberry\Core\ClassDB.h"

#include "Editor\Panels\Inspector\InspectorExpandedItemsCache.h"
#include "Editor\Panels\Picking\ComponentPicker.h"
#include "Editor\Misc\ImGuiHelper.h"
#include "Editor\Undo\UndoManager.h"
#include "Editor\Events\SceneEvents.h"
#include "Editor\Selection.h"

#include <imgui\imgui.h>

namespace Blueberry
{
	bool EntityEditor::IsInspectorPadded()
	{
		return false;
	}

	void EntityEditor::OnEnable()
	{
		m_IsActiveProperty = m_SerializedObject->FindProperty("m_IsActive");
		m_ComponentsProperty = m_SerializedObject->FindProperty("m_Components");
		auto& targets = m_SerializedObject->GetTargets();

		struct ComponentGroup
		{
			TypeId type;
			uint32_t occurrence;
			List<Object*> objects;
		};

		List<ComponentGroup> groups;
		Dictionary<TypeId, uint32_t> occurrences;

		for (Object* target : targets)
		{
			Entity* entity = static_cast<Entity*>(target);
			occurrences.clear();

			for (size_t i = 0; i < entity->GetComponentCount(); ++i)
			{
				Component* component = entity->GetComponentAt(i);
				TypeId type = component->GetType();

				uint32_t occurrence = occurrences[type]++;
				auto it = std::find_if(groups.begin(), groups.end(), [type, occurrence](const ComponentGroup& group) { return group.type == type && group.occurrence == occurrence; });
				if (it != groups.end())
				{
					it->objects.push_back(component);
				}
				else
				{
					ComponentGroup group;
					group.type = type;
					group.occurrence = occurrence;
					group.objects.push_back(component);
					groups.push_back(std::move(group));
				}
			}
		}

		for (auto& group : groups)
		{
			if (group.objects.size() != targets.size())
			{
				continue;
			}

			ObjectEditor* editor = ObjectEditor::GetEditor(group.objects);
			if (editor != nullptr)
			{
				Object* component = group.objects[0];
				m_ComponentsEditors.push_back({ component->GetObjectId(), component->GetType(), component->GetTypeName(), StringHelper::ToDisplayName(component->GetTypeName()), editor });
			}
		}

		SceneEvents::GetEntityDestroyed().AddCallback<EntityEditor, &EntityEditor::OnEntityDestroy>(this);
		SceneEvents::GetComponentCreated().AddCallback<EntityEditor, &EntityEditor::OnComponentCreate>(this);
		SceneEvents::GetComponentDestroyed().AddCallback<EntityEditor, &EntityEditor::OnComponentDestroy>(this);
	}

	void EntityEditor::OnDisable()
	{
		if (!m_ComponentsEditors.empty())
		{
			for (auto& componentEditor : m_ComponentsEditors)
			{
				ObjectEditor::ReleaseEditor(componentEditor.editor);
			}
			m_ComponentsEditors.clear();
		}
		SceneEvents::GetEntityDestroyed().RemoveCallback<EntityEditor, &EntityEditor::OnEntityDestroy>(this);
		SceneEvents::GetComponentCreated().RemoveCallback<EntityEditor, &EntityEditor::OnComponentCreate>(this);
		SceneEvents::GetComponentDestroyed().RemoveCallback<EntityEditor, &EntityEditor::OnComponentDestroy>(this);
	}

	void EntityEditor::OnDrawInspector()
	{
		m_SerializedObject->UpdateIfNeeded();

		ImGui::BeginPaddedArea(ImVec2(18, 5), ImVec2(10, 5));
		ImGui::Property(&m_IsActiveProperty, "Is Active");
		ImGui::EndPaddedArea();

		for (auto& componentEditor : m_ComponentsEditors)
		{
			ImGui::PushID(componentEditor.id);

			ImGui::SetNextItemOpen(InspectorExpandedItemsCache::Get(componentEditor.name));
			ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 0.0f);
			bool opened = ImGui::CollapsingHeader(componentEditor.displayName.c_str());
			ImGui::PopStyleVar();
			if (ImGui::IsItemToggledOpen())
			{
				InspectorExpandedItemsCache::Set(componentEditor.name, opened);
			}

			if (ImGui::BeginPopupContextItem())
			{
				if (ImGui::MenuItem("Remove component"))
				{
					if (componentEditor.type != Transform::Type)
					{
						for (Object* target : componentEditor.editor->GetSerializedObject()->GetTargets())
						{
							m_RemovedComponents.push_back(static_cast<Component*>(target));
						}
					}
				}
				ImGui::EndPopup();
			}

			if (opened)
			{
				ImGui::BeginPaddedArea(ImVec2(18, 5), ImVec2(10, 5));
				componentEditor.editor->DrawInspector();
				ImGui::EndPaddedArea();
			}

			ImGui::PopID();
		}

		m_SerializedObject->ApplyModifiedProperties();

		ImGui::Dummy(ImVec2(0, 10));
		if (ImGui::CenteredButton("   Add Component   "))
		{
			ComponentPicker::Open();
		}

		TypeId componentType;
		if (ComponentPicker::GetResult(&componentType))
		{
			const ClassInfo* info = ClassDB::GetInfo(componentType);
			for (Object* target : m_SerializedObject->GetTargets())
			{
				m_AddedComponents.push_back(std::make_pair(static_cast<Entity*>(target), static_cast<Component*>(info->Create())));
			}
		}

		bool hasAddedComponents = m_AddedComponents.size() > 0, hasRemovedComponents = m_RemovedComponents.size() > 0;
		if (hasAddedComponents)
		{
			for (auto& pair : m_AddedComponents)
			{
				UndoManager::AddComponent(pair.first, pair.second);
			}
			m_AddedComponents.clear();
		}
		if (hasRemovedComponents)
		{
			for (Component* component : m_RemovedComponents)
			{
				UndoManager::DestroyObject(component);
			}
			m_RemovedComponents.clear();
		}
	}

	void EntityEditor::OnEntityDestroy()
	{
		if (!m_SerializedObject->IsValid())
		{
			Selection::SetActiveObject(nullptr);
		}
	}

	void EntityEditor::OnComponentCreate()
	{
		if (m_SerializedObject->IsValid())
		{
			OnDisable();
			OnEnable();
		}
	}

	void EntityEditor::OnComponentDestroy()
	{
		if (m_SerializedObject->IsValid())
		{
			OnDisable();
			OnEnable();
		}
	}
}