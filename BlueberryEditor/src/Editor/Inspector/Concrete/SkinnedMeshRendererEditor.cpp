#include "SkinnedMeshRendererEditor.h"

#include "Blueberry\Scene\Components\SkinnedMeshRenderer.h"

#include "Editor\Gizmos\Gizmos.h"
#include "Editor\Misc\ImGuiHelper.h"

namespace Blueberry
{
	void SkinnedMeshRendererEditor::OnEnable()
	{
		m_MeshProperty = m_SerializedObject->FindProperty("m_Mesh");
		m_RootProperty = m_SerializedObject->FindProperty("m_Root");
		m_MaterialsProperty = m_SerializedObject->FindProperty("m_Materials");
		m_IsCastingShadowsProperty = m_SerializedObject->FindProperty("m_IsCastingShadows");
		m_HasMotionVectorsProperty = m_SerializedObject->FindProperty("m_HasMotionVectors");
	}

	void SkinnedMeshRendererEditor::OnDrawInspector()
	{
		m_SerializedObject->UpdateIfNeeded();

		ImGui::Property(&m_MeshProperty);
		ImGui::Property(&m_RootProperty);
		ImGui::Property(&m_MaterialsProperty);
		ImGui::Property(&m_IsCastingShadowsProperty);
		ImGui::Property(&m_HasMotionVectorsProperty);

		m_SerializedObject->ApplyModifiedProperties();
	}

	void SkinnedMeshRendererEditor::OnDrawSceneSelected()
	{
		for (Object* target : m_SerializedObject->GetTargets())
		{
			SkinnedMeshRenderer* renderer = static_cast<SkinnedMeshRenderer*>(target);
			AABB bounds = renderer->GetBounds();
			Gizmos::DrawBox(bounds.Center, static_cast<Vector3>(bounds.Extents) * 2);
		}
	}
}
