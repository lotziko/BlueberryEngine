#include "ParticleRendererEditor.h"

#include "Blueberry\Scene\Components\ParticleRenderer.h"

#include "Editor\Gizmos\Gizmos.h"
#include "Editor\Misc\ImGuiHelper.h"

namespace Blueberry
{
	void ParticleRendererEditor::OnEnable()
	{
		m_MainProperty = m_SerializedObject->FindProperty("m_Main");
		m_ShapeProperty = m_SerializedObject->FindProperty("m_Shape");
		m_EmissionProperty = m_SerializedObject->FindProperty("m_Emission");
		m_MaxParticlesProperty = m_SerializedObject->FindProperty("m_MaxParticles");
		m_MaterialProperty = m_SerializedObject->FindProperty("m_Material");
		m_IsCastingShadowsProperty = m_SerializedObject->FindProperty("m_IsCastingShadows");
		m_HasMotionVectorsProperty = m_SerializedObject->FindProperty("m_HasMotionVectors");
	}

	void ParticleRendererEditor::OnDisable()
	{
		for (Object* target : m_SerializedObject->GetTargets())
		{
			ParticleRenderer* particleRenderer = static_cast<ParticleRenderer*>(target);
			particleRenderer->Clear();
		}
	}

	void ParticleRendererEditor::OnDrawInspector()
	{
		m_SerializedObject->UpdateIfNeeded();

		SerializedProperty lifetimeProperty = m_MainProperty.FindProperty("m_StartLifetime");
		DrawFloatValueData(lifetimeProperty, "Start Lifetime");

		SerializedProperty speedProperty = m_MainProperty.FindProperty("m_StartSpeed");
		DrawFloatValueData(speedProperty, "Start Speed");

		SerializedProperty sizeProperty = m_MainProperty.FindProperty("m_StartSize");
		DrawFloatValueData(sizeProperty, "Start Size");

		SerializedProperty startColorProperty = m_MainProperty.FindProperty("m_StartColor");
		ImGui::Property(&startColorProperty, "Start Color");
		ImGui::Property(&m_ShapeProperty);
		ImGui::Property(&m_EmissionProperty);
		ImGui::Property(&m_MaxParticlesProperty);
		ImGui::Property(&m_MaterialProperty);
		ImGui::Property(&m_IsCastingShadowsProperty);
		ImGui::Property(&m_HasMotionVectorsProperty);

		m_SerializedObject->ApplyModifiedProperties();
	}

	void ParticleRendererEditor::OnDrawSceneSelected()
	{
		for (Object* target : m_SerializedObject->GetTargets())
		{
			ParticleRenderer* particleRenderer = static_cast<ParticleRenderer*>(target);
			Transform* transform = particleRenderer->GetTransform();
			particleRenderer->Simulate();

			Gizmos::SetMatrix(transform->GetLocalToWorldMatrix());
			const ParticleShapeData& shape = particleRenderer->GetShape();
			switch (shape.GetShapeType())
			{
			case ParticleShapeType::Circle:
				Gizmos::DrawDisc(Vector3::Zero, Vector3::Forward, shape.GetRadius());
				break;
			case ParticleShapeType::Sphere:
				Gizmos::DrawSphere(Vector3::Zero, shape.GetRadius());
				break;
			case ParticleShapeType::Box:
				Gizmos::DrawBox(Vector3::Zero, shape.GetSize());
				break;
			}
			AABB bounds = particleRenderer->GetBounds();
			Gizmos::SetMatrix(Matrix::Identity);
			Gizmos::DrawBox(bounds.Center, Vector3(bounds.Extents) * 2);
		}
	}

	void ParticleRendererEditor::DrawFloatValueData(SerializedProperty valueProperty, const char* label)
	{
		static const List<String> valueTypeNames = { "Constant", "MinMax" };
		SerializedProperty typeProperty = valueProperty.FindProperty("m_Type");
		SerializedProperty minValueProperty = valueProperty.FindProperty("m_MinValue");
		SerializedProperty maxValueProperty = valueProperty.FindProperty("m_MaxValue");
		int valueType = typeProperty.GetInt();
		float availableWidth = ImGui::GetContentRegionAvail().x;
		float labelWidth = std::max(150.0f, availableWidth * 0.4f);
		float selectorWidth = ImGui::GetFrameHeight();
		float spacing = ImGui::GetStyle().ItemSpacing.x;
		float controlWidth = availableWidth - labelWidth;
		float valueWidth = controlWidth - selectorWidth - spacing;

		ImGui::PushID(label);
		ImGui::Text(label);
		ImGui::SameLine(labelWidth);
		ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0f);
		if (valueType == static_cast<int>(ParticleValueType::MinMax))
		{
			valueWidth = (controlWidth - selectorWidth - spacing * 2.0f) * 0.5f;
			float minValue = minValueProperty.GetFloat();
			ImGui::SetNextItemWidth(valueWidth);
			ImGui::PushItemFlag(ImGuiItemFlags_MixedValue, minValueProperty.IsMixedValue());
			if (ImGui::DragFloat("##minValue", &minValue, 0.02f, 0.0f, 0.0f, "%.3f"))
			{
				minValueProperty.SetFloat(minValue);
			}
			ImGui::PopItemFlag();

			ImGui::SameLine();
			float maxValue = maxValueProperty.GetFloat();
			ImGui::SetNextItemWidth(valueWidth);
			ImGui::PushItemFlag(ImGuiItemFlags_MixedValue, maxValueProperty.IsMixedValue());
			if (ImGui::DragFloat("##maxValue", &maxValue, 0.02f, 0.0f, 0.0f, "%.3f"))
			{
				maxValueProperty.SetFloat(maxValue);
			}
			ImGui::PopItemFlag();
		}
		else
		{
			float value = maxValueProperty.GetFloat();
			ImGui::SetNextItemWidth(valueWidth);
			ImGui::PushItemFlag(ImGuiItemFlags_MixedValue, maxValueProperty.IsMixedValue());
			if (ImGui::DragFloat("##value", &value, 0.02f, 0.0f, 0.0f, "%.3f"))
			{
				maxValueProperty.SetFloat(value);
			}
			ImGui::PopItemFlag();
		}

		ImGui::SameLine();
		if (ImGui::BeginCombo("##valueType", valueTypeNames[valueType].c_str(), ImGuiComboFlags_NoPreview))
		{
			for (int i = 0; i < static_cast<int>(valueTypeNames.size()); ++i)
			{
				bool isSelected = valueType == i;
				if (ImGui::Selectable(valueTypeNames[i].c_str(), isSelected))
				{
					typeProperty.SetInt(i);
				}

				if (isSelected)
				{
					ImGui::SetItemDefaultFocus();
				}
			}
			ImGui::EndCombo();
		}
		ImGui::PopStyleVar();
		ImGui::PopID();
	}
}
