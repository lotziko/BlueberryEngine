#pragma once

#include "Editor\Inspector\ObjectEditor.h"

namespace Blueberry
{
	class ParticleRendererEditor : public ObjectEditor
	{
	public:
		virtual ~ParticleRendererEditor() = default;

		virtual void OnEnable() final;
		virtual void OnDisable() final;
		virtual void OnDrawInspector() final;

		virtual void OnDrawSceneSelected() final;

	private:
		void DrawFloatValueData(SerializedProperty valueProperty, const char* label);

		SerializedProperty m_MainProperty;
		SerializedProperty m_ShapeProperty;
		SerializedProperty m_EmissionProperty;
		SerializedProperty m_MaxParticlesProperty;
		SerializedProperty m_MaterialProperty;
		SerializedProperty m_IsCastingShadowsProperty;
		SerializedProperty m_HasMotionVectorsProperty;
	};
}
