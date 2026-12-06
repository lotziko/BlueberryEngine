#pragma once

#include "Editor\Inspector\ObjectEditor.h"

namespace Blueberry
{
	class ParticleRendererEditor : public ObjectEditor
	{
	public:
		virtual ~ParticleRendererEditor() = default;

		virtual void OnDisable() final;

		virtual void OnDrawSceneSelected() final;

	private:
		SerializedProperty m_ShapeProperty;
	};
}