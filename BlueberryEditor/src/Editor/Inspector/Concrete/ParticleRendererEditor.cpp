#include "ParticleRendererEditor.h"

#include "Blueberry\Scene\Components\ParticleRenderer.h"

#include "Editor\Gizmos\Gizmos.h"

namespace Blueberry
{
	void ParticleRendererEditor::OnDisable()
	{
		for (Object* target : m_SerializedObject->GetTargets())
		{
			ParticleRenderer* particleRenderer = static_cast<ParticleRenderer*>(target);
			particleRenderer->Clear();
		}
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
}