#include "Blueberry\Scene\Components\Renderer.h"

#include "Blueberry\Core\ClassDB.h"

namespace Blueberry
{
	OBJECT_DEFINITION(Renderer, Component)
	{
		DEFINE_BASE_FIELDS(Renderer, Component)
		DEFINE_FIELD(Renderer, m_IsCastingShadows, BindingType::Bool, FieldOptions())
		DEFINE_FIELD(Renderer, m_HasMotionVectors, BindingType::Bool, FieldOptions())
	}

	void Renderer::OnFrameEndUpdate()
	{
		UpdateMotionVectors();
	}

	const Matrix& Renderer::GetPreviousLocalToWorldMatrix()
	{
		return m_PreviousLocalToWorldMatrix;
	}

	int Renderer::GetSortingOrder() const
	{
		return m_SortingOrder;
	}

	void Renderer::SetSortingOrder(int sortingOrder)
	{
		m_SortingOrder = sortingOrder;
	}

	bool Renderer::IsCastingShadows() const
	{
		return m_IsCastingShadows;
	}

	void Renderer::SetCastingShadows(bool castingShadows)
	{
		m_IsCastingShadows = castingShadows;
	}

	bool Renderer::HasMotionVectors() const
	{
		return m_HasMotionVectors;
	}

	void Renderer::SetMotionVectors(bool motionVectors)
	{
		m_HasMotionVectors = motionVectors;
		if (motionVectors)
		{
			UpdateMotionVectors();
		}
	}

	bool Renderer::HasMovement() const
	{
		return m_HasMovement;
	}

	ObjectId Renderer::GetOctreeObjectId() const
	{
		return m_ObjectId;
	}

	OctreeNode* Renderer::GetOctreeNode() const
	{
		return m_OctreeNode;
	}

	void Renderer::SetOctreeNode(OctreeNode* node)
	{
		m_OctreeNode = node;
	}

	void Renderer::UpdateMotionVectors()
	{
		m_PreviousLocalToWorldMatrix = GetLocalToWorldMatrix();
	}
}