#pragma once

#include "Blueberry\Scene\Components\Component.h"
#include "Blueberry\Scene\FrameEndUpdateInterface.h"
#include "Blueberry\Graphics\OctreeObjectInterface.h"

namespace Blueberry
{
	class BB_API Renderer : public Component, public OctreeObjectInterface, public FrameEndUpdateInterface
	{
		OBJECT_DECLARATION(Renderer)

	public:
		virtual const AABB& GetBounds() = 0;
		virtual const Matrix& GetLocalToWorldMatrix() = 0;
		virtual const Matrix& GetWorldToLocalMatrix() = 0;

		virtual void OnFrameEndUpdate() override;

		const Matrix& GetPreviousLocalToWorldMatrix();

		int GetSortingOrder() const;
		void SetSortingOrder(int sortingOrder);

		bool IsCastingShadows() const;
		void SetCastingShadows(bool castingShadows);

		bool HasMotionVectors() const;
		void SetMotionVectors(bool motionVectors);

		bool HasMovement() const;

	protected:
		virtual ObjectId GetOctreeObjectId() const override;
		virtual OctreeNode* GetOctreeNode() const override;
		virtual void SetOctreeNode(OctreeNode* node) override;
		void UpdateMotionVectors();

	protected:
		int m_SortingOrder = 0;
		bool m_IsCastingShadows = true;
		bool m_HasMotionVectors = false;
		OctreeNode* m_OctreeNode = nullptr;

		Matrix m_PreviousLocalToWorldMatrix;
		bool m_HasMovement = false;

		friend class Scene;
	};
}