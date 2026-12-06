#pragma once

#include "Renderer.h"
#include "Transform.h"
#include "Blueberry\Graphics\CullableInterface.h"

namespace Blueberry
{
	class Mesh;
	class Material;

	enum class ParticleShapeType
	{
		Point,
		Circle,
		Sphere,
		Box
	};

	class BB_API ParticleMainData : public Data
	{
		DATA_DECLARATION(ParticleMainData)

	public:
		float GetStartLifetime() const;
		float GetStartSpeed() const;
		float GetStartSize() const;

	private:
		float m_StartLifetime = 5.0f;
		float m_StartSpeed = 1.0f;
		float m_StartSize = 1.0f;
	};

	class BB_API ParticleShapeData : public Data
	{
		DATA_DECLARATION(ParticleShapeData)

	public:
		ParticleShapeType GetShapeType() const;
		float GetRadius() const;
		Vector3 GetSize() const;

	private:
		ParticleShapeType m_ShapeType = ParticleShapeType::Point;
		float m_Radius = 1.0f;
		Vector3 m_Size = Vector3(1.0f, 1.0f, 1.0f);
	};

	class BB_API ParticleEmissionData : public Data
	{
		DATA_DECLARATION(ParticleEmissionData)

	public:
		bool IsEnabled() const;
		float GetRateOverTime() const;

	private:
		bool m_IsEnabled = false;
		float m_RateOverTime = 1.0f;
	};

	struct Particle
	{
		Vector3 position;
		Quaternion rotation;
		Vector3 scale;
		Vector3 velocity;
		Quaternion angularVelocity;
		float lifetime;
		Color color;
		Vector3 worldPosition;
	};

	struct ParticleData
	{
		Vector3 worldPosition;
		Matrix matrix;
	};

	class BB_API ParticleRenderer : public Renderer, public TransformDependencyInterface, public CullableInterface
	{
		OBJECT_DECLARATION(ParticleRenderer)

	public:
		ParticleRenderer() = default;
		virtual ~ParticleRenderer() = default;

		virtual void OnEnable() final;
		virtual void OnDisable() final;

		virtual void OnTransformInvalidate() final;
		virtual void OnPropertiesChanged() final;
		virtual void OnPreCull() final;

		const ParticleMainData& GetMain() const;
		const ParticleShapeData& GetShape() const;
		const ParticleEmissionData& GetEmission() const;

		const List<Particle>& GetParticles() const;
		size_t GetParticleCount() const;
		ParticleData GetParticleData(size_t index, const Vector3& viewVector);

		Mesh* GetMesh() const;
		Material* GetMaterial() const;

		void Simulate();
		void Emit(uint32_t particleCount);
		void Clear();

		virtual const AABB& GetBounds() final;
		virtual const Matrix& GetLocalToWorldMatrix() final;
		virtual const Matrix& GetWorldToLocalMatrix() final;

	private:
		void UpdateEmission();
		void UpdateParticles();
		void SpawnParticle();
		void UpdateBounds();
		void InvalidateBounds();

		Vector3 GetRandomPosition();
		
	private:
		ParticleMainData m_Main = {};
		ParticleShapeData m_Shape = {};
		ParticleEmissionData m_Emission = {};
		uint32_t m_MaxParticles = 0;
		ObjectPtr<Material> m_Material;

		List<Particle> m_Particles;
		AABB m_Bounds = {};
		bool m_IsBoundsDirty = true;
		float m_AccumulatedEmissionTime = 0.0f;
		size_t m_LastVisibleFrame = 0;
	};
}