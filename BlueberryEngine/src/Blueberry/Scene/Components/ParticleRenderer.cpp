#include "Blueberry\Scene\Components\ParticleRenderer.h"

#include "Blueberry\Scene\Scene.h"
#include "Blueberry\Core\ClassDB.h"
#include "Blueberry\Core\Time.h"
#include "Blueberry\Scene\Components\Transform.h"
#include "Blueberry\Graphics\Material.h"

namespace Blueberry
{
	DATA_DEFINITION(ParticleFloatValueData)
	{
		DEFINE_FIELD(ParticleFloatValueData, m_MinValue, BindingType::Float, FieldOptions())
		DEFINE_FIELD(ParticleFloatValueData, m_MaxValue, BindingType::Float, FieldOptions())
		DEFINE_FIELD(ParticleFloatValueData, m_Type, BindingType::Enum, FieldOptions().SetEnumHint("Constant,MinMax"))
	}

	DATA_DEFINITION(ParticleMainData)
	{
		DEFINE_FIELD(ParticleMainData, m_StartLifetime, BindingType::Data, FieldOptions().SetObjectType(&ParticleFloatValueData::Type))
		DEFINE_FIELD(ParticleMainData, m_StartSpeed, BindingType::Data, FieldOptions().SetObjectType(&ParticleFloatValueData::Type))
		DEFINE_FIELD(ParticleMainData, m_StartSize, BindingType::Data, FieldOptions().SetObjectType(&ParticleFloatValueData::Type))
		DEFINE_FIELD(ParticleMainData, m_StartColor, BindingType::Color, FieldOptions())
	}

	DATA_DEFINITION(ParticleShapeData)
	{
		DEFINE_FIELD(ParticleShapeData, m_ShapeType, BindingType::Enum, FieldOptions().SetEnumHint("Point,Circle,Sphere,Box"))
		DEFINE_FIELD(ParticleShapeData, m_Radius, BindingType::Float, FieldOptions())
		DEFINE_FIELD(ParticleShapeData, m_Size, BindingType::Vector3, FieldOptions())
	}

	DATA_DEFINITION(ParticleEmissionData)
	{
		DEFINE_FIELD(ParticleEmissionData, m_IsEnabled, BindingType::Bool, FieldOptions())
		DEFINE_FIELD(ParticleEmissionData, m_RateOverTime, BindingType::Float, FieldOptions())
	}

	OBJECT_DEFINITION(ParticleRenderer, Renderer)
	{
		DEFINE_BASE_FIELDS(ParticleRenderer, Renderer)
		DEFINE_FIELD(ParticleRenderer, m_Main, BindingType::Data, FieldOptions().SetObjectType(&ParticleMainData::Type))
		DEFINE_FIELD(ParticleRenderer, m_Shape, BindingType::Data, FieldOptions().SetObjectType(&ParticleShapeData::Type))
		DEFINE_FIELD(ParticleRenderer, m_Emission, BindingType::Data, FieldOptions().SetObjectType(&ParticleEmissionData::Type))
		DEFINE_FIELD(ParticleRenderer, m_MaxParticles, BindingType::Uint, FieldOptions())
		DEFINE_FIELD(ParticleRenderer, m_Material, BindingType::ObjectPtr, FieldOptions().SetObjectType(&Material::Type))
		DEFINE_ITERATOR(ParticleRenderer)
		DEFINE_EXECUTE_ALWAYS()
		DEFINE_ADD_COMPONENT_MENU("Rendering/Particle Renderer")
	}

	ParticleFloatValueData::ParticleFloatValueData(float value)
	{
		m_MaxValue = value;
	}

	ParticleFloatValueData::ParticleFloatValueData(float minValue, float maxValue)
	{
		m_MinValue = minValue;
		m_MaxValue = maxValue;
	}

	float ParticleFloatValueData::GetValue() const
	{
		if (m_Type == ParticleValueType::Constant)
		{
			return m_MaxValue;
		}
		return Math::GetRandomFloat(m_MinValue, m_MaxValue);
	}

	float ParticleMainData::GetStartLifetime() const
	{
		return m_StartLifetime.GetValue();
	}

	float ParticleMainData::GetStartSpeed() const
	{
		return m_StartSpeed.GetValue();
	}

	float ParticleMainData::GetStartSize() const
	{
		return m_StartSize.GetValue();
	}

	const Color& ParticleMainData::GetStartColor() const
	{
		return m_StartColor;
	}

	ParticleShapeType ParticleShapeData::GetShapeType() const
	{
		return m_ShapeType;
	}

	float ParticleShapeData::GetRadius() const
	{
		return m_Radius;
	}

	Vector3 ParticleShapeData::GetSize() const
	{
		return m_Size;
	}

	bool ParticleEmissionData::IsEnabled() const
	{
		return m_IsEnabled;
	}

	float ParticleEmissionData::GetRateOverTime() const
	{
		return std::max(m_RateOverTime, 0.05f);
	}

	void ParticleRenderer::OnEnable()
	{
		Scene* scene = GetScene();
		if (scene != nullptr)
		{
			m_HasMovement = true;
			m_IsBoundsDirty = true;
			m_Bounds = GetBounds();
			scene->GetRendererTree().Add(this, m_Bounds);
			GetTransform()->AddDependency(this);
		}
	}

	void ParticleRenderer::OnDisable()
	{
		Scene* scene = GetScene();
		if (scene != nullptr)
		{
			m_Bounds = {};
			scene->GetRendererTree().Remove(this);
			GetTransform()->RemoveDependency(this);
		}
	}

	void ParticleRenderer::OnTransformInvalidate()
	{
		InvalidateBounds();
	}

	void ParticleRenderer::OnPropertiesChanged()
	{
		m_Particles.clear();
		m_AccumulatedEmissionTime = 0.0f;
		InvalidateBounds();
	}

	void ParticleRenderer::OnPreCull()
	{
		if (m_IsActive)
		{
			UpdateBounds();
			GetScene()->GetRendererTree().Update(this, m_Bounds);
		}
	}

	const ParticleMainData& ParticleRenderer::GetMain() const
	{
		return m_Main;
	}

	const ParticleShapeData& ParticleRenderer::GetShape() const
	{
		return m_Shape;
	}

	const ParticleEmissionData& ParticleRenderer::GetEmission() const
	{
		return m_Emission;
	}

	const List<Particle>& ParticleRenderer::GetParticles() const
	{
		return m_Particles;
	}

	size_t ParticleRenderer::GetParticleCount() const
	{
		return m_Particles.size();
	}

	ParticleData ParticleRenderer::GetParticleData(size_t index, const Vector3& viewVector)
	{
		Particle& particle = m_Particles[index];
		return { particle.worldPosition, Matrix::CreateScale(particle.scale) * Matrix::CreateBillboard(particle.worldPosition, particle.worldPosition - viewVector, Vector3::Up), particle.color };
	}

	Mesh* ParticleRenderer::GetMesh() const
	{
		return nullptr;
	}

	Material* ParticleRenderer::GetMaterial() const
	{
		return m_Material.Get();
	}

	void ParticleRenderer::Simulate()
	{
		size_t frameCount = Time::GetFrameCount();
		if (m_LastVisibleFrame != frameCount)
		{
			UpdateParticles();
			UpdateEmission();
			m_LastVisibleFrame = frameCount;
		}
	}

	void ParticleRenderer::Emit(uint32_t particleCount)
	{
		size_t maxParticles = static_cast<size_t>(m_MaxParticles);
		if (m_Particles.size() < maxParticles)
		{
			for (size_t i = 0, n = maxParticles - m_Particles.size(); i < n; ++i)
			{
				SpawnParticle();
			}
		}
	}

	void ParticleRenderer::Clear()
	{
		m_Particles.clear();
	}

	const AABB& ParticleRenderer::GetBounds()
	{
		UpdateBounds();
		return m_Bounds;
	}

	const Matrix& ParticleRenderer::GetLocalToWorldMatrix()
	{
		return GetTransform()->GetLocalToWorldMatrix();
	}

	const Matrix& ParticleRenderer::GetWorldToLocalMatrix()
	{
		return GetTransform()->GetWorldToLocalMatrix();
	}

	void ParticleRenderer::UpdateEmission()
	{
		if (m_Emission.IsEnabled())
		{
			float deltaTime = Time::GetDeltaTime();
			float emission = 1.0f / m_Emission.GetRateOverTime();
			m_AccumulatedEmissionTime += deltaTime;
			while (m_AccumulatedEmissionTime >= emission)
			{
				m_AccumulatedEmissionTime -= emission;
				if (m_Particles.size() < m_MaxParticles)
				{
					SpawnParticle();
				}
			}
		}
	}

	void ParticleRenderer::UpdateParticles()
	{
		// TODO simulate in local space or world space and non billboard
		if (!m_Particles.empty())
		{
			Vector3 minPosition = Vector3(FLT_MAX, FLT_MAX, FLT_MAX);
			Vector3 maxPosition = Vector3(-FLT_MAX, -FLT_MAX, -FLT_MAX);
			Matrix localToWorld = GetLocalToWorldMatrix();
			float deltaTime = Time::GetDeltaTime();
			for (size_t i = 0; i < m_Particles.size();)
			{
				auto& particle = m_Particles[i];
				minPosition = Vector3::Min(minPosition, particle.worldPosition);
				maxPosition = Vector3::Max(maxPosition, particle.worldPosition);
				particle.lifetime -= deltaTime;
				if (particle.lifetime > 0.0f)
				{
					particle.position += particle.velocity * deltaTime;
					//particle.rotation *= particle.angularVelocity;
					particle.worldPosition = Math::MultiplyPoint(localToWorld, particle.position);
					++i;
				}
				else
				{
					if (m_Particles.size() > 1)
					{
						m_Particles[i] = std::move(m_Particles.back());
					}
					m_Particles.pop_back();
				}
			}
			m_Bounds = AABB(Vector3::Lerp(minPosition, maxPosition, 0.5f), (maxPosition - minPosition) * 0.5f);
			InvalidateBounds();
		}
	}

	void ParticleRenderer::SpawnParticle()
	{
		float size = m_Main.GetStartSize();
		Particle particle = {};
		particle.lifetime = m_Main.GetStartLifetime();
		particle.position = GetRandomPosition(); // TODO on surface vs inside
		particle.worldPosition = Math::MultiplyPoint(GetLocalToWorldMatrix(), particle.position);
		particle.scale = Vector3(size, size, size);
		particle.velocity = Vector3::Forward * m_Main.GetStartSpeed();
		particle.angularVelocity = Quaternion::Identity;
		particle.rotation = Quaternion::Identity;
		particle.color = m_Main.GetStartColor();
		m_Particles.push_back(std::move(particle));
	}
	
	void ParticleRenderer::UpdateBounds()
	{
		if (m_IsBoundsDirty)
		{
			if (m_Bounds.Extents.x == 0)
			{
				m_Bounds = AABB(GetTransform()->GetPosition(), Vector3::One);
			}
			m_IsBoundsDirty = false;
		}
	}

	void ParticleRenderer::InvalidateBounds()
	{
		m_IsBoundsDirty = true;
		CullableInterface::Mark(m_ObjectId, this);
	}

	Vector3 ParticleRenderer::GetRandomPosition()
	{
		switch (m_Shape.GetShapeType())
		{
		case ParticleShapeType::Point:
			return Vector3::Zero;
		case ParticleShapeType::Circle:
		{
			float angle = Math::GetRandomFloat(0.0f, 2.0f * Math::Pi);
			float r = m_Shape.GetRadius() * sqrt(Math::GetRandomFloat01());
			return Vector3(cos(angle) * r, sin(angle) * r, 0.0f);
		}
		case ParticleShapeType::Sphere:
		{
			float y = Math::GetRandomFloat(-1.0f, 1.0f);
			float phi = Math::GetRandomFloat(0.0f, 2.0f * Math::Pi);
			float s = sqrt(1.0f - y * y);
			Vector3 direction(s * cos(phi), y, s * sin(phi));
			float r = m_Shape.GetRadius() * cbrt(Math::GetRandomFloat01());
			return direction * r;
		}
		case ParticleShapeType::Box:
		{
			Vector3 extents = m_Shape.GetSize() * 0.5f;
			return Vector3(Math::GetRandomFloat(-extents.x, extents.x), Math::GetRandomFloat(-extents.y, extents.y), Math::GetRandomFloat(-extents.z, extents.z));
		}
		default:
			return Vector3::Zero;
		}
	}
}