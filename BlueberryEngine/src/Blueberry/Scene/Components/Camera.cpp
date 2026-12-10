#include "Blueberry\Scene\Components\Camera.h"

#include "Blueberry\Scene\Components\Transform.h"
#include "Blueberry\Core\ClassDB.h"

namespace Blueberry
{
	OBJECT_DEFINITION(Camera, Component)
	{
		DEFINE_BASE_FIELDS(Camera, Component)
		DEFINE_FIELD(Camera, m_IsOrthographic, BindingType::Bool, FieldOptions())
		DEFINE_FIELD(Camera, m_OrthographicSize, BindingType::Float, FieldOptions())
		DEFINE_FIELD(Camera, m_PixelSize, BindingType::Vector2, FieldOptions())
		DEFINE_FIELD(Camera, m_FieldOfView, BindingType::Float, FieldOptions())
		DEFINE_FIELD(Camera, m_AspectRatio, BindingType::Float, FieldOptions())
		DEFINE_FIELD(Camera, m_ZNearPlane, BindingType::Float, FieldOptions())
		DEFINE_FIELD(Camera, m_ZFarPlane, BindingType::Float, FieldOptions())
		DEFINE_ITERATOR(Camera)
		DEFINE_EXECUTE_ALWAYS()
		DEFINE_ADD_COMPONENT_MENU("Rendering/Camera")
	}

	void Camera::OnEnable()
	{
		m_PreviousViewProjectionMatrix = Matrix::Identity;
		m_IsViewDirty = true;
		GetTransform()->AddDependency(this);
	}

	void Camera::OnDisable()
	{
		GetTransform()->RemoveDependency(this);
	}

	void Camera::OnTransformInvalidate()
	{
		m_IsViewDirty = true;
	}

	void Camera::OnFrameEndUpdate()
	{
		m_PreviousViewProjectionMatrix = m_ViewProjectionMatrix;
	}

	void Camera::OnPropertiesChanged()
	{
		m_IsProjectionDirty = true;
	}

	const Matrix& Camera::GetProjectionMatrix()
	{
		if (m_IsProjectionDirty)
		{
			RecalculateProjection();
		}
		return m_ProjectionMatrix;
	}

	const Matrix& Camera::GetViewMatrix()
	{
		if (m_IsViewDirty)
		{
			RecalculateView();
		}
		return m_ViewMatrix;
	}

	const Matrix& Camera::GetViewProjectionMatrix()
	{
		if (m_IsViewDirty)
		{
			RecalculateView();
		}
		if (m_IsProjectionDirty)
		{
			RecalculateProjection();
		}
		return m_ViewProjectionMatrix;
	}

	const Matrix& Camera::GetInverseProjectionMatrix()
	{
		if (m_IsProjectionDirty)
		{
			RecalculateProjection();
		}
		return m_InverseProjectionMatrix;
	}

	const Matrix& Camera::GetInverseViewMatrix()
	{
		if (m_IsViewDirty)
		{
			RecalculateView();
		}
		return m_InverseViewMatrix;
	}

	const Matrix& Camera::GetInverseViewProjectionMatrix()
	{
		if (m_IsViewDirty)
		{
			RecalculateView();
		}
		if (m_IsProjectionDirty)
		{
			RecalculateProjection();
		}
		return m_InverseViewProjectionMatrix;
	}

	const Matrix& Camera::GetPreviousViewProjectionMatrix()
	{
		if (m_IsViewDirty)
		{
			RecalculateView();
		}
		if (m_IsProjectionDirty)
		{
			RecalculateProjection();
		}
		return m_PreviousViewProjectionMatrix;
	}

	bool Camera::IsOrthographic() const
	{
		return m_IsOrthographic;
	}

	void Camera::SetOrthographic(bool isOrthographic)
	{
		if (m_IsOrthographic != isOrthographic)
		{
			m_IsOrthographic = isOrthographic;
			m_IsProjectionDirty = true;
		}
	}

	float Camera::GetOrthographicSize() const
	{
		return m_OrthographicSize;
	}

	const void Camera::SetOrthographicSize(float size)
	{
		m_OrthographicSize = size;
		m_IsProjectionDirty = true;
	}

	const Vector2& Camera::GetPixelSize() const
	{
		return m_PixelSize;
	}

	const void Camera::SetPixelSize(const Vector2& pixelSize)
	{
		if (m_PixelSize != pixelSize)
		{
			m_PixelSize = pixelSize;
			m_AspectRatio = pixelSize.x / pixelSize.y;
			m_IsProjectionDirty = true;
		}
	}

	float Camera::GetAspectRatio() const
	{
		return m_AspectRatio;
	}

	void Camera::SetAspectRatio(float aspectRatio)
	{
		if (m_AspectRatio != aspectRatio)
		{
			m_AspectRatio = aspectRatio;
			m_IsProjectionDirty = true;
		}
	}

	float Camera::GetFieldOfView() const
	{
		return m_FieldOfView;
	}

	void Camera::SetFieldOfView(float fieldOfView)
	{
		if (m_FieldOfView != fieldOfView)
		{
			m_FieldOfView = fieldOfView;
			m_IsProjectionDirty = true;
		}
	}

	float Camera::GetNearClipPlane() const
	{
		return m_ZNearPlane;
	}

	void Camera::SetNearClipPlane(float nearClip)
	{
		if (m_ZNearPlane != nearClip)
		{
			m_ZNearPlane = nearClip;
			m_IsProjectionDirty = true;
		}
	}

	float Camera::GetFarClipPlane() const
	{
		return m_ZFarPlane;
	}

	void Camera::SetFarClipPlane(float farClip)
	{
		if (m_ZNearPlane != farClip)
		{
			m_ZFarPlane = farClip;
			m_IsProjectionDirty = true;
		}
	}

	Camera* Camera::GetCurrent()
	{
		return s_CurrentCamera;
	}

	void Camera::SetCurrent(Camera* camera)
	{
		s_CurrentCamera = camera;
	}

	Vector3 Camera::WorldToScreenPoint(Vector3 position)
	{
		if (m_IsViewDirty)
		{
			RecalculateView();
		}
		if (m_IsProjectionDirty)
		{
			RecalculateProjection();
		}

		Vector4 screenPosition = Vector4::Transform(Vector4(position.x, position.y, position.z, 1), m_ViewProjectionMatrix);

		if (screenPosition.w == 0)
		{
			return Vector3::Zero;
		}
		else
		{
			Vector3 cameraPosition = m_InverseViewMatrix.Translation();
			Vector3 direction = position - cameraPosition;
			// Use backward to match right handed coordinate system
			Vector3 forward = -m_InverseViewMatrix.Forward();
			float distance = direction.Dot(forward);

			screenPosition.x = (screenPosition.x / screenPosition.w + 1) * 0.5f * m_PixelSize.x;
			screenPosition.y = (screenPosition.y / screenPosition.w + 1) * 0.5f * m_PixelSize.y;
			return Vector3(screenPosition.x, screenPosition.y, distance);
		}
	}

	Vector3 Camera::ScreenToWorldPoint(Vector3 position)
	{
		// Based on https://github.com/tezheng/UH5/blob/master/src/UnityEngine/Render/Camera.cs
		if (m_IsViewDirty)
		{
			RecalculateView();
		}
		if (m_IsProjectionDirty)
		{
			RecalculateProjection();
		}

		Vector4 screenPosition = Vector4(2 * (position.x / m_PixelSize.x) - 1, 2 * (position.y / m_PixelSize.y) - 1, 0.95f, 1.0f);
		Vector3 worldPosition = Vector3::Transform(Vector3(screenPosition.x, screenPosition.y, screenPosition.z), m_InverseViewProjectionMatrix);

		Vector3 cameraPosition = m_InverseViewMatrix.Translation();
		Vector3 direction = worldPosition - cameraPosition;
		// Use backward to match right handed coordinate system
		Vector3 forward = -m_InverseViewMatrix.Forward();
		float distance = direction.Dot(forward);

		if (abs(distance) > 1.0e-6f)
		{
			if (m_IsOrthographic)
			{
				return worldPosition - forward * (distance - position.z);
			}
			else
			{
				direction *= position.z / distance;
				return cameraPosition + direction;
			}
		}
		return Vector3::Zero;
	}

	CameraType Camera::GetCameraType() const
	{
		return m_CameraType;
	}

	void Camera::SetCameraType(CameraType cameraType)
	{
		m_CameraType = cameraType;
	}

	const Color& Camera::GetBackgroundColor() const
	{
		return m_BackgroundColor;
	}

	void Camera::SetBackgroundColor(const Color& backgroundColor)
	{
		m_BackgroundColor = backgroundColor;
	}

	void Camera::RecalculateView()
	{
		Transform* transform = GetTransform();
		Matrix rotationMatrix = Matrix::CreateFromQuaternion(transform->GetRotation());

		Vector3 position = transform->GetPosition();
		Vector3 target = Vector3::Transform(m_Direction, rotationMatrix);
		target += position;

		Vector3 up = Vector3::Transform(m_Up, rotationMatrix);

		m_ViewMatrix = Matrix::CreateLookAt(position, target, up);
		m_InverseViewMatrix = m_ViewMatrix.Invert();
		if (m_PreviousViewProjectionMatrix == Matrix::Identity)
		{
			m_PreviousViewProjectionMatrix = m_ViewMatrix * m_ProjectionMatrix;
		}
		else
		{
			m_PreviousViewProjectionMatrix = m_ViewProjectionMatrix;
		}
		m_ViewProjectionMatrix = m_ViewMatrix * m_ProjectionMatrix;
		m_InverseViewProjectionMatrix = m_ViewProjectionMatrix.Invert();
		m_IsViewDirty = false;
		FrameEndUpdateInterface::Mark(m_ObjectId, this);
	}

	void Camera::RecalculateProjection()
	{
		if (m_IsOrthographic)
		{
			m_ProjectionMatrix = Matrix::CreateOrthographic((m_OrthographicSize * 2 * m_AspectRatio), (m_OrthographicSize * 2), m_ZNearPlane, m_ZFarPlane);
		}
		else
		{
			m_ProjectionMatrix = Matrix::CreatePerspectiveFieldOfView(Math::ToRadians(m_FieldOfView), m_AspectRatio, m_ZNearPlane, m_ZFarPlane);
		}
		m_InverseProjectionMatrix = m_ProjectionMatrix.Invert();
		m_ViewProjectionMatrix = m_ViewMatrix * m_ProjectionMatrix;
		m_InverseViewProjectionMatrix = m_ViewProjectionMatrix.Invert();
		m_IsProjectionDirty = false;
		FrameEndUpdateInterface::Mark(m_ObjectId, this);
	}
}