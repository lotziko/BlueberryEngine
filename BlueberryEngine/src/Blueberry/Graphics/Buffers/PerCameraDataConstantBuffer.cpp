#include "Blueberry\Graphics\Buffers\PerCameraDataConstantBuffer.h"

#include "Blueberry\Scene\Components\Camera.h"
#include "Blueberry\Scene\Components\Transform.h"
#include "..\RenderContext.h"
#include "Blueberry\Graphics\GfxDevice.h"
#include "Blueberry\Graphics\GfxTexture.h"
#include "Blueberry\Graphics\GfxBuffer.h"
#include "Blueberry\Graphics\Concrete\GraphicsSettings.h"

namespace Blueberry
{
	GfxBuffer* PerCameraDataConstantBuffer::s_ConstantBuffer = nullptr;

	#define MAX_VIEW_COUNT 2

	struct PerCameraData
	{
		Vector4Int viewCount;
		Matrix viewMatrix[MAX_VIEW_COUNT];
		Matrix projectionMatrix[MAX_VIEW_COUNT];
		Matrix viewProjectionMatrix[MAX_VIEW_COUNT];
		Matrix inverseViewMatrix[MAX_VIEW_COUNT];
		Matrix inverseProjectionMatrix[MAX_VIEW_COUNT];
		Matrix inverseViewProjectionMatrix[MAX_VIEW_COUNT];
		Matrix previousViewProjectionMatrix[MAX_VIEW_COUNT];
		Vector4 cameraPositionWS;
		Vector4 cameraForwardDirectionWS;
		Vector4 cameraNearFarClipPlane;
		Vector4 cameraSizeInvSize;
		Color cameraColor;
		Vector4 renderTargetSizeInvSize;
		Vector4 fogNearFarClipPlane;
		Vector4 debugValue;
	};

	static size_t s_PerCameraDataId = TO_HASH("PerCameraData");

	void PerCameraDataConstantBuffer::BindData(Camera* camera, GfxTexture* target)
	{
		CameraData cameraData = { camera };
		cameraData.size = Vector2Int(static_cast<int>(camera->GetPixelSize().x), static_cast<int>(camera->GetPixelSize().y));
		cameraData.renderTargetSize = Vector2Int(static_cast<int>(target->GetWidth()), static_cast<int>(target->GetHeight()));
		BindData(cameraData);
	}

	void PerCameraDataConstantBuffer::BindData(const CameraData& cameraData)
	{
		if (s_ConstantBuffer == nullptr)
		{
			BufferProperties constantBufferProperties = {};
			constantBufferProperties.elementCount = 1;
			constantBufferProperties.elementSize = sizeof(PerCameraData) * 1;
			constantBufferProperties.usageFlags = BufferUsageFlags::ConstantBuffer;

			GfxDevice::CreateBuffer(constantBufferProperties, s_ConstantBuffer);
		}

		Camera* camera = cameraData.camera;
		Transform* transform = camera->GetTransform();

		const int viewCount = GfxDevice::GetViewCount();
		PerCameraData constants = {};
		constants.viewCount = { viewCount, 0, 0, 0 };

		const Vector4& position = Vector4(transform->GetPosition());
		const Vector4& direction = Vector4(Vector3::Transform(Vector3::Forward, transform->GetRotation()));
		const Vector4& nearFar = Vector4(camera->GetNearClipPlane(), camera->GetFarClipPlane(), 1.0f - camera->GetFarClipPlane() / camera->GetNearClipPlane(), camera->GetFarClipPlane() / camera->GetNearClipPlane());
		const Vector4& fogNearFar = Vector4(camera->GetNearClipPlane(), 128, camera->GetNearClipPlane() / 128, camera->GetFarClipPlane() / 128);
		const Color& color = camera->GetBackgroundColor();

		if (viewCount == 1)
		{
			const Matrix& view = GfxDevice::GetGPUMatrix(camera->GetViewMatrix());
			const Matrix& projection = GfxDevice::GetGPUMatrix(camera->GetProjectionMatrix());
			const Matrix& viewProjection = GfxDevice::GetGPUMatrix(camera->GetViewProjectionMatrix());
			const Matrix& inverseView = GfxDevice::GetGPUMatrix(camera->GetInverseViewMatrix());
			const Matrix& inverseProjection = GfxDevice::GetGPUMatrix(camera->GetInverseProjectionMatrix());
			const Matrix& inverseViewProjection = GfxDevice::GetGPUMatrix(camera->GetInverseViewProjectionMatrix());
			const Matrix& previousViewProjection = GfxDevice::GetGPUMatrix(camera->GetPreviousViewProjectionMatrix());
			const Vector2& pixelSize = Vector2(static_cast<float>(cameraData.size.x), static_cast<float>(cameraData.size.y));
			const Vector4& sizeInvSize = Vector4(pixelSize.x, pixelSize.y, 1.0f / pixelSize.x, 1.0f / pixelSize.y);
			const Vector2& renderTargetPixelSize = Vector2(static_cast<float>(cameraData.renderTargetSize.x), static_cast<float>(cameraData.renderTargetSize.y));
			const Vector4& renderTargetSizeInvSize = Vector4(renderTargetPixelSize.x, renderTargetPixelSize.y, 1.0f / renderTargetPixelSize.x, 1.0f / renderTargetPixelSize.y);

			constants.viewMatrix[0] = view;
			constants.projectionMatrix[0] = projection;
			constants.viewProjectionMatrix[0] = viewProjection;
			constants.inverseViewMatrix[0] = inverseView;
			constants.inverseProjectionMatrix[0] = inverseProjection;
			constants.inverseViewProjectionMatrix[0] = inverseViewProjection;
			constants.previousViewProjectionMatrix[0] = previousViewProjection;
			constants.cameraSizeInvSize = sizeInvSize;
			constants.cameraColor = color;
			constants.renderTargetSizeInvSize = renderTargetSizeInvSize;
		}
		else
		{
			for (int i = 0; i < viewCount; ++i)
			{
				const Matrix& view = GfxDevice::GetGPUMatrix(cameraData.multiviewViewMatrix[i]);
				const Matrix& projection = GfxDevice::GetGPUMatrix(cameraData.multiviewProjectionMatrix[i]);
				const Matrix& viewProjection = GfxDevice::GetGPUMatrix(cameraData.multiviewViewMatrix[i] * cameraData.multiviewProjectionMatrix[i]);
				const Matrix& inverseView = GfxDevice::GetGPUMatrix(cameraData.multiviewViewMatrix[i].Invert());
				const Matrix& inverseProjection = GfxDevice::GetGPUMatrix(cameraData.multiviewProjectionMatrix[i].Invert());
				const Matrix& inverseViewProjection = GfxDevice::GetGPUMatrix((cameraData.multiviewViewMatrix[i] * cameraData.multiviewProjectionMatrix[i]).Invert());
				const Matrix& previousViewProjection = viewProjection;
				const Vector2& pixelSize = Vector2(static_cast<float>(cameraData.multiviewViewport.width), static_cast<float>(cameraData.multiviewViewport.height));
				const Vector4& sizeInvSize = Vector4(pixelSize.x, pixelSize.y, 1.0f / pixelSize.x, 1.0f / pixelSize.y);

				constants.viewMatrix[i] = view;
				constants.projectionMatrix[i] = projection;
				constants.viewProjectionMatrix[i] = viewProjection;
				constants.inverseViewMatrix[i] = inverseView;
				constants.inverseProjectionMatrix[i] = inverseProjection;
				constants.inverseViewProjectionMatrix[i] = inverseViewProjection;
				constants.previousViewProjectionMatrix[i] = previousViewProjection;
				constants.cameraSizeInvSize = sizeInvSize;
				constants.cameraColor = color;
				constants.renderTargetSizeInvSize = sizeInvSize;
			}
		}
		constants.cameraPositionWS = position;
		constants.cameraForwardDirectionWS = direction;
		constants.cameraNearFarClipPlane = nearFar;
		constants.fogNearFarClipPlane = fogNearFar;
		constants.debugValue = Vector4(GraphicsSettings::GetDebugValue0(), GraphicsSettings::GetDebugValue1(), 0, 0);

		s_ConstantBuffer->SetData(reinterpret_cast<char*>(&constants), sizeof(PerCameraData));
		GfxDevice::SetGlobalBuffer(s_PerCameraDataId, s_ConstantBuffer);
	}

	void PerCameraDataConstantBuffer::BindData(const Matrix& viewProjection)
	{
		if (s_ConstantBuffer == nullptr)
		{
			BufferProperties constantBufferProperties = {};
			constantBufferProperties.elementCount = 1;
			constantBufferProperties.elementSize = sizeof(PerCameraData) * 1;
			constantBufferProperties.usageFlags = BufferUsageFlags::ConstantBuffer;

			GfxDevice::CreateBuffer(constantBufferProperties, s_ConstantBuffer);
		}

		PerCameraData constants = {};
		constants.viewCount = { 1, 0, 0, 0 };
		constants.viewProjectionMatrix[0] = GfxDevice::GetGPUMatrix(viewProjection);

		s_ConstantBuffer->SetData(reinterpret_cast<char*>(&constants), sizeof(PerCameraData));
		GfxDevice::SetGlobalBuffer(s_PerCameraDataId, s_ConstantBuffer);
	}
}
