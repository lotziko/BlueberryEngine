#pragma once

#include "Blueberry\Core\Base.h"
#include "Blueberry\Graphics\GfxTexturePool.h"

namespace Blueberry
{
	class Scene;
	class Camera;
	class RayTracingShader;
	class ComputeShader;
	class GfxTexture;
	class GfxBuffer;
	class GfxTopLevelAccelerationStructure;
	class PerCameraData;

	struct PerCameraReflectionsData
	{
		TexturePoolPtr previousViewZ;
		TexturePoolPtr previousNormalRoughness;
		TexturePoolPtr previousInternalData;
		TexturePoolPtr specularHistory;
		TexturePoolPtr specularFastHistory;
		TexturePoolPtr historyStabilizedPing;
		TexturePoolPtr historyStabilizedPong;
		TexturePoolPtr specularHitdistForTrackingPing;
		TexturePoolPtr specularHitdistForTrackingPong;
		TexturePoolPtr output;

		Matrix previousViewToWorld = Matrix::Identity;
		Matrix previousProjection = Matrix::Identity;
		Vector4 previousFrustum = Vector4(0, 0, 0, 0);
		Vector2 previousRectSize = Vector2(0, 0);
		Vector2Int previousResourceSize = Vector2Int(0, 0);
		Vector2 previousJitter = Vector2(0, 0);
		float previousSplitScreen = 0.0f;
		bool previousIsOrthographic = false;
		bool historyValid = false;
	};

	class Reflections
	{
	public:
		static void Initialize();
		static void Shutdown();
		static void Draw(Scene* scene, Camera* camera, GfxTexture* motionVectors, const Rectangle& viewport, const Vector2Int& size, PerCameraData& perCameraData);
		static GfxTexture* GetReflectionTexture(const PerCameraData& perCameraData);

	private:
		static RayTracingShader* s_ReflectionsRayTracingShader;
		static ComputeShader* s_ReblurComputeShaders[7];
		static GfxBuffer* s_ReflectionsCameraBuffer;
		static GfxBuffer* s_ReflectionsLightBuffer;
		static GfxBuffer* s_ReblurBuffer;
		static GfxTopLevelAccelerationStructure* s_AccelerationStructure;
	};
}