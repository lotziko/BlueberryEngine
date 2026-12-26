#pragma once

#include "Blueberry\Core\Base.h"
#include "Blueberry\Core\Object.h"
#include "Blueberry\Graphics\GfxTexturePool.h"

namespace Blueberry
{
	class Camera;
	class ComputeShader;
	class GfxBuffer;
	class GfxTexture;
	class PerCameraData;

	struct PerCameraAmbientOcclusionData
	{
		TexturePoolPtr outputPing;
		TexturePoolPtr outputPong;
		TexturePoolPtr previousDepth;

		Matrix previousProjection = Matrix::Identity;
		Vector2Int previousViewportSize = Vector2Int(0, 0);
		Vector2Int previousResourceSize = Vector2Int(0, 0);
		bool historyValid = false;
	};

	class AmbientOcclusion
	{
	public:
		static void Initialize();
		static void Shutdown();
		static void Draw(Camera* camera, GfxTexture* depthStencil, GfxTexture* normals, GfxTexture* motionVectors, const Rectangle& viewport, const Vector2Int& size, PerCameraData& perCameraData);
		static GfxTexture* GetAmbientOcclusionTexture(const PerCameraData& perCameraData);

	private:
		static ComputeShader* s_GTAOShader;
		static GfxBuffer* s_GTAOData;
	};
}