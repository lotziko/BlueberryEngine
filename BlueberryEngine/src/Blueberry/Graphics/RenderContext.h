#pragma once

#include "Blueberry\Core\Base.h"
#include "Blueberry\Core\Object.h"
#include "Blueberry\Graphics\GfxDrawingOperation.h"

namespace Blueberry
{
	class Scene;
	class Renderer;
	class Camera;
	class SkyRenderer;
	class ProbeVolume;
	class ReflectionProbe;
	class Light;
	class Canvas;
	class Material;
	class MeshRenderer;

	struct CameraData
	{
		Camera* camera;
		Vector2Int size;
		Vector2Int renderTargetSize;
		Matrix multiviewViewMatrix[2];
		Matrix multiviewProjectionMatrix[2];
		Rectangle multiviewViewport;
		bool isMultiview;
	};

	struct CullingResults
	{
		struct CullerInfo
		{
			Object* object;
			uint8_t index;
			DirectX::XMVECTOR planes[6];
			List<ObjectId> renderers;
			Matrix viewMatrix;
			Vector3 viewVector;
		};

		Camera* camera;
		SkyRenderer* skyRenderer;
		List<ReflectionProbe*> reflectionProbes;
		List<ProbeVolume*> probeVolumes;
		List<Light*> lights;
		List<Canvas*> canvases;
		List<CullerInfo> cullerInfos;
	};

	enum class SortingMode
	{
		Default,
		FrontToBack
	};

	enum class ObjectsFilter
	{
		All,
		Dynamic,
		Static
	};

	struct DrawingSettings
	{
		uint64_t passId;
		SortingMode sortingMode;
		ObjectsFilter objectsFilter;
		bool useGI;
		bool isOpaque = true;
	};

	struct ShadowDrawingSettings
	{
		Light* light;
		uint32_t sliceIndex;
		ObjectsFilter objectsFilter;
	};

	class RenderContext
	{
	public:
		static void Cull(Scene* scene, const CameraData& cameraData, CullingResults& results);
		static void BindCamera(const CullingResults& results, const CameraData& cameraData);
		static void DrawSky(const CullingResults& results);
		static void DrawShadows(const CullingResults& results, const ShadowDrawingSettings& shadowDrawingSettings);
		static void DrawMotionVectors(const CullingResults& results);
		static void DrawRenderers(const CullingResults& results, const DrawingSettings& drawingSettings);
		static void DrawCanvases(const CullingResults& results);

	private:
		static GfxBuffer* s_InstanceBuffer;
	};
}