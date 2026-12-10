#include "MotionVectors.h"

#include "Blueberry\Assets\AssetLoader.h"
#include "Blueberry\Graphics\Shader.h"
#include "Blueberry\Graphics\Material.h"
#include "Blueberry\Graphics\GfxDevice.h"
#include "Blueberry\Graphics\StandardMeshes.h"
#include "..\RenderContext.h"

namespace Blueberry
{
	Material* MotionVectors::s_MotionVectorsMaterial = nullptr;

	void MotionVectors::Initialize()
	{
		s_MotionVectorsMaterial = Material::Create(static_cast<Shader*>(AssetLoader::Load("assets/shaders/MotionVectors.shader")));
	}

	void MotionVectors::Shutdown()
	{
		Object::Destroy(s_MotionVectorsMaterial);
	}

	void MotionVectors::Draw(const CullingResults& results, GfxTexture* depthStencil, GfxTexture* output)
	{
		GfxDevice::SetRenderTarget(output);
		GfxDevice::ClearColor(Color(0.0f, 0.0f, 0.0f, 0.0f));
		GfxDevice::Draw(GfxDrawingOperation(StandardMeshes::GetFullscreen(), s_MotionVectorsMaterial, 0));
		GfxDevice::SetRenderTarget(output, depthStencil);
		RenderContext::DrawMotionVectors(results);
	}
}