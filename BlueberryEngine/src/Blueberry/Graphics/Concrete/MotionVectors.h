#pragma once

namespace Blueberry
{
	struct CullingResults;
	class GfxTexture;
	class Material;

	class MotionVectors
	{
	public:
		static void Initialize();
		static void Shutdown();

		static void Draw(const CullingResults& results, GfxTexture* depthStencil, GfxTexture* output);

	private:
		static Material* s_MotionVectorsMaterial;
	};
}