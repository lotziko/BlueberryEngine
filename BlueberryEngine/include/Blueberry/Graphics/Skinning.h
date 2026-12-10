#pragma once

#include "Blueberry\Core\Base.h"

namespace Blueberry
{
	class GfxBuffer;
	class VertexLayout;
	class SkinnedMeshRenderer;
	class ComputeShader;

	class BB_API Skinning
	{
	public:
		static void Initialize();
		static void Shutdown();

		static std::pair<GfxBuffer*, VertexLayout*> GetSkinningData(SkinnedMeshRenderer* renderer);

	private:
		static ComputeShader* s_SkinningShader;
		static GfxBuffer* s_ConstantBuffer;
		static GfxBuffer* s_BoneTransformBuffer;
	};
}