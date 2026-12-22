#pragma once

#include "Blueberry\Core\Base.h"

namespace Blueberry
{
	class GfxBuffer;
	class Mesh;
	class Material;

	class MeshBatch
	{
	public:
		static bool Initialize();
		static void Shutdown();
		static void Draw(const Matrix& transform, const Matrix& normalTransform, const Color& color, Mesh* mesh, Material* material, uint64_t passId);
		static void DrawBillboard(const Matrix& transform, const Matrix& normalTransform, const Color& color, Material* material, uint64_t passId);
		static void Flush();

	private:
		struct Vertex
		{
			Vector3 position;
			Vector3 normal;
			Vector4 tangent;
			Color color;
			Vector2 uv;
		};

	private:
		static GfxBuffer* s_VertexBuffer;
		static GfxBuffer* s_IndexBuffer;
		static GfxBuffer* s_InstanceBuffer;

		static const uint32_t MAX_VERTICES = 16384;
		static const uint32_t MAX_INDICES = 16384;

		static Array<Vertex, MAX_VERTICES> s_Vertices;
		static Array<uint32_t, MAX_INDICES> s_Indices;

		static uint32_t s_VertexCount;
		static uint32_t s_IndexCount;
		static Material* s_CurrentMaterial;
		static uint64_t s_CurrentPassId;
	};
}