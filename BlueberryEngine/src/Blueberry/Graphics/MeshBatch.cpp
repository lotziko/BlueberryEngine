#include "Blueberry\Graphics\MeshBatch.h"

#include "Blueberry\Graphics\GfxDevice.h"
#include "Blueberry\Graphics\GfxBuffer.h"
#include "Blueberry\Graphics\Mesh.h"
#include "Blueberry\Graphics\Material.h"
#include "Blueberry\Graphics\Buffers\PerDrawDataConstantBuffer.h"

namespace Blueberry
{
	GfxBuffer* MeshBatch::s_VertexBuffer = nullptr;
	GfxBuffer* MeshBatch::s_IndexBuffer = nullptr;
	GfxBuffer* MeshBatch::s_InstanceBuffer = nullptr;

	Array<MeshBatch::Vertex, MeshBatch::MAX_VERTICES> MeshBatch::s_Vertices = {};
	Array<uint32_t, MeshBatch::MAX_INDICES> MeshBatch::s_Indices = {};

	uint32_t MeshBatch::s_VertexCount = 0;
	uint32_t MeshBatch::s_IndexCount = 0;
	Material* MeshBatch::s_CurrentMaterial = nullptr;
	uint64_t MeshBatch::s_CurrentPassId = 0;

	static VertexLayout s_VertexLayout;

	bool MeshBatch::Initialize()
	{
		s_VertexLayout = VertexLayout{}
			.Append(VertexAttribute::Position, 12)
			.Append(VertexAttribute::Normal, 12)
			.Append(VertexAttribute::Tangent, 16)
			.Append(VertexAttribute::Color, 16)
			.Append(VertexAttribute::Texcoord0, 8)
			.Apply();

		BufferProperties vertexBufferProperties = {};
		vertexBufferProperties.elementCount = MAX_VERTICES;
		vertexBufferProperties.elementSize = s_VertexLayout.GetSize();
		vertexBufferProperties.usageFlags = BufferUsageFlags::VertexBuffer | BufferUsageFlags::CPUWritable;

		if (!GfxDevice::CreateBuffer(vertexBufferProperties, s_VertexBuffer))
		{
			return false;
		}

		BufferProperties indexBufferProperties = {};
		indexBufferProperties.elementCount = MAX_INDICES;
		indexBufferProperties.elementSize = sizeof(uint32_t);
		indexBufferProperties.usageFlags = BufferUsageFlags::IndexBuffer | BufferUsageFlags::CPUWritable;

		if (!GfxDevice::CreateBuffer(indexBufferProperties, s_IndexBuffer))
		{
			return false;
		}

		uint32_t index = 0;
		BufferProperties instanceBufferProperties = {};
		instanceBufferProperties.elementCount = 1;
		instanceBufferProperties.elementSize = sizeof(uint32_t);
		instanceBufferProperties.data = &index;
		instanceBufferProperties.dataSize = sizeof(uint32_t);
		instanceBufferProperties.usageFlags = BufferUsageFlags::VertexBuffer;

		if (!GfxDevice::CreateBuffer(indexBufferProperties, s_InstanceBuffer))
		{
			return false;
		}
		return true;
	}

	void MeshBatch::Shutdown()
	{
		delete s_VertexBuffer;
		delete s_IndexBuffer;
	}

	void MeshBatch::Draw(const Matrix& transform, const Matrix& normalTransform, const Color& color, Mesh* mesh, Material* material, uint64_t passId)
	{
		uint32_t vertexCount = mesh->GetVertexCount();
		if (s_VertexCount + vertexCount >= MAX_VERTICES)
		{
			Flush();
		}
		uint32_t indexCount = mesh->GetIndexCount();
		if (s_IndexCount + indexCount >= MAX_INDICES)
		{
			Flush();
		}
		if (material != s_CurrentMaterial && s_CurrentMaterial)
		{
			Flush();
		}
		if (passId != s_CurrentPassId && s_CurrentPassId)
		{
			Flush();
		}
		Vector3* vertices = mesh->GetVertices();
		Vector3* normals = mesh->GetNormals();
		Vector4* tangents = mesh->GetTangents();
		Vector2* uvs = reinterpret_cast<Vector2*>(mesh->GetUVs(0));
		uint32_t* indices = mesh->GetIndices();

		for (uint32_t i = 0; i < indexCount; ++i)
		{
			s_Indices[s_IndexCount++] = s_VertexCount + indices[i];
		}
		for (uint32_t i = 0; i < vertexCount; ++i)
		{
			Vector3 position = Vector3::Transform(vertices[i], transform);
			Vector3 normal = Vector3::TransformNormal(normals[i], normalTransform);
			Vector4 tangent4 = tangents[i];
			Vector3 tangent3 = Vector3::Transform(Vector3(tangent4), transform);
			Vector2 uv = uvs[i];
			s_Vertices[s_VertexCount++] = { position, normal, Vector4(tangent3.x, tangent3.y, tangent3.z, tangent4.w), color, uv };
		}
		s_CurrentMaterial = material;
		s_CurrentPassId = passId;
	}

	void MeshBatch::DrawBillboard(const Matrix& transform, const Matrix& normalTransform, const Color& color, Material* material, uint64_t passId)
	{
		static Vector3 vertices[] = { { -0.125f, -0.125f, 0.0f }, { -0.125f, 0.125f, 0.0f }, { 0.125f, 0.125f, 0.0f }, { 0.125f, -0.125f, 0.0f } };
		static Vector3 normals[] = { { 0.0f, 0.0f, -1.0f }, { 0.0f, 0.0f, -1.0f }, { 0.0f, 0.0f, -1.0f }, { 0.0f, 0.0f, -1.0f } };
		static Vector4 tangents[] = { { 1.0f, 0.0f, 0.0f, 1.0f }, { 1.0f, 0.0f, 0.0f, 1.0f }, { 1.0f, 0.0f, 0.0f, 1.0f }, { 1.0f, 0.0f, 0.0f, 1.0f } };
		static Vector2 uvs[] = { { 0.0f, 1.0f }, { 0.0f, 0.0f }, { 1.0f, 0.0f }, { 1.0f, 1.0f } };
		static uint32_t indices[] = { 0, 1, 2, 2, 3, 0 };

		if (s_VertexCount + 4 >= MAX_VERTICES)
		{
			Flush();
		}
		if (s_IndexCount + 4 >= MAX_INDICES)
		{
			Flush();
		}
		if (material != s_CurrentMaterial && s_CurrentMaterial)
		{
			Flush();
		}
		if (passId != s_CurrentPassId && s_CurrentPassId)
		{
			Flush();
		}

		for (uint32_t i = 0; i < 6; ++i)
		{
			s_Indices[s_IndexCount++] = s_VertexCount + indices[i];
		}
		for (uint32_t i = 0; i < 4; ++i)
		{
			Vector3 position = Vector3::Transform(vertices[i], transform);
			Vector3 normal = Vector3::TransformNormal(normals[i], normalTransform);
			Vector4 tangent4 = tangents[i];
			Vector3 tangent3 = Vector3::Transform(Vector3(tangent4), transform);
			Vector2 uv = uvs[i];
			s_Vertices[s_VertexCount++] = { position, normal, Vector4(tangent3.x, tangent3.y, tangent3.z, tangent4.w), color, uv };
		}
		s_CurrentMaterial = material;
		s_CurrentPassId = passId;
	}

	void MeshBatch::Flush()
	{
		if (s_VertexCount == 0)
		{
			return;
		}
		s_VertexBuffer->SetData(s_Vertices.data(), s_VertexCount * sizeof(Vertex));
		s_IndexBuffer->SetData(s_Indices.data(), s_IndexCount * sizeof(uint32_t));

		PerDrawData perDrawData = {};
		perDrawData.modelMatrix = Matrix::Identity;
		perDrawData.normalMatrix = Matrix::Identity;
		perDrawData.lightmapChartOffset = Vector4(0, 0, 1, 1);

		PerDrawDataConstantBuffer::BindDataInstanced(&perDrawData, 1);
		GfxDevice::Draw(GfxDrawingOperation(s_VertexBuffer, s_IndexBuffer, s_CurrentMaterial, &s_VertexLayout, s_IndexCount, 0, s_VertexCount, Topology::TriangleList, s_CurrentPassId, s_InstanceBuffer));

		s_VertexCount = 0;
		s_IndexCount = 0;
		s_CurrentMaterial = nullptr;
	}
}