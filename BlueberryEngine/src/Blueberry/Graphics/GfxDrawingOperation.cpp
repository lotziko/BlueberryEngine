#include "Blueberry\Graphics\GfxDrawingOperation.h"

#include "Blueberry\Graphics\Material.h"
#include "Blueberry\Graphics\Shader.h"
#include "Blueberry\Graphics\Texture.h"
#include "Blueberry\Graphics\Mesh.h"
#include "Blueberry\Graphics\DefaultMaterials.h"

namespace Blueberry
{
	GfxDrawingOperation::GfxDrawingOperation(GfxBuffer* vertexBuffer, GfxBuffer* indexBuffer, Material* material, VertexLayout* layout, uint32_t indexCount, uint32_t indexOffset, uint32_t vertexCount, Topology topology, uint64_t passId, GfxBuffer* instanceBuffer, uint32_t instanceOffset, uint32_t instanceCount, bool isCounterClockwise, bool isSolid)
	{
		// TODO move into pipeline state
		if (vertexBuffer == nullptr || topology == Topology::Unknown)
		{
			isValid = false;
			return;
		}

		if (!material->m_Shader.IsValid() || !material->m_Shader->IsDefaultState())
		{
			isValid = false;
			return;
		}

		this->vertexBuffer = vertexBuffer;
		this->indexBuffer = indexBuffer;
		this->indexCount = indexCount;
		this->indexOffset = indexOffset;
		this->vertexCount = vertexCount;
		this->topology = topology;
		this->instanceBuffer = instanceBuffer;
		this->instanceOffset = instanceOffset;
		this->instanceCount = instanceCount;
		this->layout = layout;
		this->material = material;
		this->passId = passId;
		this->isCounterClockwise = isCounterClockwise;
		this->isSolid = isSolid;
	}

	GfxDrawingOperation::GfxDrawingOperation(Mesh* mesh, Material* material, uint32_t indexCount, uint32_t indexOffset, uint32_t vertexCount, uint64_t passId, GfxBuffer* instanceBuffer, uint32_t instanceOffset, uint32_t instanceCount, bool isCounterClockwise, bool isSolid) : GfxDrawingOperation(mesh->m_VertexBuffer, mesh->m_IndexBuffer, material, &mesh->m_Layout, indexCount, indexOffset, vertexCount, mesh->m_Topology, passId, instanceBuffer, instanceOffset, instanceCount, isCounterClockwise, isSolid)
	{
	}

	GfxDrawingOperation::GfxDrawingOperation(Mesh* mesh, GfxBuffer* vertexBufferOverride, VertexLayout* vertexLayoutOverride, Material* material, uint32_t indexCount, uint32_t indexOffset, uint32_t vertexCount, uint64_t passId, GfxBuffer* instanceBuffer, uint32_t instanceOffset, uint32_t instanceCount, bool isCounterClockwise, bool isSolid) : GfxDrawingOperation(vertexBufferOverride == nullptr ? mesh->m_VertexBuffer : vertexBufferOverride, mesh->m_IndexBuffer, material, vertexLayoutOverride == nullptr ? &mesh->m_Layout : vertexLayoutOverride, indexCount, indexOffset, vertexCount, mesh->m_Topology, passId, instanceBuffer, instanceOffset, instanceCount, isCounterClockwise, isSolid)
	{
	}

	GfxDrawingOperation::GfxDrawingOperation(Mesh* mesh, Material* material, uint64_t passId, GfxBuffer* instanceBuffer, uint32_t instanceOffset, uint32_t instanceCount, bool isCounterClockwise, bool isSolid) : GfxDrawingOperation(mesh->m_VertexBuffer, mesh->m_IndexBuffer, material, &mesh->m_Layout, mesh->m_IndexCount, 0, mesh->m_VertexCount, mesh->m_Topology, passId, instanceBuffer, instanceOffset, instanceCount, isCounterClockwise, isSolid)
	{
	}

	GfxDrawingOperation::GfxDrawingOperation(Mesh* mesh, GfxBuffer* vertexBufferOverride, VertexLayout* vertexLayoutOverride, Material* material, uint64_t passId, GfxBuffer* instanceBuffer, uint32_t instanceOffset, uint32_t instanceCount, bool isCounterClockwise, bool isSolid) : GfxDrawingOperation(vertexBufferOverride == nullptr ? mesh->m_VertexBuffer : vertexBufferOverride, mesh->m_IndexBuffer, material, vertexLayoutOverride == nullptr ? &mesh->m_Layout : vertexLayoutOverride, mesh->m_IndexCount, 0, mesh->m_VertexCount, mesh->m_Topology, passId, instanceBuffer, instanceOffset, instanceCount, isCounterClockwise, isSolid)
	{
	}

	Material* GfxDrawingOperation::GetValidMaterial(Material* material)
	{
		if (material == nullptr || !material->IsDefaultState() || !material->m_Shader.IsValid() || !material->m_Shader->IsDefaultState())
		{
			material = DefaultMaterials::GetError();
		}
		return material;
	}

	bool GfxDrawingOperation::IsValid() const
	{
		return isValid;
	}
}
