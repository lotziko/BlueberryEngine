#include "Blueberry\Graphics\Buffers\PerDrawDataConstantBuffer.h"

#include "Blueberry\Graphics\GfxDevice.h"
#include "Blueberry\Graphics\GfxBuffer.h"

namespace Blueberry
{
	GfxBuffer* PerDrawDataConstantBuffer::s_StructuredBuffer = nullptr;
	GfxBuffer* PerDrawDataConstantBuffer::s_ConstantBuffer = nullptr;
	GfxBuffer* PerDrawDataConstantBuffer::s_ConstantBufferInstanced = nullptr;

	void PerDrawDataConstantBuffer::BindData(const Matrix& localToWorldMatrix)
	{
		static size_t perDrawDataId = TO_HASH("PerDrawData");

		if (s_ConstantBuffer == nullptr)
		{
			BufferProperties constantBufferProperties = {};
			constantBufferProperties.elementCount = 1;
			constantBufferProperties.elementSize = sizeof(PerDrawData) * 1;
			constantBufferProperties.usageFlags = BufferUsageFlags::ConstantBuffer;

			GfxDevice::CreateBuffer(constantBufferProperties, s_ConstantBuffer);
		}

		const Matrix& modelMatrix = GfxDevice::GetGPUMatrix(localToWorldMatrix);

		PerDrawData constants =
		{
			modelMatrix
		};

		s_ConstantBuffer->SetData(&constants, sizeof(constants));
		GfxDevice::SetGlobalBuffer(perDrawDataId, s_ConstantBuffer);
	}

	void PerDrawDataConstantBuffer::BindDataInstanced(PerDrawData* data, size_t count)
	{
		static size_t perDrawDataId = TO_HASH("_PerDrawData");

		if (s_StructuredBuffer == nullptr)
		{
			BufferProperties structuredBufferProperties = {};
			structuredBufferProperties.elementCount = 1024;
			structuredBufferProperties.elementSize = sizeof(PerDrawData);
			structuredBufferProperties.usageFlags = BufferUsageFlags::StructuredBuffer | BufferUsageFlags::ShaderResource | BufferUsageFlags::CPUWritable;

			GfxDevice::CreateBuffer(structuredBufferProperties, s_StructuredBuffer);
		}

		s_StructuredBuffer->SetData(data, std::min(1024ull, count) * sizeof(PerDrawData));
		GfxDevice::SetGlobalBuffer(perDrawDataId, s_StructuredBuffer);
	}
}