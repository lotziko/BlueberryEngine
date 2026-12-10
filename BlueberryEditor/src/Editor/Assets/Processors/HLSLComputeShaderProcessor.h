#pragma once

#include "Blueberry\Graphics\ComputeShader.h"
#include "Concrete\Windows\ComPtr.h"
#include "Concrete\DX11\DX11.h"

namespace Blueberry
{
	class HLSLComputeShaderProcessor
	{
	public:
		HLSLComputeShaderProcessor() = default;
		~HLSLComputeShaderProcessor() = default;

		bool Compile(const String& path);
		void Save(const String& folderPath);
		bool Load(const String& folderPath);

		const ComputeShaderData& GetComputeShaderData();
		const List<ByteData>& GetShaders();

	private:
		ComputeShaderData m_ComputeShaderData;
		List<ByteData> m_Shaders;
		HashSet<String> m_Dependencies;
	};
}