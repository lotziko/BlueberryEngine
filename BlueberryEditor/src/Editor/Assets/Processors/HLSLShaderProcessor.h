#pragma once

#include "Blueberry\Graphics\Shader.h"
#include "Concrete\Windows\ComPtr.h"

#include <dxcapi.h>

namespace Blueberry
{
	class HLSLShaderProcessor
	{
	public:
		HLSLShaderProcessor() = default;
		~HLSLShaderProcessor() = default;

		bool Compile(const String& path);
		void Save(const String& folderPath);
		bool Load(const String& folderPath);

		static bool LoadDependencies(const String& folderPath, List<String>& dependencies);

		const ShaderData& GetShaderData();
		const VariantsData& GetVariantsData();

	private:
		ShaderData m_ShaderData;
		VariantsData m_VariantsData;
		HashSet<String> m_Dependencies;
	};
}