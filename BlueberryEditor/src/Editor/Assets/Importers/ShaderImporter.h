#pragma once
#include "Editor\Assets\AssetImporter.h"

namespace Blueberry
{
	class ShaderImporter : public AssetImporter
	{
		OBJECT_DECLARATION(ShaderImporter)

	public:
		ShaderImporter() = default;

		static String GetShaderFolder(const Guid& guid);
		static long long GetDependenciesLastWriteTime(const Guid& guid);

	protected:
		virtual bool IsRequiringReimport() const final;
		virtual void ImportData() final;
	};
}