#include "ShaderImporter.h"

#include "Blueberry\Graphics\Shader.h"
#include "Blueberry\Graphics\GraphicsAPI.h"

#include "Editor\Assets\AssetDB.h"
#include "Editor\Assets\Processors\HLSLShaderProcessor.h"
#include "Editor\Misc\PathHelper.h"

namespace Blueberry
{
	OBJECT_DEFINITION(ShaderImporter, AssetImporter)
	{
		DEFINE_BASE_FIELDS(ShaderImporter, AssetImporter)
	}

	String ShaderImporter::GetShaderFolder(const Guid& guid)
	{
		std::filesystem::path dataPath = Path::GetShaderCachePath();
		dataPath.append(GraphicsAPI::GetAPI() == GraphicsAPI::API::DX11 ? "DX11" : "DX12");
		dataPath.append(guid.ToString());
		if (!std::filesystem::exists(dataPath))
		{
			std::filesystem::create_directories(dataPath);
		}
		return StringHelper::ToString(dataPath);
	}

	long long ShaderImporter::GetDependenciesLastWriteTime(const Guid& guid)
	{
		String folderPath = GetShaderFolder(guid);
		List<String> dependencies;
		if (HLSLShaderProcessor::LoadDependencies(folderPath, dependencies))
		{
			long long result = 0;
			for (auto& dependency : dependencies)
			{
				result = std::max(result, PathHelper::GetLastWriteTime(dependency));
			}
			return result;
		}
		else
		{
			return INT64_MAX;
		}
	}

	bool ShaderImporter::IsRequiringReimport() const
	{
		Guid guid = GetGuid();
		if (AssetDB::HasAssetWithGuidInData(guid) && GetDependenciesLastWriteTime(guid) < PathHelper::GetDirectoryLastWriteTime(GetShaderFolder(guid)))
		{
			return false;
		}
		return true;
	}

	void ShaderImporter::ImportData()
	{
		Guid guid = GetGuid();
		String folderPath = GetShaderFolder(guid);
		String path = GetFilePath();
		HLSLShaderProcessor processor;

		if (processor.Compile(path))
		{
			processor.Save(folderPath);
			Shader* shader = GetOrCreateAssetObject<Shader>(1);
			shader->SetName(GetName());
			shader->Initialize(processor.GetVariantsData(), processor.GetShaderData());
			AssetDB::SaveAssetObjectsToCache(List<Object*> { shader });
		}
		else
		{
			BB_ERROR("Shader \"" << GetName() << "\" failed to compile.");
		}
		SetMainObject(1);
	}
}
