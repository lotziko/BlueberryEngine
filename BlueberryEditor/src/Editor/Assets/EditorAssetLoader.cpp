#include "EditorAssetLoader.h"

#include <filesystem>

#include "Blueberry\Graphics\Texture2D.h"
#include "Blueberry\Graphics\Shader.h"
#include "Blueberry\Graphics\ComputeShader.h"
#include "Blueberry\Graphics\RayTracingShader.h"
#include "Blueberry\Graphics\Font.h"
#include "Blueberry\Tools\FileHelper.h"

#include "Editor\Assets\AssetDB.h"
#include "Editor\Assets\AssetImporter.h"
#include "Editor\Assets\Importers\TextureImporter.h"
#include "Editor\Assets\Importers\ShaderImporter.h"
#include "Editor\Assets\Importers\ComputeShaderImporter.h"
#include "Editor\Assets\Importers\RayTracingShaderImporter.h"
#include "Editor\Assets\Processors\HLSLShaderProcessor.h"
#include "Editor\Assets\Processors\HLSLComputeShaderProcessor.h"
#include "Editor\Assets\Processors\HLSLRayTracingShaderProcessor.h"
#include "Editor\Misc\TextureHelper.h"
#include "Editor\Misc\PathHelper.h"
#include "Editor\Misc\PlatformHelper.h"

#include <directxtex\DirectXTex.h>

namespace Blueberry
{
	Object* EditorAssetLoader::LoadImpl(const Guid& guid, FileId fileId)
	{
		AssetImporter* importer = AssetDB::GetImporter(guid);
		if (importer != nullptr)
		{
			importer->ImportDataIfNeeded();
			return ObjectDB::GetObjectFromGuid(guid, fileId);
		}
		return nullptr;
	}

	Object* EditorAssetLoader::LoadImpl(const String& path, void* args)
	{
		auto it = m_LoadedAssets.find(path);
		if (it != m_LoadedAssets.end())
		{
			return it->second;
		}

		std::filesystem::path assetPath = path;
		std::filesystem::path extension = assetPath.extension();
		String name = StringHelper::ToString(assetPath.filename());
		Guid guid = Guid(TO_HASH(name), 0);
		
		if (extension == ".png")
		{
			String texturePath = TextureImporter::GetTexturePath(guid);
			Texture2D* texture = nullptr;

			bool needImport = true;
			if (AssetDB::HasAssetWithGuidInData(guid) && std::filesystem::exists(texturePath.data()) && PathHelper::GetLastWriteTime(path) < PathHelper::GetLastWriteTime(texturePath))
			{
				auto objects = AssetDB::LoadAssetObjects(guid, ObjectDB::GetObjectsFromGuid(guid));
				if (objects.size() == 1 && objects[0].first->IsClassType(Texture2D::Type))
				{
					texture = static_cast<Texture2D*>(objects[0].first);
					needImport = false;
				}
			}

			if (needImport)
			{
				auto parameters = std::make_pair(true, WrapMode::Repeat);
				if (args != nullptr)
				{
					parameters = *static_cast<std::pair<bool, WrapMode>*>(args);
				}
				DirectX::ScratchImage image = {};
				TextureHelper::Load(image, path, ".png", parameters.first);
				auto& metadata = image.GetMetadata();
				texture = Texture2D::Create(static_cast<uint32_t>(metadata.width), static_cast<uint32_t>(metadata.height), static_cast<uint32_t>(metadata.mipLevels), static_cast<TextureFormat>(metadata.format), parameters.second);
				ObjectDB::AllocateIdToGuid(texture, guid, 1);
				texture->SetData(static_cast<uint8_t*>(image.GetPixels()), image.GetPixelsSize());
				texture->Apply();

				AssetDB::SaveAssetObjectsToCache(List<Object*> { texture });
				FileHelper::Save(image.GetPixels(), image.GetPixelsSize(), texturePath);
			}

			if (texture != nullptr)
			{
				texture->SetName(StringHelper::ToString(assetPath.stem()));
				m_LoadedAssets.insert_or_assign(path, texture);
			}
			return texture;
		}
		else if (extension == ".shader")
		{
			String folderPath = ShaderImporter::GetShaderFolder(guid);
			auto folderWriteTime = PathHelper::GetDirectoryLastWriteTime(folderPath);
			Shader* shader = nullptr;
			HLSLShaderProcessor processor = {};

			bool needImport = true;
			if (AssetDB::HasAssetWithGuidInData(guid) && PathHelper::GetLastWriteTime(path) < folderWriteTime && ShaderImporter::GetDependenciesLastWriteTime(guid) < folderWriteTime && processor.Load(folderPath))
			{
				auto objects = AssetDB::LoadAssetObjects(guid, ObjectDB::GetObjectsFromGuid(guid));
				if (objects.size() == 1 && objects[0].first->IsClassType(Shader::Type))
				{
					shader = static_cast<Shader*>(objects[0].first);
					needImport = false;
				}
			}

			if (needImport)
			{
				PlatformHelper::ShowProgressBar("Compiling shaders", path);
				processor = {};
				if (processor.Compile(path))
				{
					processor.Save(folderPath);
					shader = Shader::Create(processor.GetVariantsData(), processor.GetShaderData());
					ObjectDB::AllocateIdToGuid(shader, guid, 1);
					AssetDB::SaveAssetObjectsToCache(List<Object*> { shader });
				}
				PlatformHelper::HideProgressBar();
			}

			if (shader != nullptr)
			{
				shader->SetName(StringHelper::ToString(assetPath.stem()));
				m_LoadedAssets.insert_or_assign(path, shader);
			}
			return shader;
		}
		else if (extension == ".compute")
		{
			String folderPath = ComputeShaderImporter::GetShaderFolder(guid);
			auto folderWriteTime = PathHelper::GetDirectoryLastWriteTime(folderPath);
			ComputeShader* shader = nullptr;
			HLSLComputeShaderProcessor processor = {};

			bool needImport = true;
			if (AssetDB::HasAssetWithGuidInData(guid) && PathHelper::GetLastWriteTime(path) < folderWriteTime && ShaderImporter::GetDependenciesLastWriteTime(guid) < folderWriteTime && processor.Load(folderPath))
			{
				auto objects = AssetDB::LoadAssetObjects(guid, ObjectDB::GetObjectsFromGuid(guid));
				if (objects.size() == 1 && objects[0].first->IsClassType(ComputeShader::Type))
				{
					shader = static_cast<ComputeShader*>(objects[0].first);
					needImport = false;
				}
			}
			
			if (needImport)
			{
				PlatformHelper::ShowProgressBar("Compiling shaders", path);
				processor = {};
				if (processor.Compile(path))
				{
					processor.Save(folderPath);
					shader = ComputeShader::Create(processor.GetShaders(), processor.GetComputeShaderData());
					ObjectDB::AllocateIdToGuid(shader, guid, 1);
					AssetDB::SaveAssetObjectsToCache(List<Object*> { shader });
				}
				PlatformHelper::HideProgressBar();
			}

			if (shader != nullptr)
			{
				shader->SetName(StringHelper::ToString(assetPath.stem()));
				m_LoadedAssets.insert_or_assign(path, shader);
			}
			return shader;
		}
		else if (extension == ".raytrace")
		{
			String folderPath = RayTracingShaderImporter::GetShaderFolder(guid);
			if (folderPath.size() == 0)
			{
				return nullptr;
			}
			auto folderWriteTime = PathHelper::GetDirectoryLastWriteTime(folderPath);
			RayTracingShader* shader = nullptr;
			HLSLRayTracingShaderProcessor processor = {};

			bool needImport = true;
			if (AssetDB::HasAssetWithGuidInData(guid) && PathHelper::GetLastWriteTime(path) < folderWriteTime && ShaderImporter::GetDependenciesLastWriteTime(guid) < folderWriteTime && processor.Load(folderPath))
			{
				auto objects = AssetDB::LoadAssetObjects(guid, ObjectDB::GetObjectsFromGuid(guid));
				if (objects.size() == 1 && objects[0].first->IsClassType(RayTracingShader::Type))
				{
					shader = static_cast<RayTracingShader*>(objects[0].first);
					needImport = false;
				}
			}

			if (needImport)
			{
				PlatformHelper::ShowProgressBar("Compiling shaders", path);
				processor = {};
				if (processor.Compile(path))
				{
					processor.Save(folderPath);
					shader = RayTracingShader::Create(processor.GetShader(), processor.GetRayTracingShaderData());
					ObjectDB::AllocateIdToGuid(shader, guid, 1);
					AssetDB::SaveAssetObjectsToCache(List<Object*> { shader });
				}
				PlatformHelper::HideProgressBar();
			}

			if (shader != nullptr)
			{
				shader->SetName(StringHelper::ToString(assetPath.stem()));
				m_LoadedAssets.insert_or_assign(path, shader);
			}
			return shader;
		}
		else if (extension == ".ttf")
		{
			Font* font = nullptr;
			
			bool needImport = true;
			if (AssetDB::HasAssetWithGuidInData(guid))
			{
				auto objects = AssetDB::LoadAssetObjects(guid, ObjectDB::GetObjectsFromGuid(guid));
				if (objects.size() == 1 && objects[0].first->IsClassType(Font::Type))
				{
					font = static_cast<Font*>(objects[0].first);
					needImport = false;
				}
			}

			if (needImport)
			{
				List<uint8_t> data = FileHelper::LoadBinary(path);
				font = Object::Create<Font>();
				ObjectDB::AllocateIdToGuid(font, guid, 1);
				font->SetData(data);
				AssetDB::SaveAssetObjectsToCache(List<Object*> { font });
			}

			if (font != nullptr)
			{
				font->SetName(StringHelper::ToString(assetPath.stem()));
				m_LoadedAssets.insert_or_assign(path, font);
			}
			return font;
		}
		return nullptr;
	}
}