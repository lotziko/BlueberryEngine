#include "ThumbnailCache.h"

#include "Blueberry\Graphics\GfxDevice.h"
#include "Blueberry\Graphics\Texture2D.h"
#include "Blueberry\Graphics\Mesh.h"
#include "Blueberry\Core\ObjectDB.h"
#include "Blueberry\Tools\FileHelper.h"
#include "Blueberry\Threading\JobSystem.h"

#include "Editor\Assets\AssetDB.h"
#include "Editor\Assets\ThumbnailRenderer.h"
#include "Editor\Assets\AssetImporter.h"
#include "Editor\Assets\Importers\FolderImporter.h"
#include "Editor\Path.h"

#include <imgui\imgui_internal.h>

namespace Blueberry
{
	Dictionary<ObjectId, ImAtlasIcon> ThumbnailCache::s_Thumbnails = {};
	Dictionary<TypeId, ImAtlasIcon> ThumbnailCache::s_DefaultThumbnails = {};
	HashSet<ObjectId> ThumbnailCache::s_InvalidAssets = {};
	List<ImAtlasIcon> ThumbnailCache::s_EmptyThumbnails = {};
	ImFontAtlas* ThumbnailCache::s_Atlas = nullptr;

	#define THUMBNAIL_SIZE 128
	#define THUMBNAIL_DATA_SIZE THUMBNAIL_SIZE * THUMBNAIL_SIZE * 4
	#define REGISTER_ICON( objectType, path ) s_DefaultThumbnails.insert({ objectType, ImGui::LoadAtlasIcon(s_Atlas, path) });

	void ThumbnailCache::Initialize()
	{
		s_Atlas = IM_NEW(ImFontAtlas)();
		s_Atlas->Flags |= ImFontAtlasFlags_NoMouseCursors | ImFontAtlasFlags_NoBakedLines | ImFontAtlasFlags_NoBakedRoundCorners;
		s_Atlas->TexMinWidth = 2048;
		s_Atlas->TexMinHeight = 2048;
		s_Atlas->TexPixelsUseColors = true;
		s_Atlas->OwnerContext = ImGui::GetCurrentContext();
		ImGui::RegisterFontAtlas(s_Atlas);

		REGISTER_ICON(Object::Type, "assets/icons/FileIcon.png");
		REGISTER_ICON(Mesh::Type, "assets/icons/FbxIcon.png");
		REGISTER_ICON(FolderImporter::Type, "assets/icons/FolderIcon.png");
	}

	ImAtlasIcon ThumbnailCache::GetThumbnail(Object* asset)
	{
		if (asset == nullptr || !ObjectDB::HasGuid(asset))
		{
			return GetDefaultThumbnail(asset);
		}

		// Return existing
		auto thumbnailIt = s_Thumbnails.find(asset->GetObjectId());
		if (thumbnailIt != s_Thumbnails.end())
		{
			return thumbnailIt->second;
		}

		// Load and return existing
		ImAtlasIcon thumbnail;
		if (Load(asset, thumbnail))
		{
			s_Thumbnails.insert_or_assign(asset->GetObjectId(), thumbnail);
			return thumbnail;
		}

		// Draw and create new
		if (DrawAndSave(asset, thumbnail))
		{
			s_Thumbnails.insert_or_assign(asset->GetObjectId(), thumbnail);
			return thumbnail;
		}
		return GetDefaultThumbnail(asset);
	}

	void ThumbnailCache::Release(Object* asset)
	{
		ObjectId id = asset->GetObjectId();
		s_InvalidAssets.insert(id);
		auto it = s_Thumbnails.find(id);
		if (it != s_Thumbnails.end())
		{
			s_EmptyThumbnails.push_back(it->second);
			s_Thumbnails.erase(it);
		}
	}

	bool ThumbnailCache::Load(Object* asset, ImAtlasIcon& thumbnail)
	{
		if (s_InvalidAssets.count(asset->GetObjectId()) > 0)
		{
			return false;
		}

		std::filesystem::path thumbnailPath = Path::GetThumbnailCachePath();
		auto pair = ObjectDB::GetGuidAndFileIdFromObject(asset);
		thumbnailPath.append(pair.first.ToString().append(std::to_string(pair.second)));
		if (!std::filesystem::exists(thumbnailPath))
		{
			return false;
		}
		
		ObjectId id = asset->GetObjectId();
		JobSystem::Execute([thumbnailPath, id]()
		{
			List<uint8_t> data = FileHelper::LoadBinary(StringHelper::ToString(thumbnailPath));
			JobSystem::PostMain([data, id]()
			{
				ImAtlasIcon thumbnail;
				if (s_EmptyThumbnails.empty())
				{
					thumbnail = ImGui::LoadAtlasIconFromMemory(s_Atlas, data.data(), THUMBNAIL_SIZE, THUMBNAIL_SIZE);
				}
				else
				{
					thumbnail = s_EmptyThumbnails.back();
					ImGui::UpdateAtlasIcon(thumbnail, data.data());
					s_EmptyThumbnails.pop_back();
				}
				s_Thumbnails.insert_or_assign(id, thumbnail);
			});
		});
		thumbnail = GetDefaultThumbnail(asset);
		return true;
	}

	void ThumbnailCache::Save(Object* asset, uint8_t* data)
	{
		s_InvalidAssets.erase(asset->GetObjectId());
		std::filesystem::path thumbnailPath = Path::GetThumbnailCachePath();
		auto pair = ObjectDB::GetGuidAndFileIdFromObject(asset);
		if (!std::filesystem::exists(thumbnailPath))
		{
			std::filesystem::create_directories(thumbnailPath);
		}
		thumbnailPath.append(pair.first.ToString().append(std::to_string(pair.second)));
		FileHelper::Save(data, THUMBNAIL_DATA_SIZE, StringHelper::ToString(thumbnailPath));
	}

	bool ThumbnailCache::DrawAndSave(Object* asset, ImAtlasIcon& thumbnail)
	{
		if (ThumbnailRenderer::CanDraw(asset->GetType()))
		{
			Guid guid = ObjectDB::GetGuidFromObject(asset);
			AssetImporter* importer = AssetDB::GetImporter(guid);
			if (importer != nullptr)
			{
				importer->ImportDataIfNeeded();

				if (importer->IsImported())
				{
					List<uint8_t> data(THUMBNAIL_DATA_SIZE);
					if (ThumbnailRenderer::Draw(data.data(), THUMBNAIL_SIZE, asset))
					{
						if (s_EmptyThumbnails.empty())
						{
							thumbnail = ImGui::LoadAtlasIconFromMemory(s_Atlas, data.data(), THUMBNAIL_SIZE, THUMBNAIL_SIZE);
						}
						else
						{
							thumbnail = s_EmptyThumbnails.back();
							ImGui::UpdateAtlasIcon(thumbnail, data.data());
							s_EmptyThumbnails.pop_back();
						}
						Save(asset, data.data());
						return true;
					}
				}
			}
		}
		return false;
	}

	ImAtlasIcon ThumbnailCache::GetDefaultThumbnail(Object* asset)
	{
		if (asset == nullptr)
		{
			return s_DefaultThumbnails[Object::Type];
		}
		auto iconIt = s_DefaultThumbnails.find(asset->GetType());
		if (iconIt != s_DefaultThumbnails.end())
		{
			return iconIt->second;
		}
		else
		{
			return s_DefaultThumbnails[Object::Type];
		}
	}
}
