#pragma once

#include "Blueberry\Core\Base.h"
#include "Blueberry\Core\Object.h"

#include "Editor\Misc\ImGuiHelper.h"

namespace Blueberry
{
	class GfxTexture;
	class Texture2D;
	class AssetImporter;

	class ThumbnailCache
	{
	public:
		static void Initialize();
		static ImAtlasIcon GetThumbnail(Object* asset);
		static void Release(Object* asset);

	private:
		static bool Load(Object* asset, ImAtlasIcon& thumbnail);
		static void Save(Object* asset, uint8_t* data);
		static bool DrawAndSave(Object* asset, ImAtlasIcon& thumbnail);
		static ImAtlasIcon GetDefaultThumbnail(Object* asset);

	private:
		typedef int ImFontAtlasRectId;

		static Dictionary<ObjectId, ImAtlasIcon> s_Thumbnails;
		static Dictionary<TypeId, ImAtlasIcon> s_DefaultThumbnails;
		static HashSet<ObjectId> s_InvalidAssets;
		static List<ImAtlasIcon> s_EmptyThumbnails;
		static ImFontAtlas* s_Atlas;
	};
}