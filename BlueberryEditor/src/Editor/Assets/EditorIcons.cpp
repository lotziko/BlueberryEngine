#include "EditorIcons.h"

#define REGISTER_ICON( name, path ) name = ImGui::LoadAtlasIcon(ImGui::GetIO().Fonts, path);

namespace Blueberry
{
	static ImAtlasIcon s_ScenePositionIconSmall;
	static ImAtlasIcon s_SceneRotationIconSmall;
	static ImAtlasIcon s_SceneScaleIconSmall;
	static ImAtlasIcon s_FolderIconSmall;
	static ImAtlasIcon s_FolderIconSmallOpened;
	static ImAtlasIcon s_TransformIconSmall0;
	static ImAtlasIcon s_TransformIconSmall1;

	void EditorIcons::Initialize()
	{
		REGISTER_ICON(s_ScenePositionIconSmall, "assets/icons/ScenePositionIconSmall.png");
		REGISTER_ICON(s_SceneRotationIconSmall, "assets/icons/SceneRotationIconSmall.png");
		REGISTER_ICON(s_SceneScaleIconSmall, "assets/icons/SceneScaleIconSmall.png");
		REGISTER_ICON(s_FolderIconSmall, "assets/icons/FolderIconSmall.png");
		REGISTER_ICON(s_FolderIconSmallOpened, "assets/icons/FolderIconSmallOpened.png");
		REGISTER_ICON(s_TransformIconSmall0, "assets/icons/TransformIconSmall0.png");
		REGISTER_ICON(s_TransformIconSmall1, "assets/icons/TransformIconSmall1.png");
	}

	ImAtlasIcon EditorIcons::GetScenePositionIconSmall()
	{
		return s_ScenePositionIconSmall;
	}

	ImAtlasIcon EditorIcons::GetSceneRotationIconSmall()
	{
		return s_SceneRotationIconSmall;
	}

	ImAtlasIcon EditorIcons::GetSceneScaleIconSmall()
	{
		return s_SceneScaleIconSmall;
	}

	ImAtlasIcon EditorIcons::GetFolderIconSmall()
	{
		return s_FolderIconSmall;
	}

	ImAtlasIcon EditorIcons::GetFolderIconSmallOpened()
	{
		return s_FolderIconSmallOpened;
	}

	ImAtlasIcon EditorIcons::GetTransformIconSmall0()
	{
		return s_TransformIconSmall0;
	}

	ImAtlasIcon EditorIcons::GetTransformIconSmall1()
	{
		return s_TransformIconSmall1;
	}
}