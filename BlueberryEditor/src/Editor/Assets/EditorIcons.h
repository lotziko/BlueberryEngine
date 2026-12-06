#pragma once

#include "Editor\Misc\ImGuiHelper.h"

namespace Blueberry
{
	class EditorIcons
	{
	public:
		static void Initialize();

		static ImAtlasIcon GetScenePositionIconSmall();
		static ImAtlasIcon GetSceneRotationIconSmall();
		static ImAtlasIcon GetSceneScaleIconSmall();
		static ImAtlasIcon GetFolderIconSmall();
		static ImAtlasIcon GetFolderIconSmallOpened();
		static ImAtlasIcon GetTransformIconSmall0();
		static ImAtlasIcon GetTransformIconSmall1();
	};
}