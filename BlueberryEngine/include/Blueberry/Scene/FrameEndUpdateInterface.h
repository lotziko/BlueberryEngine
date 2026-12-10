#pragma once

#include "Blueberry\Core\Base.h"

namespace Blueberry
{
	class BB_API FrameEndUpdateInterface
	{
	public:
		virtual void OnFrameEndUpdate() = 0;

		static void Mark(ObjectId id, FrameEndUpdateInterface* object);
		static void Flush();
	};
}