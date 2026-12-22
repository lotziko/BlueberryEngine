#pragma once

#include "Blueberry\Core\Base.h"

namespace Blueberry
{
#pragma pack(push, 1)
	struct GfxAccelerationStructureKey
	{
		ObjectId meshId;
		uint32_t opaqueMask;

		bool operator==(const GfxAccelerationStructureKey& other) const;
		bool operator!=(const GfxAccelerationStructureKey& other) const;
	};
#pragma pack(pop)
}

template <>
struct std::hash<Blueberry::GfxAccelerationStructureKey>
{
	size_t operator()(const Blueberry::GfxAccelerationStructureKey& key) const
	{
		return std::hash<Blueberry::ObjectId>()(key.meshId) ^ (std::hash<uint32_t>()(key.opaqueMask) << 1);
	}
};

namespace Blueberry
{
	class Mesh;
	class Material;

	class GfxBottomLevelAccelerationStructure
	{
	public:
		BB_OVERRIDE_NEW_DELETE

		virtual ~GfxBottomLevelAccelerationStructure() = default;

		static GfxBottomLevelAccelerationStructure* Get(Mesh* mesh, uint32_t opaqueMask);

	private:
		static GfxBottomLevelAccelerationStructure* CreateAccelerationStructure(Mesh* mesh, uint32_t opaqueMask);

	private:
		static Dictionary<GfxAccelerationStructureKey, std::pair<uint32_t, GfxBottomLevelAccelerationStructure*>> s_AccelerationStructures;
	};
}