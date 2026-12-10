#include "Blueberry\Graphics\CullableInterface.h"

#include "Blueberry\Core\Time.h"
#include "Blueberry\Core\ObjectDB.h"

namespace Blueberry
{
	Dictionary<ObjectId, CullableInterface*> m_DirtyCullables;
	size_t m_CullingFrame = 0;

	void CullableInterface::Mark(ObjectId id, CullableInterface* object)
	{
		m_DirtyCullables.insert_or_assign(id, object);
	}

	bool CullableInterface::Flush()
	{
		size_t frameCount = Time::GetFrameCount();
		if (frameCount != m_CullingFrame)
		{
			if (m_DirtyCullables.size() > 0)
			{
				for (auto& pair : m_DirtyCullables)
				{
					if (ObjectDB::IsValid(pair.first))
					{
						pair.second->OnPreCull();
					}
				}
				m_DirtyCullables.clear();
			}
			m_CullingFrame = frameCount;
			return true;
		}
		return false;
	}
}