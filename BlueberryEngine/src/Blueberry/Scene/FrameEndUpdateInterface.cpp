#include "Blueberry\Scene\FrameEndUpdateInterface.h"

#include "Blueberry\Core\ObjectDB.h"

namespace Blueberry
{
	Dictionary<ObjectId, FrameEndUpdateInterface*> m_DirtyFrameEndUpdates;

	void FrameEndUpdateInterface::Mark(ObjectId id, FrameEndUpdateInterface* object)
	{
		m_DirtyFrameEndUpdates.insert_or_assign(id, object);
	}

	void FrameEndUpdateInterface::Flush()
	{
		if (!m_DirtyFrameEndUpdates.empty())
		{
			for (auto& pair : m_DirtyFrameEndUpdates)
			{
				if (ObjectDB::IsValid(pair.first))
				{
					pair.second->OnFrameEndUpdate();
				}
			}
			m_DirtyFrameEndUpdates.clear();
		}
	}
}