#pragma once

#include "Blueberry\Core\ObjectDB.h"
#include "Blueberry\Events\Event.h"

#include <imgui\imgui.h>

namespace Blueberry
{
	template<class ObjectType>
	class ObjectPtr;

	class SerializedProperty;
}

using namespace Blueberry;

struct ImAtlasIcon
{
	ImFontAtlas* atlas;
	ImFontAtlasRectId rectId;
};

namespace ImGui
{
	class ClearOverrideEventArgs
	{
	public:
		ClearOverrideEventArgs(SerializedProperty* property) : m_Property(property)
		{
		}

		SerializedProperty* GetProperty();

	private:
		SerializedProperty* m_Property;
	};

	using ClearOverrideEvent = Event<ClearOverrideEventArgs&>;

	class Events
	{
	public:
		static ClearOverrideEvent& GetClearedOverride();

	private:
		static ClearOverrideEvent s_ClearedOverride;
	};

	struct EditorStyle
	{
		float ProjectTopPanelSize;
		float ProjectBottomPanelSize;
		float ProjectCellSize;
		float ProjectSpaceBetweenCells;
		float ProjectCellIconPadding;
		float ProjectExpandIconSize;
		float ProjectFolderIconSize;
		float InspectorIndent;
	};

	struct EditorContext
	{
		EditorStyle Style;
	};

	extern EditorContext* GEditor;

	void CreateEditorContext();
	EditorStyle& GetEditorStyle();

	bool Property(SerializedProperty* property);
	bool Property(SerializedProperty* property, const char* label);
	void BeginChangeCheck();
	void TriggerChange();
	bool EndChangeCheck();
	void SetMixedValue(const bool& mixed);
	
	bool BeginPopup(ImGuiID id, ImGuiWindowFlags flags = 0);

	void BeginPaddedArea(ImVec2 min, ImVec2 max);
	void EndPaddedArea();

	bool DragVector2(const char* label, Vector2* v);
	bool DragVector3(const char* label, Vector3* v);
	bool DragVector4(const char* label, Vector4* v);
	bool DragVectorN(const char* label, ImGuiDataType dataType, int components, void* data);
	bool InputEnum(const char* label, int* v, const List<String>* names);
	bool InputEnum(const char* label, int* v, const List<std::pair<String, int>>* nameValues);
	bool EnumEdit(const char* label, int* v, const List<String>* names);
	bool EnumEdit(const char* label, int* v, const List<std::pair<String, int>>* nameValues);
	bool BoolEdit(const char* label, bool* v);
	bool IntEdit(const char* label, int* v);
	bool UintEdit(const char* label, uint32_t* v);
	bool FloatEdit(const char* label, float* v, float min = 0, float max = 0);
	bool ColorEdit(const char* label, Color* v);
	bool StringEdit(const char* label, String* v);
	bool AABBEdit(const char* label, AABB* v);
	bool ObjectEdit(const char* label, Object** v, const TypeId& type);
	bool ObjectEdit(const char* label, ObjectPtr<Object>* v, const TypeId& type);
	bool ObjectArrayEdit(const char* label, List<ObjectPtr<Object>>* v, const TypeId& type);
	
	bool InputText(const char* label, String* str, ImGuiInputTextFlags flags = 0, ImGuiInputTextCallback callback = nullptr, void* user_data = nullptr);
	bool InputTextMultiline(const char* label, String* str, const ImVec2& size = ImVec2(0, 0), ImGuiInputTextFlags flags = 0, ImGuiInputTextCallback callback = nullptr, void* user_data = nullptr);
	bool InputTextWithHint(const char* label, const char* hint, String* str, ImGuiInputTextFlags flags = 0, ImGuiInputTextCallback callback = nullptr, void* user_data = nullptr);
	bool SearchInputText(const char* hint, String* text);

	void HorizontalSplitter(const char* strId, float* size, float minSize);

	bool CenteredButton(const char* label);

	ImAtlasIcon AllocateAtlasIcon(ImFontAtlas* atlas, int width, int height);
	ImAtlasIcon LoadAtlasIcon(ImFontAtlas* atlas, const String& path);
	ImAtlasIcon LoadAtlasIconFromMemory(ImFontAtlas* atlas, const uint8_t* data, int width, int height);
	void UpdateAtlasIcon(const ImAtlasIcon& icon, const uint8_t* data);

	void AddImageIcon(ImDrawList* drawList, const ImAtlasIcon& icon, const ImVec2& pMin, const ImVec2& pMax, ImU32 col = IM_COL32_WHITE);
	void ImageIcon(const ImAtlasIcon& icon, const ImVec2& imageSize);
	void ImageWithBgIcon(const ImAtlasIcon& icon, const ImVec2& imageSize, const ImVec4& bgColor, const ImVec4& tintColor);
	bool ImageButtonIcon(const char* strId, const ImAtlasIcon& icon, const ImVec2& imageSize, const ImVec4& bgCol = ImVec4(0, 0, 0, 0), const ImVec4& tintCol = ImVec4(1, 1, 1, 1));

	void ApplyEditorDarkTheme();
	void LoadDefaultEditorFonts();
}