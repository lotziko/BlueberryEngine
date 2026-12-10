#include "ImGuiHelper.h"

#include "Blueberry\Core\Screen.h"
#include "Blueberry\Core\ObjectPtr.h"
#include "Blueberry\Assets\AssetLoader.h"
#include "Blueberry\Core\ClassDB.h"

#include "Editor\Panels\Picking\ObjectPicker.h"
#include "Editor\Panels\Project\ProjectBrowser.h"
#include "Editor\Serialization\SerializedProperty.h"
#include "Editor\Assets\AssetDB.h"
#include "Editor\Misc\TextureHelper.h"

#include <imgui\imgui_internal.h>
#include <imgui\misc\freetype\imgui_freetype.h>
#include <imgui\misc\cpp\imgui_stdlib.h>
#include <directxtex\DirectXTex.h>

using namespace Blueberry;

ImGui::EditorContext* ImGui::GEditor = NULL;
ImGui::ClearOverrideEvent ImGui::Events::s_ClearedOverride = {};

static List<bool> s_ChangeStack = {};
static bool s_MixedValue = false;
static bool s_ShowPopup = false;
static int s_LabelIndent = 0;
static const bool* s_MixedValueMask = {};
static ImVector<ImRect> s_PaddingStack;

#define PROPERTY_LABEL()\
ImGui::PushID(label);\
float availableWidth = ImGui::GetContentRegionAvail().x;\
float labelWidth = std::max(150.0f, availableWidth * 0.4f);\
float valueWidth = std::max(0.0f, availableWidth - labelWidth);\
ImGui::SetCursorPosX(ImGui::GetCursorPosX() + s_LabelIndent);\
ImGui::Text(label);\
ImGui::SetCursorPosX(ImGui::GetCursorPosX() - s_LabelIndent);\
if (ImGui::IsItemClicked(ImGuiMouseButton_Right))\
{\
	s_ShowPopup = true;\
}\
ImGui::SameLine(labelWidth);\

#define PROPERTY_BEGIN_VALUE()\
if (s_MixedValue)\
{\
	ImGui::PushItemFlag(ImGuiItemFlags_MixedValue, true);\
}\
ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0f);\
ImGui::SetNextItemWidth(valueWidth);\

#define PROPERTY_CONTINUE_VALUE()\
ImGui::SetCursorPosX(ImGui::GetCursorPosX() + s_LabelIndent + labelWidth);\
ImGui::SetNextItemWidth(valueWidth);\

#define PROPERTY_END_VALUE()\
if (s_MixedValue)\
{\
	ImGui::PopItemFlag();\
}\
ImGui::PopStyleVar();\
ImGui::PopID();\

SerializedProperty* ImGui::ClearOverrideEventArgs::GetProperty()
{
	return m_Property;
}

ImGui::ClearOverrideEvent& ImGui::Events::GetClearedOverride()
{
	return s_ClearedOverride;
}

void ImGui::CreateEditorContext()
{
	GEditor = static_cast<EditorContext*>(BB_MALLOC(sizeof(ImGui::EditorContext)));
	s_PaddingStack.push_back(ImRect());
}

ImGui::EditorStyle& ImGui::GetEditorStyle()
{
	return GEditor->Style;
}

bool ImGui::Property(SerializedProperty* property)
{
	return Property(property, property->GetDisplayName().c_str());
}

ImVec2 GetPropertyHeight(SerializedProperty* property)
{
	if (property->GetType() == BindingType::DataList)
	{
		return ImVec2(0, 0);
	}
	return ImVec2(ImGui::GetContentRegionAvail().x, property->GetListSize() * (ImGui::GetFontSize() + ImGui::GetStyle().FramePadding.y * 2.0f + ImGui::GetStyle().ItemSpacing.y) + 6);
}

bool ImGui::Property(SerializedProperty* property, const char* label)
{
	ImGui::PushID(static_cast<int>(property->GetId()));
	ImGui::PushItemFlag(ImGuiItemFlags_LiveEditOnInput, true);
	if (property->IsOverriden())
	{
		ImVec2 screenPos = ImGui::GetCursorScreenPos() - ImVec2(s_PaddingStack.back().Min.x, 0);
		ImVec2 min = screenPos;
		ImVec2 max = screenPos + ImVec2(4, ImGui::GetTextLineHeightWithSpacing());
		ImGui::GetWindowDrawList()->AddRectFilled(min, max, ImGui::GetColorU32(ImGuiCol_SeparatorActive));
	}
	s_MixedValue = property->IsMixedValue();
	s_MixedValueMask = property->GetMixedMask();
	bool result = false;
	switch (property->GetType())
	{
	case BindingType::Bool:
	{
		bool value = property->GetBool();
		if (ImGui::BoolEdit(label, &value))
		{
			property->SetBool(value);
			result = true;
		}
	}
	break;
	case BindingType::Int:
	{
		int value = property->GetInt();
		if (ImGui::IntEdit(label, &value))
		{
			property->SetInt(value);
			result = true;
		}
	}
	break;
	case BindingType::Uint:
	{
		uint32_t value = property->GetUint();
		if (ImGui::UintEdit(label, &value))
		{
			property->SetUint(value);
			result = true;
		}
	}
	break;
	case BindingType::Float:
	{
		float value = property->GetFloat();
		if (ImGui::FloatEdit(label, &value))
		{
			property->SetFloat(value);
			result = true;
		}
	}
	break;
	case BindingType::Enum:
	{
		int value = property->GetInt();
		if (ImGui::EnumEdit(label, &value, static_cast<List<String>*>(property->GetHintData())))
		{
			property->SetInt(value);
			result = true;
		}
	}
	break;
	case BindingType::String:
	{
		String value = property->GetString();
		if (ImGui::StringEdit(label, &value)) // TODO mixed
		{
			property->SetString(String(value.data()));
			result = true;
		}
	}
	break;
	case BindingType::Vector2:
	{
		Vector2 value = property->GetVector2();
		if (ImGui::DragVector2(label, &value))
		{
			property->SetVector2(value);
			result = true;
		}
	}
	break;
	case BindingType::Vector3:
	{
		Vector3 value = property->GetVector3();
		if (ImGui::DragVector3(label, &value))
		{
			property->SetVector3(value);
			result = true;
		}
	}
	break;
	case BindingType::Vector4:
	{
		Vector4 value = property->GetVector4();
		if (ImGui::DragVector4(label, &value))
		{
			property->SetVector4(value);
			result = true;
		}
	}
	break;
	case BindingType::Quaternion:
	{
		Quaternion value = property->GetQuaternion();
		if (ImGui::DragVector4(label, &static_cast<Vector4>(value)))
		{
			property->SetQuaternion(value);
			result = true;
		}
	}
	break;
	case BindingType::Color:
	{
		Color value = property->GetColor();
		if (ImGui::ColorEdit(label, &value))
		{
			property->SetColor(value);
			result = true;
		}
	}
	break;
	case BindingType::AABB:
	{
		AABB value = property->GetAABB();
		if (ImGui::AABBEdit(label, &value))
		{
			property->SetAABB(value);
			result = true;
		}
	}
	break;
	case BindingType::ObjectPtr:
	{
		ObjectPtr<Object> value = property->GetObjectPtr();
		if (ImGui::ObjectEdit(label, &value, property->GetObjectPtrType()))
		{
			property->SetObjectPtr(value);
			result = true;
		}
	}
	break;
	case BindingType::Data:
	{
		ImGui::SetCursorPosX(ImGui::GetCursorPosX() + s_LabelIndent);
		ImGui::Text(label);
		s_LabelIndent += 15;
		SerializedProperty childProperty = *property;
		size_t depth = childProperty.GetDepth();
		childProperty.Next();
		do
		{
			ImGui::Property(&childProperty);
		} while (childProperty.Next(false) && childProperty.GetDepth() > depth);
		s_LabelIndent -= 15;
	}
	break;
	case BindingType::FloatList:
	case BindingType::StringList:
	case BindingType::Vector2List:
	case BindingType::Vector3List:
	case BindingType::Vector4List:
	case BindingType::ObjectPtrList:
	case BindingType::DataList:
	{
		ImGui::SetCursorPosX(ImGui::GetCursorPosX() + s_LabelIndent);
		ImGui::Text(label);
		ImGui::SetCursorPosX(ImGui::GetCursorPosX() + s_LabelIndent);
		ImGui::BeginChild("##list", GetPropertyHeight(property), ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY);
		ImGui::BeginPaddedArea(ImVec2(10, 5), ImVec2(4, 1));
		SerializedProperty listProperty = *property;
		for (size_t i = 0; i < listProperty.GetListSize(); ++i)
		{
			ImGui::Property(&listProperty.GetListElement(i));
		}
		ImGui::EndPaddedArea();
		ImGui::EndChild();
		ImGui::SetCursorPosX(ImGui::GetCursorPosX() + s_LabelIndent);
		if (ImGui::Button("+"))
		{
			listProperty.InsertListElement(listProperty.GetListSize());
			TriggerChange();
		}
		ImGui::SameLine();
		if (ImGui::Button("-"))
		{
			listProperty.DeleteListElement(listProperty.GetListSize() - 1);
			TriggerChange();
		}
	}
	break;
	default:
		ImGui::Text(label);
		break;
	}
	const char* popupId = "PropertyPopup";
	if (s_ShowPopup)
	{
		ImGui::OpenPopup(popupId);
		// gather items
		s_ShowPopup = false;
	}
	if (ImGui::BeginPopup(popupId))
	{
		bool hasAnyItem = false;
		if (property->IsOverriden())
		{
			if (ImGui::MenuItem("Clear override"))
			{
				property->ClearOverride();
				auto& event = ImGui::Events::GetClearedOverride();
				if (event.HasCallbacks())
				{
					ClearOverrideEventArgs args(property);
					event.Invoke(args);
				}
				TriggerChange();
			}
			hasAnyItem = true;
		}
		if (!hasAnyItem)
		{
			ImGui::CloseCurrentPopup();
		}
		ImGui::EndPopup();
	}
	s_MixedValue = false;
	ImGui::PopID();
	ImGui::PopItemFlag();
	return result;
}

void ImGui::BeginChangeCheck()
{
	s_ChangeStack.push_back(false);
}

void ImGui::TriggerChange()
{
	for (uint32_t i = 0; i < s_ChangeStack.size(); ++i)
	{
		s_ChangeStack[i] = true;
	}
}

bool ImGui::EndChangeCheck()
{
	if (s_ChangeStack.size() > 0)
	{
		bool value = s_ChangeStack[s_ChangeStack.size() - 1];
		s_ChangeStack.pop_back();
		return value;
	}
	return false;
}

void ImGui::SetMixedValue(const bool& mixed)
{
	s_MixedValue = mixed;
}

bool ImGui::BeginPopup(ImGuiID id, ImGuiWindowFlags flags)
{
	// Copy from imgui.cpp
	ImGuiContext& g = *GImGui;
	if (g.OpenPopupStack.Size <= g.BeginPopupStack.Size) // Early out for performance
	{
		g.NextWindowData.ClearFlags(); // We behave like Begin() and need to consume those values
		return false;
	}
	flags |= ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoSavedSettings;
	return BeginPopupEx(id, flags);
}

void ImGui::BeginPaddedArea(ImVec2 min, ImVec2 max)
{
	ImGui::SetCursorPos(ImGui::GetCursorPos() + min);
	s_PaddingStack.push_back(ImRect(min, max));
	ImGui::GetCurrentWindow()->ContentRegionRect.Max -= ImVec2(max.x, 0);
	ImGui::BeginGroup();
}

void ImGui::EndPaddedArea()
{
	ImGuiWindow* window = GetCurrentWindow();
	const ImVec2 padding = s_PaddingStack.back().Max;
	if (padding.y > 0.0f)
	{
		const float groupStartY = GImGui->GroupStack.back().BackupCursorPos.y;
		if (window->DC.CurrLineSize.y > 0.0f)
			NewLine();
		if (window->DC.CursorMaxPos.y > groupStartY)
			SetCursorPosY(GetCursorPosY() - GetStyle().ItemSpacing.y);
		Dummy(ImVec2(0.0f, padding.y));
	}
	EndGroup();
	window->ContentRegionRect.Max.x += padding.x;
	s_PaddingStack.pop_back();
}

bool ImGui::DragVector2(const char* label, Vector2* v)
{
	PROPERTY_LABEL()
	PROPERTY_BEGIN_VALUE()

	bool result = false;
	float vector2[2] = { v->x, v->y };
	if (ImGui::DragVectorN("##vector2", ImGuiDataType_Float, 2, vector2))
	{
		v->x = vector2[0];
		v->y = vector2[1];
		result = true;
	}

	PROPERTY_END_VALUE()
	if (result)
	{
		TriggerChange();
	}
	return result;
}

bool ImGui::DragVector3(const char* label, Vector3* v)
{
	PROPERTY_LABEL()
	PROPERTY_BEGIN_VALUE()

	bool result = false;
	float vector3[3] = { v->x, v->y, v->z };

	if (ImGui::DragVectorN("##vector3", ImGuiDataType_Float, 3, vector3))
	{
		v->x = vector3[0];
		v->y = vector3[1];
		v->z = vector3[2];
		result = true;
	}

	PROPERTY_END_VALUE()
	if (result)
	{
		TriggerChange();
	}
	return result;
}

bool ImGui::DragVector4(const char* label, Vector4* v)
{
	PROPERTY_LABEL()
	PROPERTY_BEGIN_VALUE()

	bool result = false;
	float vector4[4] = { v->x, v->y, v->z, v->w };

	if (ImGui::DragVectorN("##vector3", ImGuiDataType_Float, 4, vector4))
	{
		v->x = vector4[0];
		v->y = vector4[1];
		v->z = vector4[2];
		v->w = vector4[3];
		result = true;
	}

	PROPERTY_END_VALUE()
	if (result)
	{
		TriggerChange();
	}
	return result;
}

bool ImGui::DragVectorN(const char* label, ImGuiDataType dataType, int components, void* data)
{
	ImGuiWindow* window = ImGui::GetCurrentWindow();
	if (window->SkipItems)
		return false;

	ImGuiContext& g = *GImGui;
	bool result = false;
	ImGui::BeginGroup();
	ImGui::PushID(label);
	ImGui::PushMultiItemsWidths(components, ImGui::CalcItemWidth());// - s_PaddingStack.back().Max.x);
	size_t typeSize = ImGui::DataTypeGetInfo(dataType)->Size;
	for (int i = 0; i < components; i++)
	{
		if (i > 0)
		{
			ImGui::SameLine(0, g.Style.ItemInnerSpacing.x);
		}
		ImGui::PushID(i);
		ImGui::PushItemFlag(ImGuiItemFlags_MixedValue, s_MixedValueMask[i]);
		if (ImGui::DragScalar("", dataType, data, 0.1f, 0, 0, "%.3f"))
		{
			result = true;
		}
		data = (void*)((char*)data + typeSize);
		ImGui::PopItemFlag();
		ImGui::PopID();
		ImGui::PopItemWidth();
	}
	ImGui::PopID();
	ImGui::EndGroup();
	return result;
}

bool ImGui::InputEnum(const char* label, int* v, const List<String>* names)
{
	bool result = false;
	if (ImGui::BeginCombo("##enum", names->at(*v).c_str()))
	{
		for (int i = 0; i < names->size(); i++)
		{
			bool isSelected = *v == i;
			if (ImGui::Selectable(names->at(i).c_str(), isSelected))
			{
				*v = i;
				result = true;
			}

			if (isSelected)
			{
				ImGui::SetItemDefaultFocus();
			}
		}
		ImGui::EndCombo();
	}
	return result;
}

bool ImGui::InputEnum(const char* label, int* v, const List<std::pair<String, int>>* nameValues)
{
	int value = *v;
	int size = static_cast<int>(nameValues->size());
	const char* preview = nullptr;
	for (int i = 0; i < size; i++)
	{
		auto& pair = nameValues->at(i);
		if (pair.second == value)
		{
			preview = nameValues->at(i).first.c_str();
			break;
		}
	}

	bool result = false;
	if (ImGui::BeginCombo("##enum", preview))
	{
		for (int i = 0; i < size; i++)
		{
			auto& pair = nameValues->at(i);
			bool isSelected = value == pair.second;
			if (ImGui::Selectable(pair.first.c_str(), isSelected))
			{
				*v = pair.second;
				result = true;
			}

			if (isSelected)
			{
				ImGui::SetItemDefaultFocus();
			}
		}
		ImGui::EndCombo();
	}
	return result;
}

bool ImGui::EnumEdit(const char* label, int* v, const List<String>* names)
{
	if (names == nullptr || names->size() == 0)
	{
		return false;
	}

	PROPERTY_LABEL()
	PROPERTY_BEGIN_VALUE()

	bool result = InputEnum(label, v, names);

	PROPERTY_END_VALUE()
	if (result)
	{
		TriggerChange();
	}
	return result;
}

bool ImGui::EnumEdit(const char* label, int* v, const List<std::pair<String, int>>* nameValues)
{
	if (nameValues == nullptr || nameValues->size() == 0)
	{
		return false;
	}

	PROPERTY_LABEL()
	PROPERTY_BEGIN_VALUE()

	bool result = InputEnum(label, v, nameValues);

	PROPERTY_END_VALUE()
	if (result)
	{
		TriggerChange();
	}
	return result;
}

bool ImGui::BoolEdit(const char* label, bool* v)
{
	PROPERTY_LABEL()
	PROPERTY_BEGIN_VALUE()

	bool result = false;
	if (ImGui::Checkbox("##bool", v))
	{
		result = true;
	}

	PROPERTY_END_VALUE()
	if (result)
	{
		TriggerChange();
	}
	return result;
}

bool ImGui::IntEdit(const char* label, int* v)
{
	PROPERTY_LABEL()
	PROPERTY_BEGIN_VALUE()

	bool result = false;
	if (ImGui::DragInt("##int", v, 1.0f, 0, 0, "%d"))
	{
		result = true;
	}

	PROPERTY_END_VALUE()
	if (result)
	{
		TriggerChange();
	}
	return result;
}

bool ImGui::UintEdit(const char* label, uint32_t* v)
{
	PROPERTY_LABEL()
	PROPERTY_BEGIN_VALUE()

	bool result = false;
	if (ImGui::DragScalar("##uint", ImGuiDataType_U32, v, 1.0f, 0, 0, 0))
	{
		result = true;
	}

	PROPERTY_END_VALUE()
	if (result)
	{
		TriggerChange();
	}
	return result;
}

bool ImGui::FloatEdit(const char* label, float* v, float min, float max)
{
	PROPERTY_LABEL()
	PROPERTY_BEGIN_VALUE()
	
	bool result = false;
	if (ImGui::DragFloat("##float", v, 0.02f, min, max, "%.3f"))
	{
		result = true;
	}

	PROPERTY_END_VALUE()
	if (result)
	{
		TriggerChange();
	}
	return result;
}

bool ImGui::ColorEdit(const char* label, Color* v)
{
	PROPERTY_LABEL()
	PROPERTY_BEGIN_VALUE()

	bool result = false;
	float color4[4] = { v->R(), v->G(), v->B(), v->A() };
	if (ImGui::ColorEdit4("##color4", color4))
	{
		v->R(color4[0]);
		v->G(color4[1]);
		v->B(color4[2]);
		v->A(color4[3]);
		result = true;
	}

	PROPERTY_END_VALUE()
	if (result)
	{
		TriggerChange();
	}
	return result;
}

bool ImGui::StringEdit(const char* label, String* v)
{
	PROPERTY_LABEL()
	PROPERTY_BEGIN_VALUE()
	
	bool result = false;
	if (ImGui::InputText("##string", v))
	{
		result = true;
	}

	PROPERTY_END_VALUE()
	if (result)
	{
		TriggerChange();
	}
	return result;
}

bool ImGui::AABBEdit(const char* label, AABB* v)
{
	PROPERTY_LABEL()
	PROPERTY_BEGIN_VALUE()

	bool result = false;
	float center[3] = { v->Center.x, v->Center.y, v->Center.z };
	float extents[3] = { v->Extents.x, v->Extents.y, v->Extents.z };

	if (ImGui::DragVectorN("##center3", ImGuiDataType_Float, 3, center))
	{
		v->Center.x = center[0];
		v->Center.y = center[1];
		v->Center.z = center[2];
		result = true;
	}

	PROPERTY_CONTINUE_VALUE()

	if (ImGui::DragVectorN("##extents3", ImGuiDataType_Float, 3, extents))
	{
		v->Extents.x = extents[0];
		v->Extents.y = extents[1];
		v->Extents.z = extents[2];
		result = true;
	}

	PROPERTY_END_VALUE()
	if (result)
	{
		TriggerChange();
	}
	return result;
}

bool ImGui::ObjectEdit(const char* label, Object** v, const TypeId& type)
{
	PROPERTY_LABEL()
	PROPERTY_BEGIN_VALUE()

	bool result = false;
	Object* vObj = *v;
	ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetColorU32(ImGuiCol_FrameBg));
	ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImGui::GetColorU32(ImGuiCol_FrameBgHovered));
	ImGui::PushStyleVar(ImGuiStyleVar_ButtonTextAlign, ImVec2(0.0f, 0.5f));
	if (ImGui::Button(vObj == nullptr ? "None" : vObj->GetName().c_str(), ImVec2(ImGui::CalcItemWidth(), 0)))
	{
		ObjectPicker::Open(v, type);
	}
	ImGui::PopStyleVar();
	ImGui::PopStyleColor(2);
	if (ObjectPicker::GetResult(v))
	{
		vObj = *v;
		if (vObj != nullptr && vObj->GetState() == ObjectState::AwaitingLoading && ObjectDB::HasGuid(vObj))
		{
			AssetDB::LoadAsset(ObjectDB::GetGuidFromObject(vObj));
		}
		result = true;
	}
	
	if (ImGui::BeginPopupContextItem())
	{
		if (ImGui::MenuItem("Show in project"))
		{
			ProjectBrowser::ShowObject(vObj);
		}
		if (!ObjectDB::HasGuid(vObj))
		{
			ImGui::CloseCurrentPopup();
		}
		ImGui::EndPopup();
	}

	if (ImGui::BeginDragDropTarget())
	{
		const ImGuiPayload* payload = ImGui::GetDragDropPayload();
		if (payload != nullptr && payload->IsDataType("OBJECT_ID"))
		{
			size_t count = payload->DataSize / sizeof(ObjectId);
			ObjectId* ids = static_cast<ObjectId*>(payload->Data);
			for (size_t i = 0; i < count; ++i)
			{
				Object* object = ObjectDB::GetObject(ids[i]);
				if (object != nullptr && object->IsClassType(type) && ImGui::AcceptDragDropPayload("OBJECT_ID"))
				{
					if (object->GetState() == ObjectState::AwaitingLoading && ObjectDB::HasGuid(object))
					{
						AssetDB::LoadAsset(ObjectDB::GetGuidFromObject(object));
					}

					*v = object;
					result = true;
					break;
				}
			}
		}
		ImGui::EndDragDropTarget();
	}

	PROPERTY_END_VALUE()
	if (result)
	{
		TriggerChange();
	}
	return result;
}

bool ImGui::ObjectEdit(const char* label, ObjectPtr<Object>* v, const TypeId& type)
{
	Object* object = v->Get();
	if (ObjectEdit(label, &object, type))
	{
		*v = object;
		return true;
	}
	return false;
}

bool ImGui::ObjectArrayEdit(const char* label, List<ObjectPtr<Object>>* v, const TypeId& type)
{
	ImGui::Text(label);
	for (int i = 0; i < v->size(); ++i)
	{
		ObjectPtr<Object>* objectPtr = (v->data() + i);
		if (ObjectEdit("", objectPtr, type))
		{
			return true;
		}
	}
	return false;
}

struct InputTextCallback_UserData
{
	String* Str;
	ImGuiInputTextCallback  ChainCallback;
	void* ChainCallbackUserData;
};

static int InputTextCallback(ImGuiInputTextCallbackData* data)
{
	InputTextCallback_UserData* user_data = (InputTextCallback_UserData*)data->UserData;
	if (data->EventFlag == ImGuiInputTextFlags_CallbackResize)
	{
		// Resize string callback
		// If for some reason we refuse the new length (BufTextLen) and/or capacity (BufSize) we need to set them back to what we want.
		String* str = user_data->Str;
		IM_ASSERT(data->Buf == str->c_str());
		str->resize(data->BufTextLen);
		data->Buf = (char*)str->c_str();
	}
	else if (user_data->ChainCallback)
	{
		// Forward to user callback, if any
		data->UserData = user_data->ChainCallbackUserData;
		return user_data->ChainCallback(data);
	}
	return 0;
}

bool ImGui::InputText(const char* label, String* str, ImGuiInputTextFlags flags, ImGuiInputTextCallback callback, void* user_data)
{
	IM_ASSERT((flags & ImGuiInputTextFlags_CallbackResize) == 0);
	flags |= ImGuiInputTextFlags_CallbackResize;

	InputTextCallback_UserData cb_user_data;
	cb_user_data.Str = str;
	cb_user_data.ChainCallback = callback;
	cb_user_data.ChainCallbackUserData = user_data;
	return InputText(label, (char*)str->c_str(), str->capacity() + 1, flags, InputTextCallback, &cb_user_data);
}

bool ImGui::InputTextMultiline(const char* label, String* str, const ImVec2& size, ImGuiInputTextFlags flags, ImGuiInputTextCallback callback, void* user_data)
{
	IM_ASSERT((flags & ImGuiInputTextFlags_CallbackResize) == 0);
	flags |= ImGuiInputTextFlags_CallbackResize;

	InputTextCallback_UserData cb_user_data;
	cb_user_data.Str = str;
	cb_user_data.ChainCallback = callback;
	cb_user_data.ChainCallbackUserData = user_data;
	return InputTextMultiline(label, (char*)str->c_str(), str->capacity() + 1, size, flags, InputTextCallback, &cb_user_data);
}

bool ImGui::InputTextWithHint(const char* label, const char* hint, String* str, ImGuiInputTextFlags flags, ImGuiInputTextCallback callback, void* user_data)
{
	IM_ASSERT((flags & ImGuiInputTextFlags_CallbackResize) == 0);
	flags |= ImGuiInputTextFlags_CallbackResize;

	InputTextCallback_UserData cb_user_data;
	cb_user_data.Str = str;
	cb_user_data.ChainCallback = callback;
	cb_user_data.ChainCallbackUserData = user_data;
	return InputTextWithHint(label, hint, (char*)str->c_str(), str->capacity() + 1, flags, InputTextCallback, &cb_user_data);
}

bool ImGui::SearchInputText(const char* hint, String* text)
{
	// https://github.com/ocornut/imgui/issues/7510
	ImGuiID id = ImGui::GetID("###search");
	bool hovered = GImGui->HoveredIdPreviousFrame == id;
	bool focused = GImGui->ActiveId == id;
	if (focused)
	{
		ImGui::PushStyleColor(ImGuiCol_Border, ImGui::GetStyleColorVec4(ImGuiCol_SeparatorActive));
	}
	else if (!hovered)
	{
		ImVec4 color = ImGui::GetStyleColorVec4(ImGuiCol_FrameBg);
		color.x *= 0.9f;
		color.y *= 0.9f;
		color.z *= 0.9f;
		ImGui::PushStyleColor(ImGuiCol_FrameBg, color);
	}
	bool result = ImGui::InputTextWithHint("###search", hint, text);
	if (focused)
	{
		ImGui::PopStyleColor();
	}
	else if (!hovered)
	{
		ImGui::PopStyleColor();
	}
	if (result)
	{
		TriggerChange();
	}
	return result;
}

void ImGui::HorizontalSplitter(const char* strId, float* size, float minSize)
{
	ImVec2 screenPos = ImGui::GetCursorScreenPos();
	ImVec2 min = ImVec2(screenPos.x, screenPos.y);
	ImVec2 max = ImVec2(screenPos.x, screenPos.y + ImGui::GetContentRegionAvail().y);
	bool hovered, held;
	ImGuiID id = ImGui::GetID(strId);
	ImGui::KeepAliveID(id);

	ImGui::Dummy(ImVec2(1, 1));
	ImGui::ButtonBehavior(ImRect(ImVec2(min.x - 4, min.y), ImVec2(max.x + 4, max.y)), id, &hovered, &held);
	ImGui::GetWindowDrawList()->AddLine(min, max, ImGui::GetColorU32(held ? ImGuiCol_SeparatorActive : (hovered ? ImGuiCol_SeparatorHovered : ImGuiCol_Separator)));
	if (hovered || held)
	{
		ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
	}
	if (held)
	{
		*size = std::max(GImGui->IO.MousePos.x - GImGui->ActiveIdClickOffset.x - 4, minSize);
	}
}

bool ImGui::CenteredButton(const char* label)
{
	// https://github.com/ocornut/imgui/discussions/3862
	ImGuiStyle& style = ImGui::GetStyle();

	float size = ImGui::CalcTextSize(label).x + style.FramePadding.x * 2.0f;
	float avail = ImGui::GetContentRegionAvail().x;

	float off = (avail - size) * 0.5f;
	if (off > 0.0f)
	{
		ImGui::SetCursorPosX(ImGui::GetCursorPosX() + off);
	}

	return ImGui::Button(label);
}

ImAtlasIcon ImGui::AllocateAtlasIcon(ImFontAtlas* atlas, int width, int height)
{
	ImFontAtlasCustomRect rect;
	ImFontAtlasRectId rectId = atlas->AddCustomRect(width, height, &rect);
	return { atlas, rectId };
}

ImAtlasIcon ImGui::LoadAtlasIcon(ImFontAtlas* atlas, const String& path)
{
	DirectX::ScratchImage image = {};
	bool srgb;
	TextureHelper::Load(image, path, ".png", srgb);
	auto& metadata = image.GetMetadata();
	return LoadAtlasIconFromMemory(atlas, image.GetPixels(), static_cast<int>(metadata.width), static_cast<int>(metadata.height));
}

ImAtlasIcon ImGui::LoadAtlasIconFromMemory(ImFontAtlas* atlas, const uint8_t* data, int width, int height)
{
	ImFontAtlasCustomRect rect;
	ImFontAtlasRectId rectId = atlas->AddCustomRect(width, height, &rect);
	ImTextureData* tex = atlas->TexData;
	size_t rowSize = rect.w * sizeof(uint32_t);
	for (int y = 0; y < rect.h; y++)
	{
		void* dst = tex->GetPixelsAt(rect.x, rect.y + y);
		memcpy(dst, data, rowSize);
		data += rowSize;
	}
	return { atlas, rectId };
}

void ImGui::UpdateAtlasIcon(const ImAtlasIcon& icon, const uint8_t* data)
{
	ImFontAtlasCustomRect rect;
	if (icon.atlas->GetCustomRect(icon.rectId, &rect))
	{
		ImTextureData* tex = icon.atlas->TexData;
		size_t rowSize = rect.w * sizeof(uint32_t);
		for (int y = 0; y < rect.h; y++)
		{
			void* dst = tex->GetPixelsAt(rect.x, rect.y + y);
			memcpy(dst, data, rowSize);
			data += rowSize;
		}
		ImFontAtlasTextureBlockQueueUpload(icon.atlas, tex, rect.x, rect.y, rect.w, rect.h);
	}
}

void ImGui::AddImageIcon(ImDrawList* drawList, const ImAtlasIcon& icon, const ImVec2& pMin, const ImVec2& pMax, ImU32 col)
{
	ImFontAtlasCustomRect rect;
	if (icon.atlas && icon.atlas->GetCustomRect(icon.rectId, &rect))
	{
		drawList->AddImage(icon.atlas->TexID, pMin, pMax, rect.uv0, rect.uv1, col);
	}
}

void ImGui::ImageIcon(const ImAtlasIcon& icon, const ImVec2& imageSize)
{
	ImFontAtlasCustomRect rect;
	if (icon.atlas && icon.atlas->GetCustomRect(icon.rectId, &rect))
	{
		ImGui::Image(icon.atlas->TexID, imageSize, rect.uv0, rect.uv1);
	}
}

void ImGui::ImageWithBgIcon(const ImAtlasIcon& icon, const ImVec2& imageSize, const ImVec4& bgColor, const ImVec4& tintColor)
{
	ImFontAtlasCustomRect rect;
	if (icon.atlas && icon.atlas->GetCustomRect(icon.rectId, &rect))
	{
		ImGui::ImageWithBg(icon.atlas->TexID, imageSize, rect.uv0, rect.uv1, bgColor, tintColor);
	}
}

bool ImGui::ImageButtonIcon(const char* strId, const ImAtlasIcon& icon, const ImVec2& imageSize, const ImVec4& bgCol, const ImVec4& tintCol)
{
	ImFontAtlasCustomRect rect;
	if (icon.atlas && icon.atlas->GetCustomRect(icon.rectId, &rect))
	{
		return ImGui::ImageButton(strId, icon.atlas->TexID, imageSize, rect.uv0, rect.uv1, bgCol, tintCol);
	}
	return false;
}

void ImGui::ApplyEditorDarkTheme()
{
	ImGuiStyle* style = &ImGui::GetStyle();
	ImVec4* colors = style->Colors;

	// Neutral gray surfaces with One Dark's blue accent.
	const ImVec4 background = ImColor(40, 40, 40);  // #282828
	const ImVec4 panel = ImColor(33, 33, 33);       // #212121
	const ImVec4 field = ImColor(27, 27, 27);       // #1B1B1B
	const ImVec4 selection = ImColor(64, 64, 64);   // #404040
	const ImVec4 hovered = ImColor(77, 77, 77);     // #4D4D4D
	const ImVec4 muted = ImColor(99, 99, 99);       // #636363
	const ImVec4 text = ImColor(184, 184, 184);     // #B8B8B8
	const ImVec4 accent = ImColor(97, 175, 239);     // #61AFEF
	const ImVec4 accentHovered = ImColor(133, 193, 243); // #85C1F3
	const auto withAlpha = [](ImVec4 color, float alpha)
	{
		color.w = alpha;
		return color;
	};

	colors[ImGuiCol_Text] = text;
	colors[ImGuiCol_TextDisabled] = muted;
	colors[ImGuiCol_WindowBg] = background;
	colors[ImGuiCol_ChildBg] = withAlpha(background, 0.0f);
	colors[ImGuiCol_PopupBg] = panel;
	colors[ImGuiCol_Border] = selection;
	colors[ImGuiCol_BorderShadow] = ImVec4(0.0f, 0.0f, 0.0f, 0.0f);
	colors[ImGuiCol_FrameBg] = field;
	colors[ImGuiCol_FrameBgHovered] = selection;
	colors[ImGuiCol_FrameBgActive] = hovered;
	colors[ImGuiCol_TitleBg] = panel;
	colors[ImGuiCol_TitleBgActive] = panel;
	colors[ImGuiCol_TitleBgCollapsed] = panel;
	colors[ImGuiCol_MenuBarBg] = panel;
	colors[ImGuiCol_ScrollbarBg] = panel;
	colors[ImGuiCol_ScrollbarGrab] = selection;
	colors[ImGuiCol_ScrollbarGrabHovered] = hovered;
	colors[ImGuiCol_ScrollbarGrabActive] = accent;
	colors[ImGuiCol_CheckMark] = text;
	colors[ImGuiCol_CheckboxSelectedBg] = field;
	colors[ImGuiCol_SliderGrab] = text;
	colors[ImGuiCol_SliderGrabActive] = accentHovered;
	colors[ImGuiCol_Button] = withAlpha(background, 0.0f);
	colors[ImGuiCol_ButtonHovered] = selection;
	colors[ImGuiCol_ButtonActive] = hovered;
	colors[ImGuiCol_Header] = selection;
	colors[ImGuiCol_HeaderHovered] = hovered;
	colors[ImGuiCol_HeaderActive] = hovered;
	colors[ImGuiCol_Separator] = selection;
	colors[ImGuiCol_SeparatorHovered] = accentHovered;
	colors[ImGuiCol_SeparatorActive] = accent;
	colors[ImGuiCol_ResizeGrip] = withAlpha(text, 0.25f);
	colors[ImGuiCol_ResizeGripHovered] = withAlpha(accent, 0.67f);
	colors[ImGuiCol_ResizeGripActive] = accent;
	colors[ImGuiCol_Tab] = panel;
	colors[ImGuiCol_TabHovered] = selection;
	colors[ImGuiCol_TabSelected] = background;
	colors[ImGuiCol_TabSelectedOverline] = accent;
	colors[ImGuiCol_TabDimmed] = panel;
	colors[ImGuiCol_TabDimmedSelected] = background;
	colors[ImGuiCol_TabDimmedSelectedOverline] = muted;
	colors[ImGuiCol_DockingPreview] = withAlpha(accent, 0.781f);
	colors[ImGuiCol_DockingEmptyBg] = background;
	colors[ImGuiCol_PlotLines] = text;
	colors[ImGuiCol_PlotLinesHovered] = accent;
	colors[ImGuiCol_PlotHistogram] = accent;
	colors[ImGuiCol_PlotHistogramHovered] = accentHovered;
	colors[ImGuiCol_TableHeaderBg] = panel;
	colors[ImGuiCol_TableBorderStrong] = selection;
	colors[ImGuiCol_TableBorderLight] = panel;
	colors[ImGuiCol_TableRowBg] = withAlpha(background, 0.0f);
	colors[ImGuiCol_TableRowBgAlt] = withAlpha(text, 0.04f);
	colors[ImGuiCol_TextLink] = accent;
	colors[ImGuiCol_TextSelectedBg] = withAlpha(accent, 0.3f);
	colors[ImGuiCol_DragDropTarget] = accent;
	colors[ImGuiCol_NavCursor] = accent;
	colors[ImGuiCol_NavWindowingHighlight] = accent;
	colors[ImGuiCol_NavWindowingDimBg] = ImVec4(0.0f, 0.0f, 0.0f, 0.586f);
	colors[ImGuiCol_ModalWindowDimBg] = ImVec4(0.0f, 0.0f, 0.0f, 0.586f);

	float scale = Screen::GetScale();

	style->ChildRounding = 4.0f * scale;
	style->FrameBorderSize = 1.0f;
	style->FrameRounding = 2.0f * scale;
	style->GrabMinSize = 7.0f * scale;
	style->PopupRounding = 2.0f * scale;
	style->ScrollbarRounding = 12.0f * scale;
	style->ScrollbarSize = 13.0f * scale;
	style->TabBorderSize = 0.0f * scale;
	style->TabRounding = 3.0f * scale;
	style->WindowRounding = 4.0f * scale;
	style->WindowPadding = ImVec2(0.0f, 0.0f);

	EditorStyle* editorStyle = &GEditor->Style;

	editorStyle->ProjectTopPanelSize = 16 * scale;
	editorStyle->ProjectBottomPanelSize = 16 * scale;
	editorStyle->ProjectCellSize = 90 * scale;
	editorStyle->ProjectSpaceBetweenCells = 15 * scale;
	editorStyle->ProjectCellIconPadding = 8 * scale;
	editorStyle->ProjectExpandIconSize = 16 * scale;
	editorStyle->ProjectFolderIconSize = 16 * scale;
	editorStyle->InspectorIndent = 20 * scale;
}

void ImGui::LoadDefaultEditorFonts()
{
	ImFontConfig cfg = {};
	cfg.FontLoaderFlags |= ImGuiFreeTypeLoaderFlags_LightHinting;
	cfg.RasterizerMultiply = 1.2f;

	ImGuiIO& io = ImGui::GetIO();
	float fontSize = 14 * Screen::GetScale();
	io.Fonts->SetFontLoader(ImGuiFreeType::GetFontLoader());
	io.FontDefault = io.Fonts->AddFontFromFileTTF("assets/fonts/inter/Inter.ttf", fontSize, &cfg, io.Fonts->GetGlyphRangesCyrillic());
}