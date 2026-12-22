#pragma once

#include "Blueberry\Core\Base.h"
#include "Concrete\Windows\ComPtr.h"

#include <d3dcompiler.h>
#include <dxc\dxcapi.h>

namespace Blueberry
{
	enum class HLSLShaderCompilerProfile
	{
		None,
		Vertex,
		Geometry,
		Fragment,
		Compute
	};

	class HLSLShaderCompiler
	{
	public:
		BB_OVERRIDE_NEW_DELETE

		virtual void SetCode(const String& code) = 0;
		virtual void SetKeywords(const List<String>& keywords) = 0;
		virtual bool Compile(const String& entryPoint, HLSLShaderCompilerProfile model, uint32_t variant, ByteData& result, HashSet<String>& dependencies) = 0;
	
		static SharedPtr<HLSLShaderCompiler> Get();
		static void Release(const SharedPtr<HLSLShaderCompiler>& compiler);
	};

	struct HLSLShaderProcessorInclude : public ID3DInclude
	{
		HLSLShaderProcessorInclude(HashSet<String>& dependencies);

		HRESULT Open(D3D_INCLUDE_TYPE IncludeType, LPCSTR pFileName, LPCVOID pParentData, LPCVOID* ppData, UINT* pBytes) override;
		HRESULT Close(LPCVOID pData) override;

		HashSet<String>& dependencies;
	};

	class HLSLShaderCompilerFXC : public HLSLShaderCompiler
	{
	public:
		virtual void SetCode(const String& code) override;
		virtual void SetKeywords(const List<String>& keywords) override;
		virtual bool Compile(const String& entryPoint, HLSLShaderCompilerProfile profile, uint32_t variant, ByteData& result, HashSet<String>& dependencies) override;

	private:
		String m_Code;
		List<String> m_Keywords;
		List<D3D_SHADER_MACRO> m_Defines;
	};

	struct HLSLShaderCompilerIncludeHandler : public IDxcIncludeHandler
	{
		HLSLShaderCompilerIncludeHandler(HashSet<String>& dependencies);

		virtual HRESULT STDMETHODCALLTYPE LoadSource(LPCWSTR pFilename, IDxcBlob** ppIncludeSource) override;

		virtual HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppvObject) override;
		virtual ULONG STDMETHODCALLTYPE AddRef() override;
		virtual ULONG STDMETHODCALLTYPE Release() override;

		HashSet<String>& dependencies;
	};

	class HLSLShaderCompilerDXC : public HLSLShaderCompiler
	{
	public:
		virtual void SetCode(const String& code) override;
		virtual void SetKeywords(const List<String>& keywords) override;
		virtual bool Compile(const String& entryPoint, HLSLShaderCompilerProfile profile, uint32_t variant, ByteData& result, HashSet<String>& dependencies) override;
		bool Compile(const String& rayGenerationEntryPoint, const List<String>& anyHitEntryPoints, const List<String>& closestHitEntryPoints, const List<String>& missEntryPoints, ByteData& result, HashSet<String>& dependencies);

	private:
		void AddConstantDefine(const wchar_t* name, const wchar_t* value);

	private:
		String m_Code;
		List<WString> m_Keywords;
		List<DxcDefine> m_Defines;
		size_t m_ConstantDefines;
	};
}