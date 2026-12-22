#include "HLSLShaderCompiler.h"

#include "Blueberry\Graphics\GraphicsAPI.h"
#include "Blueberry\Tools\StringHelper.h"
#include "Concrete\Windows\DxcHelper.h"

#include <filesystem>
#include <fstream>
#include <concurrent_queue.h>

namespace Blueberry
{
	static concurrency::concurrent_queue<SharedPtr<HLSLShaderCompiler>> s_Compilers;

	SharedPtr<HLSLShaderCompiler> HLSLShaderCompiler::Get()
	{
		SharedPtr<HLSLShaderCompiler> compiler;
		if (s_Compilers.empty() || !s_Compilers.try_pop(compiler))
		{
			if (GraphicsAPI::GetAPI() == GraphicsAPI::API::DX11)
			{
				compiler = MakeShared<HLSLShaderCompilerFXC>();
			}
			else
			{
				compiler = MakeShared<HLSLShaderCompilerDXC>();
			}
		}
		return compiler;
	}

	void HLSLShaderCompiler::Release(const SharedPtr<HLSLShaderCompiler>& compiler)
	{
		s_Compilers.push(std::move(compiler));
	}

	HLSLShaderProcessorInclude::HLSLShaderProcessorInclude(HashSet<String>& dependencies) : dependencies(dependencies)
	{
	}

	HRESULT HLSLShaderProcessorInclude::Open(D3D_INCLUDE_TYPE IncludeType, LPCSTR pFileName, LPCVOID pParentData, LPCVOID* ppData, UINT* pBytes)
	{
		String filePath("assets/shaders/" + String(pFileName));
		if (!std::filesystem::exists(filePath))
		{
			return E_FAIL;
		}
		dependencies.insert(filePath);

		// Based on https://github.com/holy-shit/clion-directx-example/blob/master/main.cpp
		std::streampos dataSize;
		char* buffer;

		std::ifstream infile;
		infile.open(filePath.data(), std::ios::binary);
		infile.seekg(0, std::ios::end);
		dataSize = infile.tellg();
		infile.seekg(0, std::ios::beg);
		buffer = static_cast<char*>(malloc(dataSize));
		infile.read(buffer, dataSize);
		infile.close();

		*pBytes = static_cast<UINT>(dataSize);
		*ppData = buffer;

		return S_OK;
	}

	HRESULT HLSLShaderProcessorInclude::Close(LPCVOID pData)
	{
		free(const_cast<void*>(pData));
		return S_OK;
	}

	void HLSLShaderCompilerFXC::SetCode(const String& code)
	{
		m_Code = code;
	}

	void HLSLShaderCompilerFXC::SetKeywords(const List<String>& keywords)
	{
		m_Keywords.reserve(keywords.size());
		m_Keywords.clear();
		m_Defines.clear();
		for (auto& keyword : keywords)
		{
			m_Keywords.push_back(keyword);
			D3D_SHADER_MACRO define = {};
			define.Name = m_Keywords.back().c_str();
			m_Defines.push_back(define);
		}
		m_Defines.push_back({});
	}

	bool HLSLShaderCompilerFXC::Compile(const String& entryPoint, HLSLShaderCompilerProfile profile, uint32_t variant, ByteData& result, HashSet<String>& dependencies)
	{
		const char* targetProfile = nullptr;
		switch (profile)
		{
		case HLSLShaderCompilerProfile::Vertex:
			targetProfile = "vs_5_0";
			break;
		case HLSLShaderCompilerProfile::Geometry:
			targetProfile = "gs_5_0";
			break;
		case HLSLShaderCompilerProfile::Fragment:
			targetProfile = "ps_5_0";
			break;
		case HLSLShaderCompilerProfile::Compute:
			targetProfile = "cs_5_0";
			break;
		default:
			return false;
		}

		if (m_Defines.size() > 0)
		{
			for (size_t i = 0; i < m_Defines.size() - 1; ++i)
			{
				m_Defines[i].Definition = (1ull << i) & variant ? "1" : "0";
			}
		}

		uint32_t flags = D3DCOMPILE_ENABLE_STRICTNESS;

		HLSLShaderProcessorInclude include(dependencies);
		ComPtr<ID3DBlob> temporaryBlob;
		ComPtr<ID3DBlob> error;

		HRESULT hr = D3DCompile2(m_Code.data(), m_Code.size(), nullptr, m_Defines.data(), &include, entryPoint.c_str(), targetProfile, flags, 0, 0, nullptr, 0, temporaryBlob.GetAddressOf(), error.GetAddressOf());

		if (FAILED(hr))
		{
			BB_ERROR("Failed to compile shader.");
			BB_ERROR(static_cast<char*>(error->GetBufferPointer()));
			error->Release();
			return false;
		}

		ComPtr<ID3DBlob> resultBlob;
		hr = D3DStripShader(temporaryBlob->GetBufferPointer(), temporaryBlob->GetBufferSize(), D3DCOMPILER_STRIP_DEBUG_INFO | D3DCOMPILER_STRIP_TEST_BLOBS, resultBlob.GetAddressOf());

		if (FAILED(hr))
		{
			BB_ERROR("Failed to strip shader.");
			return false;
		}

		result.resize(resultBlob->GetBufferSize());
		memcpy(result.data(), resultBlob->GetBufferPointer(), result.size());

		return true;
	}

	HLSLShaderCompilerIncludeHandler::HLSLShaderCompilerIncludeHandler(HashSet<String>& dependencies) : dependencies(dependencies)
	{
	}

	HRESULT STDMETHODCALLTYPE HLSLShaderCompilerIncludeHandler::LoadSource(LPCWSTR pFilename, IDxcBlob** ppIncludeSource)
	{
		String filePath("assets/shaders/" + StringHelper::WideToString(pFilename));
		StringHelper::Replace(filePath, ".\\", "");
		StringHelper::Replace(filePath, "\\", "/");
		if (!std::filesystem::exists(filePath))
		{
			return E_FAIL;
		}
		dependencies.insert(filePath);

		std::streampos dataSize;
		char* buffer;

		std::ifstream infile;
		infile.open(filePath.data(), std::ios::binary);
		infile.seekg(0, std::ios::end);
		dataSize = infile.tellg();
		infile.seekg(0, std::ios::beg);
		buffer = static_cast<char*>(malloc(dataSize));
		infile.read(buffer, dataSize);
		infile.close();

		if (buffer != nullptr)
		{
			ComPtr<IDxcBlobEncoding> blob;
			DxcHelper::GetLibrary()->CreateBlobWithEncodingOnHeapCopy(buffer, static_cast<UINT32>(dataSize), CP_UTF8, blob.GetAddressOf());
			*ppIncludeSource = blob.Detach();
			return S_OK;
		}
		return E_FAIL;
	}

	HRESULT STDMETHODCALLTYPE HLSLShaderCompilerIncludeHandler::QueryInterface(REFIID riid, void** ppvObject)
	{
		return E_NOINTERFACE;
	}

	ULONG STDMETHODCALLTYPE HLSLShaderCompilerIncludeHandler::AddRef()
	{
		return 1;
	}

	ULONG STDMETHODCALLTYPE HLSLShaderCompilerIncludeHandler::Release()
	{
		return 1;
	}

	void HLSLShaderCompilerDXC::SetCode(const String& code)
	{
		m_Code = code;
	}

	void HLSLShaderCompilerDXC::SetKeywords(const List<String>& keywords)
	{
		m_Keywords.reserve(keywords.size());
		m_Keywords.clear();
		m_Defines.clear();
		m_ConstantDefines = 0;
		AddConstantDefine(L"BINDLESS", L"1");
		for (auto& keyword : keywords)
		{
			m_Keywords.push_back(StringHelper::StringToWide(keyword));
			DxcDefine define = {};
			define.Name = m_Keywords.back().c_str();
			m_Defines.push_back(define);
		}
	}

	bool HLSLShaderCompilerDXC::Compile(const String& entryPoint, HLSLShaderCompilerProfile profile, uint32_t variant, ByteData& result, HashSet<String>& dependencies)
	{
		const wchar_t* targetProfile = nullptr;
		switch (profile)
		{
		case HLSLShaderCompilerProfile::Vertex:
			targetProfile = L"vs_6_6";
			break;
		case HLSLShaderCompilerProfile::Geometry:
			targetProfile = L"gs_6_6";
			break;
		case HLSLShaderCompilerProfile::Fragment:
			targetProfile = L"ps_6_6";
			break;
		case HLSLShaderCompilerProfile::Compute:
			targetProfile = L"cs_6_6";
			break;
		default:
			return false;
		}

		for (size_t i = m_ConstantDefines; i < m_Defines.size(); ++i)
		{
			m_Defines[i].Value = (1ull << (i - m_ConstantDefines)) & variant ? L"1" : L"0";
		}

		HLSLShaderCompilerIncludeHandler includeHandler(dependencies);
		ComPtr<IDxcOperationResult> operationResult;
		DxcBuffer codeBuffer = {};
		codeBuffer.Ptr = m_Code.c_str();
		codeBuffer.Size = m_Code.size();
		codeBuffer.Encoding = CP_UTF8;
		WString wentryPoint = StringHelper::StringToWide(entryPoint);
		ComPtr<IDxcCompilerArgs> compilerArgs;
		HRESULT hr = DxcHelper::GetUtils()->BuildArguments(wentryPoint.c_str(), wentryPoint.c_str(), targetProfile, nullptr, 0, m_Defines.data(), static_cast<UINT32>(m_Defines.size()), &compilerArgs);
		hr = DxcHelper::GetCompiler()->Compile(&codeBuffer, compilerArgs->GetArguments(), compilerArgs->GetCount(), &includeHandler, IID_PPV_ARGS(&operationResult));
		operationResult->GetStatus(&hr);

		if (FAILED(hr))
		{
			BB_ERROR("Failed to compile shader.");
			ComPtr<IDxcBlobEncoding> error;
			operationResult->GetErrorBuffer(error.GetAddressOf());
			BB_ERROR(static_cast<char*>(error->GetBufferPointer()));
			return false;
		}

		ComPtr<IDxcBlob> resultBlob;
		hr = operationResult->GetResult(resultBlob.GetAddressOf());

		if (FAILED(hr))
		{
			BB_ERROR("Failed to get shader.");
			return false;
		}

		result.resize(resultBlob->GetBufferSize());
		memcpy(result.data(), resultBlob->GetBufferPointer(), result.size());

		return true;
	}

	bool HLSLShaderCompilerDXC::Compile(const String& rayGenerationEntryPoint, const List<String>& anyHitEntryPoints, const List<String>& closestHitEntryPoints, const List<String>& missEntryPoints, ByteData& result, HashSet<String>& dependencies)
	{
		const wchar_t* targetProfile = L"lib_6_6";
		WString renameArg = L"-exports ";
		List<LPCWSTR> args;
		if (rayGenerationEntryPoint.size() > 0)
		{
			renameArg.append(L"RayGeneration=");
			renameArg.append(StringHelper::StringToWide(rayGenerationEntryPoint));
			renameArg.append(L";");
		}

		for (size_t i = 0; i < anyHitEntryPoints.size(); ++i)
		{
			renameArg.append(L"AnyHit");
			renameArg.append(std::to_wstring(i));
			renameArg.append(L"=");
			renameArg.append(StringHelper::StringToWide(anyHitEntryPoints[i]));
			renameArg.append(L";");
		}

		for (size_t i = 0; i < closestHitEntryPoints.size(); ++i)
		{
			renameArg.append(L"ClosestHit");
			renameArg.append(std::to_wstring(i));
			renameArg.append(L"=");
			renameArg.append(StringHelper::StringToWide(closestHitEntryPoints[i]));
			renameArg.append(L";");
		}

		for (size_t i = 0; i < missEntryPoints.size(); ++i)
		{
			renameArg.append(L"Miss");
			renameArg.append(std::to_wstring(i));
			renameArg.append(L"=");
			renameArg.append(StringHelper::StringToWide(missEntryPoints[i]));
			renameArg.append(L";");
		}

		if (renameArg.size() > 0)
		{
			renameArg.erase(renameArg.end() - 1);
		}
		args.push_back(renameArg.c_str());

		HLSLShaderCompilerIncludeHandler includeHandler(dependencies);
		ComPtr<IDxcResult> operationResult;
		DxcBuffer codeBuffer = {};
		codeBuffer.Ptr = m_Code.c_str();
		codeBuffer.Size = m_Code.size();
		codeBuffer.Encoding = CP_UTF8;
		ComPtr<IDxcCompilerArgs> compilerArgs;
		HRESULT hr = DxcHelper::GetUtils()->BuildArguments(renameArg.c_str(), nullptr, targetProfile, args.data(), static_cast<UINT32>(args.size()), nullptr, 0, &compilerArgs);
		hr = DxcHelper::GetCompiler()->Compile(&codeBuffer, compilerArgs->GetArguments(), compilerArgs->GetCount(), &includeHandler, IID_PPV_ARGS(&operationResult));
		operationResult->GetStatus(&hr);

		if (FAILED(hr))
		{
			BB_ERROR("Failed to compile shader.");
			ComPtr<IDxcBlobEncoding> error;
			operationResult->GetErrorBuffer(error.GetAddressOf());
			BB_ERROR(static_cast<char*>(error->GetBufferPointer()));
			return false;
		}

		ComPtr<IDxcBlob> resultBlob;
		hr = operationResult->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&resultBlob), nullptr);

		if (FAILED(hr))
		{
			BB_ERROR("Failed to get shader.");
			return false;
		}

		result.resize(resultBlob->GetBufferSize());
		memcpy(result.data(), resultBlob->GetBufferPointer(), result.size());

		return true;
	}

	void HLSLShaderCompilerDXC::AddConstantDefine(const wchar_t* name, const wchar_t* value)
	{
		DxcDefine define = {};
		define.Name = name;
		define.Value = value;
		m_Defines.push_back(define);
		++m_ConstantDefines;
	}
}