#pragma once

#include "Blueberry\Graphics\GfxDevice.h"
#include "Concrete\Windows\ComPtr.h"

#include "GfxRenderStateCacheDX11.h"
#include "GfxComputeRenderStateCacheDX11.h"
#include "Concrete\DX11\DX11.h"

namespace Blueberry
{
	class GfxTextureDX11;
	class GfxBufferDX11;
	class GfxVertexShaderDX11;
	class GfxGeometryShaderDX11;
	class GfxFragmentShaderDX11;
	struct GfxRenderStateDX11;

	class GfxDeviceDX11 final : public GfxDevice
	{
	public:
		GfxDeviceDX11() = default;
		virtual ~GfxDeviceDX11();

	protected:
		virtual bool InitializeImpl(int width, int height, void* data) final;

		virtual bool IsRaytracingSupportedImpl() final;

		virtual void ClearColorImpl(const Color& color) final;
		virtual void ClearDepthImpl(float depth) final;
		virtual void WaitForFrameImpl() final;
		virtual void SwapBuffersImpl() final;

		virtual void SetViewportImpl(int x, int y, int width, int height) final;
		virtual void SetScissorRectImpl(int x, int y, int width, int height) final;
		virtual void ResizeBackbufferImpl(int width, int height) final;

		virtual uint32_t GetViewCountImpl() final;
		virtual void SetViewCountImpl(uint32_t count) final;
		virtual void SetDepthBiasImpl(uint32_t bias, float slopeBias) final;

		virtual bool CreateVertexShaderImpl(const ByteData& vertexData, GfxVertexShader*& shader) final;
		virtual bool CreateGeometryShaderImpl(const ByteData& geometryData, GfxGeometryShader*& shader) final;
		virtual bool CreateFragmentShaderImpl(const ByteData& fragmentData, GfxFragmentShader*& shader) final;
		virtual bool CreateComputeShaderImpl(const ByteData& computeData, GfxComputeShader*& shader) final;
		virtual bool CreateRayTracingShaderImpl(const ByteData& rayTracingData, GfxRayTracingShader*& shader) final;
		virtual bool CreateBufferImpl(const BufferProperties& properties, GfxBuffer*& buffer) final;
		virtual bool CreateTextureImpl(const TextureProperties& properties, GfxTexture*& texture) final;
		virtual bool CreateBottomLevelAccelerationStructureImpl(const BottomLevelAccelerationStructureProperties& properties, GfxBottomLevelAccelerationStructure*& accelerationStructure) final;
		virtual bool CreateTopLevelAccelerationStructureImpl(GfxTopLevelAccelerationStructure*& accelerationStructure) final;
		
		virtual void CopyImpl(GfxTexture* source, GfxTexture* target) final;
		virtual void CopyImpl(GfxTexture* source, GfxTexture* target, const Rectangle& area) final;
		virtual void CopyImpl(GfxTexture* source, GfxTexture* target, const Vector2Int& offset, const Rectangle& area) final;
		virtual void CopyImpl(GfxTexture* source, GfxTexture* target, uint32_t sourceSlice, uint32_t targetSlice, uint32_t mipLevel) final;

		virtual void SetRenderTargetImpl(GfxTexture** renderTextures, uint32_t renderTexturesCount, GfxTexture* depthStencilTexture, uint32_t arraySlice, uint32_t mipLevel) final;
		virtual void SetGlobalBufferImpl(size_t id, GfxBuffer* buffer) final;
		virtual void SetGlobalTextureImpl(size_t id, GfxTexture* texture, uint32_t mip) final;
		virtual void DrawImpl(const GfxDrawingOperation& operation) final;

		virtual void DispatchImpl(ComputeShader* shader, uint32_t kernelIndex, uint32_t threadGroupsX, uint32_t threadGroupsY, uint32_t threadGroupsZ) final;
		virtual void DispatchRaysImpl(RayTracingShader* shader, GfxTopLevelAccelerationStructure* accelerationStructure, uint32_t width, uint32_t height, uint32_t depth) final;
		
		virtual Matrix GetGPUMatrixImpl(const Matrix& matrix) const final;

	public:
		ID3D11Device* GetDevice();
		ID3D11DeviceContext* GetDeviceContext();
		HWND GetHwnd();

	private:
		bool InitializeDirectX(HWND hwnd, int width, int height);

		void Clear();

		ID3D11RasterizerState* GetRasterizerState(CullMode mode, uint32_t depthBias, float slopeDepthBias, bool isCounterClockwise, bool isSolid);
		ID3D11BlendState* GetBlendState(BlendMode blendSrcColor, BlendMode blendSrcAlpha, BlendMode blendDstColor, BlendMode blendDstAlpha);
		ID3D11DepthStencilState* GetDepthStencilState(ZTest zTest, ZWrite zWrite);
		ID3D11SamplerState* GetSamplerState(WrapMode wrapMode, FilterMode filterMode);

		static const uint32_t BINDED_TARGET_COUNT = 6;

		struct BindedBuffer
		{
			size_t id;
			uint32_t index;
		};

		struct BindedTexture
		{
			size_t id;
			uint32_t index;
			uint32_t mip;
		};

		HWND m_Hwnd;

		ComPtr<ID3D11Device> m_Device;
		ComPtr<ID3D11DeviceContext> m_DeviceContext;
		ComPtr<IDXGISwapChain> m_SwapChain;
		ComPtr<ID3D11RenderTargetView> m_BackbufferRenderTargetView;
		HANDLE m_FrameLatencyWaitHandle;

		List<std::pair<uint64_t, ComPtr<ID3D11RasterizerState>>> m_RasterizerStates;
		List<std::pair<uint64_t, ComPtr<ID3D11DepthStencilState>>> m_DepthStencilStates;
		List<std::pair<uint64_t, ComPtr<ID3D11BlendState>>> m_BlendStates;
		List<std::pair<uint64_t, ComPtr<ID3D11SamplerState>>> m_SamplerStates;

		GfxTextureDX11* m_BindedRenderTargets[BINDED_TARGET_COUNT];
		GfxTextureDX11* m_BindedDepthStencil;
		List<BindedBuffer> m_BindedBuffers;
		List<BindedTexture> m_BindedTextures;
		ID3D11ShaderResourceView* m_EmptyShaderResourceViews[16];
		ID3D11SamplerState* m_EmptySamplers[16];
		ID3D11UnorderedAccessView* m_EmptyUnorderedAccessViews[8];

		ID3D11InputLayout* m_InputLayout = nullptr;
		GfxRenderStateDX11 m_RenderState = {};
		GfxRenderStateCacheDX11 m_StateCache;
		GfxComputeRenderStateDX11 m_ComputeRenderState = {};
		GfxComputeRenderStateCacheDX11 m_ComputeStateCache;

		GfxBufferDX11* m_VertexBuffer = nullptr;
		GfxBufferDX11* m_IndexBuffer = nullptr;
		GfxBufferDX11* m_InstanceBuffer = nullptr;
		uint32_t m_InstanceOffset = 0;

		uint32_t m_ViewCount = 1;
		uint32_t m_DepthBias = 0;
		float m_SlopeDepthBias = 0;
		Topology m_Topology = (Topology)-1;

		friend class GfxRenderStateCacheDX11;
		friend class GfxComputeRenderStateCacheDX11;
	};
}