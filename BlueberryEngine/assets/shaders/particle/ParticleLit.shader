Shader
{
	Properties
	{
		Texture2D _BaseMap = "white"
		Float _Roughness = 1.0
		Integer _SrcBlendMode = 0
		Integer _DstBlendMode = 1
	}

	HLSLINCLUDE
	#include "Core.hlsl"

	MATERIAL_BEGIN
	TEXTURES_BEGIN
	TEXTURE2D_MATERIAL(_BaseMap);	SAMPLER_MATERIAL(_BaseMap_Sampler);
	TEXTURES_END
	FIELDS_BEGIN
	FIELD_MATERIAL(float, _Roughness)
	FIELDS_END
	MATERIAL_END

	void InitializeSurfaceData(float2 uv, out SurfaceData outSurfaceData)
	{
		outSurfaceData = (SurfaceData)0;
		float4 color = SAMPLE_TEXTURE2D_MATERIAL(_BaseMap, _BaseMap_Sampler, uv);
		outSurfaceData.albedo = color.rgb;
		outSurfaceData.alpha = color.a;
		outSurfaceData.metallic = 0;
		outSurfaceData.roughness = _Roughness;
		outSurfaceData.normalTS = float3(0.5, 0.5, 1.0);
		outSurfaceData.emission = 0;
		outSurfaceData.occlusion = 1;
	}
	HLSLEND

	Pass
	{
		Name "Forward"
		
		Blend [_SrcBlendMode] [_DstBlendMode]
		ZTest Greater
		ZWrite Off
		Cull Back

		HLSLBEGIN
		#pragma vertex ParticleVertex
		#pragma fragment ParticleFragment
		
		#pragma keyword_global_fragment SHADOWS
		#pragma keyword_global_fragment SCREEN_REFLECTIONS REFLECTION_PROBES

		#include "particle/LitForwardPass.hlsl"

		HLSLEND
	}
	Pass
	{
		Name "Deferred"

		Blend One Zero
		ZWrite On
		Cull Back

		HLSLBEGIN
		#pragma vertex ParticleVertex
		#pragma fragment ParticleFragment

		#pragma keyword_local_fragment ALPHACLIP

		#include "particle/DeferredPass.hlsl"

		HLSLEND
	}
	Pass
	{
		Name "Depth"

		Blend One Zero
		ZWrite On
		Cull Back

		HLSLBEGIN
		#pragma vertex ParticleVertex
		#pragma fragment ParticleFragment

		#pragma keyword_local_fragment ALPHACLIP

		#include "particle/DepthPass.hlsl"

		HLSLEND
	}
	Pass
	{
		Name "Shadow"

		Blend One Zero
		ZWrite On
		Cull Back

		HLSLBEGIN
		#pragma vertex ParticleVertex
		#pragma fragment ParticleFragment

		#pragma keyword_local_vertex ALPHACLIP
		#pragma keyword_local_fragment ALPHACLIP

		#include "particle/ShadowPass.hlsl"

		HLSLEND
	}
}