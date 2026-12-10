#ifndef MACROS_INCLUDED
#define MACROS_INCLUDED

static uint _ViewIndex;
static uint _RenderInstanceId;

#if (MULTIVIEW)

#define VIEW_INDEX							_ViewIndex
#define VERTEX_INPUT_INSTANCE_ID			uint instanceID : SV_InstanceID; \
											uint renderInstanceID : RENDER_INSTANCE;
#define VERTEX_OUTPUT_VIEW_INDEX			uint renderTargetIndex : SV_RenderTargetArrayIndex;
#define SETUP_INSTANCE_ID(input)			_ViewIndex = input.instanceID % _ViewCount.x; _RenderInstanceId = input.renderInstanceID - (input.instanceID / _ViewCount.x + _ViewIndex)
#define SETUP_OUTPUT_VIEW_INDEX(output)		output.renderTargetIndex = _ViewIndex
#define SETUP_INPUT_VIEW_INDEX(input)		_ViewIndex = input.renderTargetIndex

#else

#define VIEW_INDEX							0
#define VERTEX_INPUT_INSTANCE_ID			uint renderInstanceID : RENDER_INSTANCE;
#define VERTEX_OUTPUT_VIEW_INDEX
#define SETUP_INSTANCE_ID(input)			_RenderInstanceId = input.renderInstanceID
#define SETUP_OUTPUT_VIEW_INDEX(output)
#define SETUP_INPUT_VIEW_INDEX(input)

#endif

#define OBJECT_TO_WORLD_MATRIX				_PerDrawData[_RenderInstanceId].modelMatrix
#define PREVIOUS_OBJECT_TO_WORLD_MATRIX		_PerDrawData[_RenderInstanceId].previousModelMatrix
#define WORLD_TO_OBJECT_MATRIX				_PerDrawData[_RenderInstanceId].normalMatrix
#define LIGHTMAP_CHART_OFFSET				_PerDrawData[_RenderInstanceId].lightmapChartOffset
#define VIEW_MATRIX							_ViewMatrix[_ViewIndex]
#define PROJECTION_MATRIX					_ProjectionMatrix[_ViewIndex]
#define VIEW_PROJECTION_MATRIX				_ViewProjectionMatrix[_ViewIndex]
#define INVERSE_VIEW_MATRIX					_InverseViewMatrix[_ViewIndex]
#define INVERSE_PROJECTION_MATRIX			_InverseProjectionMatrix[_ViewIndex]
#define INVERSE_VIEW_PROJECTION_MATRIX		_InverseViewProjectionMatrix[_ViewIndex]
#define PREVIOUS_VIEW_PROJECTION_MATRIX		_PreviousViewProjectionMatrix[_ViewIndex]
#define CAMERA_POSITION_WS					_CameraPositionWS.xyz
#define CAMERA_FORWARD_DIRECTION_WS			_CameraForwardDirectionWS.xyz
#define CAMERA_SIZE_INV_SIZE				_CameraSizeInvSize
#define CAMERA_COLOR						_CameraColor
#define RENDER_TARGET_SIZE_INV_SIZE			_RenderTargetSizeInvSize


#define TEXTURE2D(textureName)							Texture2D textureName
#define TEXTURE2D_UINT(textureName)						Texture2D<uint> textureName
#define TEXTURE2D_MSAA(textureName, samples)			Texture2DMS<float4, samples> textureName
#define TEXTURE2D_MSAA_FLOAT(textureName, samples)		Texture2DMS<float, samples> textureName
#define TEXTURE2D_ARRAY(textureName)					Texture2DArray textureName
#define TEXTURE2D_ARRAY_UINT(textureName)				Texture2DArray<uint> textureName
#define TEXTURE2D_ARRAY_MSAA(textureName, samples)		Texture2DMSArray<float4, samples> textureName
#define TEXTURE2D_ARRAY_MSAA_FLOAT(textureName, samples)Texture2DMSArray<float, samples> textureName
#define TEXTURECUBE(textureName)						TextureCube textureName
#define TEXTURECUBE_ARRAY(textureName)					TextureCubeArray textureName
#define TEXTURE3D(textureName)							Texture3D textureName

#define SAMPLER(samplerName)							SamplerState samplerName
#define SAMPLER_CMP(samplerName)						SamplerComparisonState samplerName

#define SAMPLE_TEXTURE2D(textureName, samplerName, coord2)							textureName.Sample(samplerName, coord2)
#define SAMPLE_TEXTURE2D_LOD(textureName, samplerName, coord2, lod)					textureName.SampleLevel(samplerName, coord2, lod)
#define SAMPLE_TEXTURE2D_SHADOW(textureName, samplerName, coord2, depth)			textureName.SampleCmpLevelZero(samplerName, coord2, depth)
#define SAMPLE_TEXTURE2D_ARRAY(textureName, samplerName, coord2, index)				textureName.Sample(samplerName, float3(coord2, index))
#define SAMPLE_TEXTURE2D_ARRAY_LOD(textureName, samplerName, coord2, index, lod)	textureName.SampleLevel(samplerName, float3(coord2, index), lod)
#define LOAD_TEXTURE2D(textureName, coord2)											textureName.Load(uint3(coord2, 0))
#define LOAD_TEXTURE2D_MSAA(textureName, uv, sampleIndex)							textureName.Load(uv, sampleIndex)
#define LOAD_TEXTURE2D_ARRAY(textureName, uv, index)								textureName.Load(uint4(uv, index, 0))
#define LOAD_TEXTURE2D_ARRAY_MSAA(textureName, uv, index, sampleIndex)				textureName.Load(uint3(uv, index), sampleIndex)
#define LOAD_TEXTURE3D(textureName, coord3)											textureName.Load(uint4(coord3, 0))
#define SAMPLE_TEXTURECUBE(textureName, samplerName, coord3)						textureName.Sample(samplerName, coord3)
#define SAMPLE_TEXTURECUBE_LOD(textureName, samplerName, coord3, lod)				textureName.SampleLevel(samplerName, coord3, lod)
#define SAMPLE_TEXTURECUBE_ARRAY_LOD(textureName, samplerName, coord3, index, lod)	textureName.SampleLevel(samplerName, float4(coord3, index), lod)
#define SAMPLE_TEXTURE3D(textureName, samplerName, coord3)							textureName.Sample(samplerName, coord3)
#define SAMPLE_TEXTURE3D_LOD(textureName, samplerName, coord3, lod)					textureName.SampleLevel(samplerName, coord3, lod)

#if (MULTIVIEW)

#define TEXTURE2D_X(textureName)										TEXTURE2D_ARRAY(textureName)
#define TEXTURE2D_X_UINT(textureName)									TEXTURE2D_ARRAY_UINT(textureName)
#define TEXTURE2D_X_MSAA(textureName, samples)							TEXTURE2D_ARRAY_MSAA(textureName, samples)
#define TEXTURE2D_X_MSAA_FLOAT(textureName, samples)					TEXTURE2D_ARRAY_MSAA_FLOAT(textureName, samples)
#define SAMPLE_TEXTURE2D_X(textureName, samplerName, coord2)			SAMPLE_TEXTURE2D_ARRAY(textureName, samplerName, coord2, VIEW_INDEX)
#define SAMPLE_TEXTURE2D_X_LOD(textureName, samplerName, coord2, lod)	SAMPLE_TEXTURE2D_ARRAY_LOD(textureName, samplerName, coord2, VIEW_INDEX, lod)
#define LOAD_TEXTURE2D_X(textureName, uv)								LOAD_TEXTURE2D_ARRAY(textureName, uv, VIEW_INDEX)
#define LOAD_TEXTURE2D_X_MSAA(textureName, uv, sampleIndex)				LOAD_TEXTURE2D_ARRAY_MSAA(textureName, uv, VIEW_INDEX, sampleIndex)

#else

#define TEXTURE2D_X(textureName)										TEXTURE2D(textureName)
#define TEXTURE2D_X_UINT(textureName)									TEXTURE2D_UINT(textureName)
#define TEXTURE2D_X_MSAA(textureName, samples)							TEXTURE2D_MSAA(textureName, samples)
#define TEXTURE2D_X_MSAA_FLOAT(textureName, samples)					TEXTURE2D_MSAA_FLOAT(textureName, samples)
#define SAMPLE_TEXTURE2D_X(textureName, samplerName, coord2)			SAMPLE_TEXTURE2D(textureName, samplerName, coord2)
#define SAMPLE_TEXTURE2D_X_LOD(textureName, samplerName, coord2, lod)	SAMPLE_TEXTURE2D_LOD(textureName, samplerName, coord2, lod)
#define LOAD_TEXTURE2D_X(textureName, uv)								LOAD_TEXTURE2D(textureName, uv)
#define LOAD_TEXTURE2D_X_MSAA(textureName, uv, sampleIndex)				LOAD_TEXTURE2D_MSAA(textureName, uv, sampleIndex)

#endif

#if (BINDLESS)

float4 SampleTexture2D(uint textureIndex, uint samplerIndex, float2 uv)
{
	Texture2D<float4> texture = ResourceDescriptorHeap[textureIndex];
	SamplerState sampler = SamplerDescriptorHeap[samplerIndex];
	return texture.Sample(sampler, uv);
}

#define MATERIAL_BEGIN													cbuffer PerMaterialData {
#define MATERIAL_END													}
#define FIELDS_BEGIN
#define FIELDS_END
#define TEXTURES_BEGIN
#define TEXTURES_END
#define FIELD_MATERIAL(fieldType, fieldName)							fieldType fieldName;
#define TEXTURE2D_MATERIAL(textureName)									uint textureName##_Bindless
#define SAMPLER_MATERIAL(samplerName)									uint samplerName##_Bindless
#define SAMPLE_TEXTURE2D_MATERIAL(textureName, samplerName, coord2)		SampleTexture2D(textureName##_Bindless, samplerName##_Bindless, coord2)

#else

#define MATERIAL_BEGIN
#define MATERIAL_END
#define FIELDS_BEGIN													cbuffer PerMaterialData {
#define FIELDS_END														}
#define TEXTURES_BEGIN
#define TEXTURES_END
#define FIELD_MATERIAL(fieldType, fieldName)							fieldType fieldName;
#define TEXTURE2D_MATERIAL(textureName)									Texture2D textureName
#define SAMPLER_MATERIAL(samplerName)									SamplerState samplerName
#define SAMPLE_TEXTURE2D_MATERIAL(textureName, samplerName, coord2)		textureName.Sample(samplerName, coord2)

#endif

#endif