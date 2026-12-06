#ifndef MESH_LIT_DEFERRED_PASS_INCLUDED
#define MESH_LIT_DEFERRED_PASS_INCLUDED

struct Attributes
{
	float3 positionOS : POSITION;
	float3 normalOS	: NORMAL;
	float4 tangentOS : TANGENT;
	float2 texcoord : TEXCOORD0;
#if (LIGHTMAP)
	float3 texcoordLightmap : TEXCOORD1;
#endif
	VERTEX_INPUT_INSTANCE_ID
};

struct Varyings
{
	float4 positionCS : SV_POSITION;
	float3 positionWS : TEXCOORD0;
	float3 normalWS : TEXCOORD1;
	float3 tangentWS : TEXCOORD2;
	float3 bitangentWS : TEXCOORD3;
	float2 texcoord : TEXCOORD4;
#if (LIGHTMAP)
	centroid float2 texcoordLightmap : TEXCOORD5;
#endif
	VERTEX_OUTPUT_VIEW_INDEX
};

Varyings MeshLitVertex(Attributes input)
{
	Varyings output;
	SETUP_INSTANCE_ID(input);
	SETUP_OUTPUT_VIEW_INDEX(output);

	output.positionWS = TransformObjectToWorld(input.positionOS);
	output.positionCS = TransformWorldToClip(output.positionWS);
	output.normalWS = TransformObjectToWorldNormal(input.normalOS);
	output.tangentWS = TransformObjectToWorldDirection(input.tangentOS.xyz);
	output.bitangentWS = cross(output.normalWS, output.tangentWS) * input.tangentOS.w;
	output.texcoord = input.texcoord;
#if (LIGHTMAP)
	output.texcoordLightmap = GetLightmapChartTexcoord(input.texcoordLightmap);
#endif
	return output;
}

GBufferData MeshLitFragment(Varyings input)
{
	SETUP_INPUT_VIEW_INDEX(input);

	SurfaceData surfaceData;
	InitializeSurfaceData(input.texcoord, surfaceData);

#if (ALPHACLIP)
	clip(surfaceData.alpha - 0.125);
#endif

	GBufferData gBufferData;
	gBufferData.color.rgb = surfaceData.albedo;
	gBufferData.normalWS.xy = EncodeNormalOctahedral(NormalTSToNormalWS(ReconstructNormal(surfaceData.normalTS * 2.0 - 1.0), input.normalWS, input.tangentWS, input.bitangentWS));
	gBufferData.orm.rgb = float3(surfaceData.occlusion, AdjustRoughnessByGeometricNormal(surfaceData.roughness, input.normalWS), surfaceData.metallic);
	
#if (LIGHTMAP)
	gBufferData.bakedGI.rgb = SampleLightmap(input.texcoordLightmap);
#else
	gBufferData.bakedGI.rgb = _AmbientLightColor.rgb;
#endif

	return gBufferData;
}

#endif
