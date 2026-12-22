#ifndef PARTICLE_DEFERRED_PASS_INCLUDED
#define PARTICLE_DEFERRED_PASS_INCLUDED

struct Attributes
{
	float3 positionOS : POSITION;
	float3 normalOS	: NORMAL;
	float4 tangentOS : TANGENT;
	float4 color : COLOR;
	float2 texcoord : TEXCOORD0;
	VERTEX_INPUT_INSTANCE_ID
};

struct Varyings
{
	float4 positionCS : SV_POSITION;
	float3 positionWS : TEXCOORD0;
	float3 normalWS : TEXCOORD1;
	float3 tangentWS : TEXCOORD2;
	float3 bitangentWS : TEXCOORD3;
	float4 color : TEXCOORD4;
	float2 texcoord : TEXCOORD5;
	VERTEX_OUTPUT_VIEW_INDEX
};

Varyings ParticleVertex(Attributes input)
{
	Varyings output;
	SETUP_INSTANCE_ID(input);
	SETUP_OUTPUT_VIEW_INDEX(output);

	output.positionWS = TransformObjectToWorld(input.positionOS);
	output.positionCS = TransformWorldToClip(output.positionWS);
	output.normalWS = TransformObjectToWorldNormal(input.normalOS);
	output.tangentWS = TransformObjectToWorldDirection(input.tangentOS.xyz);
	output.bitangentWS = cross(output.normalWS, output.tangentWS) * input.tangentOS.w;
	output.color = input.color;
	output.texcoord = input.texcoord;
	return output;
}

GBufferData ParticleFragment(Varyings input)
{
	SETUP_INPUT_VIEW_INDEX(input);

	SurfaceData surfaceData;
	InitializeSurfaceData(input.texcoord, surfaceData);

#if (ALPHACLIP)
	clip(surfaceData.alpha - ALPHA_THRESHOLD);
#endif

	GBufferData gBufferData;
	gBufferData.color.rgb = surfaceData.albedo * input.color;
	gBufferData.normalWS.xy = EncodeNormalOctahedral(NormalTSToNormalWS(ReconstructNormal(surfaceData.normalTS * 2.0 - 1.0), input.normalWS, input.tangentWS, input.bitangentWS));
	gBufferData.orm.rgb = float3(surfaceData.occlusion, AdjustRoughnessByGeometricNormal(surfaceData.roughness, input.normalWS), surfaceData.metallic);
	gBufferData.bakedGI.rgb = _AmbientLightColor.rgb;

	return gBufferData;
}

#endif
