#ifndef MESH_MOTION_VECTORS_PASS_INCLUDED
#define MESH_MOTION_VECTORS_PASS_INCLUDED

struct Attributes
{
	float3 positionOS : POSITION;
#if (ALPHACLIP)
	float2 texcoord : TEXCOORD0;
#endif
#if (SKINNING)
	float3 previousPositionOS : TEXCOORD3;
#endif
	VERTEX_INPUT_INSTANCE_ID
};

struct Varyings
{
	float4 positionCS : SV_POSITION;
	float3 positionWS : TEXCOORD0;
	float3 previousPositionWS : TEXCOORD1;
#if (ALPHACLIP)
	float2 texcoord : TEXCOORD2;
#endif
	VERTEX_OUTPUT_VIEW_INDEX
};

Varyings MeshVertex(Attributes input)
{
	Varyings output;
	SETUP_INSTANCE_ID(input);
	SETUP_OUTPUT_VIEW_INDEX(output);

	float3 positionOS = input.positionOS;
#if (SKINNING)
	float3 previousPositionOS = input.previousPositionOS;
#else
	float3 previousPositionOS = input.positionOS;
#endif

	float3 positionWS = TransformObjectToWorld(positionOS);
	float3 previousPositionWS = TransformObjectToPreviousWorld(previousPositionOS);
	output.positionCS = TransformWorldToClip(positionWS);
	output.positionWS = positionWS;
	output.previousPositionWS = previousPositionWS;
#if (ALPHACLIP)
	output.texcoord = input.texcoord;
#endif
	return output;
}

float3 MeshFragment(Varyings input) : SV_Target
{
	SETUP_INPUT_VIEW_INDEX(input);

#if (ALPHACLIP)
	SurfaceData surfaceData;
	InitializeSurfaceData(input.texcoord, surfaceData);
	clip(surfaceData.alpha - ALPHA_THRESHOLD);
#endif

	float4 positionCS = mul(VIEW_PROJECTION_MATRIX, float4(input.positionWS, 1.0f));
	float4 previousPositionCS = mul(PREVIOUS_VIEW_PROJECTION_MATRIX, float4(input.previousPositionWS, 1.0f));
	float2 uv = float2(positionCS.x / positionCS.w * 0.5f + 0.5f, 0.5f - positionCS.y / positionCS.w * 0.5f);
	float2 previousUV = float2(previousPositionCS.x / previousPositionCS.w * 0.5f + 0.5f, 0.5f - previousPositionCS.y / previousPositionCS.w * 0.5f);
	float viewZ = mul(VIEW_MATRIX, float4(input.positionWS, 1.0f)).z;
	float3 previousNDC = previousPositionCS.xyz / previousPositionCS.w;
	float previousViewZ = TransformClipToView(previousNDC).z;

	return float3(previousUV - uv, previousViewZ - viewZ);
}

#endif
