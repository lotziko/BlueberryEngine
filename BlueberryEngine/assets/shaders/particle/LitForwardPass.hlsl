#ifndef PARTICLE_LIT_FORWARD_PASS_INCLUDED
#define PARTICLE_LIT_FORWARD_PASS_INCLUDED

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

void InitializeInputData(Varyings input, float3 normalTS, out InputData outInputData)
{
	outInputData = (InputData)0;
	outInputData.positionWS = input.positionWS;
	outInputData.positionVS = TransformWorldToView(input.positionWS);
	outInputData.normalGS = input.normalWS;
	outInputData.normalWS = NormalTSToNormalWS(ReconstructNormal(normalTS * 2.0 - 1.0), input.normalWS, input.tangentWS, input.bitangentWS);
	outInputData.viewDirectionWS = GetNormalizedViewDirectionWS(input.positionWS);
	outInputData.normalizedScreenSpaceUV = GetNormalizedScreenSpaceUV(input.positionCS);
	outInputData.renderTargetUV = GetRenderTargetUV(input.positionCS);
	outInputData.bakedGI = _AmbientLightColor.rgb;
}

float4 ParticleFragment(Varyings input) : SV_TARGET
{
	SETUP_INPUT_VIEW_INDEX(input);

	SurfaceData surfaceData;
	InitializeSurfaceData(input.texcoord, surfaceData);
	surfaceData.albedo *= input.color;
	surfaceData.roughness = AdjustRoughnessByGeometricNormal(surfaceData.roughness, input.normalWS);

#if (ALPHACLIP)
	clip(surfaceData.alpha - ALPHA_THRESHOLD);
#endif

	InputData inputData;
	InitializeInputData(input, surfaceData.normalTS, inputData);

	float4 color = float4(CalculatePBR(surfaceData, inputData), surfaceData.alpha);
	color = ApplyVolumetricFog(color, inputData.normalizedScreenSpaceUV, input.positionCS.z);
	return color;
}

#endif
