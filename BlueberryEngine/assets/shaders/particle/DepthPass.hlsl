#ifndef PARTICLE_DEPTH_PASS_INCLUDED
#define PARTICLE_DEPTH_PASS_INCLUDED

struct Attributes
{
	float3 positionOS : POSITION;
	float3 normalOS : NORMAL;
	float4 tangentOS : TANGENT;
	float2 texcoord : TEXCOORD0;
	VERTEX_INPUT_INSTANCE_ID
};

struct Varyings
{
	float4 positionCS : SV_POSITION;
	float3 normalWS : TEXCOORD0;
	float3 tangentWS : TEXCOORD1;
	float3 bitangentWS : TEXCOORD2;
	float2 texcoord : TEXCOORD3;
	VERTEX_OUTPUT_VIEW_INDEX
};

Varyings ParticleVertex(Attributes input)
{
	Varyings output;
	SETUP_INSTANCE_ID(input);
	SETUP_OUTPUT_VIEW_INDEX(output);

	output.positionCS = TransformObjectToClip(input.positionOS);
	output.normalWS = TransformObjectToWorldNormal(input.normalOS);
	output.tangentWS = TransformObjectToWorldDirection(input.tangentOS.xyz);
	output.bitangentWS = cross(output.normalWS, output.tangentWS) * input.tangentOS.w;
	output.texcoord = input.texcoord;

	return output;
}

void ParticleFragment(Varyings input)
{
	SETUP_INPUT_VIEW_INDEX(input);

#if (ALPHACLIP)
	SurfaceData surfaceData;
	InitializeSurfaceData(input.texcoord, surfaceData);
	clip(surfaceData.alpha - ALPHA_THRESHOLD);
#endif
}

#endif
