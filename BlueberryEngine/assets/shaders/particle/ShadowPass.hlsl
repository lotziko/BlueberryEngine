#ifndef PARTICLE_DEPTH_PASS_INCLUDED
#define PARTICLE_DEPTH_PASS_INCLUDED

struct Attributes
{
	float3 positionOS : POSITION;
#if (ALPHACLIP)
	float2 texcoord : TEXCOORD0;
#endif
	VERTEX_INPUT_INSTANCE_ID
};

struct Varyings
{
	float4 positionCS : SV_POSITION;
#if (ALPHACLIP)
	float2 texcoord : TEXCOORD0;
#endif
};

Varyings ParticleVertex(Attributes input)
{
	SETUP_INSTANCE_ID(input);

	Varyings output;
	output.positionCS = TransformObjectToClip(input.positionOS);
#if (ALPHACLIP)
	output.texcoord = input.texcoord;
#endif
	return output;
}

void ParticleFragment(Varyings input)
{
#if (ALPHACLIP)
	SurfaceData surfaceData;
	InitializeSurfaceData(input.texcoord, surfaceData);
	clip(surfaceData.alpha - ALPHA_THRESHOLD);
#endif		
}

#endif
