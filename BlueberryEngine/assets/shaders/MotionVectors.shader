Shader
{
	Pass
	{
		Blend One Zero
		ZWrite Off
		Cull None

		HLSLBEGIN
		#pragma vertex MotionVectorsVertex
		#pragma fragment MotionVectorsFragment

		#include "Core.hlsl"

		struct Attributes
		{
			float3 positionOS : POSITION;
			float2 texcoord : TEXCOORD0;
		};

		struct Varyings
		{
			float4 positionCS : SV_POSITION;
			float2 texcoord : TEXCOORD0;
		};

		TEXTURE2D(_ScreenDepthStencilTexture);	SAMPLER(_ScreenDepthStencilTexture_Sampler);

		Varyings MotionVectorsVertex(Attributes input)
		{
			Varyings output;
			output.positionCS = float4(input.positionOS, 1.0f);
			output.texcoord = input.texcoord;
			return output;
		}

		float3 MotionVectorsFragment(Varyings input) : SV_TARGET
		{
			float depth = SAMPLE_TEXTURE2D(_ScreenDepthStencilTexture, _ScreenDepthStencilTexture_Sampler, GetRenderTargetUV(input.positionCS)).r;
			
			float3 positionCS = float3(float2(input.texcoord.x, 1.0f - input.texcoord.y) * 2.0f - 1.0f, depth);
			float3 positionWS = TransformClipToWorld(positionCS);
			float4 previousPositionCS = mul(PREVIOUS_VIEW_PROJECTION_MATRIX, float4(positionWS, 1.0f));

			if (depth >= 1.0f)
			{
				return 0.0f;
			}

			float2 uv = input.texcoord;
			float2 previousUV = float2(previousPositionCS.x / previousPositionCS.w * 0.5f + 0.5f, 0.5f - previousPositionCS.y / previousPositionCS.w * 0.5f);
			float viewZ = TransformClipToView(positionCS).z;
			float previousViewZ = previousPositionCS.w;	// Perspective only

			return float3(previousUV - uv, previousViewZ - viewZ);
		}
		HLSLEND
	}
}
