Shader
{
	Pass
	{
		Blend One Zero
		ZWrite On
		Cull None

		HLSLBEGIN
		#pragma vertex SpriteObjectPickerVertex
		#pragma fragment SpriteObjectPickerFragment

		#include "Core.hlsl"

		struct Attributes
		{
			float3 positionOS : POSITION;
			float4 color : COLOR;
			float2 texcoord : TEXCOORD0;
		};

		struct Varyings
		{
			float4 positionCS : SV_POSITION;
			float4 color : COLOR;
			float2 texcoord : TEXCOORD0;
		};

		Varyings SpriteObjectPickerVertex(Attributes input)
		{
			Varyings output;
			output.positionCS = mul(VIEW_PROJECTION_MATRIX, float4(input.positionOS, 1.0f));
			output.color = input.color;
			output.texcoord = input.texcoord;
			return output;
		}

		TEXTURE2D(_BaseMap);	SAMPLER(_BaseMap_Sampler);
		
		float4 SpriteObjectPickerFragment(Varyings input) : SV_TARGET
		{
			float4 color = SAMPLE_TEXTURE2D(_BaseMap, _BaseMap_Sampler, input.texcoord);
			clip(color.a - ALPHA_THRESHOLD);
			return input.color;
		}
		HLSLEND
	}
}