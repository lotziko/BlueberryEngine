#pragma once

namespace Blueberry
{
	class Shader;

	class DefaultShaders
	{
	public:
		static void Initialize();

		static Shader* GetSkybox();
		static Shader* GetParticleLit();
		static Shader* GetParticleUnlit();

	private:
		static Shader* s_SkyboxShader;
		static Shader* s_ParticleLitShader;
		static Shader* s_ParticleUnlitShader;
	};
}