#include "Blueberry\Graphics\DefaultShaders.h"

#include "Blueberry\Graphics\Shader.h"
#include "Blueberry\Assets\AssetLoader.h"
#include "Blueberry\Core\ObjectDB.h"

namespace Blueberry
{
	Shader* DefaultShaders::s_SkyboxShader = nullptr;
	Shader* DefaultShaders::s_ParticleLitShader = nullptr;
	Shader* DefaultShaders::s_ParticleUnlitShader = nullptr;

	void DefaultShaders::Initialize()
	{
		GetSkybox();
		GetParticleLit();
		GetParticleUnlit();
	}

	Shader* DefaultShaders::GetSkybox()
	{
		if (s_SkyboxShader == nullptr)
		{
			Shader* shader = static_cast<Shader*>(AssetLoader::Load("assets/shaders/Skybox.shader"));
			if (shader == nullptr)
			{
				BB_ERROR("Failed to load skybox shader.")
				return false;
			}
			shader->SetName("Skybox");
			s_SkyboxShader = shader;
		}
		return s_SkyboxShader;
	}

	Shader* DefaultShaders::GetParticleLit()
	{
		if (s_ParticleLitShader == nullptr)
		{
			Shader* shader = static_cast<Shader*>(AssetLoader::Load("assets/shaders/particle/ParticleLit.shader"));
			if (shader == nullptr)
			{
				BB_ERROR("Failed to load particle lit shader.")
				return false;
			}
			shader->SetName("ParticleLit");
			s_ParticleLitShader = shader;
		}
		return s_ParticleLitShader;
	}

	Shader* DefaultShaders::GetParticleUnlit()
	{
		if (s_ParticleUnlitShader == nullptr)
		{
			Shader* shader = static_cast<Shader*>(AssetLoader::Load("assets/shaders/particle/ParticleUnlit.shader"));
			if (shader == nullptr)
			{
				BB_ERROR("Failed to load particle unlit shader.")
				return false;
			}
			shader->SetName("ParticleUnlit");
			s_ParticleUnlitShader = shader;
		}
		return s_ParticleUnlitShader;
	}
}
