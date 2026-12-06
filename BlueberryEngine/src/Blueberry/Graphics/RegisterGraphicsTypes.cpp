#include "RegisterGraphicsTypes.h"

#include "Blueberry\Core\ClassDB.h"

#include "Blueberry\Graphics\Texture.h"
#include "Blueberry\Graphics\Texture2D.h"
#include "Blueberry\Graphics\TextureCube.h"
#include "Blueberry\Graphics\TextureCubeArray.h"
#include "Blueberry\Graphics\Texture3D.h"
#include "Blueberry\Graphics\Mesh.h"
#include "Blueberry\Graphics\Shader.h"
#include "Blueberry\Graphics\ComputeShader.h"
#include "Blueberry\Graphics\RayTracingShader.h"
#include "Blueberry\Graphics\Material.h"
#include "Blueberry\Graphics\Font.h"

namespace Blueberry
{
	void RegisterGraphicsTypes()
	{
		REGISTER_ABSTRACT_CLASS(Texture);
		REGISTER_CLASS(Texture2D);
		REGISTER_CLASS(TextureCube);
		REGISTER_CLASS(TextureCubeArray);
		REGISTER_CLASS(Texture3D);
		REGISTER_DATA_CLASS(SubMeshData);
		REGISTER_CLASS(Mesh);
		REGISTER_DATA_CLASS(PropertyData);
		REGISTER_DATA_CLASS(PassData);
		REGISTER_DATA_CLASS(ShaderData);
		REGISTER_CLASS(Shader);
		REGISTER_DATA_CLASS(KernelData);
		REGISTER_DATA_CLASS(ComputeShaderData);
		REGISTER_CLASS(ComputeShader);
		REGISTER_DATA_CLASS(RayTracingShaderData);
		REGISTER_CLASS(RayTracingShader);
		REGISTER_DATA_CLASS(TextureData);
		REGISTER_DATA_CLASS(IntegerData);
		REGISTER_DATA_CLASS(FloatData);
		REGISTER_CLASS(Material);
		REGISTER_CLASS(Font);
	}
}
