#include "RenderContext.h"

#include "Blueberry\Scene\Scene.h"
#include "Blueberry\Core\Application.h"
#include "Blueberry\Core\Time.h"
#include "Blueberry\Scene\Components\Camera.h"
#include "Blueberry\Scene\Components\MeshRenderer.h"
#include "Blueberry\Scene\Components\SkinnedMeshRenderer.h"
#include "Blueberry\Scene\Components\ParticleRenderer.h"
#include "Blueberry\Scene\Components\SkyRenderer.h"
#include "Blueberry\Scene\Components\ProbeVolume.h"
#include "Blueberry\Scene\Components\ReflectionProbe.h"
#include "Blueberry\Graphics\Texture.h"
#include "Blueberry\Scene\Components\Light.h"
#include "Blueberry\Scene\Components\Canvas.h"
#include "Blueberry\Scene\Components\Transform.h"

#include "Blueberry\Graphics\Mesh.h"
#include "Blueberry\Graphics\Material.h"
#include "Blueberry\Graphics\StandardMeshes.h"
#include "Blueberry\Graphics\DefaultTextures.h"
#include "Blueberry\Graphics\DefaultMaterials.h"
#include "Blueberry\Graphics\Renderer2D.h"
#include "Blueberry\Graphics\MeshBatch.h"
#include "Blueberry\Graphics\Skinning.h"
#include "LightHelper.h"
#include "Blueberry\Graphics\GfxDevice.h"
#include "Blueberry\Graphics\GfxBuffer.h"
#include "Blueberry\Graphics\Buffers\PerCameraDataConstantBuffer.h"
#include "Blueberry\Graphics\Buffers\PerDrawDataConstantBuffer.h"
#include "Blueberry\Threading\JobSystem.h"

namespace Blueberry
{
	GfxBuffer* RenderContext::s_InstanceBuffer = nullptr;

	const uint32_t INSTANCE_BUFFER_SIZE = 1024;

	struct DrawingOperation
	{
		Matrix matrix;
		Matrix previousMatrix;
		Matrix normalMatrix;
		Mesh* mesh;
		ObjectId meshId;
		uint8_t submeshIndex;
		Material* material;
		ObjectId materialId;
		Color color;
		float distance;
		uint32_t lightmapChartOffset;
		GfxBuffer* vertexBufferOverride;
		VertexLayout* vertexLayoutOverride;
		bool isCounterClockwise;
		bool isBatched;
	};

	struct CullerInfo
	{
		Object* cullerObject;
		uint32_t index;
		SortingMode sortingMode;
		ObjectsFilter objectsFilter;
	};

	enum class GIType
	{
		None,
		Lightmap,
		Probes
	};
	
	static List<DrawingOperation> s_DrawingOperations = {};
	static CullerInfo s_LastCullerInfo = {};
	static Object* s_CurrentCuller = nullptr;
	static uint32_t s_CurrentCullerIndex = 0;
	static GIType s_CurrentGIType = GIType::None;
	static bool s_CurrentSkinning = false;
	static List<PerDrawData> s_PerDrawData = {};
	static uint32_t s_Indices[INSTANCE_BUFFER_SIZE];

	static size_t s_LightmapId = TO_HASH("LIGHTMAP");
	static size_t s_ProbesId = TO_HASH("PROBES");
	static size_t s_SkinningId = TO_HASH("SKINNING");
	static size_t s_ShadowPassId = TO_HASH("Shadow");
	static size_t s_MotionVectorsPassId = TO_HASH("MotionVectors");

	bool CompareOperationsDefault(const DrawingOperation& o1, const DrawingOperation& o2)
	{
		if (o1.materialId != o2.materialId)
		{
			return o1.materialId < o2.materialId;
		}
		if (o1.meshId != o2.meshId)
		{
			return o1.meshId < o2.meshId;
		}
		if (o1.submeshIndex != o2.submeshIndex)
		{
			return o1.submeshIndex < o2.submeshIndex;
		}
		return o1.distance < o2.distance;
	}

	bool CompareOperationsFrontToBack(const DrawingOperation& o1, const DrawingOperation& o2)
	{
		return o1.distance < o2.distance;
	}

	bool IsOpaque(RenderingMode renderingMode)
	{
		return static_cast<int32_t>(renderingMode) <= 1;
	}

	void FillPerDrawData()
	{
		s_PerDrawData.clear();
		for (uint32_t i = 0; i < s_DrawingOperations.size(); ++i)
		{
			auto& operation = s_DrawingOperations[i];
			PerDrawData perDrawData = {};
			perDrawData.modelMatrix = GfxDevice::GetGPUMatrix(operation.matrix);
			perDrawData.previousModelMatrix = GfxDevice::GetGPUMatrix(operation.previousMatrix);
			perDrawData.normalMatrix = GfxDevice::GetGPUMatrix(operation.normalMatrix);
			perDrawData.lightmapChartOffset = Vector4(static_cast<float>(operation.lightmapChartOffset), 0.0f, 0.0f, 0.0f);
			s_PerDrawData.push_back(std::move(perDrawData));
		}
	}

	void GatherOperations(const CullingResults& results, Object* cullerObject, uint32_t index, SortingMode sortingMode, ObjectsFilter objectsFilter, bool isOpaque, uint64_t passId)
	{
		bool isAll = objectsFilter == ObjectsFilter::All;
		bool isStatic = objectsFilter == ObjectsFilter::Static;
		bool isShadowPass = passId == s_ShadowPassId;
		bool isMotionVectorPass = passId == s_MotionVectorsPassId;

		// TODO store data of frame instead of s_LastCullerInfo
		if (s_LastCullerInfo.cullerObject == cullerObject && s_LastCullerInfo.index == index && s_LastCullerInfo.sortingMode == sortingMode && s_LastCullerInfo.objectsFilter == objectsFilter)
		{
			return;
		}
		else
		{
			s_LastCullerInfo = { cullerObject, index, sortingMode, objectsFilter };
		}

		s_DrawingOperations.clear();

		uint32_t cullerIndex = 0;
		uint32_t cullerCount = static_cast<uint32_t>(results.cullerInfos.size());
		Matrix cullerViewMatrix;
		Vector3 cullerViewVector;
		for (uint32_t i = 0; i < cullerCount; ++i)
		{
			auto& cullerInfo = results.cullerInfos[i];
			if (cullerInfo.object == cullerObject && cullerInfo.index == index)
			{
				cullerIndex = i;
				cullerViewMatrix = cullerInfo.viewMatrix;
				cullerViewVector = cullerInfo.viewVector;
				break;
			}
		}

		auto begin = results.cullerInfos[cullerIndex].renderers.begin(); // TODO store Renderer* + TypeId
		auto end = results.cullerInfos[cullerIndex].renderers.end();
		for (auto it = begin; it < end; ++it)
		{
			Renderer* renderer = static_cast<Renderer*>(ObjectDB::GetObject(*it));
			if (isShadowPass)
			{
				if (!renderer->IsCastingShadows())
				{
					continue;
				}
			}
			if (isMotionVectorPass)
			{
				if (!renderer->HasMotionVectors() || !renderer->HasMovement())
				{
					continue;
				}
			}
			if (renderer->GetType() == MeshRenderer::Type)
			{
				MeshRenderer* meshRenderer = static_cast<MeshRenderer*>(renderer);
				Transform* transform = meshRenderer->GetTransform();
				if (!isAll && isStatic != transform->IsStatic())
				{
					continue;
				}
				Mesh* mesh = meshRenderer->GetMesh();
				if (mesh == nullptr)
				{
					continue;
				}
				Matrix matrix = meshRenderer->GetLocalToWorldMatrix();
				Matrix normalMatrix = meshRenderer->GetWorldToLocalMatrix();
				float distance = Vector3::Transform(meshRenderer->GetBounds().Center, cullerViewMatrix).z;
				uint32_t lightmapChartOffset = meshRenderer->GetLightmapChartOffset();
				uint32_t subMeshCount = mesh->GetSubMeshCount();
				Vector3 scale = transform->GetScale();
				bool isCounterClockwise = (scale.x * scale.y * scale.z) < 0.0f;
				for (uint32_t i = 0; i < subMeshCount; ++i)
				{
					Material* material = GfxDrawingOperation::GetValidMaterial(meshRenderer->GetMaterial(i));
					if (material != nullptr && IsOpaque(material->GetRenderingMode()) == isOpaque)
					{
						DrawingOperation operation = {};
						operation.matrix = matrix;
						operation.previousMatrix = isMotionVectorPass ? renderer->GetPreviousLocalToWorldMatrix() : matrix;
						operation.normalMatrix = normalMatrix;
						operation.mesh = mesh;
						operation.meshId = mesh->GetObjectId();
						operation.submeshIndex = subMeshCount > 1 ? static_cast<uint8_t>(i) : 255;
						operation.material = material;
						operation.materialId = material->GetObjectId();
						operation.distance = distance;
						operation.lightmapChartOffset = lightmapChartOffset;
						operation.isCounterClockwise = isCounterClockwise;
						s_DrawingOperations.push_back(std::move(operation));
					}
				}
			}
			else if (renderer->GetType() == SkinnedMeshRenderer::Type)
			{
				SkinnedMeshRenderer* skinnedMeshRenderer = static_cast<SkinnedMeshRenderer*>(renderer);
				if (isStatic)
				{
					continue;
				}
				if (!skinnedMeshRenderer->HasRoot())
				{
					continue;
				}
				Mesh* mesh = skinnedMeshRenderer->GetMesh();
				if (mesh == nullptr)
				{
					continue;
				}
				Transform* transform = skinnedMeshRenderer->GetTransform();
				Matrix matrix = skinnedMeshRenderer->GetLocalToWorldMatrix();
				Matrix normalMatrix = skinnedMeshRenderer->GetWorldToLocalMatrix();
				float distance = Vector3::Transform(skinnedMeshRenderer->GetBounds().Center, cullerViewMatrix).z;
				uint32_t subMeshCount = mesh->GetSubMeshCount();
				auto& skinningData = Skinning::GetSkinningData(skinnedMeshRenderer);
				Vector3 scale = transform->GetScale();
				bool isCounterClockwise = (scale.x * scale.y * scale.z) < 0.0f;
				for (uint32_t i = 0; i < subMeshCount; ++i)
				{
					Material* material = GfxDrawingOperation::GetValidMaterial(skinnedMeshRenderer->GetMaterial(i));
					if (material != nullptr && IsOpaque(material->GetRenderingMode()) == isOpaque)
					{
						DrawingOperation operation = {};
						operation.matrix = matrix;
						operation.previousMatrix = isMotionVectorPass ? renderer->GetPreviousLocalToWorldMatrix() : matrix;
						operation.normalMatrix = normalMatrix;
						operation.mesh = mesh;
						operation.meshId = mesh->GetObjectId();
						operation.submeshIndex = subMeshCount > 1 ? static_cast<uint8_t>(i) : 255;
						operation.material = material;
						operation.materialId = material->GetObjectId();
						operation.distance = distance;
						operation.vertexBufferOverride = skinningData.first;
						operation.vertexLayoutOverride = skinningData.second;
						operation.isCounterClockwise = isCounterClockwise;
						s_DrawingOperations.push_back(std::move(operation));
					}
				}
			}
			else if (renderer->GetType() == ParticleRenderer::Type)
			{
				ParticleRenderer* particleRenderer = static_cast<ParticleRenderer*>(renderer);
				Transform* transform = particleRenderer->GetTransform();
				Matrix matrix = particleRenderer->GetLocalToWorldMatrix();
				Matrix normalMatrix = particleRenderer->GetWorldToLocalMatrix();
				Mesh* mesh = particleRenderer->GetMesh();
				ObjectId meshId = mesh == nullptr ? INVALID_ID : mesh->GetObjectId();
				Vector3 scale = transform->GetScale();
				bool isCounterClockwise = (scale.x * scale.y * scale.z) < 0.0f;

				Material* material = GfxDrawingOperation::GetValidMaterial(particleRenderer->GetMaterial());
				if (material != nullptr && IsOpaque(material->GetRenderingMode()) == isOpaque)
				{
					ObjectId materialId = material->GetObjectId();
					for (size_t i = 0, n = particleRenderer->GetParticleCount(); i < n; ++i)
					{
						ParticleData particleData = particleRenderer->GetParticleData(i, cullerViewVector);
						DrawingOperation operation = {};
						operation.matrix = particleData.matrix;
						operation.normalMatrix = normalMatrix;
						operation.mesh = mesh;
						operation.meshId = meshId;
						operation.submeshIndex = 255;
						operation.material = material;
						operation.materialId = materialId;
						operation.color = particleData.color;
						operation.distance = Vector3::Transform(particleData.worldPosition, cullerViewMatrix).z;
						operation.isCounterClockwise = isCounterClockwise;
						operation.isBatched = true;
						s_DrawingOperations.push_back(std::move(operation));
					}
				}
			}
		}
		if (sortingMode == SortingMode::Default)
		{
			std::sort(s_DrawingOperations.begin(), s_DrawingOperations.end(), CompareOperationsDefault);
		}
		else
		{
			std::sort(s_DrawingOperations.begin(), s_DrawingOperations.end(), CompareOperationsFrontToBack);
		}

		FillPerDrawData();
	}

	void RenderContext::Cull(Scene* scene, const CameraData& cameraData, CullingResults& results)
	{
		Camera* camera = cameraData.camera;
		if (scene == nullptr || camera == nullptr)
		{
			return;
		}
		Transform* cameraTransform = camera->GetTransform();

		results.camera = camera;
		results.reflectionProbes.clear();
		results.probeVolumes.clear();
		results.lights.clear();
		results.canvases.clear();
		results.cullerInfos.clear();

		Matrix view = cameraData.isMultiview ? cameraData.multiviewViewMatrix[0].Invert() : camera->GetInverseViewMatrix();
		Matrix projection = cameraData.isMultiview ? cameraData.multiviewProjectionMatrix[0] : camera->GetProjectionMatrix();
		Frustum cameraFrustum;
		cameraFrustum.CreateFromMatrix(cameraFrustum, projection);
		cameraFrustum.Transform(cameraFrustum, view);

		CullingResults::CullerInfo cameraFrustumInfo = {};
		cameraFrustumInfo.object = camera;
		cameraFrustumInfo.viewMatrix = camera->GetViewMatrix();
		cameraFrustumInfo.viewVector = Vector3::Transform(Vector3::Forward, cameraTransform->GetRotation());
		cameraFrustum.GetPlanes(&cameraFrustumInfo.planes[0], &cameraFrustumInfo.planes[1], &cameraFrustumInfo.planes[2], &cameraFrustumInfo.planes[3], &cameraFrustumInfo.planes[4], &cameraFrustumInfo.planes[5]);
		results.cullerInfos.push_back(cameraFrustumInfo);

		results.skyRenderer = nullptr;
		for (SkyRenderer* skyRenderer : scene->GetComponents<SkyRenderer>())
		{
			results.skyRenderer = skyRenderer;
			break;
		}

		// TODO culling
		for (ReflectionProbe* reflectionProbe : scene->GetComponents<ReflectionProbe>())
		{
			results.reflectionProbes.push_back(reflectionProbe);
		}

		// TODO culling
		for (ProbeVolume* probeVolume : scene->GetComponents<ProbeVolume>())
		{
			results.probeVolumes.push_back(probeVolume);
		}

		for (Canvas* canvas : scene->GetComponents<Canvas>())
		{
			if (canvas->GetCamera() == camera)
			{
				results.canvases.push_back(canvas);
			}
		}

		if (CullableInterface::Flush())
		{
			for (SkinnedMeshRenderer* skinnedMeshRenderer : scene->GetComponents<SkinnedMeshRenderer>())
			{
				skinnedMeshRenderer->OnPreCull();
			}
		}

		if (Application::IsRunning())	// TODO find a better place and run in parallel
		{
			for (ParticleRenderer* particleRenderer : scene->GetComponents<ParticleRenderer>())
			{
				particleRenderer->Simulate();
			}
		}

		for (Light* light : scene->GetComponents<Light>())
		{
			Transform* transform = light->GetTransform();
			// TODO light types
			Sphere bounds = Sphere(transform->GetPosition(), light->GetRange());
			LightType type = light->GetType();
			if (type == LightType::Directional || bounds.ContainedBy(cameraFrustumInfo.planes[0], cameraFrustumInfo.planes[1], cameraFrustumInfo.planes[2], cameraFrustumInfo.planes[3], cameraFrustumInfo.planes[4], cameraFrustumInfo.planes[5]))
			{
				results.lights.push_back(light);

				CullingResults::CullerInfo lightCullerInfo = {};
				lightCullerInfo.object = light;
				
				if (light->IsCastingShadows())
				{
					LightType type = light->GetType();
					if (type == LightType::Directional)
					{
						Quaternion rotation = transform->GetRotation();
						Vector3 forward = Vector3::Transform(Vector3::Forward, rotation);
						Vector3 up = Vector3::Transform(Vector3::Up, rotation);
						const float shadowSize = static_cast<float>(LightHelper::GetShadowSize(LightType::Directional));

						if (light->m_IsCached)
						{
							float planes[] = { 10.0f, 25.0f, 60.0f };
							float grid[] = { 1.0f, 5.0f, 12.0f };

							Vector3 center = cameraTransform->GetPosition();
							float zRange = 100.0f;

							for (int i = 0; i < 3; ++i)
							{
								float radius = planes[i];
								Vector3 currentCascadeCenter = camera->m_ShadowCascades[i];
								float cascadeGrid = grid[i];

								Vector3 cascadeCenter;
								cascadeCenter.x = std::roundf(center.x * cascadeGrid) / cascadeGrid;
								cascadeCenter.y = std::roundf(center.y * cascadeGrid) / cascadeGrid;
								cascadeCenter.z = std::roundf(center.z * cascadeGrid) / cascadeGrid;

								Vector3 origin = cascadeCenter - forward * (zRange / 2.0f);
								Matrix projection = Matrix::CreateOrthographicOffCenter(-radius, radius, -radius, radius, 0.001f, zRange);
								Matrix view = Matrix::CreateLookAt(origin, cascadeCenter, up);
								Matrix viewProjection = view * projection;

								Vector3 centerLS = Vector3(0, 0, 0);
								centerLS = Vector3::Transform(centerLS, viewProjection);
								float texCoordX = centerLS.x * shadowSize * 0.5f;
								float texCoordY = centerLS.y * shadowSize * 0.5f;

								float texCoordRoundedX = std::round(texCoordX);
								float texCoordRoundedY = std::round(texCoordY);

								float dx = texCoordRoundedX - texCoordX;
								float dy = texCoordRoundedY - texCoordY;

								dx /= shadowSize * 0.5f;
								dy /= shadowSize * 0.5f;

								viewProjection *= Matrix::CreateTranslation(dx, dy, 0);

								float distance = Vector3::Distance(currentCascadeCenter, cascadeCenter);
								if (distance > cascadeGrid * 0.5f)
								{
									camera->m_ShadowCascades[i] = Vector4(cascadeCenter.x, cascadeCenter.y, cascadeCenter.z, 0.0f);
									light->m_WorldToShadow[i] = viewProjection;
									light->m_ShadowCascades[i] = Vector4(cascadeCenter.x, cascadeCenter.y, cascadeCenter.z, std::powf(radius, 2));
									light->m_IsSliceDirty[i] = true;
								}

								Math::GetOrthographicPlanes(viewProjection.Invert(), &lightCullerInfo.planes[0], &lightCullerInfo.planes[1], &lightCullerInfo.planes[2], &lightCullerInfo.planes[3], &lightCullerInfo.planes[4], &lightCullerInfo.planes[5]);

								lightCullerInfo.index = i;
								lightCullerInfo.viewMatrix = view;
								lightCullerInfo.viewVector = forward;
								results.cullerInfos.push_back(std::move(lightCullerInfo));
							}
						}
						else
						{
							float planes[] = { 0.01f, 5.0f, 15.0f, 43.0f };//{ 0.01f, 5.0f, 20.0f, 100.0f };
							Vector3 forward = Vector3::Transform(Vector3::Forward, transform->GetRotation());

							for (int i = 0; i < 3; ++i)
							{
								float nearPlane = planes[i];
								float farPlane = planes[i + 1];

								Frustum cameraSliceFrustum;
								cameraSliceFrustum.CreateFromMatrix(cameraSliceFrustum, Matrix::CreatePerspectiveFieldOfView(Math::ToRadians(camera->GetFieldOfView()), camera->GetAspectRatio(), nearPlane, farPlane));
								cameraSliceFrustum.Transform(cameraSliceFrustum, view);

								// Find near and far planes

								Vector3 corners[8];
								cameraSliceFrustum.GetCorners(corners);

								float minZ = FLT_MAX;
								float maxZ = -FLT_MAX;

								for (int j = 0; j < 8; ++j)
								{
									Vector3 trf = Vector3::Transform(corners[j], view);
									minZ = std::min(minZ, trf.z);
									maxZ = std::max(maxZ, trf.z);
								}

								constexpr float zMult = 10.0f;
								if (minZ < 0)
								{
									minZ *= zMult;
								}
								else
								{
									minZ /= zMult;
								}
								if (maxZ < 0)
								{
									maxZ /= zMult;
								}
								else
								{
									maxZ *= zMult;
								}
								float zRange = maxZ - minZ;

								// Create frustum

								Sphere frustumSphere;
								Sphere::CreateFromFrustum(frustumSphere, cameraSliceFrustum);

								float radius = frustumSphere.Radius;
								Vector3 center = frustumSphere.Center;

								// https://www.gamedev.net/forums/topic/497259-stable-cascaded-shadow-maps/

								Matrix projection = Matrix::CreateOrthographicOffCenter(-radius, radius, -radius, radius, 0.001f, zRange);
								Vector3 origin = center - forward * (zRange / 2.0f);
								Matrix view = Matrix::CreateLookAt(origin, center, up);
								Matrix viewProjection = view * projection;

								Vector3 centerLS = Vector3(0, 0, 0);
								centerLS = Vector3::Transform(centerLS, viewProjection);
								float texCoordX = centerLS.x * shadowSize * 0.5f;
								float texCoordY = centerLS.y * shadowSize * 0.5f;

								float texCoordRoundedX = std::round(texCoordX);
								float texCoordRoundedY = std::round(texCoordY);

								float dx = texCoordRoundedX - texCoordX;
								float dy = texCoordRoundedY - texCoordY;

								dx /= shadowSize * 0.5f;
								dy /= shadowSize * 0.5f;

								viewProjection *= Matrix::CreateTranslation(dx, dy, 0);

								light->m_WorldToShadow[i] = viewProjection;
								light->m_ShadowCascades[i] = Vector4(center.x, center.y, center.z, std::powf(radius, 2));

								Math::GetOrthographicPlanes(viewProjection.Invert(), &lightCullerInfo.planes[0], &lightCullerInfo.planes[1], &lightCullerInfo.planes[2], &lightCullerInfo.planes[3], &lightCullerInfo.planes[4], &lightCullerInfo.planes[5]);
								
								lightCullerInfo.index = i;
								lightCullerInfo.viewMatrix = view;
								lightCullerInfo.viewVector = forward;
								results.cullerInfos.push_back(std::move(lightCullerInfo));
							}
						}
					}
					else if (type == LightType::Spot)
					{
						Matrix view = LightHelper::GetViewMatrix(light, transform);
						Matrix projection = LightHelper::GetProjectionMatrix(light);

						Frustum lightFrustum;
						lightFrustum.CreateFromMatrix(lightFrustum, projection);
						lightFrustum.Transform(lightFrustum, transform->GetLocalToWorldMatrix());

						lightFrustum.GetPlanes(&lightCullerInfo.planes[0], &lightCullerInfo.planes[1], &lightCullerInfo.planes[2], &lightCullerInfo.planes[3], &lightCullerInfo.planes[4], &lightCullerInfo.planes[5]);
						light->m_WorldToShadow[0] = view * projection;

						lightCullerInfo.viewMatrix = view;
						lightCullerInfo.viewVector = Vector3::Transform(Vector3::Forward, transform->GetRotation());
						results.cullerInfos.push_back(std::move(lightCullerInfo));
					}
					else if (type == LightType::Point)
					{
						Matrix projection = LightHelper::GetProjectionMatrix(light, 2.03f);
						for (uint32_t i = 0; i < 6; ++i)
						{
							Matrix view = LightHelper::GetViewMatrix(light, transform, i);
							Frustum lightFrustum;
							lightFrustum.CreateFromMatrix(lightFrustum, projection);
							lightFrustum.Transform(lightFrustum, view.Invert());

							lightFrustum.GetPlanes(&lightCullerInfo.planes[0], &lightCullerInfo.planes[1], &lightCullerInfo.planes[2], &lightCullerInfo.planes[3], &lightCullerInfo.planes[4], &lightCullerInfo.planes[5]);
							light->m_WorldToShadow[i] = view * projection;

							lightCullerInfo.index = i;
							lightCullerInfo.viewMatrix = view;
							lightCullerInfo.viewVector = LightHelper::GetPointViewVector(i);
							results.cullerInfos.push_back(std::move(lightCullerInfo));
						}
					}
				}
			}
		}

		JobSystem::Dispatch(static_cast<uint32_t>(results.cullerInfos.size()), 1, [&results, scene](JobDispatchArgs args)
		{
			scene->GetRendererTree().Cull(results.cullerInfos[args.jobIndex].planes, results.cullerInfos[args.jobIndex].renderers);
		});
		JobSystem::Wait();

		s_LastCullerInfo = { nullptr, 0, SortingMode::Default, ObjectsFilter::All };
	}

	void RenderContext::BindCamera(const CullingResults& results, const CameraData& cameraData)
	{
		Camera* camera = results.camera;
		PerCameraDataConstantBuffer::BindData(cameraData);
		s_CurrentCuller = camera;
		s_CurrentCullerIndex = 0;
	}

	void RenderContext::DrawSky(const CullingResults& results)
	{
		if (results.skyRenderer != nullptr)
		{
			Material* material = results.skyRenderer->GetMaterial();
			if (material != nullptr)
			{
				GfxDevice::Draw(GfxDrawingOperation(StandardMeshes::GetCube(), material, 0));
				return;
			}
		}
		GfxDevice::Draw(GfxDrawingOperation(StandardMeshes::GetFullscreen(), DefaultMaterials::GetSkybox(), 1));
	}

	void RenderContext::DrawShadows(const CullingResults& results, const ShadowDrawingSettings& shadowDrawingSettings)
	{
		Light* light = shadowDrawingSettings.light;

		PerCameraDataConstantBuffer::BindData(light->m_WorldToShadow[shadowDrawingSettings.sliceIndex]);
		s_CurrentCuller = light;
		s_CurrentCullerIndex = shadowDrawingSettings.sliceIndex;

		DrawingSettings drawingSettings = {};
		drawingSettings.passId = s_ShadowPassId;
		drawingSettings.sortingMode = SortingMode::FrontToBack;
		drawingSettings.objectsFilter = shadowDrawingSettings.objectsFilter;
		DrawRenderers(results, drawingSettings);
	}

	void RenderContext::DrawMotionVectors(const CullingResults& results)
	{
		DrawingSettings drawingSettings = {};
		drawingSettings.passId = s_MotionVectorsPassId;
		drawingSettings.sortingMode = SortingMode::FrontToBack;
		drawingSettings.objectsFilter = ObjectsFilter::Dynamic;
		DrawRenderers(results, drawingSettings);
	}

	void RenderContext::DrawRenderers(const CullingResults& results, const DrawingSettings& drawingSettings)
	{
		if (s_InstanceBuffer == nullptr)
		{
			for (uint32_t i = 0; i < INSTANCE_BUFFER_SIZE; ++i)
			{
				s_Indices[i] = i;
			}

			BufferProperties instanceBufferProperties = {};
			instanceBufferProperties.elementCount = INSTANCE_BUFFER_SIZE;
			instanceBufferProperties.elementSize = sizeof(uint32_t);
			instanceBufferProperties.data = s_Indices;
			instanceBufferProperties.dataSize = INSTANCE_BUFFER_SIZE * sizeof(uint32_t);
			instanceBufferProperties.usageFlags = BufferUsageFlags::VertexBuffer;

			GfxDevice::CreateBuffer(instanceBufferProperties, s_InstanceBuffer);
		}

		GatherOperations(results, s_CurrentCuller, s_CurrentCullerIndex, drawingSettings.sortingMode, drawingSettings.objectsFilter, drawingSettings.isOpaque, drawingSettings.passId);

		if (!drawingSettings.useGI)
		{
			//Shader::SetKeyword(s_LightmapId, false);
			Shader::SetKeyword(s_ProbesId, false);
		}
		else
		{
			s_CurrentGIType = GIType::None;
			Shader::SetKeyword(s_ProbesId, true);
		}

		// Draw meshes
		for (size_t i = 0; i < s_DrawingOperations.size(); ++i)
		{
			if ((i % INSTANCE_BUFFER_SIZE) == 0)
			{
				PerDrawDataConstantBuffer::BindDataInstanced(s_PerDrawData.data() + i, std::min(s_DrawingOperations.size() - i, static_cast<size_t>(INSTANCE_BUFFER_SIZE)));
			}
			auto& operation = s_DrawingOperations[i];
			/*if (drawingSettings.useGI)
			{
				GIType giType = operation.lightmapChartOffset > 0 ? GIType::Lightmap : GIType::Probes;
				if (giType != s_CurrentGIType)
				{
					s_CurrentGIType = giType;
					if (giType == GIType::Lightmap)
					{
						Shader::SetKeyword(s_LightmapId, true);
						Shader::SetKeyword(s_ProbesId, false);
					}
					else
					{
						Shader::SetKeyword(s_LightmapId, false);
						Shader::SetKeyword(s_ProbesId, true);
					}
				}
			}*/
			bool isSkinning = operation.vertexBufferOverride != nullptr;	// TODO find better solution
			if (isSkinning != s_CurrentSkinning)
			{
				Shader::SetKeyword(s_SkinningId, isSkinning);
				s_CurrentSkinning = isSkinning;
			}
			if (operation.isBatched)
			{
				if (operation.meshId == INVALID_ID)
				{
					MeshBatch::DrawBillboard(operation.matrix, operation.normalMatrix, operation.color, operation.material, drawingSettings.passId);
				}
			}
			else
			{
				if (operation.submeshIndex == 255)
				{
					GfxDevice::Draw(GfxDrawingOperation(operation.mesh, operation.vertexBufferOverride, operation.vertexLayoutOverride, operation.material, drawingSettings.passId, s_InstanceBuffer, i % INSTANCE_BUFFER_SIZE, 1, operation.isCounterClockwise));
				}
				else
				{
					auto& subMesh = operation.mesh->GetSubMesh(operation.submeshIndex);
					GfxDevice::Draw(GfxDrawingOperation(operation.mesh, operation.vertexBufferOverride, operation.vertexLayoutOverride,  operation.material, subMesh.GetIndexCount(), subMesh.GetIndexStart(), operation.mesh->GetVertexCount(), drawingSettings.passId, s_InstanceBuffer, i % INSTANCE_BUFFER_SIZE, 1, operation.isCounterClockwise));
				}
			}
		}
		MeshBatch::Flush();
		Shader::SetKeyword(s_SkinningId, false);
		s_CurrentSkinning = false;
	}

	void RenderContext::DrawCanvases(const CullingResults& results)
	{
		for (Canvas* canvas : results.canvases)
		{
			canvas->Draw();
		}
	}
}
