#include <boost/algorithm/string/predicate.hpp>
#include <boost/weak_ptr.hpp>
#include <gazebo/common/Events.hh>
#include <gazebo/common/Plugin.hh>
#include <gazebo/rendering/Light.hh>
#include <gazebo/rendering/Scene.hh>
#include <gazebo/rendering/Visual.hh>
#include <OgreLight.h>
#include <OgreShaderGenerator.h>
#include <OgreShaderRenderState.h>

namespace gazebo
{
class CityLighting : public VisualPlugin
{
public:
  void Load(rendering::VisualPtr visual, sdf::ElementPtr) override
  {
    const auto scene = visual->GetScene();
    const boost::weak_ptr<rendering::Scene> weakScene(scene);
    // Light helpers are created asynchronously as the GUI receives link lights.
    this->renderConnection = event::Events::ConnectPreRender([weakScene]()
    {
      const auto scene = weakScene.lock();
      if (!scene || scene->UserCameraCount() == 0)
        return;

      for (unsigned int i = 0, count = scene->LightCount(); i < count; ++i)
      {
        const auto light = scene->LightByIndex(i);
        if (!light)
          continue;
        const auto name = light->Name();
        if (boost::starts_with(name, "lamp_post_") &&
            boost::ends_with(name, "::link::downlight"))
          light->ShowVisual(false);
      }
    });

    auto *generator = Ogre::RTShader::ShaderGenerator::getSingletonPtr();
    if (!generator)
      return;

    const auto scheme = scene->Name() +
        Ogre::RTShader::ShaderGenerator::DEFAULT_SCHEME_NAME;
    if (!generator->hasRenderState(scheme))
      return;

    // OGRE 1.9 otherwise generates a shader with one slot for every light in
    // the camera frustum. Each drawable needs only its nearby streetlights.
    int lights[3] = {};
    lights[Ogre::Light::LT_POINT] = 1;
    lights[Ogre::Light::LT_DIRECTIONAL] = 1;
    lights[Ogre::Light::LT_SPOTLIGHT] = 4;
    auto *state = generator->getRenderState(scheme);
    state->setLightCountAutoUpdate(false);
    state->setLightCount(lights);
    generator->invalidateScheme(scheme);
    gzmsg << "City lighting shader uses the sun and four local spotlights per object.\n";
  }

private:
  event::ConnectionPtr renderConnection;
};
GZ_REGISTER_VISUAL_PLUGIN(CityLighting)
}  // namespace gazebo
