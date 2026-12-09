# Porsche 907 Longtail

Kyle Houchens built the original Rhino model, provided courtesy of McNeel & Associates. Diffuse Logic publishes the CAD and its tessellated Bella scene on the [sample scenes page](https://bellarender.com/scenes/).

- [Rhino scene](https://bellarender.com/doc/scenes/rhino/porsche/porsche-907.zip), archive SHA-256 `6ba747bd5ad2170515b494c99abfd73d46a05559c3b9da9f9eafb4990cbc51f8`
- [Matching Bella scene](https://bellarender.com/doc/scenes/rhino/porsche/porsche-907.bsz), SHA-256 `c63bb4d10b88e9ee539b743f6538b449c23c467adb2d7030222e3a83534249c3`

The native Rhino archive is stored in the source package at `cad/porsche-907.zip`.

The sim uses the CAD's metric geometry and layer colours. Component IDs connect the tessellated faces to the Rhino assembly, including its mirrored wheel and glazing instances. The meshes use metres, +X forward, and a ground-level origin halfway between the axles. The driving surface, studio lights and surroundings in the source scene are excluded. The conversion orients closed shells outwards and gives open Rhino sheets a back face for the Gazebo and RViz renderers. The original tyre surfaces retain their full CAD tessellation. The separate body collision mesh encloses the CAD exterior. Wheel contact cylinders use each axle's measured tread radius and width.

The 40 mm lidar housing sits on a 3 mm roof pad. A bracket secures the forward camera to the inside of the original windscreen. The optical centre is (0.205, 0, 0.860) m in base_link, pitched 1.8° upwards. The original lens calibration is retained. The auxiliary virtual traffic-light camera keeps its original base-frame pose, optics and ROS topics. Vehicle mass is based on the published 650 kg empty weight. The centre of gravity, inertias and tyre friction are simulation estimates. [907 LH specifications](https://www.ixocollections.com/en/magazine/porsche-907lh-1968)
