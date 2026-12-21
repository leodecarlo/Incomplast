# Implementation notes

## Global mesh refinement

The Netgen script generates a tagged mesh of the perforated traction plate. Each global pass splits every triangle into four and preserves the polygonal hole. This gives a sequence of finer meshes over the whole plate for comparing the computed fields at different resolutions. [Mesh generator](../meshes/make_mesh.py)

## Incompatibility-guided local refinement

The traction mesh study found bands of large incompatibility extending from the hole. The current refinement uses that observed pattern to choose where to add triangles. It splits the marked triangles near the hole and in four fixed diagonal bands, along with neighbors where needed so shared edges still match. This gives finer cells in the bands while retaining the coarser mesh farther away. The starting mesh can already be globally refined. When refinement and solving are requested together, the model solves over the whole plate on the resulting mesh. [Local refinement](../meshes/refine.py)

The planned extension first solves the model over the whole domain on the starting mesh. It uses that solution to mark and refine triangles where the incompatibility has a large magnitude, of either sign. It then solves the model again over the whole domain on the resulting mesh. The marked regions can then follow the geometry and loading of each case. The magnitude tells us where the incompatibility is concentrated. Comparisons with finer meshes tell us how well the field is resolved.

## Safeguarded Newton–bisection material update

With the mechanical fields held fixed, the material step chooses one value of `theta` per triangle. If the best value is at the lower bound, it takes `theta_min`. For the general interior case, the code rewrites the local minimization as a one-variable equation and keeps an interval that contains its root.

A Newton step uses the local slope to move toward the root. If the proposed step leaves the interval or exceeds half its width, the code tries the midpoint instead.[Material update](../material.py)
