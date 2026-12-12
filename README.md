# CAD Modeling Lab

Experimental Python toolkit for reference-driven 3D game-art props using CadQuery/OCCT and Blender. Focused on editable geometry and asset quality, not manufacturing or engineering certification.

## Features
Parametric components, CAD/Blender hybrid assemblies, nondestructive revisions, camera-matched comparisons, geometry checks, UVs, material baking, LODs, and optional Unreal FBX preparation.

## Quick start (Windows)
Install Python 3.11 and Blender 5.2.
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe cad_component_library.py list
.\.venv\Scripts\python.exe -m unittest test_cad_feature_graph test_cad_hypothesis
```
See TOOLKIT_GUIDE.md for detailed schemas and usage. Adjust local Blender paths if needed. Optional Unreal verification requires --uproject pointing to a disposable test project; it imports and saves assets there.

## Status
Experimental source snapshot. Historical renders, binaries, virtual environments, private reference images, logs and production project data excluded. Some integration experiments require external inputs. No open-source license selected yet.

The quick-start test selection skips three historical-run checks when their fixtures are absent. Other integration tests may require locally generated artifacts.
