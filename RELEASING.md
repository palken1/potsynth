# Release checklist

1. **Version.** The version is written in `include/potsynth.h`
   (`POTSYNTH_VERSION_MAJOR`, `_MINOR`, `_PATCH`); CMake and the documentation take it
   from there. Set the same version in two more places, which are checked:
   - `python/potsynth/_lib.py`: `VERSION` (the package's `__version__`, and the line from
     which `pyproject.toml` takes the version of the wheels; the Python test and the build
     of a wheel compare it with the header, and the package refuses a library of another
     version)
   - `CITATION.cff`: `version` (CMake stops if it differs)

   If a public struct changed, raise `POTSYNTH_ABI` in `include/potsynth.h` and `ABI` in
   `_lib.py` together; the soname of the shared library follows `POTSYNTH_ABI`.

2. **Changelog.** In `CHANGELOG.md`, replace "(unreleased)" with the release date
   (YYYY-MM-DD). Add `date-released: YYYY-MM-DD` to `CITATION.cff`.

3. **Local checks.**
   - `tests/check.sh` (release, shared, generic, ASan+UBSan without and with OpenMP, TSan,
     TSan with OpenMP): all pass
   - `make -C doc html SPHINXOPTS="-W -n"`: no warnings
   - `python examples/example_mag.py` and `examples/example_grav.py` run

4. **CI.** Commit and push; the CI workflow must pass on every platform.

5. **Tag.** `git tag -a vx.y.z -m "potsynth x.y.z"` and `git push origin vx.y.z`. The
   tag starts the Wheels workflow, which builds and tests the wheels and the sdist.

6. **GitHub release.** Create a release from the tag, with the changelog section as the
   notes, and attach the wheels and the sdist (artifacts of the Wheels run).

7. **After the release.** Add a new "(unreleased)" section at the top of `CHANGELOG.md`.
