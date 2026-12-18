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

   The version also appears in `doc/install.rst` (`find_package(potsynth x.y REQUIRED)`).

2. **Changelog.** In `CHANGELOG.md`, replace "(unreleased)" with the release date
   (YYYY-MM-DD). Add `date-released: YYYY-MM-DD` to `CITATION.cff`.

3. **Local checks.**
   - `tests/check.sh` (release, shared, generic, ASan+UBSan without and with OpenMP, TSan,
     TSan with OpenMP): all pass
   - `make -C doc html SPHINXOPTS="-W -n"`: no warnings
   - `python examples/example_mag.py` and `examples/example_grav.py` run

4. **CI.** Commit and push; the CI workflow must pass on every platform.

5. **Wheels, before the tag.** Start the Wheels workflow by hand on the release commit
   (Actions, Wheels, "Run workflow"). It builds and tests the wheels on Linux, macOS and
   Windows and the sdist; a tag must not be the first time they are built.

6. **A version that computations cite.** If results were computed with an earlier commit
   (a paper), the library must be the same in the release:
   `git diff <computed>..HEAD -- src include python CMakeLists.txt` prints nothing.

7. **Archive and DOI.** The archive of the tag is the source distribution: it leaves out
   `prototype/` except `prototype/refld.py`, and the git and CI files (`.gitattributes`); check
   with `git archive HEAD | tar -t | grep -E '^[.]|/[.]|prototype'` (only `prototype/` and
   `prototype/refld.py`). Before the GitHub
   release exists, switch the repository on in Zenodo (GitHub page of the Zenodo account):
   Zenodo archives a release when it is published, and takes the title, authors and
   license from `CITATION.cff`.

8. **Tag.** `git tag -a vx.y.z -m "potsynth x.y.z"` and `git push origin vx.y.z`. The
   tag starts the Wheels workflow again.

9. **GitHub release.** Create a release from the tag, with the changelog section as the
   notes, and attach the wheels and the sdist (artifacts of the Wheels run). Check the
   record that Zenodo makes of it.

10. **PyPI.** Upload the wheels and the sdist of the tag (`twine upload`), then check
    `pip install potsynth` in a new environment.

11. **After the release.** Add the DOI to `CITATION.cff` (`doi:`, and `preferred-citation`
    once the paper has one) and to the README; add a new "(unreleased)" section at the top
    of `CHANGELOG.md`.
