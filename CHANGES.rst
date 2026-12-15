..
  This file is updated by setup.py. Do not edit.

Revisions
=========

2026.12.16

- Fix buffer overflow in yxt_dft.
- Fix ipcf output shape for points not centered on origin.
- Fix rfftnd.lstics and rfftnd.imsd passing byte strides (breaking).
- Fix ndpointer accepting None for required arguments.
- Fix zyx_deconv (initialization, PSF centering and normalization).
- Fix race condition in yxt.ipcf.
- Fix lstics block validation for asymmetric lines.
- Remove xyt alias for yxt (breaking).
- Make npoints argument of circle keyword-only (breaking).
- Report memory errors and exceptions from OpenMP regions.
- Validate array shapes, dtypes, and lengths before calling DLL functions.
- Return float64 from yxt_dft for all int32 input.
- Default zyx_deconv output dtype to float64 for float64 input.
- Raise ValueError for unsupported dtypes and smooth in yxt_correct_bleaching.
- Add public IcsDll class for interfacing with the C++ library.
- Add type hints.
- Improve documentation, switch to Google style (Python) and Doxygen (C++).
- Drop support for Python 3.11 and numpy 2.0 (SPEC0).
- Support Python 3.15.
- Rebuild package with oneAPI MKL 2026.2.

2026.3.3

- Rename class xyt to yxt to match the C API (breaking).
- Enforce keyword-only arguments (breaking).
- Fix code review issues.
- Improve documentation.
- Rebuild package with oneAPI MKL 2025.3.

2025.8.8

- Support Python 3.14.
- Rebuild package with oneAPI MKL 2025.2.

2025.1.6

- Support Python 3.13 and numpy 2.
- Rebuild package with oneAPI MKL 2025.0.

2024.1.6

- Rebuild package with oneAPI MKL 2024.0.0.

2023.1.6

- Rebuild package with oneAPI MKL 2022.2.1 and Visual Studio 2022.
- Update metadata.

2022.2.6

- Rebuild package with oneAPI 2022.

2021.3.2

- Rebuild package.

2019.11.22

- Wrap yxt_dft functions.
- Upgrade to ICSx64.DLL version 2019.11.22.

2019.7.10

- Pass 22 tests.
- Wrap apcf, imsd, and lstics functions.
- Raise IcsError in case of DLL function errors.
- Use ICSx64.DLL version 2019.7.10.

2019.5.22

- Initial release based on ICSx64.DLL version 2018.7.18.
