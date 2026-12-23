## Unreleased

### 🐞 Bug Fixes

- **lattice:** correct Brillouin zone overlay orientation (#688) ([39ada7d](https://github.com/kmnhan/erlabpy/commit/39ada7d367b70978cc1306975ae4b2f4b1e294d6))

  Fixes a 90° rotation of in-plane Brillouin zones and incorrect momentum axis orientations in out-of-plane BZ overlays. Affects `erlab.lattice`, plotting functions, `ktool`, and Figure Composer.

  Users who compensated for the previous orientation should review their BZ rotation settings in their code and figures.

- **analysis.transform:** preserve valid samples next to NaNs when shifting (#687) ([1e1a653](https://github.com/kmnhan/erlabpy/commit/1e1a65303bed346a1d8b0d64e0ead72e38fadba7))

  Fixes an issue where `shift` could replace a valid sample with NaN when a neighboring sample was missing.

- **io.plugins.mbs:** load KRX time scans and interrupted maps (#685) ([de33dd4](https://github.com/kmnhan/erlabpy/commit/de33dd4c619e8555fce662e094eb0ec0914222db))

  Fixes an issue where the loader labeled repeated measurements at a fixed deflector angle as a `beta` scan. The `frame` dimension now counts the measurements.

  The loader now also recovers complete images from corrupt maps with no image index.

- **imagetool:** prevent invalid bin widths in linked windows (#684) ([c6c49cd](https://github.com/kmnhan/erlabpy/commit/c6c49cd4fdf48f8cd6034d7809f021da352127b8))

  Fixes an issue where changing the bin width in one ImageTool could give an empty selection and a NaN intensity in a linked window when the axis spacing or direction differed between the two datasets.

## v3.30.1 (2026-11-15)

### 🐞 Bug Fixes

- **imagetool:** various memory optimizations (#679) ([e33b806](https://github.com/kmnhan/erlabpy/commit/e33b8066f7c21915e89f9d9f1107c98c6a84cf4f))

  Reduce full-array copies in filtering, interpolation, shifts, symmetrization, normalization, and axis configuration changes.

- **manager:** limit memory spikes when saving workspaces (#680) ([ecb853a](https://github.com/kmnhan/erlabpy/commit/ecb853a396a98a170cf2106014c8695a7e22206a))

  Fixes an issue where the first save of a large workspace can become very slow because saving makes full-array copies.

## v3.30.0 (2026-11-14)

### ✨ Features

- **ftool:** import model and parameter settings from another `ftool` (#673) ([9586ac6](https://github.com/kmnhan/erlabpy/commit/9586ac6a53d4103cfe063a89cf4257e76bd555b9))

  Adds a context menu action that enables reusing model and parameter settings from another `ftool` in the same ImageTool Manager.

- **imagetool:** add robust color levels (#672) ([307c92c](https://github.com/kmnhan/erlabpy/commit/307c92cbae4a2fc90b392263fc6e02ff04cb29f1))

  Adds `View > Robust Levels` that enables the use of 2nd and 98th percentiles for automatic color limits instead of the entire range. This is applied when the colorbar is hidden. When using the colorbar, a similar option named `Remove Outliers` in the colorbar's context menu can be used.

- **plotting:** add robust color limits to `eplt.plot_array` (#671) ([86256ff](https://github.com/kmnhan/erlabpy/commit/86256ff1b4188e113dc69cc1710c3700e7cf2ee1))

  Adds a `robust` argument to `eplt.plot_array` to compute automatic color limits from the 2nd and 98th percentiles, analogous to `xarray.plot.imshow`.

- **manager:** interpolate to another ImageTool's coordinates (#670) ([93d75f3](https://github.com/kmnhan/erlabpy/commit/93d75f30f3c997667696fc43716999dcbdf14233))

  Extends the interpolate dialog so that the target coordinates can be chosen from coordinates with the same label in another ImageTool.

- **figurecomposer:** add custom label completions (#668) ([f4244c5](https://github.com/kmnhan/erlabpy/commit/f4244c5c1e8c7dbb854616f239389b3656c868ed))

- **manager:** allow disabling unused loader plugins (#666) ([ff54e25](https://github.com/kmnhan/erlabpy/commit/ff54e254e8b3e3c53bc502e041304e8074fa2431))

  Adds an Enabled plugins checklist in Settings to hide unused loaders from file dialogs and Data Explorer.

- **manager:** improve controls that select other tools (#661) ([3c23e9e](https://github.com/kmnhan/erlabpy/commit/3c23e9e4e92b1b5b0c562a9be9d07f4d55667421))

  Adds a detailed dropdown control dedicated to selecting data in the manager. One example is the Shift dialog.

- **figurecomposer:** extend text completion to axes and color controls (#660) ([a1680ad](https://github.com/kmnhan/erlabpy/commit/a1680adb5a2c53928646f51b5da01ccaebc5a39f))

  Adds label completion to Customize Axes and suggestions for aspect ratios and Matplotlib colors.

### 🐞 Bug Fixes

- **io.plugins.ssrl52:** load files with extra axis metadata (#676) ([7f8c212](https://github.com/kmnhan/erlabpy/commit/7f8c212200e7941e0446ffa4b967f8fd73161660))

- **manager:** paint reload progress on Windows (#667) ([12f56d8](https://github.com/kmnhan/erlabpy/commit/12f56d8f1994c912efa9306b1610ead219355294))

  Fixes an issue where the progress dialog stays blank when reloading a multi-file scan on Windows.

- **figurecomposer:** respect defaults and defer hidden control work (#665) ([3d047c6](https://github.com/kmnhan/erlabpy/commit/3d047c6566a4118aa3cc7806a213c3b19d4d45bc))

  Fixes some controls that displayed incorrect Matplotlib defaults or colors. Also slightly improves drawing performance by limiting updates for hidden controls.

- **manager:** preserve figure names when duplicating (#662) ([edecb97](https://github.com/kmnhan/erlabpy/commit/edecb977fd7dd5d956f9fdb47ca5cfa1c4b839cb))

  Duplicating a figure now keeps its name with a lowercase copy suffix, such as `Figure 1 copy`.

### ⚡️ Performance

- **analysis.image.ml:** accelerate denoising inference (#674) ([96811db](https://github.com/kmnhan/erlabpy/commit/96811db259f1fe56dcdab486cf4fb2e709cf9364))

  Automatically uses CoreML on Apple silicon or CUDA when it is installed, improving denoising performance.

### ♻️ Code Refactor

- **figurecomposer:** plot parameters directly from `ftool` (#663) ([12f02f8](https://github.com/kmnhan/erlabpy/commit/12f02f8a10c3d64917ebc9fbca86127a636fb211))

  When plotting parameters from `ftool`, directly add `ftool` as a source instead of creating intermediate ImageTool windows.

## v3.29.1 (2026-11-05)

### 🐞 Bug Fixes

- **manager:** prevent workspace worker destruction races (#657) ([959acb6](https://github.com/kmnhan/erlabpy/commit/959acb6295b45753a0dc3c472269f3da037996f4))

  Fixes a rare crash when saving.

## v3.29.0 (2026-11-04)

### ✨ Features

- **plotting:** add Physical Review stylesheet for Matplotlib (#652) ([85733cd](https://github.com/kmnhan/erlabpy/commit/85733cd4f9b3af17c771dc0f7901b7a840eea4be))

  Adds a new matplotlib stylesheet, `erlab.physrev`, that meets Physical Review guidelines.

- **analysis.image:** implement ML-based denoising (#646) ([1ae1279](https://github.com/kmnhan/erlabpy/commit/1ae12796a7e7f2da810ec1fac503895f586fb136))

  Adds ML-based denoising. The function can be accessed with `erlab.analysis.image.ml.denoise`, and can also be performed interactively with the new `dntool` available in ImageTool Manager.

  Co-authored by [Younsik Kim](https://github.com/Younsik-phys).

- **io.plugins:** add loaders `fesuma` and `esqm` (#649) ([c01b15f](https://github.com/kmnhan/erlabpy/commit/c01b15f3abb4495a6f9a93ff13706f9af1bdcde0))

  Adds the `fesuma` loader for `.h5` files produced by the Fermiologics FeSuMa analyzer and the `esqm` loader for the home lab setup at ESQM Lab @ Ajou University.

### 🐞 Bug Fixes

- **manager:** store concatenate actions as structured provenance (#653) ([9ae9423](https://github.com/kmnhan/erlabpy/commit/9ae94232e40cb3f1d65e7d83fe9afbfe92ef763a))

  Fixes an issue where built-in Concatenate steps can ask for approval when reopening a saved workspace.

- **manager:** preserve expression meaning in provenance code (#650) ([808cd89](https://github.com/kmnhan/erlabpy/commit/808cd89ee8771ff97ce6412a576ce7d8d4f6c0c3))

  Fixes an issue where the meaning of grouped expressions or invalid python identifiers in console code were not preserved during code export or replay.

- **interactive:** improve contrast for some UI elements under dark mode (#648) ([0f17663](https://github.com/kmnhan/erlabpy/commit/0f17663303a392abbea003781b006e04e248430f))

- **manager:** improve error message for interrupted workspace writes (#647) ([ff60e8f](https://github.com/kmnhan/erlabpy/commit/ff60e8f9960314edea02a56ccc42f400f7ed6dba))

  An interrupted workspace write can leave an HDF5 status flag set. Manager previously reported the workspace as already open, even when no process held the file. This change improves the error message to inform the user to try to reset the file flags using `h5clear`.

- **manager:** keep workspace saves responsive during file contention (#645) ([70633fb](https://github.com/kmnhan/erlabpy/commit/70633fb10cf314142fd45026ae0cf8f0014cee6c))

  Fixes an issue where saving a workspace can freeze ImageTool Manager while a cloud storage provider holds the file.

- **goldtool:** allow larger spline smoothing parameters (#644) ([09aea44](https://github.com/kmnhan/erlabpy/commit/09aea448b4c8a82de633aec84149da1f4a974f34))

  Removes the upper limit on the spline smoothing parameter input.

- **interactive:** correct widget lifetimes during cleanup (#640) ([c8b2105](https://github.com/kmnhan/erlabpy/commit/c8b21054c9368a82f12547c2fb34487229b27fa7))

- **interactive:** correct Qt object ownership and cleanup (#639) ([51c1564](https://github.com/kmnhan/erlabpy/commit/51c1564b0a349b781f1afb194925c58eaa43eb12))

  Fixes rare crashes when closing Explorer tabs, cancelling extension work, or processing delayed updates after a window closes.

### ⚡️ Performance

- **manager:** reduce workspace file size (#643) ([4dc6c1c](https://github.com/kmnhan/erlabpy/commit/4dc6c1cf54991081a48cc62402ae5649393cf0a3))

  Releases unused checkpoints that takes up space and also update to share identical arrays.

## v3.28.2 (2026-10-27)

### 🐞 Bug Fixes

- **manager:** preserve coordinates on workspace restore (#632) ([61670d6](https://github.com/kmnhan/erlabpy/commit/61670d69b95420997e21158ebb3ab1d31615d340))

  Fixes an issue where reopening a workspace causes some one-dimensional data to lose physical coordinates and restore blank Figure Composer plots.

- **io.plugins.mbs:** expand MBS file support (#631) ([61e6f75](https://github.com/kmnhan/erlabpy/commit/61e6f757839ee91b027c1fe50ad4f68c72475ec0))

  Adds support for larger headers in `.krx` files and also loads spin-resolved data generated by MBS analyzers.

- **manager:** preserve sessions when opening workspace files (#630) ([c42f324](https://github.com/kmnhan/erlabpy/commit/c42f3249e25b0599a07de27adffbdd33ea9938a1))

  Fixes an issue where opening an `.itws` file from Finder in macOS tries to replace the current Manager session. Instead, changed to reuse an empty Manager or open another instance, and bring the existing Manager forward if the workspace is already open.

- **interactive:** preserve NaN in saved tool state (#629) ([4715299](https://github.com/kmnhan/erlabpy/commit/471529996c59fff8d6a29c742fb65795f04fbb01))

  Fixes a case where workspace save and load might fail for Figure Composer sources that record a shift with the default NaN fill value.

- **figurecomposer:** prevent blank rectangles over step controls (#628) ([46d50da](https://github.com/kmnhan/erlabpy/commit/46d50dac84324a710f8c4af4a7e8337af24215dd))

  Fixes an issue where unused editor pages cover the recipe controls when Figure Composer opens.

- **manager:** prevent unnecessary workspace file size increase (#626) ([a63cf5a](https://github.com/kmnhan/erlabpy/commit/a63cf5a32d12993d8df437eba2ac5e3bf6022230))

  Fixes an issue where loading ImageTool data that is used in a figure into memory or changing its chunks embeds duplicate arrays in workspace files, increasing the file size.

### ⚡️ Performance

- **manager:** speed up workspace saves (#635) ([cf3e719](https://github.com/kmnhan/erlabpy/commit/cf3e719368231f7261f2241be01e1b55fe1ebc4b))

  Improves workspace save speed, especially when using Save As. Also includes some minor file size optimizations.

- **manager:** defer Manage Extensions dialog creation (#634) ([74405cf](https://github.com/kmnhan/erlabpy/commit/74405cff07658d7920c609e9553ebd6efbcaee66))

  Slightly improves startup time for ImageTool Manager.

## v3.28.1 (2026-10-20)

### 🐞 Bug Fixes

- **figurecomposer:** refresh sources after ImageTool rename (#625) ([f9b080c](https://github.com/kmnhan/erlabpy/commit/f9b080c5e2ffc7ae8e5ffe6b4b5bb891ffa76775))

  Fixes an issue where refreshing a Figure Composer source fails after renaming its ImageTool.

- **manager:** use Python stack sizes for Qt workers (#624) ([8be7be4](https://github.com/kmnhan/erlabpy/commit/8be7be4bacf03718bd5baabf6aad4fc5aaf1ad7c))

  Fixes an issue where Numba compilation on a Manager Qt worker could overflow the default macOS stack.

## v3.28.0 (2026-10-19)

### ✨ Features

- **plotting:** add fit result plots (#618) ([ec2f5ef](https://github.com/kmnhan/erlabpy/commit/ec2f5efa4cbcdcf040c35cc520fb0634af8d06d7))

  Adds `eplt.plot_fit` which plots a 1D fit result with optional confidence intervals and components. The functionality is also available as a new step in figure composer, and can be created from the right-click context menu of a fit in `ftool`.

- **figurecomposer:** inherit ImageTool axis settings (#615) ([8522e60](https://github.com/kmnhan/erlabpy/commit/8522e60f065185d8652ed0b15f1a9926978c45f5))

- **interactive:** add optional light plot backgrounds (#613) ([4b3f026](https://github.com/kmnhan/erlabpy/commit/4b3f026a3449fd1d70322060336140aa15f611ac))

  Adds an option to render GUI plots with black text and white backgrounds.

- **manager:** make color linking opt-in (#611) ([bfa2258](https://github.com/kmnhan/erlabpy/commit/bfa2258d384001c0afecfba94d5037fb36641982))

  Clicking on the link badge now opens a menu where users can toggle color linking.

- **manager:** add Open Style Directory action (#610) ([9dc7490](https://github.com/kmnhan/erlabpy/commit/9dc749079a6076536f25f4fdd947935bbfef34c9))

  Adds an action beside Open Log Directory to open the custom Matplotlib style directory.

- **imagetool:** remove scalar coordinates in the coordinate editor (#608) ([979c548](https://github.com/kmnhan/erlabpy/commit/979c548394c8a4e7385f978523fd770b78b2d38e))

  Adds a Remove Coordinates tab for selecting scalar coordinates to remove from ImageTool data.

- **interactive:** add Angle Calculator ([19d9bf0](https://github.com/kmnhan/erlabpy/commit/19d9bf0e911cfb579211a860285d59f037d48e98))

  Adds a new Angle Calculator application for planning ARPES experiments. Angle Calculator visualizes angular and photon energy coverage in momentum space. Users can import Fermi surface images from calculations to visualize where a feature will appear in angle space, or draw arbitrary elliptical pockets in momentum space which will be mapped to angle space. These image and pocket overlays are also available in `ktool`.

- **kspace:** add optional Jacobian correction ([b057ca4](https://github.com/kmnhan/erlabpy/commit/b057ca439965105745b9e8750b6022096c1d70bb))

  Implements Jacobian intensity correction for when converting from angles to momentum coordinates.

- **io.plugins:** add support for SES `.txt` files (#606) ([6701e27](https://github.com/kmnhan/erlabpy/commit/6701e27dde43e28a6c39c41db6cedf9af59a83a0))

  Adds SES `.txt` file loading capabilities to the `da30` loader.

  Also adds the `espresso` data loader plugin for the HiSOR BL9B ESPRESSO endstation.

### 🐞 Bug Fixes

- **manager:** retain data history across multiple inputs (#614) ([46ae204](https://github.com/kmnhan/erlabpy/commit/46ae204b1cdab98618d9a3600f2eac67113c6408))

  Improve code generation and store data so that Revert can restore prior data even for some destructive edits.

- **manager:** preserve closed app state (#617) ([c660b02](https://github.com/kmnhan/erlabpy/commit/c660b024f8a22d1f8527fa514a74ffb7779febc2))

- **manager:** improve provenance code quality (#616) ([c312c9d](https://github.com/kmnhan/erlabpy/commit/c312c9d86d300417fff9b611509ec1c3e5d5cfbf))

  Fixes an issue where copying selected provenance steps includes internal ImageTool dimension restoration helpers and disconnected variable names.

- **analysis:** preserve data coordinates in corrections and models (#609) ([3b5886b](https://github.com/kmnhan/erlabpy/commit/3b5886b59d19137a5e95230101e031870d2daebc))

  Fixes an issue where non-index coordinates on correction, mask, and model parameter arrays could add or remove coordinates in the result.

- **manager:** use current workspace defaults when opening `ktool` ([4b9c15b](https://github.com/kmnhan/erlabpy/commit/4b9c15b4fa0601ef1faa0cd002b913eba56f28ab))

  Fixes an issue where the current workspace preferences were not applied to newly opened `ktool` windows.

- **goldtool:** prevent macOS crashes (#600) ([ece9173](https://github.com/kmnhan/erlabpy/commit/ece9173801deab5cadb0e6f07f0a200049cd552c))

  Prevents a possible stack overflow during initial Numba compilation triggered by fitting on macOS.

### ♻️ Code Refactor

- **kspace:** separate analyzer and sample work functions ([bea6d31](https://github.com/kmnhan/erlabpy/commit/bea6d31c36563b593ec03347917d8796a312c2d0))

  The work function is now stored separately for the analyzer and sample. The work function setter attribute was called `sample_workfunction` which was misleading; the work function used for kinetic energy conversion is now stored in `analyzer_work_function`.

## v3.27.3 (2026-09-12)

### 🐞 Bug Fixes

- **ftool:** persist parameter plot selection (#599) ([f5d0ac9](https://github.com/kmnhan/erlabpy/commit/f5d0ac94f4049fdb42a3e65fcae25d25ea93c267))

- **imagetool:** preserve colorbar zoom during limit edits (#598) ([989fa29](https://github.com/kmnhan/erlabpy/commit/989fa298456415b517b3961e57a02ebffbd41356))

- **manager:** improve workspace restoration and metadata persistence (#597) ([e8e8036](https://github.com/kmnhan/erlabpy/commit/e8e803623df6fc5b4a1c2abdca3a571b02e13e2b))

- **ftool:** preserve fits after model changes (#596) ([ee41849](https://github.com/kmnhan/erlabpy/commit/ee41849359a9e6b016bfef631b8f1312fd2b758e))

  Fixed a crash in ftool when refitting slices after changing the model parameters.

## v3.27.2 (2026-09-05)

### 🐞 Bug Fixes

- **manager:** preserve restored window sizes (#594) ([4e823ea](https://github.com/kmnhan/erlabpy/commit/4e823ea48cb66c496dc5a51cf6e3de438aace262))

- **ftool:** improve performance for 2D fits (#593) ([0988871](https://github.com/kmnhan/erlabpy/commit/0988871123117f1ac51bfa96bedda2005c63a210))

- **manager:** preserve workspace trust on save (#589) ([ec683a7](https://github.com/kmnhan/erlabpy/commit/ec683a705a498cb4bec2e0af9f9cfc404bba5055))

  Fixes an issue where saving a workspace after clicking trust will invalidate the trust.

- **figurecomposer:** isolate step section scrolling (#590) ([eab6c2c](https://github.com/kmnhan/erlabpy/commit/eab6c2c696d0662fef51b826a6d5b82d9e998d69))

  Gives each recipe step section its own scroll area.

- **ftool:** make control tabs scrollable (#588) ([2cf7930](https://github.com/kmnhan/erlabpy/commit/2cf79306ab904326a2b39cc64447f3b320b00b8a))

  Keeps `ftool` usable on screens with limited vertical space.

- **interactive:** restore window geometry safely (#587) ([12c5271](https://github.com/kmnhan/erlabpy/commit/12c52715ad5ac5248fa1359d086734381638554c))

## v3.27.1 (2026-09-03)

### 🐞 Bug Fixes

- **manager:** correct window sizing and placement (#585) ([b7f823e](https://github.com/kmnhan/erlabpy/commit/b7f823efd789256b703149055055df3e843bd854))

  Fixes an issue where sometimes, especially on Windows, ImageTool and Figure Composer windows would appear on the edge of the screen.

- **manager:** properly restore saved `ktool` windows (#584) ([ea2a5ba](https://github.com/kmnhan/erlabpy/commit/ea2a5ba31f0fae41dbcd668769b4298bff5f466a))

- **io.plugins.erpes:** normalize timestamp coordinates (#583) ([fecd7f8](https://github.com/kmnhan/erlabpy/commit/fecd7f810b5ec603d243e976e5cda83a1c93291a))

- **manager:** fix slow workspace open (#582) ([b113d35](https://github.com/kmnhan/erlabpy/commit/b113d35dd29a7820d943da0968e57543ff8fb0ed))

## v3.27.0 (2026-09-03)

### ✨ Features

- **manager:** add tutorial (#555) ([4e2b595](https://github.com/kmnhan/erlabpy/commit/4e2b5959f54e4fd6c77aa9e68fa650862a14bb4a))

  Adds an interactive tutorial and keyboard shortcut reference that can be triggered from the help menu. Also updated the documentation website.

- **manager:** improve edge correction and alignment workflows (#576) ([86d7d48](https://github.com/kmnhan/erlabpy/commit/86d7d4886c264327bc855132ad3f40d4f5295a70))

  Added a button in GoldTool that allows opening fitted polynomial or spline evaluated at the input data's angle coordinate in an ImageTool. This can be used to correct data using the new `Shift` action.

- **ftool:** support weighted fits (#564) ([b1d8688](https://github.com/kmnhan/erlabpy/commit/b1d868821b502bf45d8624ad0372799f2e01370f))

  Adds uncertainty support for `ftool` inputs.

- **manager:** edit shared provenance across selections (#569) ([bb9bfcc](https://github.com/kmnhan/erlabpy/commit/bb9bfcc113eab12abd26a7972f646cda54a42e80))

  Show shared provenance steps when multiple ImageTools are selected. Users can edit, revert, or delete matching steps across the selection.

- **manager:** add durable trust for executable saved content (#566) ([21b9992](https://github.com/kmnhan/erlabpy/commit/21b999247a6f264559a50c8f7ca30dbb13381bda))

- **explorer:** preview general data files (#565) ([f0e51a2](https://github.com/kmnhan/erlabpy/commit/f0e51a2fd3ee67c2dd8ffaf76984a08fd2b57ca7))

  Data Explorer can now also preview generic HDF5, NetCDF, Zarr, IBW, and single-wave PXT data.

- **manager:** add extension framework (#543) ([451dc74](https://github.com/kmnhan/erlabpy/commit/451dc74a18a2a67dc0864a8a5457fdd346660c0e))

  ImageTool Manager can now register custom Python scripts that can extend analysis routines and file loaders.

- **figurecomposer:** autocomplete labels and font sizes (#562) ([1e4fe82](https://github.com/kmnhan/erlabpy/commit/1e4fe82160adf81f016dcf00751e9101ded7d181))

  Figure Composer now suggests common axis labels and named Matplotlib font sizes.

- **figurecomposer:** add font size controls to text methods (#559) ([b719440](https://github.com/kmnhan/erlabpy/commit/b7194408af5ff09b2c9c2a8d6c7e7cac10954ab9))

  Figure Composer now provides a dedicated font size control for various text annotation-related steps.

- **figurecomposer:** allow creating empty figures (#552) ([40f973f](https://github.com/kmnhan/erlabpy/commit/40f973fd4167ca523f13224d7f4c3a4870488adc))

  Adds a File menu command that creates an empty Figure Composer without ImageTool sources.

- **figurecomposer:** support shared GridSpec axes (#550) ([e2cfcc0](https://github.com/kmnhan/erlabpy/commit/e2cfcc0480c133b3c92e29b6e75642608af1c075))

- **analysis.gold:** add adaptive range adjustment for Fermi edge fitting (#544) ([86b9b70](https://github.com/kmnhan/erlabpy/commit/86b9b7074be5d4364fa2bd156b22a7d2ca7e116a))

  Adds a new `adaptive` argument to Fermi edge fitting functions. When enabled, the algorithm tries to estimate an independent energy range for each EDC, which greatly improves results when there are bands or when the edge location differs a lot. Supplying a reasonable temperature and energy resolution improves the estimate. The argument can also be enabled in `goldtool`.

- **figurecomposer:** add configurable export settings (#541) ([2254a88](https://github.com/kmnhan/erlabpy/commit/2254a881f1346d24c49589c193e8a6e42923194e))

  Adds a new tab that controls how the figure is saved.

- **figurecomposer:** add more controls (#540) ([5b9ed92](https://github.com/kmnhan/erlabpy/commit/5b9ed925c9587eb91dd0d47475e82a17a4bd865b))

  Adds the following Figure Composer options:

  - `axvline` and `axhline`: color and line style.

  - `set_xticks` and `set_yticks`: minor ticks.

  - `set_xlabel` and `set_ylabel`: label location.

  - `set_title` and `eplt.set_titles`: title location.

  - `text`, `figtext`, and related text methods: color, alignment, and rotation.

  Also bumps the minimum supported Matplotlib version to 3.11.

- **figurecomposer:** add minor tick controls to axes customization dialog (#534) ([1d83b96](https://github.com/kmnhan/erlabpy/commit/1d83b9683b0a280ac48787cac42c56e845cc3409))

- **plotting:** add function to annotate core level energies (#536) ([b794734](https://github.com/kmnhan/erlabpy/commit/b794734ff7f011421219d44297a21e8aedc112d3))

  Adds `eplt. plot_core_levels` that annotates core level energies as lines. This function is also available in figure composer.

### 🐞 Bug Fixes

- **manager:** keep data names consistent across actions (#574) ([738bda2](https://github.com/kmnhan/erlabpy/commit/738bda20b7ec5c9f5eb374f73a2669c01cb84501))

- **manager:** preserve tool type labels in restored workspaces (#560) ([3b32cfe](https://github.com/kmnhan/erlabpy/commit/3b32cfec9b5becdb210ecc972b99dc6cdca40cc6))

- **figurecomposer:** support extra line style kwargs (#561) ([65189f2](https://github.com/kmnhan/erlabpy/commit/65189f2b456f6e69eb86a632fb633e8d1dad28e7))

  Figure Composer now accepts additional Matplotlib Line2D keyword arguments for BZ Overlay, Photon Energy Overlay, and Line/Profile steps. Users can set custom dash patterns, transparency, markers, and other advanced line properties.

- **figurecomposer:** respect stylesheet title locations (#558) ([0761ab6](https://github.com/kmnhan/erlabpy/commit/0761ab62489c1dbc042af6164153af5f5da3a50b))

  Add a Default location option to the `set_title` and `set_titles` steps. This option uses the title location from the active Matplotlib stylesheet.

- **analysis.transform:** correctly shift coordinates for inputs containing NaNs (#557) ([f8f48e5](https://github.com/kmnhan/erlabpy/commit/f8f48e53ecdb844764b0c19e0efd6c0980e8e470))

  Fixes an issue where the `shift` function would return an incorrect coordinate grid for shifts including NaNs with `shift_coords=True`.

- **figurecomposer:** only show controls for selected Brillouin zone overlay mode (#553) ([2b998a0](https://github.com/kmnhan/erlabpy/commit/2b998a0badff9f2dbb4f6a9f2535ddcc6702c82d))

- **ktool:** correct rotational guideline delta sign (#551) ([4cf838c](https://github.com/kmnhan/erlabpy/commit/4cf838c370768af88bba5c439eccb75893f4dd4e))

  Fixes a problem where the sign of the inferred `delta` was sometimes incorrect when automatically filling `ktool` parameters from rotation guidelines.

- **analysis:** rechunk Dask core dimensions automatically for incompatible routines (#549) ([c6a6887](https://github.com/kmnhan/erlabpy/commit/c6a68879b5237ef813e1b3c7341635347f8c68b1))

- **manager:** preserve deferred tools after source removal (#548) ([37b9735](https://github.com/kmnhan/erlabpy/commit/37b9735034e180f7600ae013f27012f8006b913b))

- **interactive:** restore `meshtool` workspace state safely (#546) ([2c31319](https://github.com/kmnhan/erlabpy/commit/2c3131985fc4c3dda9a009eda2664683522f7de2))

  Fixes an issue where `meshtool` instances saved to `.itws` files would sometimes fail to load.

- **manager:** properly support nested ImageTool selection (#542) ([31df100](https://github.com/kmnhan/erlabpy/commit/31df1006a7868860f6a815fa4b87e27d537b3638))

- **io.ssrl52:** avoid implicit JIT during loading (#539) ([6bfd3f5](https://github.com/kmnhan/erlabpy/commit/6bfd3f539e992250b12f2642781bbffe3825ba3b))

  Fixes a rare issue where loading older data with the ssrl52 loader in ImageTool manager could cause a stack overflow.

- **imagetool:** handle binned unindexed selections (#538) ([cf43ccc](https://github.com/kmnhan/erlabpy/commit/cf43ccc99f0cd9c49445e9cb787d9a5a3343d5dd))

- **imagetool:** omit placeholder dimensions from code copied from 1D profile selections (#537) ([7eb50f7](https://github.com/kmnhan/erlabpy/commit/7eb50f7cf0ca7f0816f6c0033fae04f808b70e89))

- **manager:** preserve data when updating (#535) ([4ac62af](https://github.com/kmnhan/erlabpy/commit/4ac62af654765c774fc7dcf8391ef68fe51563cc))

  Fixes an issue where updating the standalone version with an active workspace may overwrite it with an empty one.

### ⚡️ Performance

- **analysis.transform:** accelerate rotational transforms (#575) ([c503bd2](https://github.com/kmnhan/erlabpy/commit/c503bd2ec1039e9f7bdebb19be2d0865db4a589b))

  Speed up `rotate` and `symmetrize_nfold` when using linear interpolation. For some cases, the transformation is now more than an order of magnitude faster.

### ♻️ Code Refactor

- **analysis.gold:** rename `fast` to `use_step_edge` (#547) ([dcb1cbd](https://github.com/kmnhan/erlabpy/commit/dcb1cbdfea00a8364f1a93ab28bcf953c5cc6550))

  Rename the `fast` argument to be more intuitive. Existing code will still work.

## v3.26.1 (2026-08-06)

### 🐞 Bug Fixes

- **manager:** isolate workspace readers from saves (#530) ([001147b](https://github.com/kmnhan/erlabpy/commit/001147b1dd2375b4f2b608b749a2bd91f42fb9f1))

  Fixes a problem where workspace saves would sometimes fail on Windows.

- **figurecomposer:** apply axes changes to selected steps (#529) ([b7074ee](https://github.com/kmnhan/erlabpy/commit/b7074ee6f12e82d66cc77a12705f26d9723427db))

  Fixes an issue where axes selection with multiple steps selected would only update one step.

- **figurecomposer:** show render errors on the responsible step (#527) ([0a885a6](https://github.com/kmnhan/erlabpy/commit/0a885a61326bd2b3b49962050e1d156e47bcb66a))

- **figurecomposer:** improve window sizing (#526) ([0511e8f](https://github.com/kmnhan/erlabpy/commit/0511e8f00c29300bad96b7db6c8822ed4ceed0ef))

- **ptable:** normalize full-width inputs for photon energy and work function (#520) ([3dfb048](https://github.com/kmnhan/erlabpy/commit/3dfb0480a67ac301607fdb19bf48b083f56b090a))

  Normalize Unicode compatibility characters before parsing photon energy and work function values for some Japanese and Chinese IMEs.

- **interactive:** defer typed spinbox updates (#519) ([80f37e6](https://github.com/kmnhan/erlabpy/commit/80f37e6a5435793645d4d1aa4a62732b44076932))

  Fixes a problem where numerical inputs did not behave correctly in the settings dialog.

- **dtool:** fix color cutoff application (#518) ([fb81071](https://github.com/kmnhan/erlabpy/commit/fb8107119aa6585866f32d9c47390f6ac7668f19))

  Clear the saved manual result levels when the user changes a color cutoff.

- **manager:** correctly parse cross-platform source file labels (#516) ([89ed162](https://github.com/kmnhan/erlabpy/commit/89ed162c49c74e561146e509f2630ebc4fccea1d))

- **imagetool:** elide long provenance tooltips (#515) ([08e0b56](https://github.com/kmnhan/erlabpy/commit/08e0b56ae32024bac0ca590b4237c7bcb60fa12b))

### ⚡️ Performance

- **manager:** speed up manager provenance handling (#517) ([6e61ab4](https://github.com/kmnhan/erlabpy/commit/6e61ab4e110fb20346ed5b6aeb825d577189e7ad))

  Adds various optimizations that improves responsiveness throughout the manager, especially for multiple nested tools.

- **ptable:** slightly improve responsiveness (#522) ([a7f99d3](https://github.com/kmnhan/erlabpy/commit/a7f99d31c5f79bcd6d86c8bbbad4a49761402bb1))

### ♻️ Code Refactor

- improve agent skill (#531) ([763414f](https://github.com/kmnhan/erlabpy/commit/763414f5987eb5c9d373d178ca89e9af1e9eec14))

- **ktool:** allow editing input coordinates in ktool (#524) ([68dfcd6](https://github.com/kmnhan/erlabpy/commit/68dfcd61b85b44aec9a437f18a881c0e44466995))

  Opening `ktool` no longer requires the data to contain the correct configuration attribute or scalar angle/photon energy coordinates. The only requirement is that the dimensions are correctly labeled (e.g., `alpha` for angle along analyzer slit, etc.). If additional coordinates are required, opening `ktool` will open a dialog where users can specify the correct values. Also, existing scalar coordinates can be edited in this dialog, which can also be opened from `ktool`.

- **ktool:** clarify normal emission and angle scale controls (#521) ([d0f3749](https://github.com/kmnhan/erlabpy/commit/d0f3749c6cf8d39b3ea4fe968c9b3399a25fbb3e))

  Changes the angle offset controls to read-only boxes. Momentum conversion angle parameters should now be set using normal emission angles, not angle offsets. Also hides the seldom used angle-scale controls by default. It can be enabled within the interactive settings dialog.

## v3.26.0 (2026-07-28)

### ✨ Features

- **imagetool:** support scalar-coordinate offsets (#511) ([3c0c955](https://github.com/kmnhan/erlabpy/commit/3c0c955efa44a95b388949b76fc2a5de99a522b0))

  Allow Coordinate Editor affine transforms to add or subtract a numeric scalar coordinate.

### 🐞 Bug Fixes

- **ftool:** for 2D data, preserve fit ranges for each slice (#514) ([50ac60a](https://github.com/kmnhan/erlabpy/commit/50ac60a723db175510576c034b0d30d90d4b6599))

- **analysis:** ignore NaNs in leading edge detection (#513) ([4597882](https://github.com/kmnhan/erlabpy/commit/459788289430eb2f4803bd53aa175c41f125ade3))

- **manager:** truncate long provenance input lists (#512) ([072b13f](https://github.com/kmnhan/erlabpy/commit/072b13f192e4c48214c19b692f211baa697ace4d))

- **manager:** fix slow initialization for standalone windows builds (#510) ([6ce8d3f](https://github.com/kmnhan/erlabpy/commit/6ce8d3f4112923b2fd17110e85ed3e9dfbab7204))

## v3.25.1 (2026-07-27)

### 🐞 Bug Fixes

- **interactive:** sync linked ImageTool splitter layouts (#509) ([55d997a](https://github.com/kmnhan/erlabpy/commit/55d997aff57890db237c4220cb599b0c03b8afeb))

- **interactive:** stabilize queued Qt restore events (#507) ([5a4a60b](https://github.com/kmnhan/erlabpy/commit/5a4a60b541bd9fd05eeff0bdafdceb535a243314))

- **manager:** bundle xarray-lmfit version metadata (#506) ([068ebfe](https://github.com/kmnhan/erlabpy/commit/068ebfe9f3de9546df830b0d022314665d87c90c))

- **figurecomposer:** preserve source orientation and report render errors correctly (#504) ([5ce68ec](https://github.com/kmnhan/erlabpy/commit/5ce68ecebef4a7526d62ed5c83221bb7dc59bbe3))

  Figure Composer now attributes invalid image color limits to the plot step that caused the error instead of marking unrelated steps. Figure sources also retain their displayed ImageTool orientation across workspace saves, deferred loading, and reopen cycles.

- **figurecomposer:** honor subplot ordering (#502) ([18c0b58](https://github.com/kmnhan/erlabpy/commit/18c0b5894e9d3a95f63a5983e596e0759c3a5cde))

  Keep rectangular axes selections two-dimensional during live rendering so row- and column-major order match generated code.

- **figurecomposer:** support negative indices for colorbar mappable selection (#503) ([2f53022](https://github.com/kmnhan/erlabpy/commit/2f530221dc5066ec2af6e868e4e9f41b15f1d31c))

- **figurecomposer:** catch close operations (#501) ([b7345b9](https://github.com/kmnhan/erlabpy/commit/b7345b9b752ee3d352cd9802cb0f5b1b43fcaf79))

  Fixes an issue where the `Show Plot` button would not work after closing and reopening a figure composer window.

- **manager:** show better error message when save fails due to deleted workspace file (#500) ([11fb832](https://github.com/kmnhan/erlabpy/commit/11fb83258add8edaf3d4e4abee24783edf7e2911))

  Detects when a workspace save still depends on a backing `.itws` file that has been moved or deleted and shows an informative error message.

- **interactive:** persist tool plot color settings to workspace files (#498) ([5ac1af1](https://github.com/kmnhan/erlabpy/commit/5ac1af132a42415bd02848e64bd58f4288e6796d))

- **interactive:** show wait indicators on Windows and Linux (#497) ([6830062](https://github.com/kmnhan/erlabpy/commit/6830062097d3eff64853909c6d148e0f5494a217))

- **imagetool:** harden controls bar teardown (#495) ([4cb79bd](https://github.com/kmnhan/erlabpy/commit/4cb79bd20c75d314ec3cdb56fbff7c3028d6ce86))

- **manager:** preserve deferred coordinate order (#490) ([1e6c588](https://github.com/kmnhan/erlabpy/commit/1e6c588efce08944b508ac615f47554895fbbd6c))

  Keep the saved coordinate order when deferred ImageTool metadata loads coordinate values, so dimension coordinates remain at the top of the summary.

### ♻️ Code Refactor

- **plotting:** add prefixed matplotlib stylesheets (#499) ([597998b](https://github.com/kmnhan/erlabpy/commit/597998b215f4ad41de7de93e555830e48a0a359e))

  Adds `erlab.general`, `erlab.nature`, `erlab.arial`, and `erlab.times` stylesheets. Existing unprefixed styles remain available for compatibility, while documentation now recommends the new namespaced styles for gradual migration.

- **manager:** add reveal-in-manager shortcut (#496) ([ad02bd2](https://github.com/kmnhan/erlabpy/commit/ad02bd2688d26fcf3d18cf6700d6dfe20c9497e5))

  Enables Ctrl+Shift+M (Command+Shift+M on macOS) in tools to select their corresponding manager entry.

- **analysis.transform:** add overlap averaging option to `symmetrize` (#491) ([c8f941e](https://github.com/kmnhan/erlabpy/commit/c8f941ee616e8cb0177c1f84acff5bbebab3ff6a))

  Adds an option to `era.transform.symmetrize()` that toggles averaging the overlapping region.

## v3.25.0 (2026-07-23)

### ✨ Features

- **plotting:** add new style files (#486) ([c5697cd](https://github.com/kmnhan/erlabpy/commit/c5697cd9c7dfa9fe687ef52df9ae5e8ca49d426e))

  Adds 2 new matplotlib stylesheets: `erlab.helvetica` and `erlab.stixsans-fallback`.

  `erlab.helvetica` sets the text and math font to Helvetica.

  `erlab.stixsans-fallback` enables missing glyphs to fall back to STIX Sans, which is especially useful when using `erlab.arial` or `erlab.helvetica` styles.

- **io.plugins:** add data loader for NSRRC TPS Beamline 39A (#485) ([7effe60](https://github.com/kmnhan/erlabpy/commit/7effe60ebb0e4483fbbe790df46ae4cc592a616e))

- **imagetool:** improve window layout (#477) ([2fdfb9d](https://github.com/kmnhan/erlabpy/commit/2fdfb9dab7f77c662554b91d52dfdecf6d663d17))

  ImageTool windows can now be resized to be even smaller. Also added a context menu item to ImageTool manager that helps distribute multiple ImageTool windows across the screen.

- **io:** fill metadata from spreadsheets (#474) ([a5d96a2](https://github.com/kmnhan/erlabpy/commit/a5d96a2bb013fe3089b12f702e417bbf21c724dc))

  Adds a way to load metadata from spreadsheets (Excel or Google Sheets) into data coordinates and attributes when loading data. This is useful for endstations that do not provide sufficient metadata in the raw data files. The behavior can be set up using the new `metadata` argument to `erlab.io.load`, or interactively in ImageTool Manager. See the [How-to guide](https://erlabpy.readthedocs.io/en/stable/how-to/python/loading-and-saving.html#io-spreadsheet-metadata) for more information.

- **manager:** add provenance reordering (#470) ([1ef894e](https://github.com/kmnhan/erlabpy/commit/1ef894ef01056c5cac0eac640846d1bbb43c5732))

  ImageTool Manager now lets users rearrange compatible operations through `Reorder Steps…` in the provenance context menu.

- **manager:** add acquisition context and metadata editor (#472) ([52d7b79](https://github.com/kmnhan/erlabpy/commit/52d7b79017fada8e33d5a674f3c8ef913547ecbd))

  Add workspace-scoped Acquisition Context settings for assigning or replacing scalar coordinates and attributes as new data files are loaded. This is useful when conducting experiments at endstations that produce data with insufficient metadata.

  Also introduces a Metadata Editor window that works on selected ImageTool rows in ImageTool manager. The new window allows editing coordinates and attributes in a logbook-like spreadsheet interface.

  See the updated ImageTool manager user guide for more information.

- **manager:** drag tool references into console (#473) ([48f5bf7](https://github.com/kmnhan/erlabpy/commit/48f5bf721a96794ffe98637c8e00e8e94fb44749))

  Typing `tools[...].children[...].children[...]` expressions in the console to access deeply nested tools was inconvenient. This commit adds a convenient way: to access nested tools, drag a single ImageTool or child-tool row from the manager tree into the embedded console to insert its current `tools[...]` expression. Nested rows include their complete `.children[...]` path automatically.

- **figurecomposer:** add generated palette modes (#469) ([165455d](https://github.com/kmnhan/erlabpy/commit/165455d682fd7b650dbec79a0bfc42ba7e74f40e))

  Adds seaborn's cubehelix, diverging, light, and dark palette editor UI with live previews to the set palette step.

- **manager:** reveal windows in manager (#462) ([89a6eee](https://github.com/kmnhan/erlabpy/commit/89a6eee07a3f6430ac850697592dbb3f20920655))

  Add a Window menu action that selects the corresponding ImageTool, tool, or figure source in ImageTool Manager.

### 🐞 Bug Fixes

- **manager:** fix PDF export for figures in the standalone application (#484) ([8bd9c36](https://github.com/kmnhan/erlabpy/commit/8bd9c362e73ddfb6d1ea2be608e050fd8c824a9f))

- **dtool:** restore provenance editing (#482) ([bd53be9](https://github.com/kmnhan/erlabpy/commit/bd53be9b90323f6e826e3471c7e7494668c8d51e))

- **manager:** allow dropping files with mixed extensions (#475) ([f8fd75e](https://github.com/kmnhan/erlabpy/commit/f8fd75eae8df056a567e625d0303b9ebe0bccc04))

- **manager:** fix deferred tool duplication and linking (#471) ([4e67ce3](https://github.com/kmnhan/erlabpy/commit/4e67ce3dd6433a4431508dc1a0a77dbd2b1bcdeb))

- **interactive:** keep colormap thumbnails visible (#466) ([f4435a6](https://github.com/kmnhan/erlabpy/commit/f4435a6a9825c5d22ce0649a0f47ea645d861291))

- **io:** preserve loader identity for shared file filters (#465) ([6516432](https://github.com/kmnhan/erlabpy/commit/65164326300e76e60ed40ff4bfedfee115feb230))

  Fixes an issue where selecting "DA30 Raw Data" from file dialogs would silently use the `kriss` loader.

- **imagetool:** support readonly arrays in fast binning (#464) ([d6a94a0](https://github.com/kmnhan/erlabpy/commit/d6a94a0e2b4c7c5ce7ca61843acba26c12d6f4af))

  Fixes an issue where binning would not work on some read-only arrays, like those loaded from DA30 `.zip` files.

### ⚡️ Performance

- **figurecomposer:** speed up repeated plotting in certain cases by caching selections (#476) ([a3a2b87](https://github.com/kmnhan/erlabpy/commit/a3a2b87864ab84d4476a77ef1c4e3e83ee9864a4))

### ♻️ Code Refactor

- **manager:** show more recent workspaces (#481) ([20abe8b](https://github.com/kmnhan/erlabpy/commit/20abe8bb6ee6dbef2a03d31f22c989ef405330ca))

  Keep 20 recent workspaces by default and add a user setting for choosing a limit from 1 to 50.

- **manager:** move data size to details tab (#480) ([7d1ed4f](https://github.com/kmnhan/erlabpy/commit/7d1ed4f1162babb31d3351ac094bcd145bbc5cda))

## v3.24.1 (2026-07-12)

### 🐞 Bug Fixes

- **manager:** fix intermittent errors during startup (#456) ([5472d06](https://github.com/kmnhan/erlabpy/commit/5472d0669bb476f3443ad5acdb72ff996ab7738d))

- **goldtool:** harden persistence in a manager workspace (#452) ([6c02ee5](https://github.com/kmnhan/erlabpy/commit/6c02ee5f195a70e1f9f687179606a827335ffd4b))

- **manager:** fix figure composer preview aspect ratio (#451) ([06f16b4](https://github.com/kmnhan/erlabpy/commit/06f16b41df3b4bef2b2b3236aeebb5542d9af31e))

- **manager:** fix incorrect `plot_array` selection UI behavior in Figure Composer (#450) ([c8cba47](https://github.com/kmnhan/erlabpy/commit/c8cba47533258eb14d0f2b93daa26b605046a793))

### ⚡️ Performance

- **manager:** optimize ImageTool workspace save and load (#453) ([b753ccd](https://github.com/kmnhan/erlabpy/commit/b753ccd8a67e9396674a81205d21d8611da18f74))

  Greatly improves speed of saving/loading workspaces. Saving is now asynchronous, so workspaces can be saved without interrupting work. Also, loading workspaces is now lazy, so data is read from disk on demand. This allows loading extremely large workspaces that exceed available memory.

- **imagetool:** improve slicing speed by skipping degenerate updates (#455) ([4650417](https://github.com/kmnhan/erlabpy/commit/4650417f8e9b8bad0b87ae2a84323205de95053a))

### ♻️ Code Refactor

- **manager:** improve Figure Composer workflow (#460) ([8a752f0](https://github.com/kmnhan/erlabpy/commit/8a752f032af9fc757dd45a6c92ce6d6505ab7b9c))

  Adds a separate tab to manage source data for each figure, and also optimizes various aspects of the figure composer to make it easier to use.

## v3.24.0 (2026-07-01)

### ✨ Features

- **ktool:** add the ability to scale angles (#442) ([6b31ec9](https://github.com/kmnhan/erlabpy/commit/6b31ec9089a62da4bcb7e31a25fe61130bfb9853))

  On some rare cases, badly calibrated spectrometers and/or stray fields may cause warping of the angle coordinates. This adds the ability to scale the recorded angles linearly in `ktool` before converting to momentum space.

- **interactive:** make momentum conversion easy to apply to multiple tools (#427) ([0ab2f4f](https://github.com/kmnhan/erlabpy/commit/0ab2f4fdf99da713285d1c9518dbf7049e9103c8))

  ImageTool now has a `Convert to kspace…` menu item that opens a dialog with momentum conversion parameters. The dialog can be applied to multiple tools at once using the batch workflows.

  Also adds some improvements for `ktool`, such as the ability to switch experimental configurations directly, and automatic guards against badly conditioned grid sizes that would use too much memory.

- **manager:** add notes to the ImageTool manager (#429) ([6c11d7e](https://github.com/kmnhan/erlabpy/commit/6c11d7e35034f8102808a531f368ce5a5b4db27c))

  Add a Notes tab to the ImageTool Manager where users can add notes for each tool.

- **plotting:** add utilities for plotting arbitrary BZs (#420) ([584af41](https://github.com/kmnhan/erlabpy/commit/584af41f8b463794209e97cbfffa62b0bafecd2e))

  Adds `eplt.plot_in_plane_bz` and `eplt.plot_out_of_plane_bz` that allows overlaying Brillouin zones on plots. They are also available as steps in the Figure Composer.

- **imagetool:** reduce high-dimensional data before opening (#419) ([79d7355](https://github.com/kmnhan/erlabpy/commit/79d735534e4f64fc7dccd77475c6ca2d1dfe1dbf))

  ImageTool now shows a dialog when the user tries to import data with more than four dimensions instead of rejecting it. The dialog lets users keep, select, or aggregate dimensions until the data is reduced to a compatible number of dimensions.

- **manager:** add replace-source handling for concatenated results (#416) ([9f1c3b9](https://github.com/kmnhan/erlabpy/commit/9f1c3b9b509b6e91daeedc00417ea0ad6bbb7291))

  The ImageTool Manager concatenate dialog now lets users choose whether to open a concatenated result as a new ImageTool or replace one of the selected source tools. Replacing a source keeps compatible child ImageTools linked and refreshed from the new concatenated data, while incompatible children remain attached but unavailable instead of being removed.

- **manager:** add provenance step copy and paste (#410) ([aa11593](https://github.com/kmnhan/erlabpy/commit/aa11593c50ef0e10caa3e3cbe6b908af952dda54))

  ImageTool manager provenance can now be copied and pasted into other ImageTools. This is useful when you want to repeat the same analysis steps on multiple data.

- **manager:** make provenance steps editable and revertible (#409) ([25b54e0](https://github.com/kmnhan/erlabpy/commit/25b54e08001a648507b1aa74d4426ea9054aa7d5))

  ImageTool manager provenance details now let users edit individual rows by double clicking on them.

  Also adds a new action to the right-click menu that allows reverting the ImageTool to a previous state.

  This also applies to the data loading step, so loader arguments and file path can be changed after performing analysis on the data.

- **interactive:** add undo and redo support to interactive tools (#402) ([bc36f17](https://github.com/kmnhan/erlabpy/commit/bc36f17f358cf3fe2060c609ce35b7c6ed14f73e))

  Adds undo & redo functionality that was only available in ImageTool and `ktool` to all interactive tools, including `ktool`, `meshtool`, `goldtool`, and `dtool`.

- **imagetool:** add interface to `xarray.DataArray.sortby` (#397) ([506dc2c](https://github.com/kmnhan/erlabpy/commit/506dc2cc2ebe59b2453150683ddb646357cbb083))

  Add a `Sort By` dialog for sorting data with `xarray.DataArray.sortby`.

- **manager:** add figure composer (#389) ([43283ad](https://github.com/kmnhan/erlabpy/commit/43283ad5d20c9d30fa7ee35beda348ec87c2b2cc))

  Add a new interface named Figure Composer for building reproducible publication-quality Matplotlib figures without leaving the GUI. Users can create new figures from ImageTool panels or the manager list. The figures are also saved to the workspace file and can be reloaded in future sessions.

  See the [Figure Composer reference](https://erlabpy.readthedocs.io/en/latest/reference/gui/figure-composer.html) for details about the application.

- **manager:** add batch operations (#387) ([7256cf5](https://github.com/kmnhan/erlabpy/commit/7256cf5847cb1d07e726b5a35f0268ede260dddb))

  Add a Batch Operation dialog to ImageTool Manager for applying operations to multiple ImageTools at once.

### 🐞 Bug Fixes

- **manager:** show parent histories in script-derived tool provenance (#418) ([a0c8f5f](https://github.com/kmnhan/erlabpy/commit/a0c8f5f026e9e2f62ba91dc8628ee492623674e0))

  Multi-input script-derived tools now show parent histories as expandable rows, so users can inspect and edit steps from each input history directly from the derived tool.

- **manager:** properly expose reload for child tools (#417) ([a5ff0b9](https://github.com/kmnhan/erlabpy/commit/a5ff0b91e11bed6276e1f52559e188145d72a248))

  Fixes an issue where Reload Data was not exposed in the menu bar or as a keyboard shortcut for child tools.

- **manager:** make console children follow the manager tree (#415) ([50f99ed](https://github.com/kmnhan/erlabpy/commit/50f99edcf47998b25d1dbcd1167de1da9bee1ecf))

  The ImageTool manager console now exposes `tools[i].children` exactly as the manager tree is organized so that child rows of analysis tools such as `dtool`, `ftool`, and `meshtool` can be accessed from the console.

- **manager:** use platform-native manager selection shortcuts (#408) ([1a31e64](https://github.com/kmnhan/erlabpy/commit/1a31e6409f5d5e923d99fa755941d634f379dbfc))

  ImageTool Manager now follows platform conventions when selecting items in the Data/Tools tree and Figures view. On macOS, `Return`/`Enter` starts renaming the selected item and `Cmd+Down` opens the selected window; on Windows and Linux, `F2` renames and `Return`/`Enter` opens.

- **manager:** improve some fragile paths during workspace save and load (#407) ([75de6cb](https://github.com/kmnhan/erlabpy/commit/75de6cb1518ebd995060c940bd0619549a80f3fd))

- **manager:** handle unavailable Data Explorer folders (#405) ([aa8c196](https://github.com/kmnhan/erlabpy/commit/aa8c1963ac7b8eca789f2beb9508311c75c320cf))

  Data Explorer tabs restored from workspace files now stay usable when the saved folder is missing, unreadable, or on a disconnected drive. The saved path remains visible so users can reconnect the source or choose another folder, and the explorer shows an inline recovery message instead of raising an uncaught error.

  Folder metadata lookup is also more efficient when browsing and sorting files, especially for larger directories.

- **imagetool:** fix colorbar handle scaling for large data ranges (#404) ([ee90de9](https://github.com/kmnhan/erlabpy/commit/ee90de9736f8bfd9881f9a015b89e322cd3fdc97))

  Fixes an issue where the colorbar handles in ImageTool did not work properly when image values span large numeric ranges, such as 1e11 to 1e15.

- **ftool:** Suppress harmless restore warnings during fit restore (#403) ([d5f010d](https://github.com/kmnhan/erlabpy/commit/d5f010d3d08a6dd66d0d94287ece1340780c844e))

  `ftool`s saved with another Python version no longer shows warnings when the model can be loaded without problems.

- **ftool:** keep ftool parameter ImageTools bound to their parameter (#401) ([507fafa](https://github.com/kmnhan/erlabpy/commit/507fafa1c4e641e46cda5efca2e711ccd4f72f88))

  ImageTool windows opened from 2D ftool parameter plots now stay tied to the parameter that created them. Different parameters now create distinct manager child windows.

- **imagetool:** keep rotation guidelines above cursors (#400) ([9bf0b1e](https://github.com/kmnhan/erlabpy/commit/9bf0b1e3ad022a6bc09a96ff86da35d0c142c65b))

  Rotation guideline crosshairs now draw above ImageTool cursor lines and spans so they remain visible even when they overlap the active cursor or other cursors.

- **plotting:** fix compatibility with matplotlib 3.11 (#399) ([59bf86b](https://github.com/kmnhan/erlabpy/commit/59bf86b3e0a8eb248246c290773f4d7caab694a8))

- **ftool:** fixes ambiguous warnings when restoring fit results (#395) ([bd80eab](https://github.com/kmnhan/erlabpy/commit/bd80eabef7b3a4a23247fbd2edde238a17805173))

  Loading saved fit tools now restores persisted fit parameters before generating model defaults. This avoids spurious RuntimeWarning messages from deserialized lmfit models.

- **manager:** prevent manager metadata from widening details pane (#396) ([e30b647](https://github.com/kmnhan/erlabpy/commit/e30b64783caed92be3b907cb7589bac646b202fd))

- **manager:** make unavailable code generation more informative (#393) ([e547bbc](https://github.com/kmnhan/erlabpy/commit/e547bbcabe998cf2a6b3e81fac5effb8a6d3756b))

  When ImageTool Manager cannot generate replay code for a selected result, Copy Full Code now opens a warning dialog instead of only showing a status-bar message.

- **imagetool:** prevent transpose failures from stale cursor state (#394) ([c0660bd](https://github.com/kmnhan/erlabpy/commit/c0660bd4eac8841ed6ee8a0d1f6aad9cab77807c))

  ImageTool now normalizes cursor state before axis swaps and when preserving cursors across compatible data updates. This prevents transpose operations from crashing when restored or linked tools contain older partial cursor metadata, while preserving valid off-grid cursor values when snapping to data is disabled.

  The fix also keeps cursor bin, index, value, and binned-state arrays aligned after axis changes, so linked and restored ImageTool windows can transpose reliably.

- **manager:** properly expose delete action for child ImageTools (#392) ([92cbe8c](https://github.com/kmnhan/erlabpy/commit/92cbe8c99b6c15d514c2a7581884a3bdd127db2f))

- **manager:** make workspace save/load robust (#390) ([5f0c283](https://github.com/kmnhan/erlabpy/commit/5f0c28342c732f20ef9d670f03b25d882f2ab9ae))

  ImageTool Manager workspaces now save and restore rich data attributes such as dictionaries, lists, tuples, NumPy scalars/arrays, bytes, complex values, booleans, numbers, strings, and None. Unsupported attribute objects are skipped with a warning instead of crashing the save.

- **imagetool:** fixes an issue where loading a saved ImageTool with multiple cursors restored the cursors internally but left the cursor selection combo box showing only one cursor (#388) ([38c05cc](https://github.com/kmnhan/erlabpy/commit/38c05cc78179e55ccc2924ad44fcb5aa6686d7d1))

### ⚡️ Performance

- **manager:** various improvements to workspace saving (#449) ([86c60ce](https://github.com/kmnhan/erlabpy/commit/86c60ce7a8783a3d64902b3ba77ddd7c2cc17e44))

  ImageTool Manager now uses a more efficient algorithm to compress the file size of `.itws` files. The behavior can also be tweaked in the settings window.

  Also tweaks various parts of the loading process to speed up workspace opening.

- **manager:** speed up loading large workspace files (#439) ([fc56948](https://github.com/kmnhan/erlabpy/commit/fc56948079794f45f46bfe8e1539af41a1477085))

### ♻️ Code Refactor

- **manager:** drop support for workspace files saved with .h5 extension (#448) ([b0ba70a](https://github.com/kmnhan/erlabpy/commit/b0ba70a09b5e6d06cacf07b1ed7759a012f0ecef))

  On early versions, manager workspaces were saved to .h5 instead of .itws files. This commit drops compatibility for those files; manually rename the extension to .itws to load them in the manager.

## v3.23.2 (2026-05-31)

### 🐞 Bug Fixes

- **manager:** harden window geometry save/load path (#385) ([d22d5ef](https://github.com/kmnhan/erlabpy/commit/d22d5efa0239a60016358f6508c29f9cdfa9e527))

- **manager:** resolve colormap restore recursion (#384) ([b5bc726](https://github.com/kmnhan/erlabpy/commit/b5bc726daccb38165fcaf6dcc6439d2086454237))

  Fixes an issue where ImageTool Manager could recurse indefinitely when opening a workspace that referenced a colormap unavailable in the current environment. Manager now falls back to the default colormap and shows a warning listing the affected workspace windows.

- **manager:** fixes an issue where resizing the ImageTool Manager details pane could stutter when the selected window had a long file path in its metadata (#383) ([91a9794](https://github.com/kmnhan/erlabpy/commit/91a97947062b1fe8732d8132cd47bd31a1e4654f))

- **manager:** fixes an issue where axis limits were sometimes not properly restored when loading a workspace (#382) ([de016bf](https://github.com/kmnhan/erlabpy/commit/de016bf01bd1e3b3716ba299676a0a342c881286))

- **imagetool:** refine generated code in Edit Coordinates dialog (#381) ([2178f85](https://github.com/kmnhan/erlabpy/commit/2178f858f73fe7b20e15e9f2069cd1d4f0de1093))

- **imagetool:** change renaming behavior (#375) ([1733b23](https://github.com/kmnhan/erlabpy/commit/1733b233d3e1c785355ebff53a7cedfc07b87729))

  Changes the behavior when renaming tools. Renaming will rename the underlying DataArray, and suffixes are no longer added when editing data. Also, file name labels are preserved even after the data is modified.

- **imagetool:** fix code generation and selection for data with descending coordinates (#376) ([dc94962](https://github.com/kmnhan/erlabpy/commit/dc949624135b32a9d42e9ac54876b87617b8d998))

- **interactive:** do not include full provenance inside copied code from tools (#374) ([f966c25](https://github.com/kmnhan/erlabpy/commit/f966c2593498f4963c3f4e4a856f131d78149430))

- **manager:** preserve added time in workspace files (#373) ([fba3f8e](https://github.com/kmnhan/erlabpy/commit/fba3f8ea958a1078293365563ce2e319d3e3249e))

  The added time was reset every time a workspace was newly loaded. With this commit, timestamps are properly stored in the workspace file, and restored when re-opening.

- **manager:** fixes reloading child tools not updating parents (#370) ([136856c](https://github.com/kmnhan/erlabpy/commit/136856c765fbda712e0b2dd0e77106a73b111911))

- **manager:** properly preserve history for filter operations (#369) ([6964e28](https://github.com/kmnhan/erlabpy/commit/6964e28bfbaa981840c4ba95f3ba07b0d06564c0))

- **manager:** strip invalid attribute names when saving workspaces (#367) ([64a9faf](https://github.com/kmnhan/erlabpy/commit/64a9faf8cbb11c5e645b083000ad76a7e02f8c8e))

### ⚡️ Performance

- **manager:** debounce manager details refreshes (#368) ([14481b4](https://github.com/kmnhan/erlabpy/commit/14481b409a44eb9e0d649c1fcf83064882e40f2c))

- **manager:** persist matplotlib font cache to improve startup in standalone version (#366) ([f8cd8ef](https://github.com/kmnhan/erlabpy/commit/f8cd8efd39e29545fe645e1d2368b5c25b1ac060))

### ♻️ Code Refactor

- **manager:** persist workspace loader and app state (#386) ([549e4cc](https://github.com/kmnhan/erlabpy/commit/549e4cc0b0456fce359d366456311bcbae07250e))

  Extends workspace files to store more information, like data explorer tabs and geometry.

- **manager:** show settings tooltips on the entire row (#379) ([61d15de](https://github.com/kmnhan/erlabpy/commit/61d15de9a5462f0a33e1442fa8ab8ef7b28eef22))

## v3.23.1 (2026-05-28)

### 🐞 Bug Fixes

- **docs:** fix failing documentation build (#365) ([1d99caa](https://github.com/kmnhan/erlabpy/commit/1d99caa3d71e261e0328288d607171a6a196c572))

## v3.23.0 (2026-05-27)

### ✨ Features

- **io:** allow keyword arguments to be dispatched to `identify` or `load_single` based on their signatures ([645fa61](https://github.com/kmnhan/erlabpy/commit/645fa612d7564d38455e309ad2d0189ed2e57ae8))

  The previous behavior of the `load` function was to pass all additional keyword arguments to the `identify` method of the active loader. Keyword arguments to `load_single` had to be passed through the `load_kwargs` argument. To provide more flexibility and allow for more intuitive usage, `load` now automatically detects which keyword arguments are accepted by `identify` and `load_single` and dispatches them accordingly. If a keyword argument is accepted by both methods, it is passed to `identify` by default, but can still be forced to go to `load_single` using the  `load_kwargs` argument.

- **manager:** improve general quality of generated code ([6db3932](https://github.com/kmnhan/erlabpy/commit/6db3932020e75a71b07c69878abbfee0e5e4830d))

  Cleaned up useless intermediate variables and relay assignments in generated code across multiple tools.

- **io.plugins.hers:** add angle conversion and B-field correction (#361) ([81d3fbe](https://github.com/kmnhan/erlabpy/commit/81d3fbe4117eca5d38855a1277f99dec51b27e3e))

  ALS BL10.0.0.1 data is now automatically converted to angles upon loading. The loader also tries to automatically correct warping due to small magnetic fields for maps.

- **manager:** add provenance-aware operations in console (#357) ([b0b6959](https://github.com/kmnhan/erlabpy/commit/b0b6959f7851093ba45b9bac26ba90bfe5087469))

  ImageTool Manager now supports provenance-aware operations between multiple tools from both the console and UI actions. With this addition, users can conduct complex analysis within the GUI and still keep provenance of the exact steps required to reproduce results from raw data.

  In the console, `tools[i]` now acts similar to a DataArray, so just typing expressions like `tools[0] - tools[1]` can create ImageTools with preserved parent history. Complex expressions that use xarray and numpy methods are also supported.

  ImageTools created this way records each input’s history and the code used to create the new tool. One use case would be assigning coordinates from one tool to another, e.g. `tools[0].assign_coords(tools[1].eV)`, which creates a new tool with the same data but updated coordinates and provenance. These tools are also reloadable, enabling complex real-time data analysis without external scripts.

  Concatenation also uses the same provenance path as console-derived results, so that where the concatenated data came from is recorded in the provenance of the resulting tool.

  Also enables access to child ImageTools from the console using `tools[i].children[j]`. Nested children can be accessed by chaining `children`, like `tools[i].children[j].children[k]`. Type `tools[i].children` to see a summary of children.

- **imagetool:** add leading edge extraction dialog (#355) ([a28de00](https://github.com/kmnhan/erlabpy/commit/a28de00d2b3a0a5212886eb0781700392fe32ef5))

  ImageTool now includes an `Edit → Leading Edge…` dialog for calculating leading-edge positions with `erlab.analysis.interpolate.leading_edge`. Users can choose the dimension, fraction of the maximum, and search direction.

- **analysis.interpolate:** support leading edge axis selection (#353) ([458c703](https://github.com/kmnhan/erlabpy/commit/458c7038212c7b28e6dc84a25d10a2b35d8bc8d2))

  Allows selecting dimension and direction for leading edge extraction.

- **qsel:** add min/max/sum aggregation (#351) ([3a27026](https://github.com/kmnhan/erlabpy/commit/3a270265bc0c9bba091fd98c16199a88305dadeb))

  The `xarray.DataArray.qsel` accessor now supports mean, minimum, maximum, and sum reductions through `qsel.mean/min/max/sum` helpers. `qsel.average` remains available as an alias for `qsel.mean`. They can also be selected with the `func` argument to `qsel`.

- **imagetool:** share axis inversion by dimension (#350) ([1c915d6](https://github.com/kmnhan/erlabpy/commit/1c915d622976488176543cc55862add3bef98000))

  ImageTool now treats axis inversion as shared state for each data dimension, matching shared manual limits. Inverting an axis from a plot context menu or from `View → Invert Axis` updates every plot showing that dimension. It is now also undo/redoable.

- **imagetool:** select variables from Datasets and DataTrees (#346) ([45cc30e](https://github.com/kmnhan/erlabpy/commit/45cc30ed017495db225b62cc73837ed9a719a989))

  When opening data structures containing multiple DataArrays, ImageTool now prompts the user to select which of the data variables to open.

- **imagetool:** better history entries ([cc7b2b0](https://github.com/kmnhan/erlabpy/commit/cc7b2b017c4c3e04d40f8020aaadffd20b21e830))

  History entries are more descriptive. Also combines multiple operations into one entry if they are performed in quick succession.

- **imagetool:** add selection dialog ([8f929bf](https://github.com/kmnhan/erlabpy/commit/8f929bf65a0310732954007202be7c3b5a554548))

  Add `Select Data…` to the ImageTool Edit menu for building validated xarray selections without writing free-form code. The dialog supports per-dimension qsel, sel, and isel point/range selectors, previews the resulting shape, and can copy executable code.

  Although it is easier to directly select slices from the right-click context menu of each plot, this is not always possible (e.g. for 4D data) and the dialog provides a more comprehensive interface for building complex selections.

- **imagetool:** add a toggle for controls visibility ([3f81f9d](https://github.com/kmnhan/erlabpy/commit/3f81f9d0624bafea3feff391de906c06db95086b))

  Adds a new menu action to toggle the visibility of the ImageTool controls.

- **manager:** add menu item that shows the current workspace properties, including path and file status ([46c4055](https://github.com/kmnhan/erlabpy/commit/46c4055ee35229ac7d3ed855c7d04bbc67efd07d))

- **manager:** add right-click menu items to Windows taskbar icon and macOS dock icon for standalone installations ([73ec9d2](https://github.com/kmnhan/erlabpy/commit/73ec9d2adb93a07dd61694fc3ca08b1bc91fe9cf))

- **manager:** add "Open Recent" menu with recently used workspace files ([1b2e18b](https://github.com/kmnhan/erlabpy/commit/1b2e18b50b02d5358202e79cb518826c699a6f96))

- **manager:** add workspace offload for ImageTool data ([70f15ce](https://github.com/kmnhan/erlabpy/commit/70f15ce825d75e9ded6277ba32e28b507681779a))

  Replace the old Archive/Unarchive workflow with `Offload to Workspace` in the ImageTool manager. The new action saves the workspace when needed, frees selected in-memory ImageTool data, and reconnects it as dask-backed data from the `.itws` workspace file. Dask-backed data can be loaded in to memory with `Load Into Memory`. Additionally, user-configured chunk size edits are now saved into the workspace file so reloaded data keeps the intended chunk layout.

### 🐞 Bug Fixes

- **imagetool:** ensure filter dialogs generate provenance and copy code ([1ae87e2](https://github.com/kmnhan/erlabpy/commit/1ae87e23e9fab03b4e4efe869477283f8f58fab2))

- **ftool:** properly handle coordinates with spaces (#358) ([eff9b96](https://github.com/kmnhan/erlabpy/commit/eff9b96a07355e855afac808c015691be1322844))

- **interactive:** preserve exact float spinbox display (#356) ([aeae172](https://github.com/kmnhan/erlabpy/commit/aeae17217fbb55dec602f37dad09bdb7c52bfd05))

  Some spinboxes were rounded to 15 significant digits, which may have reduced precision in some cases.

- **imagetool:** handle dropped workspace load failures (#354) ([3a0e7ee](https://github.com/kmnhan/erlabpy/commit/3a0e7eeffe34fd4a92468a90840828298e669eef))

  Fixes an issue where drag-and-dropping a `.itws` file into the manager window would sometimes fail.

- **imagetool:** preserve full precision in numeric entries (#352) ([cd38fa1](https://github.com/kmnhan/erlabpy/commit/cd38fa1d5a8376785a22457b0fea70dd0c570963))

  Fixed an issue where coordinate data or selection argument inputs were rounded to the spinbox display precision.

- **imagetool:** guard unsafe normalize and display values (#349) ([0ae5b24](https://github.com/kmnhan/erlabpy/commit/0ae5b24802f7f16c937162c0ed5f6b19f3fe8cc1))

  ImageTool now treats invalid or rendering-unsafe values as missing. Infinite values and extreme finite display outliers no longer blow up colormap generation or crash rendering.

  Normalize now returns NaN where area or range denominators are non-finite or effectively zero, instead of dividing by those values and producing unusably large results.

- **manager:** fixes an issue where the manager would sometimes crash after saving (#348) ([2ff502b](https://github.com/kmnhan/erlabpy/commit/2ff502bfe66f67e7fecc0979005ebba45c61891d))

- **imagetool:** fix all-NaN selections after ImageTool coordinate edits (#344) ([d38a398](https://github.com/kmnhan/erlabpy/commit/d38a39891b52c54fa2ed887c9ad131057e47d0b1))

  Tools and ImageTool windows opened from cursor, bin, or crop selections now refresh using the same selected positions on the current source data. This fixes cases where refreshing or extracting selected data returned all-NaN values after `Edit → Edit Coordinates`, even when no crop was applied.

- **manager:** group watched badges by source (#343) ([a320b59](https://github.com/kmnhan/erlabpy/commit/a320b5983c8c92ae01c549c19ce06f0513b1e2fa))

  Fixes a regression where watched variables from the same notebook will appear in different colors.

- **imagetool:** properly link multiple cursor drag ([0cb8982](https://github.com/kmnhan/erlabpy/commit/0cb8982b745d3bd5d313b4e3325c0d9a55f63e41))

- **imagetool:** fix inconsistent history entry creation behavior ([92fd122](https://github.com/kmnhan/erlabpy/commit/92fd122414731f0b07007788b7370a4c6be35524))

- **imagetool:** preserve manual manager row names on reload ([e947e88](https://github.com/kmnhan/erlabpy/commit/e947e8811f3f2789c8e650b55d83c4ef17890ef1))

  Manually set row names in ImageTool Manager now remain stable when data is reloaded.

- **manager:** preserve and restore links in workspaces ([d1f8cb6](https://github.com/kmnhan/erlabpy/commit/d1f8cb6af0c1f8ea0e77639ac355aa9585384bce))

- **ftool:** update plots when using fit × 20 (#341) ([4538b2d](https://github.com/kmnhan/erlabpy/commit/4538b2d5d6d1c2917c152b37f70670f473e1be7f))

- **imagetool:** preserve associated coords with spaces in names on workspace save/load ([6fcbd8b](https://github.com/kmnhan/erlabpy/commit/6fcbd8b697a0e43f5b18e7dd34294578cd9ee141))

- **ftool:** preserve transpose when updating data and restoring status ([42ed880](https://github.com/kmnhan/erlabpy/commit/42ed880f9f1ff5d78f465548abb43042567a84a7))

- **manager:** show message while optimizing workspaces on quit ([2853ef1](https://github.com/kmnhan/erlabpy/commit/2853ef1ebc6d5b854edf23a36d932e8a1de81b3c))

- **manager:** allow Reload Data from child tools ([d41649e](https://github.com/kmnhan/erlabpy/commit/d41649e3af7c15a4e23795947ce68a8ebb58197d))

  Reload Data now works from child tools and child ImageTool rows in the manager.

  chore: fix bug

- **manager:** avoid standalone macOS matplotlib cursor crash ([85bfbb7](https://github.com/kmnhan/erlabpy/commit/85bfbb794c575ffcd4febffc7968717c1328dfd9))

  Disable Matplotlib QtAgg cursor updates inside the packaged macOS ImageTool Manager before the console imports `matplotlib.pyplot`. This avoids the Qt Cocoa `QImage::toCGImage` crash triggered by `Plot with matplotlib`.

- **imagetool:** show dask badges for child ImageTools ([c34941a](https://github.com/kmnhan/erlabpy/commit/c34941a679093d1497019fcf75a658dbcb1aeb7b))

- **manager:** preserve non-dask data after manager save ([63a4d55](https://github.com/kmnhan/erlabpy/commit/63a4d556713c51b61322e96674bb89c1053ee615))

  Retains the chunked state of each ImageTool's data when saving a workspace, and ensures that non-dask data remains non-dask after saving and reloading a workspace.

### ⚡️ Performance

- **manager:** improve saving performance on network drives (#360) ([fef14e7](https://github.com/kmnhan/erlabpy/commit/fef14e7c8bd94bae1f69746487444823a9c63317))

- **imagetool:** remove redundant computations for dask-backed data ([25e1e4e](https://github.com/kmnhan/erlabpy/commit/25e1e4ecdb26f20688195474f1b14b038fb275d4))

- **manager:** greatly speed up saving and loading `.itws` files ([c4c9914](https://github.com/kmnhan/erlabpy/commit/c4c99141d23a70ef1838be402c388a3f615b962e))

### ♻️ Code Refactor

- **imagetool:** simplify Select Data row controls (#345) ([ce2b0b0](https://github.com/kmnhan/erlabpy/commit/ce2b0b0f79b4ecb284873f901613868ab297b991))

- **imagetool:** move rotation guidelines to `View` menu ([b955ee9](https://github.com/kmnhan/erlabpy/commit/b955ee944106dc597c552bedd5185e69f6023f0c))

  Although it was initially added to the `Edit` menu, the rotation guidelines are more appropriately categorized under the `View`. This change moves `Rotation Guidelines` from `Edit` to `View`.

- **interactive:** improve menu action labels and icons for clarity and consistency ([9ad2def](https://github.com/kmnhan/erlabpy/commit/9ad2def749f74915360e3c834475204f62b55897))

- **manager:** clarify menu action names ([ffb2964](https://github.com/kmnhan/erlabpy/commit/ffb296408410e6b4f98148b2e51a33268ca31323))

  Rename manager file-menu actions so `.itws` workspace handling is the primary open flow: `Open Workspace...` now owns the `Ctrl + O` shortcut, and data loading is renamed to `Add Data Files...`.

## v3.22.0 (2026-05-13)

### ✨ Features

- **manager:** reconnect watched variables from saved workspaces (#337) ([6a3d433](https://github.com/kmnhan/erlabpy/commit/6a3d433773e0e9981bc45038d5078e4a58bcaeb3))

  Makes watched variables in ImageTool Manager now reconnect by their name after notebook or workspace restarts.

  Users can watch a variable with the usual `%watch data` command, restart the notebook kernel, rerun the notebook, and run `%watch data_name` again to reconnect the existing watched row instead of creating a duplicate. Saved ImageTool workspaces also remember watched variables, so reopening an `.itws` file shows the watched rows and lets the notebook reconnect them.

  A new `%watch --restore` command reconnects all watched variables from the open manager workspace when matching variables exist in the notebook. This makes sharing notebooks and workspaces together straightforward: send the `.itws` file along with the `.ipynb` file, open both, execute run the notebook cells, then run `%watch --restore`.

  Watched rows that cannot currently connect to a notebook variable are shown as disconnected until they are restored.

- **imagetool:** add interpolation dialog (#336) ([f7ab159](https://github.com/kmnhan/erlabpy/commit/f7ab159a42bef48f45c176b87e708814464d4474))

  Add an interpolation dialog for resampling data along a selected dimension. The dialog allows users to apply interpolation along customizable coordinates.

- **ktool:** support angle-energy cuts in `ktool` (#332) ([743eda6](https://github.com/kmnhan/erlabpy/commit/743eda6f37165bfbf6e99a9ef933b55c3044fcf0))

  `ktool` now supports displaying `alpha`-`eV` cuts.

- **manager:** better manager workspace files (#333) ([e8600a4](https://github.com/kmnhan/erlabpy/commit/e8600a4f18041ec226c36c50f69f9169bb6477d6))

  This is a change that significantly influences the workflow when working in ImageTool Manager. One ImageTool Manager window is now logically coupled to one workspace file, allowing you to save and load workspace documents more easily. You can save the entire state of your workspace by pressing `Ctrl+S` in any child window, just like working with experiment files in Igor Pro.

- **manager:** support multiple manager instances (#331) ([d331f82](https://github.com/kmnhan/erlabpy/commit/d331f8242eca2e4624debf4c996245d98b8b0426))

  Allow multiple ImageTool Manager windows to run at the same time. You can target a specific manager with a 0-based index in client code (e.g., `manager=2`), or set a default for the session. When multiple managers are running and no default is set, `manager=True` now raises an error. You can start a new manager instance from an existing manager window with the new `File → New Manager Instance` menu option.

  Also adds new `%manager` magics for listing managers, selecting a default, checking the current default, and clearing it.

- **imagetool:** add coordinate and attribute editing ([e0c954d](https://github.com/kmnhan/erlabpy/commit/e0c954ddd5ea51bd828489018e309a6f2d7b2228))

  Allows users to add scalar coordinates, add 1D associated coordinates along existing dimensions, and edit DataArray attributes directly from ImageTool. Use `Edit → Edit Coordinates` and `Edit → Edit Attributes` to open the respective dialogs.

- **imagetool:** add dialog for renaming coordinates and dimensions ([a0bec2f](https://github.com/kmnhan/erlabpy/commit/a0bec2f71712c500fc077bc07bd696388cc6e485))

  Adds an ImageTool `Edit → Rename...` dialog as an interface to `DataArray.rename`, allowing users to rename coordinates and dimensions in the ImageTool.

- **manager:** prefer scan-number loading in copied code ([ca59635](https://github.com/kmnhan/erlabpy/commit/ca596357cc6041d918283f9d966497cf865ff755))

  ImageTool Manager now writes cleaner copied workflow code for data loaded from files. When an ERLab loader can infer and verify the scan number for the opened file, the copied code uses `erlab.io.load(scan, data_dir=...)` instead of embedding the full file path.

- **imagetool:** add scale and offset coordinate editing ([4cf0db0](https://github.com/kmnhan/erlabpy/commit/4cf0db0170c874087f13690c92ddc96a31d5a4f2))

  ImageTool’s Coordinate Editor can now transform numeric scalar and 1D coordinates with a simple `new = scale * old + offset` operation in a new tab.

- **imagetool:** improve copied code ([9c19644](https://github.com/kmnhan/erlabpy/commit/9c19644bff05610be020dfa69a0a2e3e9a75793e))

  Code copied in various workflows in ImageTool Manager now starts from a meaningful source instead of assuming an arbitrary variable named `data`. Watched variables keep using the watched variable name, data loaded from files includes load code when available, and others prompt for the source variable name before copying.

  Also cleans up some of the code so that unnecessary seed aliases like `derived = data` are not included in the copied code.

- **io:** add data loader `pal4a1` for PAL beamline 4A1 (#328) ([4d80751](https://github.com/kmnhan/erlabpy/commit/4d80751806266812c1b1818b9bc599283d6940ca))

  Updates the Igor text parser to preserve empty-unit `SetScale` axes as x/y/z/t and parse `X Note` metadata into attrs to support loading data files from PAL beamline 4A1 at Pohang.

- **imagetool:** add a way to view associated coordinate values (#327) ([5f5fb15](https://github.com/kmnhan/erlabpy/commit/5f5fb1557dd44a395c576a6095d4f5a50e31dc7c))

  ImageTool now lets users inspect plotted associated coordinates values corresponding to the currently active cursor position directly from the cursor value readout. The readout source can now be selected from the value field’s right-click context menu.

  Also, the right-click context menu of profile plots now includes actions to open associated coordinates in a new ImageTool window.

- **manager:** add guided loader extension editors (#325) ([5912d4c](https://github.com/kmnhan/erlabpy/commit/5912d4cc0d5d12f933e1ad69e8cb220b84f79145))

  Add interactive helper dialogs for ImageTool manager loader extensions. The `name_map` and `coordinate_attrs` fields still support raw literal editing, but now include guided editors that inspect the first selected file, show available metadata attributes, clarify loader-provided mappings, and write the resulting literal values back into the existing fields.

- **imagetool:** add divide-by-coordinate data operation (#326) ([c9841be](https://github.com/kmnhan/erlabpy/commit/c9841be948544523194761d70e6f1ec18822e19b))

  Add an ImageTool Edit menu action for dividing data by a selected numeric coordinate, such as mesh current.

- **imagetool:** plot multidimensional associated coordinates (#324) ([a928be6](https://github.com/kmnhan/erlabpy/commit/a928be6bccd0938e5d5bd0c7a102bbbae2ab8b4a))

  ImageTool can now plot numeric non-dimension coordinates with one or more dimensions from `View` → `Plot Associated Coordinates`. Multidimensional associated coordinates are sliced with the active cursor and averaged over binned hidden dimensions, so their profile overlays stay aligned with the displayed data slice. Cursor color mapping also supports multidimensional associated coordinates by sampling the coordinate value at each cursor position.

- **io.plugins.merlin:** add support for loading beamline control system scans (#317) ([43ae4a6](https://github.com/kmnhan/erlabpy/commit/43ae4a6461a301c1a2218a420ebf35b66d6434a8))

  Adds a new function `load_bcs` to the MERLIN plugin, which can load beamline control system (BCS) scan data from text files. Currently only tested with DiagOn images, but should be flexible enough to support other image columns and varying/constant numeric columns.

  This adds Pillow as a new optional dependency which is required to load `.png` image files.

- **imagetool:** support Igor binary wave export (#318) ([e06f735](https://github.com/kmnhan/erlabpy/commit/e06f735d9f8912016449f983b3bb3f1f37070710))

  ImageTool’s File -> Save As dialog now includes an Igor Binary Waves (`.ibw`) option. Exports use `erlab.io.igor.save_wave`, making it easier to save displayed data directly for use in Igor Pro.

### 🐞 Bug Fixes

- **manager:** improve contrast of some text in the metadata panel in dark mode ([9830ef8](https://github.com/kmnhan/erlabpy/commit/9830ef8bd3609155370ae050926546df9e68053e))

- **manager:** fixes a PySide6 incompatibility related to provenance handling ([c948dc0](https://github.com/kmnhan/erlabpy/commit/c948dc0c51d7aca7a9aa0d6990e1af8bd397e0dd))

- **manager:** preserve file information during analysis ([3b7f1b7](https://github.com/kmnhan/erlabpy/commit/3b7f1b72672b6a61646c9f7242257aa377a89e0f))

  ImageTool now keeps the file information when data loaded from a file is transformed in place, opened in a detached top-level window, or restored through the manager. ImageTool windows detached from the originally loaded parent now retain their full history. The manager metadata panel also shows the originating file when available.

- **imagetool:** fix coordinate edit code generation ([eeedeb0](https://github.com/kmnhan/erlabpy/commit/eeedeb0002cfb7e0c31311233c116905fa966ab6))

- **io.plugins.hers:** correct coordinate handling for ALS BL10 data (#329) ([733eb60](https://github.com/kmnhan/erlabpy/commit/733eb60df99c49dc8984c50114ecc7e7b89ff2b8))

  FITS data from ALS BL10 now use the nominal scan axis from the FITS header for single-motor scans, matching Igor Pro’s loader behavior. This fixes cases where analyzer rotation (`Alpha`, translated to `beta` in `erlab` conventions) loaded with slightly nonuniform measured readback values. The measured values are still retained as `<motor>_readback` coordinates for diagnostics.

  FITS binary table image axes also now interpret `TRPIX` as a one-based reference pixel, so `TRPIX=1` starts exactly at `TRVAL`, matching FITS/Igor semantics. This was previously misinterpreted as zero-based, causing a one-pixel shift in the loaded data.

- **manager:** respect default loader for manager file dialogs (#321) ([d16dbda](https://github.com/kmnhan/erlabpy/commit/d16dbda6288e46f5b0f3aafdf7dd35a74a434fb2))

  ImageTool manager file opening now respects the default data loader setting when choosing the initial loader filter for drag-and-drop, `load_in_manager(..., loader_name=None)`, and `File` -> `Open`.

- **interactive:** make standalone windows close consistently (#320) ([7937bdd](https://github.com/kmnhan/erlabpy/commit/7937bdd75f05d0e7fcc67277c4499890702436f3))

  Fixes inconsistent Ctrl+W keyboard shortcut behavior for standalone apps like Periodic Table and Data Explorer.

- **imagetool:** make manager row badges consistently interactive (#319) ([f04ec18](https://github.com/kmnhan/erlabpy/commit/f04ec185fb905f0bcf5a1950b4a04cf167c4b11c))

  ImageTool manager row badges now all show tooltips and respond to clicks. Dask badges open Dask/chunk controls, link and watched-variable badges expose the relevant row-specific actions with confirmation for destructive changes, tool-type badges focus the child tool, and source-status badges keep opening update controls.

### ⚡️ Performance

- **interactive:** reduce memory usage of colormaps (#322) ([97ee0d3](https://github.com/kmnhan/erlabpy/commit/97ee0d3bd7683f8fef8f02fe3acc51b0d44d2491))

## v3.21.0 (2026-04-26)

### ✨ Features

- **io:** add `loader_extensions` keyword argument to `load` (#313) ([ccccc1a](https://github.com/kmnhan/erlabpy/commit/ccccc1a704a2382dd741522cb9dcec76ad620883))

  This allows passing temporary loader extension settings to a single load call without needing to wrap it in `erlab.io.extend_loader`.

  Also implement GUI for setting `loader_extensions` in the ImageTool Manager and the Data Explorer.

- **manager:** add refreshable nested ImageTool workflows (#308) ([f19cf12](https://github.com/kmnhan/erlabpy/commit/f19cf123b275222579d54fa722c28c3269d1be33))

  This is a major update to the ImageTool Manager that changes the workflow for ImageTool-based analysis.

  Previously, ImageTool windows were always top-level items in the manager, while tools launched from ImageTool were nested under their source ImageTool. This made derived ImageTool outputs inconsistent: opening an ImageTool from an existing ImageTool created a sibling window instead of a child, and the manager could not track the relationship between the output and its source.

  Starting with this release, ImageTool windows can be nested below the tool or ImageTool that created them, and the manager tracks parent-child relationships between source data, tools, and derived outputs. Results are organized under their source in the manager tree, and their provenance is tracked back to the original data. When parent data changes, child tools and outputs are marked as stale and can be refreshed manually or automatically. `ftool`, `goldtool`, and `restool` can also be configured to rerun fits when their source data updates.

  ImageTool transform dialogs now include a `Result Placement` selector. In manager-backed windows, the default is `Open Child Window`. Choose `Open Top-Level Window` to keep the previous detached-window behavior, or `Replace Current` to overwrite the active ImageTool.

  The manager side panel now shows source metadata, derivation steps, and copyable replay code for derived results. Select individual derivation steps to copy only the relevant code, or copy the full derivation at once. This makes it easier to inspect how a result was created and move the workflow into reproducible code.

  Workspaces are upgraded so that nested tools, nested ImageTool outputs, fit results, source bindings, and derivation metadata persist across save/load.

- **manager:** let child tools refresh after source data changes (#305) ([c8180b2](https://github.com/kmnhan/erlabpy/commit/c8180b25dd6cf29d4c41d66d4dcbfe159c5261dc))

  Child tools opened from ImageTool, such as `dtool`, `goldtool`, `restool`, `ktool`, and `meshtool`, now keep track of the selection they were opened from. When the parent ImageTool is updated with compatible new data, for example after reload, replace, watch updates, or in-place editing dialogs, those tools no longer silently stay on outdated data. Instead, they are marked as stale or unavailable in both the tool window and the ImageTool manager. Users can click the marker to refresh the tool from the latest source data, and can optionally enable automatic updates for future replacements. This makes real-time and iterative analysis much smoother because helper tools no longer need to be reopened every time the parent data changes.

- **imagetool:** add interface for `symmetrize_nfold` ([07eb6c8](https://github.com/kmnhan/erlabpy/commit/07eb6c86bd8cfb58bb7501e5f10b5922ec8d702c))

  Adds a new `Edit → Symmetrize → Rotational...` dialog to ImageTool as an interface to `era.transform.symmetrize_nfold`. The interface for `era.transform.symmetrize` is moved to `Edit → Symmetrize → Mirror...`.

- **analysis.transform:** add n-fold rotational symmetrization ([468f967](https://github.com/kmnhan/erlabpy/commit/468f96712878b3e3c2e357693d7f3cc25cc429ce))

  Add `era.transform.symmetrize_nfold` as a public transform API for rotational averaging with arbitrary rotational symmetry.

- **imagetool:** add interface for `thin` ([d973702](https://github.com/kmnhan/erlabpy/commit/d97370238878b4ab0d5584b356a44db284db34b5))

  Adds a new `Edit → Thin` dialog to ImageTool for resampling with `xarray.DataArray.thin`.

- **imagetool:** add interface for `coarsen` ([5e2e672](https://github.com/kmnhan/erlabpy/commit/5e2e672a6db67943e53a4395266afb19d21b448e))

  Adds a new `Edit → Coarsen` dialog to ImageTool for block-wise reduction with `xarray.DataArray.coarsen`.

- **imagetool:** add interface for `swap_dims` ([a36a5d3](https://github.com/kmnhan/erlabpy/commit/a36a5d356621cd3d06f97f605e4220f336f2c8b0))

  Adds an `Edit → Swap Dimensions` dialog to ImageTool as a GUI for `xarray.DataArray.swap_dims`.

- **imagetool:** add Gaussian filter (#301) ([9d2e49a](https://github.com/kmnhan/erlabpy/commit/9d2e49a4ae8cd68192b4d9b96482c1686687c7f3))

  Adds a Gaussian filter dialog with the same preview/reset behavior as the normalization dialog.

- **imagetool:** make rotation guidelines more useful ([e30341a](https://github.com/kmnhan/erlabpy/commit/e30341adf92251f77f8ccb747053f24dad9a81dd))

  Rotation guidelines now move together with the cursor by default, making it easier to manipulate them. The guidelines can still be used as fixed reference lines when the "Follow Active Cursor" option is disabled.

  Also, the center and angle of the rotation guidelins are now also fed into `ktool` as normal emission angles and azimuthal offset if a `ktool` is opened from an ImageTool window with a visible rotation guideline on a `alpha`-`beta` slice.

- **imagetool:** make rotation guidelines undoable and restorable ([3217138](https://github.com/kmnhan/erlabpy/commit/3217138fa01d06c33eaa009942102e111c7ffddc))

- **ktool:** add symmetrization preview ([522f554](https://github.com/kmnhan/erlabpy/commit/522f5543b6edb3ca5b7689031f83fb66e65df0f8))

  Adds the ability to preview n-fold symmetrized constant-energy surfaces to `ktool`.

- **interactive.ptable:** add periodic table app (#297) ([7e77064](https://github.com/kmnhan/erlabpy/commit/7e77064c3cfa6abffeddf2eb749c704834772de0))

  Adds a new interactive periodic table app, `erlab.interactive.ptable`, that provides x-ray absorption edge tables, and photoionization cross-section plots. The app is also accessible from the ImageTool manager's `Apps` menu.

- **analysis.xps:** add module that provides x-ray cross sections and absorption edge energies for core-level photoemission analysis (#296) ([dd7d824](https://github.com/kmnhan/erlabpy/commit/dd7d824f3284130f28308b1ebb692c4996b05490))

- **kspace:** make cut conversion exact (#293) ([426ae22](https://github.com/kmnhan/erlabpy/commit/426ae225186ce9cdbced67d97b7b0a6bb2e1fb60))

  Momentum conversion for cuts previously approximated the momentum perpendicular to the slit as a single value across the cut. This is exact only for cuts passing through the origin in momentum space, but can lead to errors for off-center cuts. Now, the exact momentum coordinates are calculated for each point in the output grid, allowing for accurate conversion of arbitrary cuts. The cuts also contain correct momentum coordinates.

  This should not affect most use cases since many cuts of interest are taken near normal emission, and the deviation from the approximation is small for typical angles and kinetic energy ranges.

  This also covers hv-dependent cuts that are measured while varying the map angle (beta). Also in this case, the Brillouin Zone overlay of `ktool` is now plotted by slicing with a curved surface in momentum space rather than a flat plane, so the overlay is more accurate for off-center cuts.

  This change only affects cuts (i.e., data with only one in-plane momentum axis) since for full 2D momentum maps, the exact momentum coordinates are always calculated. Cuts through the origin are also unaffected.

- **kspace:** allow setting offsets from normal emission angles in momentum conversion (#291) ([f56ad87](https://github.com/kmnhan/erlabpy/commit/f56ad875f5e6f4ddd2b888b3b50a9721c2d86e0c))

  Adds a new workflow for setting angle offsets based on the normal emission angles in the data. This is accessible through a new "Normal Emission" section in `ktool`, and the underlying method `xarray.DataArray.kspace.set_normal` is now the recommended way to set angle offsets for momentum conversion. The existing `xarray.DataArray.kspace.offsets` attribute remains available for direct, dictionary-style access to angle offsets for advanced use cases. Also adds a `DataArray.kspace.set_normal_like` method to copy normal emission angles from another DataArray.

- **plotting:** add fine-grained control over mappable selection for colorbars ([70442cc](https://github.com/kmnhan/erlabpy/commit/70442cc97986724e523e1418cbdbc51639447a68))

  Adds a new `index` parameter to `proportional_colorbar` and `nice_colorbar` that allows users to specify which mappable to use when multiple are present. Also adds an `image_only` parameter to restrict the selection to images. This provides more flexibility in cases where multiple mappables are present in a single axes.

- **analysis.fit:** properly allow multidimensional xarray broadcasting for functions that use convolution ([7c1d1ca](https://github.com/kmnhan/erlabpy/commit/7c1d1ca5a51793565e3177f4ffbf14faacf86376))

  Also adds support for lazy-computing dask-based inputs.

### 🐞 Bug Fixes

- **ktool:** suppress warnings about missing k-space parameters in ktool ([3388182](https://github.com/kmnhan/erlabpy/commit/3388182de88d2d4a02fc48d56c85b2190a6ff565))

- **imagetool:** properly include watched data name in generated code for average and crop dialogs ([1e1d4ef](https://github.com/kmnhan/erlabpy/commit/1e1d4ef8342191062a6d5eb75405fcc1532d5fa9))

- **interactive:** defer `ftool` 2D stepped fits to next event loop turn ([7abb9a3](https://github.com/kmnhan/erlabpy/commit/7abb9a313b385a5230d25fb14d9d6d056a366ef5))

  Defer the next slice in `ftool` 2D up/down fit sequences with a queued Qt callback so cursor and fit overlays have a chance to repaint between steps.

- **analysis.gold:** fix regression where open bounds (`None`) was not avaliable in range slicing and plotting functions ([4fdc856](https://github.com/kmnhan/erlabpy/commit/4fdc856bfa1907d4f1e07cfbc8e0f2de78b3082b))

- **interactive:** better lifecycle management of colorbar menu widgets to prevent rare crashes due to garbage collection of menu widgets from worker threads during later allocations ([37f5cc4](https://github.com/kmnhan/erlabpy/commit/37f5cc4e1c3628874892db46851fe20944476dfc))

- **interactive:** fix failures when both PyQt6 and PySide6 are installed ([cf982f5](https://github.com/kmnhan/erlabpy/commit/cf982f5fbec75d72084cc5af0e75a6f87ed4ac8d))

## v3.20.2 (2026-03-13)

### ⚡️ Performance

- **io.plugins.da30:** improve DA30 zip loading performance ([ef5b315](https://github.com/kmnhan/erlabpy/commit/ef5b3155bbee883f41e4f29e17c5b3c172aa6a35))

  Rewrites `load_zip` to avoid temporary directory extraction by parsing `.ini` files directly from zip contents and reading spectrum binaries into NumPy arrays in memory.

- **manager:** slightly improve `watch` change detection speed and remove `xxhash` optional dependency ([1b2c453](https://github.com/kmnhan/erlabpy/commit/1b2c4538968466e926ea15ca3e19d4069b28697e))

- **imagetool:** optimize data handling and memory management ([0ba2268](https://github.com/kmnhan/erlabpy/commit/0ba22683609f9d5418a1f2c5016bdc5f43b496b7))

  Implements a more efficient approach where data is not copied unnecessarily. This almost halves the memory usage when opening floating point arrays, and allows in-place updates from the console without risking unintended side effects on the original data. Temporary transformations like normalization will take up more memory only when activated.

- **imagetool:** micro-optimization for binning along multiple axes ([0466bd5](https://github.com/kmnhan/erlabpy/commit/0466bd5e697416d07d96816f577d2c74f67a80fa))

### ♻️ Code Refactor

- remove optional `libarchive` dependency for DA30 zip file loading ([e5fd1b5](https://github.com/kmnhan/erlabpy/commit/e5fd1b519ce9d953f8d9ee755a809c73d83bd27a))

  Benchmarks show that using `libarchive` does not have a significant performance improvement when loading a single DA30 zip file, and it adds an optional dependency that can be difficult to install on some platforms. This commit removes the option to use `libarchive` for loading DA30 zip files, and simplifies the code accordingly.

## v3.20.1 (2026-03-04)

### 🐞 Bug Fixes

- **kspace:** Use arctan2 for correct quadrant in inverse conversion function for very large angles ([d34a3f1](https://github.com/kmnhan/erlabpy/commit/d34a3f1567b56e53189d69e9da8b0213eb173050))

- **analysis.fit:** make resolution convolution invariant to descending energy axes ([4e7ca4a](https://github.com/kmnhan/erlabpy/commit/4e7ca4ac818c0fb4500d15ded700e5d3e41176e4))

  `do_convolve` previously produced physically shifted broadened spectra for descending energy coordinates because kernel generation extended its padded domain assuming ascending order. This caused axis-order-dependent broadening results (for example, shifted Fermi-edge crossing positions) even though the underlying data were identical up to reversal.

- **kspace:** correct kz point-count resolution spacing for momentum conversion ([2e55f0a](https://github.com/kmnhan/erlabpy/commit/2e55f0ada6e73a7c4d5503f55ceb3b81201b4cfd))

  `DataArray.kspace.estimate_resolution(..., from_numpoints=True)` now uses adjacent-point spacing over inclusive bounds (`(max - min) / (N - 1)`) instead of dividing by `N`, which previously underestimated `kz` step size and could generate overly dense default `kz` grids in `convert()`. The change also adds a single-point guard (`np.inf` when fewer than two points exist).

- **analysis.gold:** honor coordinate order for fit-range slicing ([f956429](https://github.com/kmnhan/erlabpy/commit/f956429bea0e5ceaaf5dbd429b8c7bbdabba4d07))

  Patches functions that select the fit range using input parameters to sort the input range to match the coordinate order of the input dataset. This ensures that the fit range is correctly applied regardless of the coordinate order of the input dataset. The affected functions include `edge`, `poly`, `spline`, and `quick_fit`.

- **analysis.gold:** plot FWHM span with correct half-width around fitted center ([2479f31](https://github.com/kmnhan/erlabpy/commit/2479f31c15b5404770a43bb95ecba7e0d8b4c8e2))

  The fit visualization now shades the true FWHM interval. Previously, the span used center ± resolution, doubling the displayed width. It now uses the correct one (center ± resolution/2).

- **analysis.gold:** normalize fixed center parameter calculation in `edge` ([519f001](https://github.com/kmnhan/erlabpy/commit/519f001a32e515f7e9a17ad06283dbf3d915b11a))

- **kspace:** add kinetic energy validation to prevent nonphysical values ([6bd6f47](https://github.com/kmnhan/erlabpy/commit/6bd6f4777028645a77ed6c2ec25fa578ae6863c2))

  Raises `ValueError` when kinetic energy is nonpositive during resolution estimation and coordinate conversion in kspace tools and accessors. This ensures that users are informed of nonphysical conditions in their data and prevents downstream errors.

- **imagetool:** properly handle non-uniform descending coordinates ([e221a92](https://github.com/kmnhan/erlabpy/commit/e221a9274b143e0c63ddb195ea11e3533bddddbe))

  Non-uniform descending coordinates were not handled correctly when indexing by value or when synchronizing with different ImageTools. This commit adds support for non-uniform descending coordinates by reversing the coordinate array and adjusting the index accordingly.

- **ktool:** Descending eV axes (common from some loaders) collapsed center range and selected wrong bins, producing wrong preview results ([a3442eb](https://github.com/kmnhan/erlabpy/commit/a3442eba18855277b844d9d22fb5e178ebef5df2))

- **ktool:** "Estimate resolution" ignored current UI wf, so estimated momentum resolution could be inconsistent with actual conversion parameters ([515262a](https://github.com/kmnhan/erlabpy/commit/515262ab5297f9ca7a39ead63f1e81fca52d8c47))

- **ktool:** "Estimate bounds" ignored current UI V0/wf, so low-hv and hv-dependent data could get wrong momentum bounds ([a57da0c](https://github.com/kmnhan/erlabpy/commit/a57da0c4503c9ffe04c926dfb534f339161aab0e))

- **ktool:** fixed a bug where the result could be wrong for data with the energy axis given in kinetic energy. ([f310caf](https://github.com/kmnhan/erlabpy/commit/f310caf4315bf935ddecbdca8e2faf67f2b9ba14))

- **analysis.gold:** correct parameter assignment for fixed center in `edge` ([1521908](https://github.com/kmnhan/erlabpy/commit/1521908afdcbe9f396c7d686a78f96f8dc5808af))

- **io:** add warning for squeezing dimensions in `save_as_hdf5` with `igor_compat=True` ([80ef869](https://github.com/kmnhan/erlabpy/commit/80ef8698b9fddaa6985a1d8974b91a20a580a59e))

### ⚡️ Performance

- **ktool:** improve memory efficiency and speed by using shallow copies ([2ee88a4](https://github.com/kmnhan/erlabpy/commit/2ee88a4a69499d67a07e27ba8f8e1a1726514aac))

### ♻️ Code Refactor

- **meshtool:** add manager-aware warning for peak detection failure ([171d0ad](https://github.com/kmnhan/erlabpy/commit/171d0ad8592ec53e6ea2839e8758677532843994))

- **analysis.mesh:** raise an error if invalid peaks are provided or automatic detection fails ([14a5500](https://github.com/kmnhan/erlabpy/commit/14a55005fea895305a20199ec1de07c4745b9cda))

- **imagetool:** deprecate `core` module and re-export from `viewer` and `plot_items` ([1dcc093](https://github.com/kmnhan/erlabpy/commit/1dcc0938a80a20e6327a88ea63281b2380cf38d1))

- **imagetool:** split viewer internals into focused modules ([cc39a81](https://github.com/kmnhan/erlabpy/commit/cc39a813d363e683c80adb4189d15ff9723e0343))

- **imagetool:** rename core module to viewer ([cbb2792](https://github.com/kmnhan/erlabpy/commit/cbb2792075dba5a313226d45911ba01140b4a2ae))

## v3.20.0 (2026-02-15)

### ✨ Features

- **manager:** add reusable `watch` API and deprecate low-level watch transports (#273) ([f0f5567](https://github.com/kmnhan/erlabpy/commit/f0f5567fc7b30233be60620bf1321b7e2ccb001c))

  Introduces a thread-safe, module-level watcher API (`watch`, `watched_variables`, `maybe_push`, `shutdown`) that works both with and without the IPython extension (including non-IPython notebook environments like marimo). Refactors `%watch` and extension load/unload to delegate to this shared API, keeping IPython behavior consistent while adding a polling fallback when post-cell hooks are unavailable.

  This does not affect behavior for existing users of `%watch` in IPython notebooks, but enables new use cases for programmatic data watching in other contexts.

- **ftool:** export fit parameters (values and stderr) to HDF5 or ImageTool from the right-click menu of the parameter plot (#270) ([0d76dbb](https://github.com/kmnhan/erlabpy/commit/0d76dbb069283d8bc911182a254a5e3741734fd9))

- **imagetool:** support non-uniform non-display axes in multicursor plot code (#268) ([8392e9f](https://github.com/kmnhan/erlabpy/commit/8392e9f23bf8a913b4929232175686347c5fa994))

  Generate valid matplotlib code for multicursor selections when non-display axes are non-uniform by using mixed selection (`isel` for non-uniform axes, `qsel` for uniform axes) and correctly averaging binned non-uniform selections.

- **ftool:** improve parameter merging when changing model parameters (#264) ([e70e0e9](https://github.com/kmnhan/erlabpy/commit/e70e0e971d6120a4472c7c30c203a8bcd307a94c))

  Changing model parameters now merges parameters more intelligently. Parameters that exist in both the old and new models are retained with their current values. Also, expressions are transferred if they can be evaluated with the new model's parameters; otherwise the computed value and bounds are

  copied instead.

- **ftool:** add overlay plot (#263) ([764379a](https://github.com/kmnhan/erlabpy/commit/764379a985ea0f87b0ba7b2509934a72706bd8d4))

  Adds a parameter overlay checkbox next to the parameter selector for 2D fits that plots the selected parameter on the 2D image.

- **analysis.fit:** add a Shirley background option to `MultiPeakModel` (#258) ([edcecb5](https://github.com/kmnhan/erlabpy/commit/edcecb5b680099f53b036c0756c95a04ce3b25e1))

  `MultiPeakModel` now supports a Shirley background.

  This also changes `MultiPeakModel.eval_components` to return several named background components instead of a single `_bkg` entry. This may require changes to user code that references the background.

### 🐞 Bug Fixes

- **restool:** ensure fit results are computed inside the thread for dask-backed inputs ([60786ae](https://github.com/kmnhan/erlabpy/commit/60786aec4a3a0a95d1247003d5028f2d6f235799))

- **ftool:** fix thread lifetime handling and possible deadlock on very fast fits ([7fe75fb](https://github.com/kmnhan/erlabpy/commit/7fe75fbf20a62c9c28825952a889987d8653763d))

- **restool:** resolved threading issues related to canceling fits and closing window while fit is running ([aedf5da](https://github.com/kmnhan/erlabpy/commit/aedf5da9ae305285466e688b3268e746f919f3a5))

- **imagetool:** suppress duplicate UI alerts for exceptions and warnings (#271) ([68c2893](https://github.com/kmnhan/erlabpy/commit/68c2893e07a76c5fce54c4bfd60caae02d38ce2f))

  This fixes an issue where multiple alert dialogs would appear for the same error condition when creating ImageTool windows or loading workspaces, leading to a hang on Windows.

- **imagetool:** allow out-of-bounds center values in RotationDialog ([e677e58](https://github.com/kmnhan/erlabpy/commit/e677e58ed2cf812c9ae3402073fa3cb0522e97e5))

  Center coordinates are no longer clamped to the current data bounds. This lets users rotate around arbitrary points (including outside the visible coordinate range).

- **imagetool:** improve server shutdown handling and timeout management ([f8135cd](https://github.com/kmnhan/erlabpy/commit/f8135cd4779cec12bb2e8105933cf968f0a36e05))

- **analysis.image:** make `boxcar_filter` compatible with dask arrays ([ea80731](https://github.com/kmnhan/erlabpy/commit/ea8073159c3cae67b27c36bd9417a6cbf16b0bae))

- **analysis:** enforce coordinate validity in filters and correlation ([c699574](https://github.com/kmnhan/erlabpy/commit/c6995746abe010f21f911e9913823e42fe6b343a))

  Tighten coordinate handling in gaussian filters and autocorrelation, and raises on invalid/degenerate spacing. This prevents divide-by-zero issues and makes errors explicit for constant coordinates.

- **imagetool:** correct formatting of error traceback ([8b90db8](https://github.com/kmnhan/erlabpy/commit/8b90db837e899c6de4a66e4e42a599c590da0ca1))

- **analysis:** correctly handle dimensions of size 1 across various functions ([67875c6](https://github.com/kmnhan/erlabpy/commit/67875c64bb6f476ed0649b9e4526c844520d6f65))

- **dtool:** handle data with dimensions of size 1 ([5d53894](https://github.com/kmnhan/erlabpy/commit/5d53894dc451c89ee253220300f085c1971c98c1))

- **interactive.utils:** improve cut tolerance (histogram) handling for scalar and iterable inputs ([e5e159f](https://github.com/kmnhan/erlabpy/commit/e5e159f3775b15973e93079413c10f23b80884c2))

- **interactive.utils:** handle singleton dimensions in `array_rect` ([5ea9163](https://github.com/kmnhan/erlabpy/commit/5ea9163a3dd4e1fece7f43444b293fddad8285b4))

- **imagetool:** avoid false non-uniform axes for user _idx dims ([42f073e](https://github.com/kmnhan/erlabpy/commit/42f073e4afb62eb5ca7ef6fd89a12358f91af2f2))

  Refine ImageTool so that non-uniform axis detection so only dims created by `make_dims_uniform` are treated as non-uniform. This prevents accidental misclassification when users provide their own `*_idx` dimensions.

- **interactive:** ensure spinbox value updates and validation checks are accurate ([0c4e67e](https://github.com/kmnhan/erlabpy/commit/0c4e67e895d795e30c33fe6306274ea65811b53c))

- **qsel.average:** average over all dimensions when no dimension is specified ([54d460b](https://github.com/kmnhan/erlabpy/commit/54d460bc3ce74473f69b0a141e44d2ea7be49e6a))

  `DataArray.qsel.average()` now averages over all dimensions when `dim=None` is passed to match the behavior of `DataArray.mean()`.

- **imagetool:** average coordinates when binning over non-uniform axes ([bce5a66](https://github.com/kmnhan/erlabpy/commit/bce5a66c67ebac122d38346d092f1881e2838ee7))

  When binning over non-uniform axes, coordinates associated to the non-uniform dimension were dropped instead of being

  averaged. This commit fixes that by using `qsel.average()` to average the coordinates along the binned dimensions.

- **qsel:** drop non-numeric coordinates silently when averaging instead of raising an error ([26b4b29](https://github.com/kmnhan/erlabpy/commit/26b4b29351c8298c7c2248248f04af1ada38092e))

### ⚡️ Performance

- **imagetool:** micro-optimization for restoring single cursor state ([09619f3](https://github.com/kmnhan/erlabpy/commit/09619f34f3dd07371af2f1cd3d17e17fc2dfd158))

- **itool:** avoid unnecessary deep-copying of data ([4ef1bd2](https://github.com/kmnhan/erlabpy/commit/4ef1bd2918b9fc63ed0777ad41f54ed7a1942a2b))

- **manager:** speed up closing multiple ImageTool windows (#272) ([4c334a5](https://github.com/kmnhan/erlabpy/commit/4c334a5cb901577f47b92a6849b0ea3db3a026b9))

- **ktool:** ensure updates are smooth under rapid input parameter changes (#267) ([133205e](https://github.com/kmnhan/erlabpy/commit/133205ea4112195b351db9f7614125d45c7d245f))

- **analysis.transform:** disable parallel interpolation in `shift` with order 1 and add some parameters for further optimization ([b53e89f](https://github.com/kmnhan/erlabpy/commit/b53e89fea6640f1bb3648b2e51971e236840b425))

  Uses serial interpolation in `shift` for compatibility with workflows that utilize multiprocessing, like dask. Also adds new parameters `keep_dim_order` and `assume_sorted` which further optimizes the graph for dask-based workflows.

- **ftool:** cache y values for 2D data ([e2c4611](https://github.com/kmnhan/erlabpy/commit/e2c46114690edad60d5bfca0c10b5e3364d25400))

- **analysis.correlation:** micro-optimization to use shallow copy ([d5a88b7](https://github.com/kmnhan/erlabpy/commit/d5a88b79413a6c7c3d47e56aed9a7261bd31313d))

- **imagetool:** micro-optimize shallow copy when updating data ([5e7d4fe](https://github.com/kmnhan/erlabpy/commit/5e7d4fe1f46777948aa1e9faab41e2ef1143a41d))

- **interactive:** defer ImageTool UI updates (#262) ([e2ad0e8](https://github.com/kmnhan/erlabpy/commit/e2ad0e84aebe1f7bd9ef55386c0cbfc4849a5563))

  ImageTool now lazy-populates colormap and control UI to reduce startup time, and avoids auto-showing windows when loading multiple DataArrays at once. The window contents are now computed on demand.

### ♻️ Code Refactor

- **manager:** change console toggle shortcut to `Ctrl+J` ([9ebb92f](https://github.com/kmnhan/erlabpy/commit/9ebb92f0e21120b3e041bf0fc0fea19ecd157d82))

- **ftool:** ask for confirmation before transposing data ([580c933](https://github.com/kmnhan/erlabpy/commit/580c93375980008262f99f93eb08671fd5db9561))

## v3.19.2 (2026-01-27)

### 🐞 Bug Fixes

- **ftool:** fix state restoration for 2D data ([8736d68](https://github.com/kmnhan/erlabpy/commit/8736d68305a63962d7fa02ff8b695652c0fa436a))

- **goldtool:** use adaptive decimal steps for range selection ([8942b45](https://github.com/kmnhan/erlabpy/commit/8942b453b8417b86fe405d540316b9c78196fc06))

  The range selection spinboxes will now adjust its number of decimals based on the coordinates of the input data.

- **ftool:** update parameters for all slices in 2D data when changing the model ([d358f9d](https://github.com/kmnhan/erlabpy/commit/d358f9db6f6dc1ca1a919029a3d53881bc589e03))

- **ftool:** make initial values of parameters change more consistently with user expectations when making changes to the model options that change the parameter set ([6ec1785](https://github.com/kmnhan/erlabpy/commit/6ec178599e6e2131df9c9743bbd7ab81d4eadc88))

- ensure compatibility with coordinates with negative increments across the codebase (#255) ([5478eb0](https://github.com/kmnhan/erlabpy/commit/5478eb03e6d0bd970e9623727d45a2f6155a0147))

  Many functions and interactive tools returns wrong results or raises ambiguous errors when working with data with coordinates that are decreasing. This commit ensures that the following functions and tools function correctly for such data:

  - `gaussian_filter`, `gaussian_laplace`, `diffn`, `scaled_laplace`, and `curvature` in `erlab.analysis.image` module

  - Cropping and code generation in ImageTool

  - `goldtool`, `restool`, `ftool`, `dtool`

- **ftool:** fix transpose button not working for 2D data (#254) ([dde56c0](https://github.com/kmnhan/erlabpy/commit/dde56c06aa3e042245ccbafcd96c1c1edb6fc961))

## v3.19.1 (2026-01-22)

### 🐞 Bug Fixes

- allow read-only arrays to be passed to `_split_uniform_segments` ([d5d9b97](https://github.com/kmnhan/erlabpy/commit/d5d9b976192cd9510d5f01cb07331eaab9a90522))

- **ftool:** improve fit cancellation handling ([eef9c21](https://github.com/kmnhan/erlabpy/commit/eef9c21ba5fe99d7186ce8111a5f0e3a2cbec89f))

- **ftool:** allow changing fit range during 2D fit propagation ([c16b734](https://github.com/kmnhan/erlabpy/commit/c16b7341ee9b17fa618f1751d10934e33f57e8fc))

- **goldtool:** allow polynomial degree to be 0 (effectively functions as weighted average) ([d3f4641](https://github.com/kmnhan/erlabpy/commit/d3f46413c45a6316a72fffd48404fff1525a1464))

- **ktool:** fix unit for inner potential showing as degrees ([e8322dd](https://github.com/kmnhan/erlabpy/commit/e8322ddd1403373959b1ab7021c67e0478d45d10))

- **interactive:** prioritize HDF5 format when saving fit results (#252) ([16b46d8](https://github.com/kmnhan/erlabpy/commit/16b46d8a47f125e4c84104c9eabd7093b1dd467d))

- **analysis.gold:** correctly fit spline along dimensions other than alpha (#250) ([60aa88a](https://github.com/kmnhan/erlabpy/commit/60aa88aa105405718dd8fbc252a80cdc433ed31c))

- **io:** improve handling of non-uniform coordinates in `save_wave` (#245) ([404882d](https://github.com/kmnhan/erlabpy/commit/404882d7cab7c13f0c50e146bbf91daa42723397))

  Non-uniform coordinates are now replaced with index-based coordinates when saving to Igor waves, with a user-level warning.

  Also combines multiple warnings complaining about dropped non-dimension coordinates into a single warning to reduce clutter.

### ⚡️ Performance

- **analysis.transform.shift:** improve speed for linear interpolation (#251) ([2a391fd](https://github.com/kmnhan/erlabpy/commit/2a391fd9830ab4035d0fee63f84ef225655933cc))

  Speeds up `erlab.analysis.transform.shift` for `order=1` and `mode='constant'` by switching to a fast linear interpolation implementation instead of `scipy.ndimage.shift`.

### ♻️ Code Refactor

- **ftool:** `ftool` now accepts fit result datasets saved from `xarray-lmfit` so that users can load and visualize previous fit results in the GUI. ([6773511](https://github.com/kmnhan/erlabpy/commit/67735117be6ec032489eb3b5172cc7e94f49755d))

- **docs:** add information about AI assistance and the [new VS Code extension](https://marketplace.visualstudio.com/items?itemName=khan.erlab) to the getting started guide ([ca09e99](https://github.com/kmnhan/erlabpy/commit/ca09e9997e71cd136914c9c0cb6c0bddb8828d40))

- remove curvefittingtool, nobody uses it anymore ([cb23d93](https://github.com/kmnhan/erlabpy/commit/cb23d93b72e9fc5c55d0f0ab46c379a2a4777996))

## v3.19.0 (2026-01-09)

### ✨ Features

- **analysis.fit:** add voigt peak shape to `MultiPeakModel` ([547d4ab](https://github.com/kmnhan/erlabpy/commit/547d4ab8188e7a9a596bb399219238c62b3be324))

- **io:** support loading data with chunks for some loaders ([c5cc15b](https://github.com/kmnhan/erlabpy/commit/c5cc15bdddeb16f1fa7c1e0977c2d338d7d27b3d))

  Some supported loaders (`erpes`, `maestro`, `ssrl52`) now accept a `chunks` argument in `erlab.io.load`. Users can control the chunk size when loading large datasets to optimize memory usage and performance. The default chunking is `None`.

- **imagetool:** add reload action directly to ImageTool window ([6529b33](https://github.com/kmnhan/erlabpy/commit/6529b3336fec9cc4da11b2def858ef4fd76a60a1))

  The reload action was only available in the manager right-click context menu. Now, it is also accessible directly from the ImageTool window's File menu and also with a standard refresh keyboard shortcut.

- **interactive:** add option to ignore specific warning messages in ImageToolManager ([79ef0d7](https://github.com/kmnhan/erlabpy/commit/79ef0d7e782cea87e20233ffc9ccdcb5b5befa9c))

  When a warning dialog is shown in the ImageToolManager, users can now choose an `Ignore` button. This will suppress future warnings with the same message for the duration of the session.

- **erlab.analysis.fit:** add 2 new models for data fitting ([9baea86](https://github.com/kmnhan/erlabpy/commit/9baea86a6538ceb8fa7dfb1e7f69441af6bf61b6))

  Adds `TLLModel` which represents a Tomonaga-Luttinger liquid power-law suppression of the density of states, and `SymmetrizedGapModel` which represents the superconducting gap spectral function symmetrized about the Fermi level.

- **analysis.interpolate:** add `leading_edge` function that computes the leading edge of EDCs. ([846aafc](https://github.com/kmnhan/erlabpy/commit/846aafc058e819db882ac73161e6219f8b5ddc7e))

- add interactive GUI for curve fitting ([633f722](https://github.com/kmnhan/erlabpy/commit/633f7229a9258ee9fac38144a945bdaa7f88000b))

  Adds a new `erlab.interactive.ftool` tool that can be used to interactively fit arbitrary 1D lmfit models to 1D and 2D data.

- **analysis.fit:** add oversampling parameter to convolution fit function  for improved accuracy ([dea64ff](https://github.com/kmnhan/erlabpy/commit/dea64ffc4295680b7568e1b78f6d9d65eb25499b))

  With narrow peaks smaller than the data step size, convolution-based fitting can produce inaccurate results due to undersampling. This commit introduces an 'oversampling' parameter to the convolution fit function, allowing users to specify a higher sampling rate during convolution operations.

  Oversampling is also available as a parameter to `MultiPeakModel`.

- **analysis.fit.models:** add rough guess of peak centers and widths to `MultiPeakModel` ([0c45f93](https://github.com/kmnhan/erlabpy/commit/0c45f93249f7a9972da308573a27f4c8aeb26fd6))

  MultiPeakModel's `guess` method now estimates peak centers and widths based on the input data, improving initial parameter estimates for fitting. Note that this is a basic heuristic and will only work when peaks are well-separated and distinct.

- add functions for plotting arbitrary BZ slices ([2bdd1fc](https://github.com/kmnhan/erlabpy/commit/2bdd1fc12219f245eacba7c701e326fa2e5302fe))

  Adds functions to compute the intersections of Brillouin zone boundaries with arbitrary planes in k-space.

  Also updates `ktool` to use the new functions, improving visualization of BZ slices.

### 🐞 Bug Fixes

- **io.plugins.ssrl52:** check ssrl loader correctly loads all example files including camera ([24656b0](https://github.com/kmnhan/erlabpy/commit/24656b0d0a260656b720da86bbc98c6ea81dc355))

- **imagetool:** fixes an issue where disabling setting cursor colors from coordinate values did not work as intended ([9718a8a](https://github.com/kmnhan/erlabpy/commit/9718a8ab3ccd27947445b0a08f1c87cab9312d17))

- **manager:** improve running check reliability ([4192eba](https://github.com/kmnhan/erlabpy/commit/4192eba657b7f915352cd4acdaa792d2f56f7c8e))

  The previous implementation of `is_running` relied on checking if the TCP port was open, which could lead to false positives if the port was occupied by another process. The updated implementation uses ZeroMQ's monitoring capabilities to verify that the server is actively responding to handshake events, providing a more accurate assessment of its running state.

- **manager:** add timeout for communication with ImageTool Manager to prevent hangs in user code. ([fae261f](https://github.com/kmnhan/erlabpy/commit/fae261f6c6c2c7cc4483ed04240b8d6fdbb5644f))

  The default htimeout is set to 15 seconds, and can be configured by the `ITOOL_MANAGER_ZMQ_TIMEOUT_MS` environment variable.

- **interactive:** fix inconsistent Ctrl+W behavior in tools, especially on macOS ([4c7ccef](https://github.com/kmnhan/erlabpy/commit/4c7ccef090efe70709940b694d2c27d4952c8b87))

- **restool:** fix trying to fit sometimes resulting in a RuntimeError ([610649c](https://github.com/kmnhan/erlabpy/commit/610649c908cfc9580829f8e569fc0d7b7aa65a47))

- **analysis.fit.models:** properly display reprs for `FermiEdgeModel` and `FermiDiracModel` ([d71f40a](https://github.com/kmnhan/erlabpy/commit/d71f40ac4be5ca4a39b5c6c76bc928ff58dcbc18))

- **analysis.mesh:** fix undoing automatic straight slit Fermi level correction for data containing NaNs ([9c0dcb2](https://github.com/kmnhan/erlabpy/commit/9c0dcb2a9ad7e68ea5b43ea9a9b7b2604367714a))

- **interactive:** make interactive tool windows close completely when pressing Ctrl+W if it is not in the ImageTool manager ([3350324](https://github.com/kmnhan/erlabpy/commit/335032481e07973c2e2c76eb06e48be69c2181a1))

- **imagetool:** fix error when dragging cursor line with alt key pressed ([a7ef23f](https://github.com/kmnhan/erlabpy/commit/a7ef23f36ddbcfbb1c3eb1ea4421f5fef72c6971))

- **manager:** fix duplicate error messages for standalone build of ImageTool Manager ([4428604](https://github.com/kmnhan/erlabpy/commit/4428604b95c4a97a65f21b49ac801e106fb5a4a1))

### ⚡️ Performance

- **analysis.fit:** speed up convolution by using `fftconvolve` ([ab974a7](https://github.com/kmnhan/erlabpy/commit/ab974a717faa43ac8e9b8c3e7f556566728b2d18))

### ♻️ Code Refactor

- **analysis.fit:** improve gaussian convolution stability and accuracy ([3cc0718](https://github.com/kmnhan/erlabpy/commit/3cc0718dab84263ab1228748176b3bef052b12f8))

- **analysis.fit:** set default coefficients for `PolynomialModel` and `StepEdgeModel` ([2b3aa9a](https://github.com/kmnhan/erlabpy/commit/2b3aa9a82ac22ca22fc95a4a03b65b0e5c01b5e0))

- **analaysis.fit.minuit:** allow passing lmfit parameters directly to `from_lmfit` ([9eef563](https://github.com/kmnhan/erlabpy/commit/9eef563b6a7bdbc44c9a6405b62e798c644e70d4))

- **analysis.fit.functions.general:** add defaults to `gaussian_wh` and `lorentzian_wh` ([3ceb79c](https://github.com/kmnhan/erlabpy/commit/3ceb79c4c251c183e09785b9aa7adfa0cf453102))

## v3.18.0 (2025-12-14)

### ✨ Features

- **imagetool:** improve dimension handling, add support for 1D data ([2104d92](https://github.com/kmnhan/erlabpy/commit/2104d92a00b37e586920a1894ef932800d078035))

  1D inputs are now automatically converted and displayed as 2D data, effectively enabling support for 1D data. This also enables the `Open in New Window` button in the right-click menu for line profiles. Users can now directly load and analyze 1D datasets like core level spectra.

  This change also disables automatic squeezing of dimensions of size 1 for <5D data, so that the data is preserved as-is when opened in ImageTool.

- **imagetool:** add dynamic cursor colors ([0b33b95](https://github.com/kmnhan/erlabpy/commit/0b33b95b7ce7a7f758b8e341d88f6eaed617a12f))

  Adds a new feature to ImageTool allowing cursor colors to be set dynamically based on their coordinates. With the new option, cursor colors change dynamically depending on their positions. This feature can be enabled from the "Set Cursor Colors by Coordinate..." menu option under the View menu.

- **manager:** add direct removal of windows ([5d104ed](https://github.com/kmnhan/erlabpy/commit/5d104edb18b39c37565b8188c453a86885d33dbc))

  The currently active window can now be directly removed from the ImageTool manager without switching to the manager interface by using the keyboard shortcut `Delete` (`fn + Backspace` on MacBook keyboards). A confirmation dialog is presented to prevent accidental deletions.

- **imagetool:** export plots to matplotlib ([5f0379f](https://github.com/kmnhan/erlabpy/commit/5f0379f35eefe8c7829940fa3b5639733cb8d14f))

  Adds ability to export plots from the ImageTool to matplotlib code. The new functionality is available via the right-click context menu on each plot.

- **qsel:** allow multiple widths for multiple indices ([4424c21](https://github.com/kmnhan/erlabpy/commit/4424c2167f1dbc075c5861fbd911ce0a4dc2d3d8))

- add support for Python 3.14 (#226) ([9003791](https://github.com/kmnhan/erlabpy/commit/9003791a0905d6246cf61e437dc73c353c2ee614))

- **io.plugins.ssrl52:** reimplement loader to support dask (#224) ([440012a](https://github.com/kmnhan/erlabpy/commit/440012ab7b3ee77566aeeb32c13c878b58de559e))

  Rewrites the SSRL 5-2 data loader to use xarray native methods. Data are now loaded as dask arrays with automatic chunking by default.

- **interactive:** add interactive mesh removal tool with UI and integration into ImageTool ([7f0a920](https://github.com/kmnhan/erlabpy/commit/7f0a920ca39038aaa42287bb400d7a9e794646ed))

- **analysis:** add new `mesh` module for experimental Fourier-based mesh removal ([4c5e1c7](https://github.com/kmnhan/erlabpy/commit/4c5e1c7391185af24bf55eee21e75818f97354f2))

### 🐞 Bug Fixes

- **imagetool:** better instance management, prevent premature closing and memory leaks ([9fdbbfd](https://github.com/kmnhan/erlabpy/commit/9fdbbfddc32405e4c01ff42e5b80cc24c65aa09a))

- **io.plugin.merlin:** ensure region numbers are only processed if region files are found (#230) ([8ef0882](https://github.com/kmnhan/erlabpy/commit/8ef088235c939cc13640edd46b005dc8eba496a2))

- **manager:** fix inconsistent behavior for unarchived tools ([bad1406](https://github.com/kmnhan/erlabpy/commit/bad14063d92a5237b6814c89e87a9a44379813e2))

- **plotting.plot_slices:** also convert axis labels to fancy ones for line plots ([aec318f](https://github.com/kmnhan/erlabpy/commit/aec318f94709a404a920049e66bdb22f22d38ea0))

- **imagetool:** disable errors due to non-plottable associated coordinates ([1bb0d0b](https://github.com/kmnhan/erlabpy/commit/1bb0d0b000c93316d53088da6366d4de8b253def))

  Data with associated coordinates that cannot be converted to float64 (e.g., str) would cause ambiguous errors when displayed. This change ensures that such coordinates are silently skipped.

- **interactive:** fix some issues with DataArray handling and colormap settings ([9dfc7b8](https://github.com/kmnhan/erlabpy/commit/9dfc7b8b12703f3cf0e0c4081fc184bf00627ccc))

- **manager:** display progress bar correctly in the packaged version ([8b8498d](https://github.com/kmnhan/erlabpy/commit/8b8498df4f9f31e49654be4f87be1720932a453b))

- **manager:** fix very large DataArrays (>2 GB) failing to send via socket (#221) ([607eeac](https://github.com/kmnhan/erlabpy/commit/607eeac039ca27819a2dd4215200a38333f549d1))

### ⚡️ Performance

- **imagetool:** delay associated coords calculation until needed ([067a550](https://github.com/kmnhan/erlabpy/commit/067a5504f6dbd7ea7294147dab30c24e3a747633))

  Associated coordinates for each dimension are now not accessed until they are needed for plotting. This improves performance when loading large data with many associated coordinates.

### ♻️ Code Refactor

- **io.plugins.merlin:** automatically complete incomplete motor positions when loading data (#228) ([4c8d24f](https://github.com/kmnhan/erlabpy/commit/4c8d24fd28c354abd2641dfc077db261cf429357))

  Data with incomplete motor positions are now automatically completed using the start and step size, while showing a warning.

- **manager:** move show/hide/archive actions from Edit menu to File menu ([2eda37c](https://github.com/kmnhan/erlabpy/commit/2eda37ca92d2ee6b19343dbd57fe771afe17a750))

- **interactive.utils:** update `generate_code` to support multiple assignment ([17e8d30](https://github.com/kmnhan/erlabpy/commit/17e8d30c7e2e996f7194add612eda3507cb99dc0))

## v3.17.0 (2025-11-24)

### ✨ Features

- **manager:** label watched variables from different notebooks with different colors ([413eb00](https://github.com/kmnhan/erlabpy/commit/413eb00f4fb29e5e455465df21643b8277a7e3c6))

- **manager:** fully support dask arrays (#216) ([46ce5a3](https://github.com/kmnhan/erlabpy/commit/46ce5a31a79df49e8007d494243a66c62ff23dc9))

  Dask-based DataArrays are now fully supported for all ImageTool manager features including notebook integration and data retrieval. If a dask graph includes non-picklable functions, it will be automatically serialized using cloudpickle to ensure compatibility.

  This change introduces incompatibility with older versions of ImageTool manager. The manager will still be able to receive data from older versions, but older versions of the manager will not be able to handle requests from this version.

- **imagetool:** add menu for viewing all undo/redo history ([3b8fbad](https://github.com/kmnhan/erlabpy/commit/3b8fbad15a5196a1bbc8cbc2883afb9435258882))

- **interactive:** add magic commands `%ktool`, `%dtool`, `%goldtool`, and `%restool` for launching various interactive tools from Jupyter notebooks ([1c69e3e](https://github.com/kmnhan/erlabpy/commit/1c69e3e1f1db4d8245fdef35d60ea9d2ad2d4747))

- **manager:** show warnings as pop-up ([acabaf9](https://github.com/kmnhan/erlabpy/commit/acabaf921788f719327eeceba0415010e3550e75))

  Warnings emitted from the code are now shown in the ImageTool manager in dialogs. Also adds logging functionality for debugging.

- **manager:** support reloading data containing multiple DataArrays in a single file ([1d76d34](https://github.com/kmnhan/erlabpy/commit/1d76d34053eefb49864005a617b97b58142138b4))

- **io.plugins.merlin:** add support for multi-region scans ([9293556](https://github.com/kmnhan/erlabpy/commit/92935560680a2a2e5aec9531caca8dd70e21d438))

  Multi-region scans are now loaded as DataTrees, with each region as a separate branch. Multi-region motor scans are also supported.

- **io:** add support for automatic concatenation of DataTrees ([3324a17](https://github.com/kmnhan/erlabpy/commit/3324a17377f752e97198d2818739f38d47ec211d))

- **imagetool:** add polygon ROI support (#202) ([dcd9754](https://github.com/kmnhan/erlabpy/commit/dcd97547f0acaf57c81c9e5809ec71119a3f272c))

  This commit introduces support for polygonal Regions of Interest (ROIs) in ImageTool. For each image plot, users can now create a polygon or line ROI from the right-click context menu. The created ROI can be manipulated by dragging its vertices. New vertices can be added by clicking on the edges of the polygon, and existing vertices can be removed by right-clicking on them. The right-click context menu of a ROI also includes options such as editing the ROI's coordinates directly, deleting the ROI, and multidimensional slicing of the data along the edges of the ROI or masking within the polygonal area.

- **analysis.gold:** allow fermi edge fitting functions to be used with any angle dimension and higher dimensional data ([b5f007a](https://github.com/kmnhan/erlabpy/commit/b5f007ac2502d1e34062c8e6e2216b0c36bd0aa3))

  Adds an 'along' parameter to the functions like `edge`, `poly`, and `correct_with_edge` to specify which dimension to use for fitting. Previously, these functions assumed an 'alpha' dimension, limiting their applicability.

  With this change, the functions can also fit higher dimensional data; for instance, a 3D DataArray containing hν-alpha-eV data can be passed directly to `edge` or `poly` to get a multidimensional fit.

  Dask parallelization is also automatically handled for chunked inputs, as long as the data is not chunked along the energy dimension. Previously, passing a dask array to `edge` used to fail miserably.

- **manager:** allow user to edit keyword arguments when loading data by drag-and-drop (#199) ([7fc89db](https://github.com/kmnhan/erlabpy/commit/7fc89dbc94c31298ae1d2543a0cee06b07fe5548))

  When loading data via drag-and-drop, users can now specify custom keyword arguments for the loader functions.

### 🐞 Bug Fixes

- **imagetool:** make coordinate edit dialog display the full precision of coordinate values ([4afa974](https://github.com/kmnhan/erlabpy/commit/4afa974a9cdff1006bb70f0b5ecb9f4a5a174129))

  When editing coordinate values in the image tool, the start and end/step spinboxes were only showing up to 4 decimal places, which could lead to loss of precision. This change updates the dialog to allow full precision input.

- **imagetool:** fix coordinate edit dialog reset button not working ([66b7427](https://github.com/kmnhan/erlabpy/commit/66b74279254f559250f17b45745924779c947420))

- **imagetool:** fix state restoration of viewbox autorange and reduce unnecessary refreshes (#214) ([27989f1](https://github.com/kmnhan/erlabpy/commit/27989f1b7f00c13bf4d587d0a8eb2829861298f1))

- **imagetool:** retain keyword arguments to loader function when reloading data ([8717bd1](https://github.com/kmnhan/erlabpy/commit/8717bd1c35fe14bb57739045a2eae600bed817a5))

- **imagetool:** retain colorbar reversed state when opening in new window ([3c2e14d](https://github.com/kmnhan/erlabpy/commit/3c2e14d87d078cff392b4e4742f340007f2495da))

- **imagetool:** include watched variable name in code copied from dialogs ([1248dfd](https://github.com/kmnhan/erlabpy/commit/1248dfdd79c3b2219fc504272f4c9a8a3f99e4bd))

- **imagetool:** fix regression with all-NaN data ([41d13ed](https://github.com/kmnhan/erlabpy/commit/41d13ed0f8457f849dd9470821f209cff87e2840))

- **interactive:** ensure compatiblilty with pyqtgraph 0.14.0 ([e12cb4e](https://github.com/kmnhan/erlabpy/commit/e12cb4edee7f6b95337949bc3112e76174329689))

  `pyqtgraph 0.14.0` introduced changes that affected the behavior of linked views and range updates, which impacted some tools and tests.

- **imagetool:** update shortcut for copying cursor values to `Ctrl+Shift+C` instead of `Ctrl+C` due to conflict with standard copy action ([336cc99](https://github.com/kmnhan/erlabpy/commit/336cc9979496a35346aaf69c43e3bbd8ce75f37b))

- **imagetool:** apply crop to copied selection code ([6f3cf44](https://github.com/kmnhan/erlabpy/commit/6f3cf4496dd7ea05f0c1463d67451f4713adeab1))

- **manager:** unify window close shortcut across all platforms ([0d32830](https://github.com/kmnhan/erlabpy/commit/0d32830e3a892b3c039c71db6b65b32603e25504))

  Windows sometimes had `Ctrl+F4` as the close shortcut. This change makes `Ctrl+W` the standard close shortcut across all platforms and all interactive windows, improving consistency.

- **analysis.transform.shift:** resolve dask chunk size issues when using chunked arrays with `shift_coords=True` ([d6be258](https://github.com/kmnhan/erlabpy/commit/d6be258f3e93ea27d2da3539b0e6e8220748becc))

### ♻️ Code Refactor

- **imagetool:** improve colormap handling logic ([00c7b90](https://github.com/kmnhan/erlabpy/commit/00c7b90beb7b9566ea744516bbd9106216ba913a))

- **interactive:** allow closing interactive tools with Ctrl+W ([6fdcf86](https://github.com/kmnhan/erlabpy/commit/6fdcf864b847f939f81cea148192ed69a34ed56c))

- **io:** improve error message upon failure during preparing data for combination ([f5f5ede](https://github.com/kmnhan/erlabpy/commit/f5f5ede3f4c8ab72925f7843843a306df0ef9f88))

- **goldtool:** use execute like other tools ([ab5b80b](https://github.com/kmnhan/erlabpy/commit/ab5b80b419f7f096a47ffc2eb9894e85eb6ced78))

- **manager:** use macOS icon on other platforms ([da52629](https://github.com/kmnhan/erlabpy/commit/da52629f4ef3f5af695315d5821d16f95835b47c))

  Use the current macOS icon for the application window on all platforms to maintain a consistent look and feel across different operating systems.

- **imagetool:** change dimension name label buttons to labels ([44f4f48](https://github.com/kmnhan/erlabpy/commit/44f4f48e55b07d4840b41e13bcf6ed302c2e33a7))

  The dimension name label buttons in ImageTool actually did nothing, so they have been converted to static labels.

- **analysis.transform.shift:** do not prefilter by default since prefiltering messes up `shift_coords=True` use case ([5b671f4](https://github.com/kmnhan/erlabpy/commit/5b671f42716538af22a9d17096220669f60cc3d9))

## v3.16.2 (2025-11-13)

### 🐞 Bug Fixes

- **analysis.gold.correct_with_edge:** allow fit result datasets without `modelfit_results` and also allow passing bare polynomial coefficients ([0b903c9](https://github.com/kmnhan/erlabpy/commit/0b903c9f824aba8be7ec919cf34ed73d48a9c989))

### ⚡️ Performance

- **imagetool:** micro-optimizations for slicing ([0c906a3](https://github.com/kmnhan/erlabpy/commit/0c906a375533c1603d27638fc3099b44675f7edb))

- **imagetool:** disable caching transposed data ([2e7cca2](https://github.com/kmnhan/erlabpy/commit/2e7cca29cae03ed80340e11db71d21626eee8bb2))

  Improves memory usage and performance by accessing the data directly without caching transposed versions.

- **imagetool:** greatly improve performance for dask-based data (#197) ([171c18f](https://github.com/kmnhan/erlabpy/commit/171c18f5f89f8f3a404de4ec85b2693cbd429512))

  Previously, indexing/slicing/averaging was done for all plots individually. This commit changes the behavior for dask-based data so that dask.compute is now called only once for a given update, which greatly improves performance when working with dask. Regular data retains the original behavior, but should benefit from additional optimizations such as improved signal handling when moving multiple cursors simultaneously and ignored image updates for plots that are hidden.

### ♻️ Code Refactor

- **io:** add `zarr` to optional dependencies and allow loading dataarrays stored with zarr if installed ([b42ccba](https://github.com/kmnhan/erlabpy/commit/b42ccbafdef6147c66200f78ccf844e2142da9f1))

## v3.16.1 (2025-11-11)

### 🐞 Bug Fixes

- **manager:** update installer script to remove old files to prevent conflicts on windows (#194) ([f2269cf](https://github.com/kmnhan/erlabpy/commit/f2269cfcf46fb8a3caa67cf0adc3caf9f8e2dfec))

- **manager:** fix missing win32com imports for numba on Windows standalone builds ([47142b2](https://github.com/kmnhan/erlabpy/commit/47142b241969a948fe9ac3c409c7f92a70a338bc))

- **analysis.transform.shift:** fix wrong shifted coordinate calculation ([973f3e6](https://github.com/kmnhan/erlabpy/commit/973f3e68b70c9b0ca0e458d34e1dec7513e96d46))

## v3.16.0 (2025-11-10)

### ✨ Features

- **ktool:** add BZ parameters to options ([ef4ae2e](https://github.com/kmnhan/erlabpy/commit/ef4ae2ed0c3d10bda42eaacc905522fd5ac3b088))

- **manager:** show Dask icon for chunked data ([a38780b](https://github.com/kmnhan/erlabpy/commit/a38780b805ec648adc72b14f3ee3a088017363ba))

  Displays an icon for chunked (Dask) data in the ImageTool manager.

- **imagetool:** add menu actions for editing dask chunk sizes ([925daec](https://github.com/kmnhan/erlabpy/commit/925daec6bbf5d697bbfbee0e512e734e7b21f126))

  Adds a new Dask menu to the ImageTool that includes actions for editing the chunk sizes of dask-backed data arrays directly from the GUI.

- **imagetool:** add file selector for loading HDF5 files with chunking ([5c5d53b](https://github.com/kmnhan/erlabpy/commit/5c5d53b9767f9ac9062419dd3afa7c3a8103baf0))

  File dialogs in the imagetool manager now include an option to load HDF5 files with `chunks="auto"` using xarray's `open_dataarray` function. This allows for efficient handling of large datasets by enabling lazy loading and chunking.

- **imagetool:** add normalize to view that adjusts color levels based on the currently visible data ([7be78c6](https://github.com/kmnhan/erlabpy/commit/7be78c6981a303ece9336625ac1fe013cede462b))

  Adds a new action to the right-click context menu of ImageTool image panels that adjusts the color levels to span the data values currently visible in the view, like AdjustCT in Igor Pro.

- **manager:** add more options to concat dialog ([8473728](https://github.com/kmnhan/erlabpy/commit/84737288f41f999c86209f8c672d180463c13210))

  The concatenation dialog now allows users to specify keyword arguments to `xarray.concat` such as `coords`, `compat`, `join`, and `combine_attrs`. Also add a checkbox to remove original tools after concatenation.

- **manager:** display watched variable name in tool title ([567e7cb](https://github.com/kmnhan/erlabpy/commit/567e7cb3cfaded5e3cf4f67abd60da996572c34e))

  When creating an ImageTool for a watched variable, a label is added just like for data loaded from files. This makes it easier to identify which variable is being displayed.

- **manager:** add menu for Dask client management ([aef4178](https://github.com/kmnhan/erlabpy/commit/aef41780d854a43465ae68d2f49a2e2c79089418))

  Adds a Dask menu to the main window, allowing users to connect to existing Dask

  clusters, create local clusters, and view client information.

### 🐞 Bug Fixes

- **plotting.general.plot_array_2d:** allow supplying custom cax for 2D colorbar ([a7711f8](https://github.com/kmnhan/erlabpy/commit/a7711f8709e5b794e8b34ef442dd14195638a241))

- **analysis.image:** rewrite `gaussian_filter` to support dask ([7d691d3](https://github.com/kmnhan/erlabpy/commit/7d691d3a4574892160dfb66a36e682d5afc505f0))

- **analysis.transform.rotate:** rewrite rotate function to support dask ([ea4ad00](https://github.com/kmnhan/erlabpy/commit/ea4ad0006f7360a0decf5984e3b679705b2e9246))

  The rotate function has been rewritten to support chunked inputs. The input array must not be chunked along the rotation axes.

- **utils.array.trim_na:** make trim_na work with dask ([ec267b3](https://github.com/kmnhan/erlabpy/commit/ec267b3468a8872034d7e6a6737b20a57ecb51a4))

- **analysis.transform.shift:** rewrite shift function to support dask ([fec0cf1](https://github.com/kmnhan/erlabpy/commit/fec0cf124034e384f7621574f943fa1c99610b59))

  The shift function has been rewritten to support chunked inputs.

- **explorer:** improve double click handling for directories and allow folders to be opened by plugins ([e5d795f](https://github.com/kmnhan/erlabpy/commit/e5d795f66bcaa6436d36d98fb44050a247c35ee2))

- **explorer:** correct file manager open command on Windows ([0325010](https://github.com/kmnhan/erlabpy/commit/032501048f6ad8cca477461a1b0a5a185a316fe5))

  Opening the current selection in the file manager on Windows was not working correctly due to an incorrect command format. This commit updates the command to use the proper syntax for selecting a file in Windows Explorer.

- **manager:** fix occasional failure to detect running manager instance ([63319a1](https://github.com/kmnhan/erlabpy/commit/63319a1578dae41fd44327eb5ad4543c9cac6e62))

- **ktool:** correct unit for work function spinbox ([384c4dc](https://github.com/kmnhan/erlabpy/commit/384c4dcf29c91f6373b5be90400061d52e345b08))

- **manager:** improve error message for trying to open unpicklable objects in ImageTool manager ([15f2968](https://github.com/kmnhan/erlabpy/commit/15f296846f1c68a00fc93a4b2ef61052a530fc97))

- **imagetool:** ignore mouse events from invisible plots ([b2e764a](https://github.com/kmnhan/erlabpy/commit/b2e764aeb7e3d385d823002a2dc800ea428166fd))

- **manager:** properly include watched var name in ktool code generation ([f90cf0b](https://github.com/kmnhan/erlabpy/commit/f90cf0b525a86da2dc6c7d2776d96a4463a45fcf))

- **manager:** fix workspace file explorer integration for standalone application ([93150ab](https://github.com/kmnhan/erlabpy/commit/93150ab0860f3e718ec53d4ec0434e10fea23ae1))

  Also resolves a related issue where double-clicking a file in the system file explorer while another instance of the application is running would fail in macOS.

### ⚡️ Performance

- **manager:** chunk by default when loading workspace ([4ee0a57](https://github.com/kmnhan/erlabpy/commit/4ee0a57f561045217389e4dc3c0630679d5beb79))

- **imagetool:** faster data slicing for dask arrays ([b215d2f](https://github.com/kmnhan/erlabpy/commit/b215d2f392deed4ea03a402a1cc7bbb82645a414))

  Optimizes performance by caching transposed graphs.

- **kspace:** do not allow dask rechunking for momentum conversion ([d42132e](https://github.com/kmnhan/erlabpy/commit/d42132e485a2131eb0fc0be5ea7d301d8c4e5d7f))

  During momentum conversion, rechunking can lead to excessive memory usage and slow performance; therefore, rechunking has been disabled. Users should ensure that their input arrays are appropriately chunked or loaded into memory before performing momentum conversion operations.

- **imagetool:** avoid recomputing data when showing or hiding the colorbar ([b5c27e0](https://github.com/kmnhan/erlabpy/commit/b5c27e066b6ab47aea6a492ec4388a3886c57bf5))

- **imagetool:** speed up initialization for dask arrays by optimizing global min/max calculation ([b9b08f6](https://github.com/kmnhan/erlabpy/commit/b9b08f6e91a1dbf9d9c09b8fabec3d57ffcd5eb6))

- **imagetool:** match drag refresh rate to screen refresh rate ([22bb48c](https://github.com/kmnhan/erlabpy/commit/22bb48c2cda1c069ad235459c930fca6de7bd8bd))

### ♻️ Code Refactor

- **imagetool:** make controls unfloatable ([912cd0a](https://github.com/kmnhan/erlabpy/commit/912cd0ab5ac14242e9d2145bd55d1c7813ae89a8))

- **interactive:** change default compute threshold to 256 instead of 2048 ([01c51f8](https://github.com/kmnhan/erlabpy/commit/01c51f81b6a3f31ec4819476e40261680b42b9d3))

- **manager:** add tooltips to link, dask, and watched var name icons ([b43063f](https://github.com/kmnhan/erlabpy/commit/b43063f6f4c5e1ad6f61a03b3b2ea8ad0bdb0024))

- **imagetool:** open in explorer if dropped files are folders ([a2616fd](https://github.com/kmnhan/erlabpy/commit/a2616fdf650809b1466f2b344130537aa9b45a5d))

  Previously, dropping folders into the imagetool would lead to an error message stating that files with extension '' are not supported. This commit changes the behavior so that if all dropped items are folders, they will open in a new tab of the tabbed explorer instead.

- **imagetool:** reorder some menu items for better grouping ([9cba0ac](https://github.com/kmnhan/erlabpy/commit/9cba0ac6422885c84ec5431bb09f42b1b65fe8dd))

- **manager:** show tool indices in batch rename dialog ([e05a923](https://github.com/kmnhan/erlabpy/commit/e05a9233a2a695c6b50430d0cdb03cf5cbaae09d))

## v3.15.1 (2025-10-29)

### 🐞 Bug Fixes

- **io:** make dataloader thread-safe (#185) ([c31755c](https://github.com/kmnhan/erlabpy/commit/c31755c3bc936a246bf5f27f92218c4ef53e8ea1))

  Ensure that the dataloader methods function as expected in multithreaded contexts. Especially, `current_loader` and `current_data_dir` are now context variables, meaning that they are now safe under multiple threads setting different values.

- **imagetool:** make associated tool access thread-safe ([6dcddf5](https://github.com/kmnhan/erlabpy/commit/6dcddf5d08a979f63a91b6efd050e4822edb65ef))

- **manager:** include real variable name when copying code for watched variables ([f6b6062](https://github.com/kmnhan/erlabpy/commit/f6b60625b81a2bd55fbd2ea0a044a4ba1f42be48))

- **imagetool:** fix wrong slot handling in PySide ([c456b1f](https://github.com/kmnhan/erlabpy/commit/c456b1f1a852a19e04c5524ffb06d67d23863d6f))

- add dask distributed to dependencies ([0c13ad4](https://github.com/kmnhan/erlabpy/commit/0c13ad410eb4640c3410e60131942579ccae8c34))

- **io.plugins.erpes:** fixes an issue where empty files would be cached when viewing info of DA maps in the data explorer ([b328611](https://github.com/kmnhan/erlabpy/commit/b328611f00f150e4f7d7b066dcb5345a0e067a6d))

- **goldtool:** better remaining time estimation ([495202d](https://github.com/kmnhan/erlabpy/commit/495202d92b0e8704a58f5b912df009a9e3a2bb28))

### ⚡️ Performance

- **imagetool:** improve performance with dask arrays ([9641043](https://github.com/kmnhan/erlabpy/commit/9641043046a9f8b187542bd21ac43cdffc3d5092))

## v3.15.0 (2025-10-18)

### ✨ Features

- **imagetool:** auto-compute small dask arrays ([4b10312](https://github.com/kmnhan/erlabpy/commit/4b103128dcd0ff1944bd3bdd6f3a7e347fb01c35))

  When loading data into the imagetool, if the data is a dask array and its size is below a certain threshold (configurable via `erlab.interactive.options["io/compute_threshold"]` or the settings GUI), the data will be automatically computed into memory. Default threshold is 2048 MB.

  Additionally, adds a "Load Into Memory" action to the `File` menu in ImageTool only visible for chunked arrays which calls `.compute()` on the data when triggered.

- **io.plugins.erpes:** cache .zip files as HDF5 files for faster loading ([412fdc4](https://github.com/kmnhan/erlabpy/commit/412fdc44e31911521733cb995499fb0e896b28a4))

  When loading a `.zip` file, cache it as an `.h5` file in a hidden cache directory. This speeds up subsequent loads of the same file. Also, DA maps are now always loaded as chunked (dask) arrays, improving scalability for large data.

- **manager:** show child tools ([ff1f9b1](https://github.com/kmnhan/erlabpy/commit/ff1f9b18721865b553c8c13df6500586e7ef00a6))

  When opening analysis tools (e.g., `dtool`, `ktool`, ...) from an imagetool in the manager, the child tools are now displayed in the manager as well. When saving and loading the workspace, the state of these child tools is also preserved.

  This change also enables the user to cherry-pick which tools to save when saving the workspace, or to load only a subset of tools from a saved workspace.

  Note that this change accompanies many changes across the whole interactive module under the hood. Although workspaces saved with older versions should still be loadable, workspaces saved with this version will not be loadable in older versions, with ambiguous error messages.

- **interactive:** add `show_traceback` utility function that displays error messages with highlighted tracebacks ([6798f83](https://github.com/kmnhan/erlabpy/commit/6798f83e54c3afcb6027630a40d07de3342f1912))

- **manager:** enable reindexing tools ([62b41a4](https://github.com/kmnhan/erlabpy/commit/62b41a47b5d2a60f156e234bbf633c036b8797ef))

  Adds a new action to reset all indices of ImageTools in the manager in the order they appear.

- **manager:** enhance integration with Jupyter notebooks ([69ef2af](https://github.com/kmnhan/erlabpy/commit/69ef2affb0bec022cb01527e99e8edd2773f1264))

  Adds a new magic command `%watch` to monitor and sync data between ImageTool manager and Jupyter notebooks. This feature allows users to easily update data in the notebook when changes are made in the ImageTool window and vice versa, facilitating a smoother workflow for data analysis and visualization.

  Also adds a new function, `erlab.interactive.imagetool.manager.fetch` which allows users to fetch a copy of the data in a specific ImageTool window in the manager by its index.

- **utils.hashing:** add utilities for hashing xarray DataArrays (#172) ([4fc1f5f](https://github.com/kmnhan/erlabpy/commit/4fc1f5fdfd9d5823e2d1ab707557e400c1588113))

  Adds a new module that provides `fingerprint_dataarray`, a function to generate a unique fingerprint for xarray DataArrays. This is useful for quickly comparing data and checking for changes.

### 🐞 Bug Fixes

- **io.plugins.maestro:** fix concurrent access to cache dir ([21f5df8](https://github.com/kmnhan/erlabpy/commit/21f5df8f4c0704c92716bd6548717f4469a57f92))

- **manager:** update icons in menubar on system appearance change ([eb357a3](https://github.com/kmnhan/erlabpy/commit/eb357a3cfd37a50452d7e74f897391f9ffc0268a))

- **io:** make igor datatree backend compatible with xarray 2025.9.1 ([8d8eab5](https://github.com/kmnhan/erlabpy/commit/8d8eab5765b5b8fe3aace706c949cb3e916a7a23))

- **manager:** improve compatibility with numpy <2.3 ([9019613](https://github.com/kmnhan/erlabpy/commit/901961371a58202ece5b8bdd3ed251f1acc17565))

  Note that from this version, the ImageTool manager is no longer compatible with previous versions of `erlab`.

- **io:** suppress xarray warnings due to new defaults introduced in pydata/xarray#10062 (#175) ([2f1cd64](https://github.com/kmnhan/erlabpy/commit/2f1cd6476b433fe958a1668395a28ff4886cd9e3))

### ⚡️ Performance

- **manager:** micro-optimizations to file loading mechanism ([be1c624](https://github.com/kmnhan/erlabpy/commit/be1c62435fcb9ba10ad27955b8423bfac5a25b2a))

- **explorer:** micro-optimization for data explorer rendering, might be effective on windows ([0f6ef67](https://github.com/kmnhan/erlabpy/commit/0f6ef67c3251701cb02cb5e144be6903cdde3a78))

### ♻️ Code Refactor

- **imagetool:** add icons for some menu actions and buttons ([b232640](https://github.com/kmnhan/erlabpy/commit/b232640121cdd240c139decc3d44ef5e974eda3c))

- explicitly remove support for Qt5 ([995c96b](https://github.com/kmnhan/erlabpy/commit/995c96bdba9dd1b079807b39ef3b26a40294a3aa))

- **io:** use dask for parallel loading ([081c706](https://github.com/kmnhan/erlabpy/commit/081c706b05fe51d6df849f25f0e547d5e8701236))

  This commit changes the parallel loading mechanism from `joblib` to `dask`. The `parallel_kwargs` attribute for loaders are now ignored. In order to configure parallel loading, users should set up the `dask` client accordingly.

- **manager:** allow using the `Enter` key (`Return` on macOS) to open selected items ([83ef7bc](https://github.com/kmnhan/erlabpy/commit/83ef7bcf26153c6a094701d6bdc7c262a3dffef3))

- **manager:** set workspace file default extension to `.itws` to avoid confusion with regular HDF5 files ([6455528](https://github.com/kmnhan/erlabpy/commit/6455528944972dea5d03181711f8ff38b4991900))

- new ImageTool Manager icon for macOS ([c15ce26](https://github.com/kmnhan/erlabpy/commit/c15ce268ac5f9bd1b4d17ac15e32d7660339db8f))

- **io.plugins.erpes:** add new temperature sensors ([b56f2b0](https://github.com/kmnhan/erlabpy/commit/b56f2b0aeaadf915a22021f5b0b5e67fdc36a1c6))

- use pydantic for user configuration handling (#179) ([252bf14](https://github.com/kmnhan/erlabpy/commit/252bf1409363f89221615487d9a24bb3ecfb6d6d))

  Changed the internal implementation of ImageTool user configuration handling, making future maintenance easier.

- **utils.formatting:** make some private formatting functions public ([da28dd5](https://github.com/kmnhan/erlabpy/commit/da28dd59ac8d82f1d502a2d36f50631b2aa3d4bf))

## v3.14.1 (2025-09-10)

### 🐞 Bug Fixes

- **qsel:** handle decreasing coordinates in width-based selection (#169) ([cff0bed](https://github.com/kmnhan/erlabpy/commit/cff0bed7d38c21e43ef27cc0d7d654c4e0199992))

- **imagetool:** make ImageTool work with dask arrays ([73f8ad6](https://github.com/kmnhan/erlabpy/commit/73f8ad6a898b6e22a757d3cb9bda1d1f409482e8))

  Passing dask arrays to ImageTool used to load the entire array into memory. This commit fixes that by ensuring that the data is kept as a dask array and is indexed lazily. However, this makes the GUI much slower to respond, so it is recommended to use ImageTool with in-memory arrays when possible.

- improve autoscaling behavior for `erlab.plotting.gradient_fill` ([fd065f2](https://github.com/kmnhan/erlabpy/commit/fd065f2eacf7bbf9e9ff8e5cc29c124423a8cdab))

- **utils:** fixes uniform spacing check not applying tolerance ([1ba2483](https://github.com/kmnhan/erlabpy/commit/1ba24832f4d9a210f91618f68d55d3c507561607))

### ⚡️ Performance

- speed up momentum conversion grid calculation ([8da5bc0](https://github.com/kmnhan/erlabpy/commit/8da5bc093ec33bdc4079c9b06e2f5d7c717e42b0))

  Improves speed of k-space grid calculation using `numexpr`. Should also reduce memory usage during momentum conversion for large data.

### ♻️ Code Refactor

- deprecate `DataArray.parallel_fit` in favor of `DataArray.xlm.modelfit` with dask (#167) ([385bfd2](https://github.com/kmnhan/erlabpy/commit/385bfd21cd55b7145e356ee915b079d76b74a436))

  Deprecates the `DataArray.parallel_fit` method in favor of using `DataArray.xlm.modelfit` with dask for parallel fitting. For more details, see the updated documentation in the curve fitting user guide.

- **io:** show current loader and data directory details in `erlab.io.loaders` representation ([63c4c50](https://github.com/kmnhan/erlabpy/commit/63c4c50a3da22aed063d4b0d8a1d7349e597cac4))

- **io:** sort loader registry alphabetically instead of by registration order ([bb8dcc2](https://github.com/kmnhan/erlabpy/commit/bb8dcc2191acfbaae80a5c16b00849c28af8b111))

- move `TINY` constant from `analysis.fit.functions.general` to `constants` ([b212062](https://github.com/kmnhan/erlabpy/commit/b212062f992e6a56013f878efd674ee775b60e85))

- adjust top level mthods in `analysis.mask` module ([2c6f004](https://github.com/kmnhan/erlabpy/commit/2c6f004027940661f21141971a1964ed21ac2cec))

- refactor 2D BZ vertices generation into `erlab.lattice.get_2d_vertices` function ([fa89077](https://github.com/kmnhan/erlabpy/commit/fa890779bb7fc8a1aee91111ef4b19b3160a3c39))

- move `erlab.plotting.bz.get_bz_edge` to `erlab.lattice.get_bz_edge` ([9c1e78d](https://github.com/kmnhan/erlabpy/commit/9c1e78d9ad316429c8d4241458ea9f7a5431ccb6))

- **plotting:** remove unused and undocumented functions from public API ([b2def4d](https://github.com/kmnhan/erlabpy/commit/b2def4d3450846f823052fdb3055cd6f13f8ac4c))

## v3.14.0 (2025-08-12)

### ✨ Features

- **imagetool:** add cursor color customization ([c90b52d](https://github.com/kmnhan/erlabpy/commit/c90b52de2ac36d0007a297a943a983e4b1983aaf))

  Adds a new dialog that can be used to customize the colors of cursors in the ImageTool. This allows users to set specific colors for each cursor, and also allows sampling cursor colors from colormaps.

- **imagetool:** add toggle action for cursor visibility ([c2a6640](https://github.com/kmnhan/erlabpy/commit/c2a6640c6b3a80472f1420fdadc07c926896c498))

  Allows users to toggle the visibility of cursors. The new action is located in the View menu, and can be accessed with the keyboard shortcut `Shift + V`.

- **plotting.bz:** add `plot_bz` function for plotting arbitrary 2D Brillouin zones given the basis vectors ([11fa5a8](https://github.com/kmnhan/erlabpy/commit/11fa5a8c9bd619e0d22801e2c29076cd02d589de))

- **interactive:** implement user customization options for interactive tools ([6af26f3](https://github.com/kmnhan/erlabpy/commit/6af26f398fff6d747cc5794c5bf35851f885b4be))

  Users can now customize various default settings related to ImageTool, such as the default cursor color and colormap. The options can be modified from a new preference menu option in the menu bar of ImageTool and ImageTool manager. The changes are saved and restored across sessions.

### 🐞 Bug Fixes

- **imagetool:** fixes cursor removal resulting in incorrect autorange behavior ([240c29e](https://github.com/kmnhan/erlabpy/commit/240c29e11eebdd59707a2004b0b6fb9529b1fcca))

- **imagetool:** fix selection of cropped data with manual limits ([55cd311](https://github.com/kmnhan/erlabpy/commit/55cd31194ff62c4cb59fbfb8059eb0060f099d57))

- **io.plugins.erpes:** fix loading incomplete 2-motor scan ([6de4558](https://github.com/kmnhan/erlabpy/commit/6de45585a4e61ba571c3a45db85f25793b3b0930))

  Fixes an issue where incomplete 2-motor scans with nan values in datetime coordinates failed to load.

- **interactive.colors:** automatically load all colormaps when given cmap is not found ([7bdf47d](https://github.com/kmnhan/erlabpy/commit/7bdf47df4bc8e2b775ae045f9680ac0afc604169))

### ♻️ Code Refactor

- **imagetool:** improve robustness of dialog management ([f23bfda](https://github.com/kmnhan/erlabpy/commit/f23bfda193726b68c6ebf00ee84903f6ab978386))

  Contains some internal changes to dialog creation and garbage collection, avoiding `exec()`. Users should not notice any difference in functionality.

- **plotting.annotations:** enhance `mark_points` function with additional options ([84e80a1](https://github.com/kmnhan/erlabpy/commit/84e80a19625ddd3f91b87d556af8938835b5d558))

- **interactive:** include stack trace in error dialogs for better debugging ([1c59997](https://github.com/kmnhan/erlabpy/commit/1c599971382d9be95303f01372e8ab7f30a47794))

- **plotting.annotations:** remove seldom used `label_subplots_nature` function ([28150fc](https://github.com/kmnhan/erlabpy/commit/28150fc19b1197aa151a0ee57b862b45528c88e5))

- remove unused private functions ([59734d1](https://github.com/kmnhan/erlabpy/commit/59734d1a2b23a33b4dde8703a3c950d38041fb06))

- **io.utils:** deprecate wrapper functions for xarray I/O ([a1d740b](https://github.com/kmnhan/erlabpy/commit/a1d740b3e6ee4597a3646e566585341e82e5b3ec))

  Deprecates `open_hdf5`, `load_hdf5`, `save_as_hdf5`, and `save_as_netcdf` in favor of direct xarray methods. Use `xarray.open_dataarray` and `xarray.DataArray.to_netcdf` directly for better compatibility and performance.

## v3.13.0 (2025-07-18)

### ✨ Features

- **interactive.explorer:** improve open in finder functionality ([8571106](https://github.com/kmnhan/erlabpy/commit/85711060fb7b91a65d44ed959ca484e6be4a7bf9))

  On macOS and windows, using the open in finder/explorer functionality now also highlights the selected file in the file manager instead of just opening the directory.

- **interactive.explorer:** add multiple tabs to data explorer ([04bfcdf](https://github.com/kmnhan/erlabpy/commit/04bfcdfc3981ea17d0c6c73a24f0efdcc6496eff))

  The data explorer is now tabbed, allowing users to open and manage multiple directories simultaneously.

- **interactive.utils:** enhance IconButton to accept additional icon customization options ([1dee58b](https://github.com/kmnhan/erlabpy/commit/1dee58b5e423d29d7628b9c99fbd7521a9eb4a8c))

- **imagetool.manager:** enhance data replacement logic (#153) ([cf3005a](https://github.com/kmnhan/erlabpy/commit/cf3005a501d83c96f0ba5666a29e8074fc6dbd9f))

  The `replace` argument for `itool` now supports negative indices to replace the newest ImageTool window, and allows for replacing the next index if it has not yet been created. For example, if you have 2 windows open (indices 0 and 1), you can use `replace=-1` to replace the newest window (index 1) or `replace=2` to create a new window if it does not exist yet.

- **io.igor:** add support for saving DataArrays to Igor Pro binary files (#152) ([9207cde](https://github.com/kmnhan/erlabpy/commit/9207cde6b7d0b485bb87b92623c0678512a0506c))

  - Implemented `save_wave` function in `erlab.io.igor` to save xarray DataArray objects as Igor Pro binary files (.ibw).

  - Adds a new dependency: `igorwriter`

### 🐞 Bug Fixes

- **io.plugins.da30:** use libarchive-c only if it is correctly installed ([017685f](https://github.com/kmnhan/erlabpy/commit/017685fe976afaf2381a90e2235b117d1ef42673))

  Improper installation of `libarchive-c` can lead to `TypeError` upon import. This change places the import of `libarchive` inside a try-except block to handle such cases gracefully, ensuring that the code falls back to using the built-in `zipfile` module if `libarchive` is not available or improperly installed.

- **io:** remove alias for da30 and improve documentation ([ea5ae2b](https://github.com/kmnhan/erlabpy/commit/ea5ae2b9ca667e0b4756c4b153335ffb9ce4c8d5))

### ♻️ Code Refactor

- **interactive.explorer:** refactor into submodule ([6313bbc](https://github.com/kmnhan/erlabpy/commit/6313bbc3fcbe4d03cb0dc2f70ac53a12227e252c))

- **interactive.explorer:** misc. edits for future improvements ([a6113ca](https://github.com/kmnhan/erlabpy/commit/a6113caeef1e1876954c47aa5e814a63d3182969))

## v3.12.1 (2025-07-04)

### 🐞 Bug Fixes

- **io.plugins.merlin:** take energy step from data attributes ([84bc6b9](https://github.com/kmnhan/erlabpy/commit/84bc6b9e133c841597f6f74e727a13fe3c6a0147))

  Fixed and swept mode scans have random numerical errors in the start & step of the energy axis. The error of the step accumulates over the scan, effectively resulting in a tiny renormalization of the energy axis. We choose to ignore the energy axis information contained in the wave, and take the step from the attributes instead.

### ♻️ Code Refactor

- **io.plugins.merlin:** do not subtract BL Energy from eV for Live XY and Live Polar scans ([379fc8d](https://github.com/kmnhan/erlabpy/commit/379fc8dd9635589bbcdcd4af1f61e38d3f4a0959))

  The BL Energy attribute is not reliable for Live XY and Live Polar scans, so we just take the raw energy values like Igor Pro does.

## v3.12.0 (2025-06-29)

### ✨ Features

- **io:** allow loading single-wave `.itx` files using `xarray.open_dataarray` ([c5a0d59](https://github.com/kmnhan/erlabpy/commit/c5a0d5972941b5db165277f232162ee9a855e2fe))

- **imagetool:** allow more color options to be passed to the ImageTool constructor ([983b7ab](https://github.com/kmnhan/erlabpy/commit/983b7ab78436fd0779ab190dd10ffd34b1bdb471))

  Adds boolean flag `high_contrast` and numbers `vmin` and `vmax` to the ImageTool constructor.

- **imagetool.manager:** add duplicate functionality ([f635236](https://github.com/kmnhan/erlabpy/commit/f635236a67549d3e6ebc30d084babcfc4cc3df00))

  ImageTool windows in the manager can now be duplicated from the right-click context menu.

- **imagetool.manager:** replace data in existing ImageTool manager windows ([a86b64b](https://github.com/kmnhan/erlabpy/commit/a86b64b0616b811698cf17f5fff7897ca748d24a))

  Adds a new function `erlab.interactive.imagetool.manager.replace_data` that allows replacing the data in existing ImageTool manager windows. Also adds a new argument `replace` to the `itool` function which takes a list of indexes of existing ImageTool manager windows to replace their data.

- **io.dataloader:** add new method `pre_combine_multiple` method for data pre-processing ([91b7455](https://github.com/kmnhan/erlabpy/commit/91b745510ba6307d5f9c244b1aa971a98ed53622))

  Adds a new method `pre_combine_multiple` to the `DataLoader` class that allows pre-processing multiple data files prior to combining them.

### 🐞 Bug Fixes

- **analysis.tranform.symmetrize:** fix subtract behavior to produce properly antisymmetrized output (#150) ([b00625c](https://github.com/kmnhan/erlabpy/commit/b00625cf253a77719a5c2d89c32805e4ff223f00))

- **goldtool:** fix potential segfault by copying instead of supplying a pointer ([5e3a812](https://github.com/kmnhan/erlabpy/commit/5e3a812480e9f212ab1b17ec131ce7dfe26d3fdf))

- **imagetool.manager:** do not override recent directory and loader name for already open data explorer ([e82c73b](https://github.com/kmnhan/erlabpy/commit/e82c73ba956cf0715dfbf20a3a221d3f46b132a7))

- **imagetool:** preserve color levels when reloading compatible data ([5948c56](https://github.com/kmnhan/erlabpy/commit/5948c56c496b9e63a129fab9a09ccd5172705c73))

- **imagetool:** keep color related settings when opening in new window from existing tool ([96dfa7a](https://github.com/kmnhan/erlabpy/commit/96dfa7a2802e0f3d74912e73b7220829cde1fc33))

- **imagetool:** keep visible colorbar on unarchive or reload ([1f3af1c](https://github.com/kmnhan/erlabpy/commit/1f3af1ceebdc660c0afcff5269426303985223e0))

- **imagetool.manager:** fix tools not showing on windows ([4e8f8a8](https://github.com/kmnhan/erlabpy/commit/4e8f8a8bed33a202bf792c559632d378120390f4))

- **io.plugins.merlin:** fix broken energy axis while concatenating non-dither mode motor scans ([861e68f](https://github.com/kmnhan/erlabpy/commit/861e68f696192062a81b9f7ce25a023ed8fcc77f))

- **analysis.fit.models:** allow StepEdgeModel to be used in composite models ([77fb4e6](https://github.com/kmnhan/erlabpy/commit/77fb4e6c076b635d99973cbe2e3e6609a0269aab))

### ♻️ Code Refactor

- **imagetool.manager:** improve server connection handling ([7989b5d](https://github.com/kmnhan/erlabpy/commit/7989b5dd76513b575dfa32fec2068ae1d23f61d6))

## v3.11.1 (2025-05-28)

### 🐞 Bug Fixes

- **io.plugins.snu1:** change wrong configuration value ([a089d3a](https://github.com/kmnhan/erlabpy/commit/a089d3a87403a153baaa62de3bdb8f1b0130b2ce))

## v3.11.0 (2025-05-28)

### ✨ Features

- **imagetool:** add "Edit Coordinates" option ([24e8875](https://github.com/kmnhan/erlabpy/commit/24e887558ef9395965f260e5b8b2e946cf0352ca))

  Adds a new feature to ImageTool that allows users to edit the coordinates directly. The new dialog can be accessed via `Edit Coordinates` in the `Edit` menu.

- **io.igor:** add functions to read igor text files (#142) ([1075b1e](https://github.com/kmnhan/erlabpy/commit/1075b1e7a499c556d2388d21e4ca195c1500e3ae))

  Also adds a data loader plugin for the spin-ARPES setup (system 1) at Seoul National University.

- **imagetool.manager:** add check for invalid python identifiers when storing data with iPython ([f3bf529](https://github.com/kmnhan/erlabpy/commit/f3bf529ce3e31cf2df133a0ea0f857fb50dd04aa))

- **io:** add data loader for ALS BL10.0.1 HERS ([4945fe7](https://github.com/kmnhan/erlabpy/commit/4945fe76b68f1e954a9358b9df6bfd4645584e84))

### 🐞 Bug Fixes

- **imagetool:** preserve coordinate order displayed in repr ([d54462c](https://github.com/kmnhan/erlabpy/commit/d54462c4a4db7647f2859ad83b1c5cd5c1a0b383))

- **imagetool.manager:** improve taskbar grouping on Windows ([ae86938](https://github.com/kmnhan/erlabpy/commit/ae86938d923d8cbe72bcff3bd69ec90f5acca9e3))

- **interactive:** correctly show exceptions raised during initializing interactive tools ([75fd45e](https://github.com/kmnhan/erlabpy/commit/75fd45e37df1a3d2d0c5e48071d9c29c6120761b))

- **imagetool:** correctly display error message for undefined selection code in 2D data ([6a1b276](https://github.com/kmnhan/erlabpy/commit/6a1b2760630eef535e591d8e7fd40e1741121657))

- **analysis.image:** allow N-dimensional input to 2D curvature ([83048b9](https://github.com/kmnhan/erlabpy/commit/83048b955d9684dc4d6f0c5ec476c5ed323cd06b))

  Allow N-dimensional input to 2D curvature function. The curvature is computed for the first two dimensions.

## v3.10.2 (2025-05-20)

### 🐞 Bug Fixes

- **io.dataloader:** fix concatenation of multiple files (#139) ([0f16d96](https://github.com/kmnhan/erlabpy/commit/0f16d9667b5b9b82b1f394cfe0e5abd67b942cc6))

  Reverts the behavior of the concatenation of multiple files, fixing failures while loading multidimensional motor scans.

  Also adds support for data across multiple files with some data missing non-dimensional coordinates.

- **imagetool.manager:** set xarray option `keep_attrs` to `True` by default in console ([330aca9](https://github.com/kmnhan/erlabpy/commit/330aca9d2adc405e9a769f40a66e7550a791caaf))

### ♻️ Code Refactor

- **io.plugins.erpes:** add 'laser_power' to coordinate attributes (#140) ([0b86283](https://github.com/kmnhan/erlabpy/commit/0b862834e4ac2d895e88ed1b2fd3b515c1eb647a))

- remove deprecated direct comparison of uncertainties ([c237a4d](https://github.com/kmnhan/erlabpy/commit/c237a4d30432c638529d1a2c7183651b58db53ba))

## v3.10.1 (2025-05-01)

### 🐞 Bug Fixes

- **io.plugins.merlin:** load motor position file as string to handle empty lines and trailing spaces (#136) ([7305f8f](https://github.com/kmnhan/erlabpy/commit/7305f8ff79a4d1687f227e5d2f9c89a7208d06f2))

## v3.10.0 (2025-05-01)

### ✨ Features

- **dtool:** add `fillna()` to generated code for input data with missing values ([fc1ad89](https://github.com/kmnhan/erlabpy/commit/fc1ad89d522ebd9d34a8a710b36b1e79abeaa657))

- **imagetool:** add IPython magic commands for ImageTool integration ([470e0b4](https://github.com/kmnhan/erlabpy/commit/470e0b46cbec7e8f3edd1a2329abeeeb76b76c9d))

  Adds a new IPython magic command `%itool` for convenient integration of ImageTool with IPython and Jupyter notebooks. Load the extension using `%load_ext erlab.interactive` and run `%itool?` to see available commands.

- **imagetool:** enable directly opening tools with cropped data ([d6bf78a](https://github.com/kmnhan/erlabpy/commit/d6bf78ae4673ea35dd1f250c924e2a1e4a79b064))

  A new feature has been added to the imagetool that allows users to open the tool with cropped data directly. When holding down the Alt key (Option on Mac) while in the right-click menu of the image, relevant menus will automatically work with the data cropped to the currently visible range.

- **explorer:** show the name of the current directory in data explorer ([7262b4c](https://github.com/kmnhan/erlabpy/commit/7262b4c6cb5f7a461a108eca8bc11d95a9e35531))

- **imagetool:** add edge correction menu ([fb47f1b](https://github.com/kmnhan/erlabpy/commit/fb47f1b23889030d8f4ae61455284af26530e137))

  Adds a new menu item that allows correcting the Fermi edge by loading a polynomial fit result from a file saved from `goldtool`.

- **goldtool:** add button to save polynomial fit to file ([94422b1](https://github.com/kmnhan/erlabpy/commit/94422b1429ae61ef4d250ffe0d74cd1a7a5dc5c2))

- **interactive.utils:** add functions for saving and loading fit results from the GUI ([30caff2](https://github.com/kmnhan/erlabpy/commit/30caff28f2c82b1dd6eb82092fe9338390e3f4a4))

### 🐞 Bug Fixes

- **imagetool:** fix centered normalization and reverse colormap not being applied when loading or unarchiving ([5626509](https://github.com/kmnhan/erlabpy/commit/56265093b0561ecd49b6801d88171b4b0a050155))

- **imagetool:** resolve undesired y axis autoscaling of line plots when resizing unrelated axes ([a089c8b](https://github.com/kmnhan/erlabpy/commit/a089c8bb29b2f3a994ecff36b30b190d53670e9f))

- **imagetool:** resolve associated coords not updating on data reload ([66c44f5](https://github.com/kmnhan/erlabpy/commit/66c44f5b3c6591a1771551e3d50b1eb24ff95f5a))

  Fixes associated coordinates limits not being updated when the data is reloaded.

- **plotting:** fix color limits not being autoscaled when passing an iterable of norms to `plot_slices` ([fbfd3ec](https://github.com/kmnhan/erlabpy/commit/fbfd3ec41a807a01d685c00c9f5b9a1f7ad7e514))

### ⚡️ Performance

- **goldtool:** do not apply correction if not required ([6276883](https://github.com/kmnhan/erlabpy/commit/6276883b1fc78b50fac4ec6b481fff5ae490095c))

  Greatly improves the performance of spline and polynomial fitting in goldtool by correcting data just in time.

### ♻️ Code Refactor

- **imagetool:** improve error messages for invalid input ([90d3461](https://github.com/kmnhan/erlabpy/commit/90d34612d6969d3cd69f97202d6eb6e9370daa97))

- **manager:** add internal function to retreive recent directory (intraprocess only) ([5d5cf96](https://github.com/kmnhan/erlabpy/commit/5d5cf96fec86c0917c0718d2cd1225787ded202e))

## v3.9.0 (2025-04-16)

### ✨ Features

- **io.dataloader:** implement loader-based parallel keyword arguments ([ea8cfc6](https://github.com/kmnhan/erlabpy/commit/ea8cfc6d150a942d9c9b6bc5beaea8019e2ec335))

  Allows plugins to pass different keyword arguments to `joblib.Parallel` by setting the `parallel_kwargs` class attribute.

- **ktool:** set default angle offsets to coordinate values ([a8115d0](https://github.com/kmnhan/erlabpy/commit/a8115d05122b08311ec60fe1dbb64f835f22e4a9))

- **ktool:** show current configuration in KspaceTool GUI ([907aeb9](https://github.com/kmnhan/erlabpy/commit/907aeb995a4c8a4445209b20c77f7bf06dd7701b))

- **analysis.image:** add function to remove energy-independent 'stripe' artifacts (#122) ([028239e](https://github.com/kmnhan/erlabpy/commit/028239ee4ef41a33ba57a494eee60b519b8c0aee))

### 🐞 Bug Fixes

- **io.dataloader:** enhance value formatting for native datetime coordinates in summary ([f79bce5](https://github.com/kmnhan/erlabpy/commit/f79bce5de9eb1a923655e846385fbdbc84dfa9e9))

- **io.plugins.erpes:** fix summary generation ([598fb2d](https://github.com/kmnhan/erlabpy/commit/598fb2d68a612b373493f7ce12ba9f1d69bde0ec))

- **utils.formatting:** improve value formatting for various types and enhance datetime handling ([7e34614](https://github.com/kmnhan/erlabpy/commit/7e3461472d713eec53ef1012998c3ea1b053030d))

- **ktool:** properly set initial bounds and resolution ([5abf988](https://github.com/kmnhan/erlabpy/commit/5abf9880e165b12bf70de2d15fbdb94129c2b2f2))

- **ktool:** expand offset spin box range from ±180 to ±360 degrees ([6895214](https://github.com/kmnhan/erlabpy/commit/68952147b39d37b0f8d7a9915aa4b6dfb4cf2df7))

- **qsel:** preserve non-averaged coord in multidimensional associated coordinates (#127) ([44ceb7e](https://github.com/kmnhan/erlabpy/commit/44ceb7e328036a7b55e58d6a591c0d927fde5545))

  Fixes an issue where averaging over a dimension with `DataArray.qsel()` or `DataArray.qsel.average()` with multidimensional associated coordinates would average the coordinates over all dimensions instead of averaging over just the specified dimension.

- **utils.formatting:** properly format numpy datetime64 objects ([1c74983](https://github.com/kmnhan/erlabpy/commit/1c7498342aa17e59b1a7d0f128cecd7b4e056bb9))

### ⚡️ Performance

- **io.plugins.erpes:** default to threading ([ebfc527](https://github.com/kmnhan/erlabpy/commit/ebfc527f50b7583b3f3f5139746e074c385477ac))

- **io.plugins.da30:** use `libarchive-c` library if it is installed when loading DA30 zip files ([6b9369f](https://github.com/kmnhan/erlabpy/commit/6b9369fc363ed0c0ba8f99c876251a26b7fe27d6))

### ♻️ Code Refactor

- **kspace:** do not write offset attributes unless explicitly specified ([613820f](https://github.com/kmnhan/erlabpy/commit/613820f80fb667332512d75d3a35e5ca4c999778))

- **io.plugins.erpes:** promote waveplate angle attributes to coordinates ([6920528](https://github.com/kmnhan/erlabpy/commit/6920528ec464873cef1cc8509a0159846cc5601b))

## v3.8.4 (2025-04-09)

### 🐞 Bug Fixes

- **analysis.transform:** correct symmetrize function to return full data ([7ad76db](https://github.com/kmnhan/erlabpy/commit/7ad76db50fe49ce5fdb6b4ce76a213f08cff1ad3))

## v3.8.3 (2025-04-09)

### 🐞 Bug Fixes

- **analysis.fit.minuit:** properly support composite models ([64b31a6](https://github.com/kmnhan/erlabpy/commit/64b31a61b71599cc7d5c97c8402f0546a91425e4))

- **qshow.fit:** support interactively plotting components for concatenated fit results ([6bec175](https://github.com/kmnhan/erlabpy/commit/6bec175169dc5716f3f1a1a4d73ce2968ad07ca7))

- **analysis.transform.symmetrize:** keep original coordinate direction in symmetrization ([be255c2](https://github.com/kmnhan/erlabpy/commit/be255c266cedca2ead566aea1a0158762c01a117))

- **imagetool.manager:** ensure console and explorer are closed on main window exit ([d39360d](https://github.com/kmnhan/erlabpy/commit/d39360d015efce09cbf39c600825af9648f32e25))

- **analysis.transform.symmetrize:** correct full mode symmetrization ([e21aa3f](https://github.com/kmnhan/erlabpy/commit/e21aa3f63754ccac5584fea230eafd89a3e3e66e))

### ♻️ Code Refactor

- **analysis.fit:** add broadened Fermi-Dirac model without linear background ([4c4552d](https://github.com/kmnhan/erlabpy/commit/4c4552d4538d58fe72ede3615d6e5c85dc7aac88))

## v3.8.2 (2025-03-25)

### 🐞 Bug Fixes

- **analysis.transform.symmetrize:** fix compatibility with data including NaN ([ce173ce](https://github.com/kmnhan/erlabpy/commit/ce173ce8fc067ee2d9898f89883f7120b9784f47))

- **formatting:** make float formatting use scientific notation for very small values ([83843a0](https://github.com/kmnhan/erlabpy/commit/83843a047c5b38a6e68d92eb2fb430fa744652f7))

- **plugins.erpes:** promote more attributes to coords ([c2c066a](https://github.com/kmnhan/erlabpy/commit/c2c066ae7bc09af69f393c4cf79e00fc925baaf0))

- **dataloader:** allow datetime and callable objects in `additional_coords` ([732288f](https://github.com/kmnhan/erlabpy/commit/732288f585cef6b2b8cff86cb9c35aa9cbaff2dd))

- **imagetool:** update associated coords on show and reload; ensure float64 type for associated coordinates ([1958b80](https://github.com/kmnhan/erlabpy/commit/1958b80e47bac3bb4424733c18d66a4ebfa09668))

- **qsel:** allow passing arrays to simultaneously select multiple indices ([a5c987b](https://github.com/kmnhan/erlabpy/commit/a5c987bca3bd1fd0d3874129c9bc33226716ed8a))

  `DataArray.qsel` now supports collection arguments. For example, actions like `darr.qsel(x=[1, 2, 3], x_width=2)` now works properly.

- **analysis.fit.functions:** allow passing arrays to any argument ([ffe4914](https://github.com/kmnhan/erlabpy/commit/ffe491459c555e05ecde9015559298375aad7347))

### ⚡️ Performance

- **imagetool.manager:** improve server responsiveness (#117) ([255c04f](https://github.com/kmnhan/erlabpy/commit/255c04f7f1950fa06bfd466f0137d3d616a23b8d))

  Changes the internal detection mechanism for running manager instances to be more reliable, along with some server side micro-optimizations.

### ♻️ Code Refactor

- **kspace:** hide progress messages during momentum conversion ([9eab40c](https://github.com/kmnhan/erlabpy/commit/9eab40ce1fa8c1f921c526ef71e943bc3df26aa2))

  Hides the printed messages during momentum conversion by default. The messages can be enabled by passing `silent=False` to `DataArray.kspace.convert`.

- **imagetool.fastslicing:** fix type signature ordering ([a409322](https://github.com/kmnhan/erlabpy/commit/a4093224e60401d8c144d7a3bbe4429f9fe8e5e1))

## v3.8.1 (2025-03-11)

### 🐞 Bug Fixes

- **fit:** allow convolution on piecewise evenly spaced domain ([0d2c7e3](https://github.com/kmnhan/erlabpy/commit/0d2c7e3e4abcf8f6a438b4ed7a9378c4c104bf0b))

### ⚡️ Performance

- **utils.array:** micro-optimizations for uniformity check ([4d4da4d](https://github.com/kmnhan/erlabpy/commit/4d4da4d2bc4652a6d4160bd56134679845e6cf2c))

## v3.8.0 (2025-03-11)

### ✨ Features

- **kspace:** add method to convert between experimental configurations ([7a426a8](https://github.com/kmnhan/erlabpy/commit/7a426a85c0346c7fcf9e9f5e78f2cafc2b9701b7))

  Adds a new method `DataArray.kspace.as_configuration` that allows the user to easily correct data loaded in the wrong configurations. This is useful for setups where the experimental geometry can be changed.

- **io.plugins:** add `mbs` plugin for setups based on MB Scientific AB analyzers (#112) ([43e454b](https://github.com/kmnhan/erlabpy/commit/43e454b1b27aa9a538449875b2df92284a845c8f))

- **imagetool:** add Symmetrize dialog ([4ebaeab](https://github.com/kmnhan/erlabpy/commit/4ebaeabf7d0c34420e4b32080a2ac96641aca228))

- **imagetool.dialogs:** enhance CropToViewDialog with dimension selection and validation ([6394121](https://github.com/kmnhan/erlabpy/commit/6394121c9f428d522dd919e98451598b417fa1fb))

- **imagetool:** add Average dialog for averaging data over selected dimensions ([2e81aec](https://github.com/kmnhan/erlabpy/commit/2e81aecb88fe057d2028191bb9ff5da5044c6175))

- **imagetool:** include rotation angle in rotation transform suffix ([2842c5f](https://github.com/kmnhan/erlabpy/commit/2842c5f0a29b4a49e7b2ef9945f7380e04f2b3e4))

- **imagetool.manager:** add new action to refresh ImageTool data from the file it was loaded from. ([d822f73](https://github.com/kmnhan/erlabpy/commit/d822f7378291781a3ced5a4834f7c99220a3bf9f))

  When performing real-time data analysis, it is often necessary to update the data in the ImageTool from the file it was loaded from. This commit adds a new `Reload Data` action to the right-click context menu of the ImageTool manger. The action is only visible when the data can be properly reloaded.

- **imagetool:** retain cursor info when loading new data that is compatible with the current data ([917851f](https://github.com/kmnhan/erlabpy/commit/917851fd9be8375f374eb6e2ea0db7d68d40d124))

- **analysis.gold:** `gold.poly` now returns a fit result Dataset instead of a  lmfit modelresult. ([ff224e7](https://github.com/kmnhan/erlabpy/commit/ff224e7d16ef7c104a1f54ab93b16d02b989cbaf))

- **analysis.gold:** add background slope option for Fermi edge fitting ([513e531](https://github.com/kmnhan/erlabpy/commit/513e531f7fb44365841b8079e36fcabe8f86254a))

- **io:** allow temporary overriding of loader properties (#101) ([bd4c50b](https://github.com/kmnhan/erlabpy/commit/bd4c50bb7cde93ea9a0d88dfb442349f18985fe0))

  Adds a new context manager, `erlab.io.extend_loader`, for temporarily overriding data loader behaviour.

  This is especially useful for data across multiple files, where the user can specify additional attributes to treat as coordinates, allowing them to be concatenated.

- **explorer:** add image preview and fine-grained loading control ([dca8fcb](https://github.com/kmnhan/erlabpy/commit/dca8fcb6f4803cce39436d7610c98c9ebe2e9403))

- **imagetool:** implement non-dimension coordinate plotting ([48eac24](https://github.com/kmnhan/erlabpy/commit/48eac242e0d08fba8aa5e4f5e94c05d6db144003))

  1D Non-dimension coordinates associated with a data dimension can now be plotted alongside 1D slices on a secondary axis.

  For instance, if an ARPES map has a temperature coordinate that varies for each mapping angle, the temperature coordinate can be plotted as a function of angle.

  The plot can be toggled in the added item inside the `View` menu of the menu bar in ImageTool.

- add accessor method for averaging over dimensions while retaining coordinates ([90d28fb](https://github.com/kmnhan/erlabpy/commit/90d28fbe27114e6191b2b777c3d8fefc96e607cb))

  Adds `DataArray.qsel.average`, which takes dimension names and calls `DataArray.qsel` with the bin widths set to infinity. Unlike `DataArray.mean`, the new method retains coordinates associated with the averaged dimension.

- **analysis.fit.functions:** make several fitting functions xarray-aware ([53b3688](https://github.com/kmnhan/erlabpy/commit/53b368813f570cef2c84a9517c618428310a4a2e))

- **utils.array:** add `broadcast_args` decorator for DataArray broadcasting ([76149b9](https://github.com/kmnhan/erlabpy/commit/76149b97c1c380b0f67482d668359715b86251b2))

  Adds a new decorator that enables passing DataArrays to functions that only accepts numpy arrays or always returns numpy arrays, like numba-accelerated functions and some scipy functions.

- **analysis.transform:** add `symmetrize` (#97) ([aefb966](https://github.com/kmnhan/erlabpy/commit/aefb966db44f940a795857b56e6f5d550f53549c))

  Adds a new method `erlab.analysis.transform.symmetrize` for symmetrizing data across a single coordinate.

### 🐞 Bug Fixes

- **imagetool:** center rotation guidelines on cursor position upon initialization ([18a7114](https://github.com/kmnhan/erlabpy/commit/18a711447523b21158f397d5d983d1a4ba8383e5))

- **io.plugins.kriss:** support tilt compensated angle maps ([0229ea2](https://github.com/kmnhan/erlabpy/commit/0229ea21311a187f744543cdf18907f3359ded1d))

- **io:** enforce native endianness for Igor Pro waves (#114) ([92fe389](https://github.com/kmnhan/erlabpy/commit/92fe3899cd655a3919439456f25f4e2e21369456))

  Data loaded from Igor Pro waves will now be converted to have native endianness. Some old data were loaded in big-endian by default, causing incompatibility with several numba functions, with ambiguous error messages.

- **io.plugins.kriss:** properly assign rotation axes names ([3dcb2ae](https://github.com/kmnhan/erlabpy/commit/3dcb2ae26b4e641fd05fb9e573f6306d77850726))

- **imagetool.dialogs:** make new windows opened within data transformation dialogs forget file path information ([7a012cd](https://github.com/kmnhan/erlabpy/commit/7a012cd2a21f8f3a3c65c1be0d50f8854aa3817d))

- **imagetool:** properly handle integer coordinates, closes [#94](https://github.com/kmnhan/erlabpy/issues/94) ([5f0cd36](https://github.com/kmnhan/erlabpy/commit/5f0cd36d4b5bae03f6e689eea45557c55cd3ff45))

- **imagetool:** correct 1D data axis padding ([68f59e9](https://github.com/kmnhan/erlabpy/commit/68f59e903cc9822f665c5c790a8296b7142358fb))

- **imagetool:** allow loading data saved with non-default colormap (#102) ([c476be2](https://github.com/kmnhan/erlabpy/commit/c476be2775fb7f0e2a08f4a74346d419e3dc0e05))

- **io.dataloader:** preserve darr name when loading without values ([3310ed6](https://github.com/kmnhan/erlabpy/commit/3310ed61e0ce7fb6f5569a455252fec5d173e54b))

- **imagetool:** allow data with constant coordinates ([6ed4f2b](https://github.com/kmnhan/erlabpy/commit/6ed4f2b34c6c027cc06c565afa191dd97aa753b4))

- **imagetool.manager:** disable scrolling in image preview ([bd77e8d](https://github.com/kmnhan/erlabpy/commit/bd77e8d17db4a5b09cdacb1263d66da6f2bb8ec5))

- **io.plugins.da30:** zero DA offset for non-DA lens modes (#96) ([a3bdf84](https://github.com/kmnhan/erlabpy/commit/a3bdf8400278a1df9b38d40d7d9a33135bfb0961))

### ♻️ Code Refactor

- move fitting accessors to `xarray-lmfit` (#110) ([9106cef](https://github.com/kmnhan/erlabpy/commit/9106cef37a9c4e1b40ff78fea96ae2b8efd3ce07))

  `DataArray.modelfit` and `Dataset.modelfit` are deprecated. The functionality has been moved to the [xarray-lmfit](https://github.com/kmnhan/xarray-lmfit) package, and can be accessed via `DataArray.xlm.modelfit` and `Dataset.xlm.modelfit` as a drop-in replacement.

- **ktool:** adjust default lattice parameter spinbox step to 0.1 for finer adjustments ([d7cba80](https://github.com/kmnhan/erlabpy/commit/d7cba80eaba9111180d4f05e089931106b83650b))

- improve error message for missing hvplot package ([a0c2460](https://github.com/kmnhan/erlabpy/commit/a0c246024f990f2862915517175a3a4e365c9b22))

- **utils.array:** simplify decorators for 2D array checks ([7275e2e](https://github.com/kmnhan/erlabpy/commit/7275e2e0b276a401f377fb68df195891e61cac0e))

## v3.7.0 (2025-02-14)

### ✨ Features

- **imagetool:** add 'Crop to View' functionality ([ab6976b](https://github.com/kmnhan/erlabpy/commit/ab6976bd3f74ed648547a8aee72d41b8d3e1d9eb))

  Adds new menu option that crops the data to the currently visible axes limits.

- **explorer:** remember scroll location when selecting a different file ([ae58268](https://github.com/kmnhan/erlabpy/commit/ae5826872c3d13f96ef628dc5aadc37c31715d40))

- **imagetool:** reimplement axis linking logic ([8f8648c](https://github.com/kmnhan/erlabpy/commit/8f8648c6e9bc409dc936032b0d5a27a9eefc806f))

  Limits for all axes that correspond to the same dimension are now shared.

  Furthermore, view limits are now also shared across linked tools.

- **io.dataloader:** display progress bar when loading data from multiple files (#91) ([4d3a704](https://github.com/kmnhan/erlabpy/commit/4d3a70445b4cfa460ad63a8966309349f393fe7b))

  A progress bar is now displayed by default when loading data that spans multiple files. The visibility of the progress bar can be controlled with the newly added `progress` argument to `erlab.io.load`.

### 🐞 Bug Fixes

- **imagetool:** improve manual range handling and auto range behavior ([4864129](https://github.com/kmnhan/erlabpy/commit/4864129e42f01313a4be60a136bae223ece83097))

- **imagetool:** adjust bin spinbox range to include maximum data shape ([701e189](https://github.com/kmnhan/erlabpy/commit/701e18949ca9acd0cb832745c49812b86bafde14))

- **imagetool.manager:** resolve exceptions that sometimes appear on initialization ([04c23ba](https://github.com/kmnhan/erlabpy/commit/04c23ba0c1fdc460a37a096465a8505bf3d42a3e))

- **imagetool.manager:** ensure compatibility with lazy-loaded data ([6d57e13](https://github.com/kmnhan/erlabpy/commit/6d57e13e66339161935c47d524e1822bd65c20b8))

- **analysis.gold:** fix incorrect normalization for Fermi edge fits and add resolution parameter ([1fe773d](https://github.com/kmnhan/erlabpy/commit/1fe773d685b3422225df9b39f1ebac34edda33bd))

- **analysis.fit.functions.general:** properly normalize convolution kernel for small sigma ([390769e](https://github.com/kmnhan/erlabpy/commit/390769e031e10b343da2f38438f84350007cafc4))

- **ktool:** resolve incompatibility with hv-dependent data (#88) ([472e98e](https://github.com/kmnhan/erlabpy/commit/472e98ee35a062a524cff0ec774d704007a594b8))

### ⚡️ Performance

- **analysis.fit.models.FermiEdgeModel:** micro-optimizations related to EF guessing ([afc5c90](https://github.com/kmnhan/erlabpy/commit/afc5c9026b0a72c488f11a32d30e8c5ce3cfbe24))

### ♻️ Code Refactor

- **io.plugins.da30:** show error for invalid zip files ([4c348e6](https://github.com/kmnhan/erlabpy/commit/4c348e6671306cb3d3608ddfc5ebfbf629371884))

- **goldtool:** add initial resolution spinbox ([9d8dd8d](https://github.com/kmnhan/erlabpy/commit/9d8dd8d4269371a561dffe3f9c6cb369af57f03e))

- **analysis.gold.quick_fit:** enable resolution plot customization through keyword arguments ([a3058e6](https://github.com/kmnhan/erlabpy/commit/a3058e65248f0f28a680af97e075930dac79fc1a))

- **io.plugins.da30:** support loading unzipped DA30 scans (#89) ([eadc676](https://github.com/kmnhan/erlabpy/commit/eadc6760bbf6ddad635bcac10b829c234662b59e))

## v3.6.0 (2025-02-03)

### ✨ Features

- add support for Python 3.13, closes [#58](https://github.com/kmnhan/erlabpy/issues/58) ([df4f479](https://github.com/kmnhan/erlabpy/commit/df4f479b5a388d111f397e1d999ae8a4f995d427))

- **explorer:** add a new interactive tool for browsing file systems ([a70b222](https://github.com/kmnhan/erlabpy/commit/a70b222b4113b97697b30c376095295056bd928f))

  Adds a `explorer` GUI window that provides a view of the file system with a summary of selected ARPES data files.

  The window can be started within ImageTool Manager from the File menu, or as a standalone application with `python -m erlab.interactive.explorer`.

  Closes [#83](https://github.com/kmnhan/erlabpy/issues/83).

- **misc:** add function to open directory in system's file manager ([7d3db3f](https://github.com/kmnhan/erlabpy/commit/7d3db3ff5674bfc88e2a99cc0f662286ca79f795))

### 🐞 Bug Fixes

- **io.exampledata:** replace `sph_harm` deprecated in scipy 1.15.0 with `sph_harm_y` ([eba902c](https://github.com/kmnhan/erlabpy/commit/eba902c9d4dacd682207e456fe744ebe5b6486d5))

- **interactive.utils:** ignore all other arguments for separator actions in `DictMenuBar` ([5c94b92](https://github.com/kmnhan/erlabpy/commit/5c94b9286fe11501dc2b5e9a4dc9deb46387cabf))

  This fixes unintended text showing alongside menubar separators in some operating systems.

- **imagetool.manager:** fix archived files being deleted after a few days ([7d93442](https://github.com/kmnhan/erlabpy/commit/7d93442376f90d5f9e48d2666fc2db0691247aad))

### ♻️ Code Refactor

- **io.exampledata:** update sph_harm usage to match scipy 1.15.0 changes ([1dde195](https://github.com/kmnhan/erlabpy/commit/1dde195b556a91e92b0445a33c46c134a02bc901))

- replace direct `typing` imports with namespace imports ([fc2825d](https://github.com/kmnhan/erlabpy/commit/fc2825d2a0459ae81a5d3791051807449dd5e361))

- **imagetool:** update type hints and preload fastbinning module ([ab0b3fd](https://github.com/kmnhan/erlabpy/commit/ab0b3fdd2668fe126135f197f7cc74cd6c307f69))

- **io:** improve docs structure by reorganizing namespace ([5e2d7e5](https://github.com/kmnhan/erlabpy/commit/5e2d7e51e62d11a292da4747076ac8316b9c71fd))

- **io:** improve error messages for folders ([8d63c09](https://github.com/kmnhan/erlabpy/commit/8d63c095cb8595860c8700fbf4354845b0d2f2a8))

## v3.5.1 (2025-01-14)

### 🐞 Bug Fixes

- **restool:** improve parameter guessing and copied code formatting ([0b33770](https://github.com/kmnhan/erlabpy/commit/0b33770fd5cf7a828cacaef8e465319183d03a00))

  The temperature and center can now be guessed independently.

### ♻️ Code Refactor

- **plotting:** add `literal` option for point label formatting in `mark_points_outside`, consistent with `mark_points` ([db723fd](https://github.com/kmnhan/erlabpy/commit/db723fd8c7b926c5de2cabe033171455e9e2a92b))

- generalize fomatting DataArray to raw HTML ([85c735e](https://github.com/kmnhan/erlabpy/commit/85c735e6397747ee8fa32fa0fb5804a07aee27be))

- **analysis.gold:** add plot capability to `quick_fit` and deprecate quick_resolution ([903450b](https://github.com/kmnhan/erlabpy/commit/903450b6c74a1382a14c4cff05c90871a5d6854d))

  Future code shoule use `quick_fit` with `plot=True` instead of `quick_resolution`.

- **ktool:** add work function spinbox ([31c5ae8](https://github.com/kmnhan/erlabpy/commit/31c5ae874893c99b0b41d50457b4ea82967dedb5))

- **io.dataloader:** adds a `extensions` attribute to data loaders ([a819960](https://github.com/kmnhan/erlabpy/commit/a8199603df8d1a35b0be719fa0c76fa8c29794de))

  Data loaders can now choose to implement an `extensions` attribute that returns a set of file extensions supported by the loader. This reduces the possibility of the user trying to load files with a wrong loader and gives informative error messages.

- **io:** expose ``load_krax`` as public API ([3508a0a](https://github.com/kmnhan/erlabpy/commit/3508a0abffe8555317ae5f696717bc33fa609b16))

  Adds a new function ``erlab.io.utils.load_krax`` that can parse MBS deflector maps saved as ``.krx``.

## v3.5.0 (2025-01-04)

### ✨ Features

- **imagetool.manager:** implement threaded file loading ([feeb06b](https://github.com/kmnhan/erlabpy/commit/feeb06bbd5b7e88e554d9e728d3c005b552abb98))

  Data are now loaded in the background.

### 🐞 Bug Fixes

- **plotting:** properly expose `__all__` ([03cdf89](https://github.com/kmnhan/erlabpy/commit/03cdf898920d072d5d7b9449fd3e4b9d95eabc96))

- **imagetool:** inverted state and aspect ratio of axes are now properly restored ([321c837](https://github.com/kmnhan/erlabpy/commit/321c83711f5a12a0f4becd3510464a24f006127e))

### ♻️ Code Refactor

- **imagetool:** make imagetool respect the most recently used loader and data directory if opened in the manager ([df1d550](https://github.com/kmnhan/erlabpy/commit/df1d5505e2a09b1bb22c99fa224c5288ab0be8a4))

## v3.4.0 (2025-01-02)

### ✨ Features

- introduce `utils.array.sort_coord_order` function ([0e694d2](https://github.com/kmnhan/erlabpy/commit/0e694d241a281663fc21c48bb8a2e0d36ae5aaaf))

  Sorts coordinates order to be prettier! Sorting now applied in various places such as data loaders, ImageTool, and the `qsel` accessor.

- **interactive:** add `restool` ([fd838b1](https://github.com/kmnhan/erlabpy/commit/fd838b1eac9f8b8936008a4f6af86b27955fed45))

  Adds a new interactive tool `restool` for fitting Fermi-Dirac distributions with a linear background to EDCs averaged over angles. The angle and energy range can be adjusted interactively.

- **imagetool.manager:** add integration with IPython ([cf346b9](https://github.com/kmnhan/erlabpy/commit/cf346b95c20b71e638e4cb7227595cc2d8b73eb2))

  Adds a new action that stores data with the [`%store`](https://ipython.readthedocs.io/en/stable/config/extensions/storemagic.html) magic command. With this, it is much more easy to import data processed in the manager into jupyter notebook sessions.

- **imagetool.manager:** add preview ([9fdc63d](https://github.com/kmnhan/erlabpy/commit/9fdc63d23253d6ccc783eb61eca406af085d4f9b))

  Adds an image preview panel that shows the main image of the selected data.

  Also, a new hover preview option can be toggled on to show the preview images when hovering over each item.

### 🐞 Bug Fixes

- **kspace:** properly handle maps with energy given as kinetic ([02bce90](https://github.com/kmnhan/erlabpy/commit/02bce9032c93087f549b59aa9d4594071e187b11))

- **io.plugins.erpes:** show warning when loading with index is ambiguous ([95a88b6](https://github.com/kmnhan/erlabpy/commit/95a88b6e77264f6e0c8ceca8e364bba12471ba6e))

- **io:** fixes loaded data losing their original names ([a19f37a](https://github.com/kmnhan/erlabpy/commit/a19f37a43f5cd3409d6e0c7e186f00d727bb75a2))

- **analysis.fit:** handle NaN values in linear fit guesses ([1aef937](https://github.com/kmnhan/erlabpy/commit/1aef93752a04ae4a4bddb8a302d1a6c0716082b4))

- **imagetool.manager:** fix undefined selection order ([4c486e2](https://github.com/kmnhan/erlabpy/commit/4c486e2c2f27cfb25c52edfbea695bac306b148f))

### ⚡️ Performance

- improve import time ([e2a2542](https://github.com/kmnhan/erlabpy/commit/e2a25429395b11c59e84212490f515d3294fb836))

### ♻️ Code Refactor

- reorganize interactive module structure ([87a6e89](https://github.com/kmnhan/erlabpy/commit/87a6e89f756a45213166dd166e60cfe45a624014))

- **imagetool:** add `update` parameter to `apply_func` ([fd0238d](https://github.com/kmnhan/erlabpy/commit/fd0238dcdbd5fe6e50c875c2b84f017780b82ce7))

- **accessors.kspace:** make errors during momentum conversion due to missing coords or attrs more explicit ([eb3d01c](https://github.com/kmnhan/erlabpy/commit/eb3d01cc7fc92687a7075a308abd9f52ccff2e1d))

- **imagetool:** change argument `use_manager` to `manager` in `itool()` ([0929e5c](https://github.com/kmnhan/erlabpy/commit/0929e5c9926f0e7cc68b37d71492cc2f0d143fda))

- **imagetool:** move main window setup from `__init__.py` to `mainwindow.py` ([0997149](https://github.com/kmnhan/erlabpy/commit/099714954de07ce6af50fa6dcd5a47ea3cf9c156))

  This refactor enhances maintainability and readability by clearly separating the main window setup logic from the package initialization.

- **imagetool:** disable manager by default ([34e943f](https://github.com/kmnhan/erlabpy/commit/34e943fcbca2741e020a36093420311acef78a99))

  This update modifies `itool` and `qshow` so that tools are opened in the manager only when `use_manager=True` is explicitly specified.

  To address the inconvenience, a new `Move to Manager` action with keyboard shortcut `Ctrl+Shift+M` has been added to the `File` menu of ImageTool windows opened outside the manager when the manager is running.

- make sequence type checking function public and move to `utils` module ([0475cfd](https://github.com/kmnhan/erlabpy/commit/0475cfd2fc5d3b861ef96c355862598828d7f0e5))

  Adds `utils.misc.is_sequence_of`, which checks if an object is a sequence of elements of the specified type.

- **imagetool:** show all axes by default for 4D data ([b034477](https://github.com/kmnhan/erlabpy/commit/b0344775fd512b40d5fa9d382d84d38d4e1ce64a))

- **imagetool:** add icons to context menu items that opens a new window ([1f548f7](https://github.com/kmnhan/erlabpy/commit/1f548f77a1b698d55637d37f896771f002473b54))

- **imagetool:** streamline window title naming ([0f9dcda](https://github.com/kmnhan/erlabpy/commit/0f9dcdaa0963baa9f20d6bacd330167295017be5))

- replace boilerplate decimal calculation with new `utils.array.effective_decimals` ([7873669](https://github.com/kmnhan/erlabpy/commit/78736690f811a055f8b3d49a7fdebbf77869be7c))

- **imagetool:** initial migration to QAction ([7807174](https://github.com/kmnhan/erlabpy/commit/7807174208c535ee27db244d7cb4811288367149))

  Mostly internal changes that reduces duplicate code and makes keyboard shortcuts robust.

- **imagetool.manager:** refactor console and jitted functions to private modules to improve startup time ([280bfd8](https://github.com/kmnhan/erlabpy/commit/280bfd8cca7d146d0013103d8c45363804118137))

## v3.3.0 (2024-12-23)

### ✨ Features

- **io:** improve loader registry repr with descriptions and dynamic formatting ([3f43405](https://github.com/kmnhan/erlabpy/commit/3f434050030b903750330ec5d927173a583e035f))

- **io:** add descriptions to loaders for better user guidance ([7087c04](https://github.com/kmnhan/erlabpy/commit/7087c04bfebafb6bf645948e2953dc254dbfb767))

- **dtool:** add boxcar filter and 1D curvature, along with internal improvements ([0bd2b17](https://github.com/kmnhan/erlabpy/commit/0bd2b17af300bea63420b3c6cd92ba4da20f472d))

- **analysis.image:** add `diffn` function for nth derivative calculation ([a70812f](https://github.com/kmnhan/erlabpy/commit/a70812f87e8ce766bea60cb1b82a42b855963f1a))

  Adds a function that calculates accurate n-th order partial derivatives of DataArrays using [findiff](https://github.com/maroba/findiff).

  Also, functions that use derivatives including `curvature` and `scaled_laplace` now uses properly scaled derivatives from [findiff](https://github.com/maroba/findiff). As a consequence, the output of these functions may be slightly different.

- **analysis.image:** add boxcar filter ([7475266](https://github.com/kmnhan/erlabpy/commit/74752663d065104db9d01e5407c490e7153aab97))

- **analysis.image:** add 1D curvature ([522d554](https://github.com/kmnhan/erlabpy/commit/522d5540ebb8c5831421ceec039884d0896ff8fc))

- **io.plugins.erpes:** add data loader for our homelab system! ([48dcbb4](https://github.com/kmnhan/erlabpy/commit/48dcbb47691f1250ade2f93968521471e61e08f6))

- **io.plugins.merlin:** allow loading BL4 single file in `ImageTool` file menu ([079914e](https://github.com/kmnhan/erlabpy/commit/079914e7d8e5c49fbb234bb1c50482559512f9af))

- **io.dataloader:** automatically load in parallel with per-loader threshold ([33a8c63](https://github.com/kmnhan/erlabpy/commit/33a8c63abed6bd8cf0db20aac8ea1cb0c6610232))

- **imagetool:** add support for DataTree objects ([c4c03e3](https://github.com/kmnhan/erlabpy/commit/c4c03e363f850551b59f6f683983f5ee48b0aa3c))

### 🐞 Bug Fixes

- **imagetool.manager:** fix dark mode handling and focus management in console ([ed81f70](https://github.com/kmnhan/erlabpy/commit/ed81f70a5a309756b4f333e7aa8c9b9b52e6fb25))

- **imagetool.manager:** bind associated tools to the manager ([a38cf7f](https://github.com/kmnhan/erlabpy/commit/a38cf7f582bb775e1a070c21c897b4fd1cd258ee))

  With this change, closing an ImageTool window no longer affects tools such as ktool and dtool opened in that ImageTool.

- **imagetool:** make dimension order in exported image data from image plot consistent with the GUI ([0ee225b](https://github.com/kmnhan/erlabpy/commit/0ee225b50139ef2181a4df020432b1704b226f9b))

- **imagetool:** fix issue with selection with multiple binned dimensions ([121c968](https://github.com/kmnhan/erlabpy/commit/121c968a68da82bd53fa95d596d1486aa21e3715))

- **io.dataloader:** adjust condition to handle single file loading ([d98c71f](https://github.com/kmnhan/erlabpy/commit/d98c71f2e900884c8649741f3fe7c57c5838a3de))

- **io.plugins.da30:** update `DA30Loader` to handle multiple regions in one `.pxt` file ([1ff8b93](https://github.com/kmnhan/erlabpy/commit/1ff8b93590d78db041409a1e914fdf9c7d5d799b))

### ♻️ Code Refactor

- **io:** deprecate choosing loaders with their aliases, closes [#76](https://github.com/kmnhan/erlabpy/issues/76) ([464ee45](https://github.com/kmnhan/erlabpy/commit/464ee455d0e843e93827b0a8cc28f2e94bbbd23b))

- **interactive.utils:** improve code generation ([2b24e08](https://github.com/kmnhan/erlabpy/commit/2b24e086c56108ae1220dfb3a4c8af7a253dc221))

- replace direct imports with module references ([b3ca55c](https://github.com/kmnhan/erlabpy/commit/b3ca55c241197f878e11b819663545d6cfcf2d52))

- **io.nexusutils:** defer error message until actually trying to load nexus files ([8eec5aa](https://github.com/kmnhan/erlabpy/commit/8eec5aabd40a75f6f26e113cc0bdd9c0d35759ec))

## v3.2.3 (2024-12-19)

### 🐞 Bug Fixes

- enforce strict monotonicity check in data loader ([513554e](https://github.com/kmnhan/erlabpy/commit/513554efd350d5acffba0b6c0c1e787161052bf9))

- **da30:** return empty dict instead of None for matches in loader ([2d8b8ae](https://github.com/kmnhan/erlabpy/commit/2d8b8ae7f045ae085a35b6fdcce96b62a325f07e))

- **io.dataloader:** assign coords also for multifile scan of length 1 ([0b14f75](https://github.com/kmnhan/erlabpy/commit/0b14f750973b0dc897536a93ef50bfbdb1af216b))

- **io.plugins.merlin:** adjust handling logic for motor scan aborted after one file ([1ac25f1](https://github.com/kmnhan/erlabpy/commit/1ac25f1ec84a84199fba7ca1428859df28355f4c))

### ♻️ Code Refactor

- **io:** implement lazy loading ([da5244a](https://github.com/kmnhan/erlabpy/commit/da5244a10f100f670f67cf28e58fdf862342e1bb))

## v3.2.2 (2024-12-14)

### ♻️ Code Refactor

- update deprecation warnings to FutureWarning for improved clarity ([f2d7ae7](https://github.com/kmnhan/erlabpy/commit/f2d7ae73ec7e611878ea9bfb75e5a69ff230822c))

## v3.2.1 (2024-12-14)

### 🐞 Bug Fixes

- **docs:** ensure docstring compatibility with matplotlib 3.10.0 ([e881a6b](https://github.com/kmnhan/erlabpy/commit/e881a6b20e96d1a2fa5ab0cf933fed928228d039))

## v3.2.0 (2024-12-14)

### ✨ Features

- **io.dataloader:** enhance data combination logic ([80f2772](https://github.com/kmnhan/erlabpy/commit/80f2772f2e991032c795b317d9502f7846f5766f))

  When given multi-file data with multiple coordinates, the previous behavior was to include every coordinate as a dimension. This is logical for scans such as 4D position-dependent scans, but unnecessary for data like hv and angle dependent scans. Now, the loader will concatenate only along one axis if all motor coordinates are strictly monotonic.

- **constants:** add Bohr radius ([f8e4ca2](https://github.com/kmnhan/erlabpy/commit/f8e4ca2245e3e2a922dc26387fa97bdc62c14340))

- **imagetool.manager:** enable concatenating selected data ([44d61ba](https://github.com/kmnhan/erlabpy/commit/44d61ba559d26a11b72d6151e08d490a91f5ca9f))

- **imagetool:** add normalization option for 1D plot data ([5417a32](https://github.com/kmnhan/erlabpy/commit/5417a32f4ea4fb661036279e00289d2a9012ddc1))

  Adds an option to normalize 1D data with its mean to the right-click menu of 1D plots.

- add lazy-loader support ([e5ec658](https://github.com/kmnhan/erlabpy/commit/e5ec65895f347ce69c70bf999ec876261abbdd2b))

  Properly implements [SPEC 1](https://scientific-python.org/specs/spec-0001/) lazy-loading to top-level modules and the analysis module. Users can now directly access submodules after importing the top-level module only:

  ```

  import erlab

  erlab.analysis.transform.rotate(...)

  ```

- **imagetool.manager:** add console ([470808f](https://github.com/kmnhan/erlabpy/commit/470808fca209d93d18db041eb5a3a0cbb71f4672))

  Adds a python console to the manager that can be triggered from the `View` menu.

- **imagetool:** add keyboard shortcut to close ImageTool window ([97a7533](https://github.com/kmnhan/erlabpy/commit/97a7533d578b2e28dc5e05c9ab4484762bb77817))

- **interactive.imagetool:** add info box to manager ([0918a5b](https://github.com/kmnhan/erlabpy/commit/0918a5b357298bf4bf943e785c2f4cfa111dce29))

  Adds a textbox to ImageTool manager that shows coordinates and attributes of the selected window.

### 🐞 Bug Fixes

- **kspace:** fix broken hv-dependent data momentum conversion ([4695583](https://github.com/kmnhan/erlabpy/commit/46955838e18d9ab940e2f786711a9a78626da3d3))

  Fixes completely wrong implementation of kz-dependent momentum conversion. I can't believe this went unnoticed!

- **imagetool:** remove and reapply filter upon transformation ([af54a1d](https://github.com/kmnhan/erlabpy/commit/af54a1d52b8f8b53250aae9c9a950590a97853ad))

- **imagetool:** fix nonuniform data io and cropping ([8b538e6](https://github.com/kmnhan/erlabpy/commit/8b538e68312c3c92f223be0d8d1653c36c664abf))

- **imagetool:** fix wrong cursor position when loading ImageTool state from file ([e8191a8](https://github.com/kmnhan/erlabpy/commit/e8191a87aa9663c4e0ac5098ce0fcfe623fe5396))

- **imagetool:** resolve menu widgets losing keyboard focus ([90f8868](https://github.com/kmnhan/erlabpy/commit/90f8868de7a22b997cefd5b74a1f5a7f2e592c67))

### ⚡️ Performance

- **imagetool.manager:** accelerate opening new windows within the manager ([d4380b7](https://github.com/kmnhan/erlabpy/commit/d4380b7fca42e857f8cace0b6bd0d42a20bdbbda))

- delay imports for performance optimization in interactive tools ([abac874](https://github.com/kmnhan/erlabpy/commit/abac87401237d7f695261c51cb1a98d56841b49a))

### ♻️ Code Refactor

- **plotting:** update import statements to use `erlab.plotting` directly and deprecate `erlab.plotting.erplot` ([6a19f6a](https://github.com/kmnhan/erlabpy/commit/6a19f6ab57c9f65fdc855d1f1a155adc52421316))

  The import convention `import erlab.plotting.erplot as eplt` is now deprecated. Users should replace them with `import erlab.plotting as eplt`.

- **imagetool:** streamline namespace handling and improve layout structure ([5506f18](https://github.com/kmnhan/erlabpy/commit/5506f18888093da7842b98ed87b768f317bff38e))

- **imagetool:** move center zero button to context menu ([48deb6d](https://github.com/kmnhan/erlabpy/commit/48deb6d41a0a31c0815c9cdb7553783bc185f552))

- improve cli interface ([34a4db1](https://github.com/kmnhan/erlabpy/commit/34a4db1f120ae5839fa8c0375d7d951d9407e36b))

- cleanup some function signatures ([b04df05](https://github.com/kmnhan/erlabpy/commit/b04df05559f75b882075ab223adc8013f25241bc))

- **analysis.fit:** enable lazy loading for fit functions ([e877e12](https://github.com/kmnhan/erlabpy/commit/e877e12360157e8303ec0177e8a8999b4c307ab4))

- **imagetool.manager:** add ipython-based console ([f0b0adf](https://github.com/kmnhan/erlabpy/commit/f0b0adfefc5bd4e71ed0be427dd530bca89ff024))

- **analysis.gold:** adjust resolution plot cosmetics ([5d4a486](https://github.com/kmnhan/erlabpy/commit/5d4a4863391e08392f3b65e11e9b086cf98d831f))

- **interactive.colors:** minimize number of default colormaps ([a4c750c](https://github.com/kmnhan/erlabpy/commit/a4c750c21e8fbb11a93b3bc2f33cfb0477c4cf5a))

  Reduces the number of colormaps initially available in ImageTool. All colormaps can be loaded from the right-click menu of the colormap selection widget.

- **interactive.imagetool:** simplify method names for clarity ([48d0453](https://github.com/kmnhan/erlabpy/commit/48d04531c9b11ed120fbecac7885a7503c732973))

## v3.1.2 (2024-12-05)

### 🐞 Bug Fixes

- **plotting:** correct axis labels in `plot_array_2d` ([2fa358a](https://github.com/kmnhan/erlabpy/commit/2fa358af3c1866c6f886f03f23ec03eebdde08ec))

- **interactive.imagetool:** fix selection and io for non-uniform data ([5670a15](https://github.com/kmnhan/erlabpy/commit/5670a153fd19fcca93c9a926e57c32d29b25aac3))

- **accessors.kspace:** fix binding energy detection ([ed26162](https://github.com/kmnhan/erlabpy/commit/ed26162724ffb1fb263347f1a1c21d26602b6784))

- **interactive.imagetool:** show unarchiving message on double click ([d3dd3ee](https://github.com/kmnhan/erlabpy/commit/d3dd3eeffc25ccb10d507962815019deb961fa3c))

- **interactive.imagetool:** fix saving and loading non-uniform data ([73a1d4b](https://github.com/kmnhan/erlabpy/commit/73a1d4b23d2a043f3400b609e8f6343beda7c5d2))

## v3.1.1 (2024-11-28)

### 🐞 Bug Fixes

- **interactive.imagetool:** fix compatibility issues with Windows ([8691014](https://github.com/kmnhan/erlabpy/commit/86910140b25c62a093f68bd34efd1bce68587cba))

## v3.1.0 (2024-11-28)

### ✨ Features

- **interactive.imagetool:** overhaul manager UI ([a2ce551](https://github.com/kmnhan/erlabpy/commit/a2ce551067e05dba018bfef8dcae14d7a836afe9))

  Replaced widget-based implemenation with a model/view architecture. As a consequence, the displayed interface looks like a list. The user can now click a selected item to rename it, and drag items to reorder them. Each item now has a dedicated right-click menu.

- **interactive.imagetool.manager:** improve file opening ([da3425f](https://github.com/kmnhan/erlabpy/commit/da3425f6ec66364bfdb909c4742d6447d441c1b3))

  Implements opening multiple files at once through the open menu of the manager. Also, add support for opening data files by dragging them into the manager window.

- **interactive.imagetool:** add save and load functionality for workspace ([a5d38af](https://github.com/kmnhan/erlabpy/commit/a5d38affa85db0a213eecc86e48741b7506892fa))

  Enables users to save multiple ImageTool windows to a single file using the manager.

- **interactive.imagetool:** show dialog when data is being loaded ([5577249](https://github.com/kmnhan/erlabpy/commit/557724964f60db7f8c587d0c0b2d76b0a21e0dd6))

- **interactive.imagetool:** change manager icon ([3e20e63](https://github.com/kmnhan/erlabpy/commit/3e20e6342c5cf164dc2662e1de7fe5bceefa3007))

- **interactive.imagetool.manager:** add menubar to manager ([59326a1](https://github.com/kmnhan/erlabpy/commit/59326a1e0b37291a1c920c80c948dd23e5a678f7))

- **io.plugins:** add summary generation to maestro loader ([aa6f5d2](https://github.com/kmnhan/erlabpy/commit/aa6f5d28e1dd0a441e6440eb0fab61db5544896d))

- **plotting:** add fine-grained control over color limit normalization ([46c962f](https://github.com/kmnhan/erlabpy/commit/46c962f9131f9a1a691167eb192a13c2a5e7d2fa))

- **interactive.imagetool:** open ktool from imagetool ([d2cb8a7](https://github.com/kmnhan/erlabpy/commit/d2cb8a734f51af68e2ab7cbc50cf43a50d61a136))

- **interactive.imagetool:** add equal aspect ratio checkbox to right-click menu ([d4db0cf](https://github.com/kmnhan/erlabpy/commit/d4db0cf71124870778ee3af1e90d5d8d319fa486))

- **interactive.imagetool:** add crop menu ([639749f](https://github.com/kmnhan/erlabpy/commit/639749f30966181b619796d0b6bb2485db931e19))

- **interactive.utils:** add qobject that handles mutually exclusive selection comboboxes ([33b5f6b](https://github.com/kmnhan/erlabpy/commit/33b5f6beead46b57bb3bdc54cffe29ec9862c0c5))

- **interactive.imagetool:** add rename button to manager ([56ac884](https://github.com/kmnhan/erlabpy/commit/56ac88463b25257b3fc29fbbf78aa4670a5091b9))

- **interactive.imagetool:** add open in new window option to right-click menu of each plot ([8742659](https://github.com/kmnhan/erlabpy/commit/874265909f8036da9e68b36046982f6d25ec3311))

- **accessors.general:** added `qshow.params` accessors for fit results ([2592e5a](https://github.com/kmnhan/erlabpy/commit/2592e5a480970252b8ecd744c208a9cf3366c6ae))

  Calling `ds.qshow.params()` on a fit result dataset will now plot the coefficient value and errorbars as a function of fit coordinates.

- **analysis.fit:** add Fermi-Dirac distribution to MultiPeakFunction components ([65a1e8c](https://github.com/kmnhan/erlabpy/commit/65a1e8cdce5fc67a3a21c0019775cb380f8ff2aa))

- **io.dataloader:** add itool button to interactive summary ([ba3aa15](https://github.com/kmnhan/erlabpy/commit/ba3aa15d84a675612cd174968c319e753c2c4f81))

  A button that can open the data directly in ImageTool has been added to the interactive summary. The button is displayed when the interactive summary is called while the ImageTool manager is running.

### 🐞 Bug Fixes

- **io.plugins.lorea:** fix file dialog method ([4c74105](https://github.com/kmnhan/erlabpy/commit/4c741055d156bb4121fb7420ff1106ffe16282f3))

- **interactive.imagetool:** resolve segfault on save current data ([5699fa3](https://github.com/kmnhan/erlabpy/commit/5699fa3960b1a876c70771d37033aff8c610829b))

- **interactive.imagetool:** retain axis order when opening dtool and goldtool ([e14c9fc](https://github.com/kmnhan/erlabpy/commit/e14c9fc778759a961154f4360d69c80c8ec098d6))

- **io.plugins.merlin:** fix match signature ([5586cce](https://github.com/kmnhan/erlabpy/commit/5586cce9fa32d2ce6b3d6ef0538f1894d80bfe92))

- **interactive.imagetool:** cursor sync for non-uniform coords ([4aa1425](https://github.com/kmnhan/erlabpy/commit/4aa1425e1009ae50d40485dfa99fecc6146f9c0a))

- **io.plugins.maestro:** fix wrong temperature attribute ([6ed2a70](https://github.com/kmnhan/erlabpy/commit/6ed2a7075c71af972eff36250b073f6f7cba5566))

- **io.dataloader:** allow dimensions without coordinates in output data ([752facf](https://github.com/kmnhan/erlabpy/commit/752facfeda2f2a5ce2312a6fe355654baf4f2423))

- **interactive:** improve ktool compatibility with manager ([4c775cf](https://github.com/kmnhan/erlabpy/commit/4c775cf1b4018777275c95625915d23641e42bf0))

- **interactive.imagetool:** fix opening slice in new tool when manager is running ([db8e0af](https://github.com/kmnhan/erlabpy/commit/db8e0afaeb705a09a5395e67b83646e2aba4d6d0))

- **interactive.utils:** fix opening with manager in tools ([3726049](https://github.com/kmnhan/erlabpy/commit/3726049c4383da5fa2224efa4a4596ba635ecb16))

- **accessors.general:** allow `qshow` for fit results from multivariable Datasets ([f5b88e7](https://github.com/kmnhan/erlabpy/commit/f5b88e742f34819bbad6a46caebbcc54bed771bb))

- **interactive.imagetool:** fix wrong decimals for rotation center ([3fc3a50](https://github.com/kmnhan/erlabpy/commit/3fc3a500da532d73792a77ac769d15349cd36622))

- **accessors.general:** fix component plotting for concatenated fit datasets with multiple models ([7d2976d](https://github.com/kmnhan/erlabpy/commit/7d2976db0b7cc5721b192285170941b8434e6225))

### ⚡️ Performance

- **interactive.imagetool:** improve associated tool garbage collection ([839dab0](https://github.com/kmnhan/erlabpy/commit/839dab01682d4903ede92144a3337a69684c3a38))

- **io:** implement lazy loading for h5netcdf and nexusformat imports ([3f219ae](https://github.com/kmnhan/erlabpy/commit/3f219aef8764859f1eaccb2e354c7780f41133bb))

- speed up initial import ([d7f3b3c](https://github.com/kmnhan/erlabpy/commit/d7f3b3c2b5a1265c52f6416c7050ccda724532a2))

  Accelerates initial import time by refactoring heavy imports to reside inside functions.

  Importing the plotting module no longer automatically imports the colormap packages `cmocean`, `cmasher`, and `colorcet`. The user must add manual import statements.

- **analysis.interpolate:** cache jitted interpolation functions ([34521ef](https://github.com/kmnhan/erlabpy/commit/34521ef485a1ec0d3123885c6290f10410ce347e))

- **interactive.imagetool:** optimize memory usage by reducing circular references ([a675e1a](https://github.com/kmnhan/erlabpy/commit/a675e1a9d1d96f4ad4fa8d4853c2cca78864342e))

### ♻️ Code Refactor

- **interactive.imagetool:** make it easier to show and hide windows in manager ([aefc560](https://github.com/kmnhan/erlabpy/commit/aefc5600d82d0cfea24d2f4f1ef5b0e29b212f69))

- **interactive.imagetool:** use `QSharedMemory` instead of `multiprocessing` ([234c19f](https://github.com/kmnhan/erlabpy/commit/234c19f25ef2669cc32f45c4c56d9f40566a082b))

- **plotting.general:** use matplotlib api instead of xarray plot for 1D ([9e38b2c](https://github.com/kmnhan/erlabpy/commit/9e38b2cab68386443dfe04ce829032fe5836fcdf))

- **io.dataloader:** improve warning messages and error handling ([1ebfa72](https://github.com/kmnhan/erlabpy/commit/1ebfa7257b2238f8df34fd687f26f8a8a2c6c2ea))

- **interactive:** move IconButton to interactive utils and add IconActionButton ([e78190f](https://github.com/kmnhan/erlabpy/commit/e78190f286f5cf79978d499276be41c7900b76ae))

- **interactive.imagetool:** use HDF5 files instead of pickle to cache tools ([be66297](https://github.com/kmnhan/erlabpy/commit/be66297c76ed2062cc281ff9c21e761b94d2616b))

- move `AxesConfiguration` from `erlab.analysis.kspace` to `erlab.constants` ([3593d41](https://github.com/kmnhan/erlabpy/commit/3593d41e864caa68400fb806b5ce0c86de86e29d))

- **plotting:** streamline igor CT loading ([e1e8baa](https://github.com/kmnhan/erlabpy/commit/e1e8baac003be0a763cc22bc9cf2d7e3e9ce03cb))

- **io:** update type hints for file handling functions to use Iterable ([e3caf83](https://github.com/kmnhan/erlabpy/commit/e3caf83735561de57d00b5088a34a884edfb4c00))

- **io:** streamline file identification logic and add user warnings for multiple file scenarios ([05b7e6c](https://github.com/kmnhan/erlabpy/commit/05b7e6ccd2305aec0a743e36f1d6f53a1eeebdd6))

- **io:** replace several `os.path` calls with pathlib ([bdfdd22](https://github.com/kmnhan/erlabpy/commit/bdfdd22536271bbbeafca8ef7f23fbed928130fa))

- **dataloader:** make some methods private ([31cf008](https://github.com/kmnhan/erlabpy/commit/31cf00855d563536b4a410bf6257093b50c1601b))

  This makes all dataloader methods and attributes that are not meant to be overriden private. Affected methods and properties are `combine_multiple`, `generate_summary`, and `name_map_reversed`.

- **accessors.kspace:** cleanup namespace ([7af0d66](https://github.com/kmnhan/erlabpy/commit/7af0d66cf356f923014d1144c150ed2e85b954a9))

  Withdraws some internal properties and methods from public API.

- directly import `_THIS_ARRAY` from xarray core ([3bd72ec](https://github.com/kmnhan/erlabpy/commit/3bd72ecc8fd57abc6abe6624c360a3a06f72ae23))

- **interactive.imagetool:** improve dialog code structure ([5a16686](https://github.com/kmnhan/erlabpy/commit/5a16686df302ecf69098f542179bedc20aa99226))

- **interactive.imagetool:** move dialogs into new dedicated module ([a90a735](https://github.com/kmnhan/erlabpy/commit/a90a735874e16769b135df1d2e70ef04922f27c8))

- **interactive.imagetool:** improve error messages for invalid data ([a715ba1](https://github.com/kmnhan/erlabpy/commit/a715ba131b032ba7b2258b7c934764bde6424f62))

## v3.0.0 (2024-11-06)

### 💥 Breaking Changes

- Deprecated module `erlab.io.utilities` is removed. Use `erlab.io.utils` instead. ([e189722](https://github.com/kmnhan/erlabpy/commit/e189722f129d55cab0d2ec279e5303929cb09979))

- Deprecated module `erlab.interactive.utilities` is removed. Use `erlab.interactive.utils` instead. ([af2c81c](https://github.com/kmnhan/erlabpy/commit/af2c81c676455ddfa19ae9bbbbdbdd68d257f26c))

- Deprecated module `erlab.characterization` is removed. Use `erlab.io.characterization` instead. ([8d770bf](https://github.com/kmnhan/erlabpy/commit/8d770bfe298253c020aeda6d61a9eab625facf6c))

- Deprecated module `erlab.analysis.utils` is removed. Use `erlab.analysis.transform.shift` and `erlab.analysis.gold.correct_with_edge`. ([0b2ca44](https://github.com/kmnhan/erlabpy/commit/0b2ca44844cc5802d32d9ed949e831b534525183))

- Deprecated alias `slice_along_path` in `erlab.analysis` is removed. Call from `erlab.analysis.interpolate` instead. ([305832b](https://github.com/kmnhan/erlabpy/commit/305832b7bb18aa3d1fda21f4cd0c0992b174d639))

- Deprecated aliases `correct_with_edge` and `quick_resolution` in `erlab.analysis` are removed. Call from `erlab.analysis.gold` instead. ([075eaf8](https://github.com/kmnhan/erlabpy/commit/075eaf8cd222044aa5cc0c3459698ab33568958c))

- Removed deprecated aliases `load_igor_ibw` and `load_igor_pxp`. Use `xarray.open_dataarray` and `xarray.open_dataset` instead. ([7f07ad2](https://github.com/kmnhan/erlabpy/commit/7f07ad2c46f80d48c255d408f3f200ae01930060))

- The default attribute name for the sample temperature is changed to `sample_temp` from `temp_sample`. This will unfortunately break a lot of code that relies on the key `temp_sample`, but will be easy to refactor with find and replace. ([32e1cd5](https://github.com/kmnhan/erlabpy/commit/32e1cd5fb45bce12cfa83c520e8c61af96a8cb39))

- All dataloaders must now add a new keyword argument to `load_single`, but implementing it is not mandatory.

  Also, dataloaders that implements summary generation by overriding `generate_summary` must now switch to the new method.

  See the summary generation section in the updated user guide.

  Furthermore, the `isummarize` method is no longer public; code that uses this method should use `summarize` instead.

  The `usecache` argument to the `summarize` method is no longer available, and the cache will be updated whenever it is outdated. ([0f5dab4](https://github.com/kmnhan/erlabpy/commit/0f5dab46e3d3a75fc77908b4072f08aa89059acd))

### ✨ Features

- **io.igor:** enable loading experiment files to DataTree ([1835be0](https://github.com/kmnhan/erlabpy/commit/1835be0d08ed899b2edbb06fb442cd9addb40929))

  Added methods to the backend to allow using `xarray.open_datatree` and `xarray.open_groups` with Igor packed experiment files. Closes [#29](https://github.com/kmnhan/erlabpy/issues/29)

- add `qinfo` accessor ([eb3a742](https://github.com/kmnhan/erlabpy/commit/eb3a74297211aae8f13e6974563e6da819bfbedb))

  Adds a `qinfo` accessor that prints a table summarizing the data in a human readable format. Closes [#27](https://github.com/kmnhan/erlabpy/issues/27)

- **interactive.kspace:** pass lattice parameters and colormap info to `ktool` ([6830af3](https://github.com/kmnhan/erlabpy/commit/6830af343326e0367a6dfb016728a6cf1325cf64))

  Added the ability to pass lattice vectors and colormaps to `ktool`.

- **interactive.kspace:** add circle ROI to ktool ([304e1a5](https://github.com/kmnhan/erlabpy/commit/304e1a53f189ebed9a890680c3499a756c586498))

  Added a button to the visualization tab which creates a circle ROI. The position and radius can be edited by right-clicking on the roi.

- **interactive.colors:** add zero center button to right-click colorbar ([c037de1](https://github.com/kmnhan/erlabpy/commit/c037de1f4387c0daf7cc7aa252124f01269bc633))

- **interactive.imagetool:** add `.ibw` and `.pxt` files to load menu ([73c3afe](https://github.com/kmnhan/erlabpy/commit/73c3afef306109be858d23dbf8511617c5d203dd))

- **io.dataloader:** allow passing rcParams to interactive summary plot ([a348366](https://github.com/kmnhan/erlabpy/commit/a34836673315fdc9acc0ed52d8e56edc90c18456))

- **io.dataloader:** implement automatic summary generation ([0f5dab4](https://github.com/kmnhan/erlabpy/commit/0f5dab46e3d3a75fc77908b4072f08aa89059acd))

  It is now much easier to implement a summary generation mechanism. This commit also adds a new keyword argument to `load_single` that can greatly speed up summary generation.

- **io.dataloader:** support callable objects in `additional_attrs` ([e209499](https://github.com/kmnhan/erlabpy/commit/e209499c8044f0085fda74b7dc491517a695099c))

### 🐞 Bug Fixes

- **interactive.imagetool:** fix copy cursor value for numpy 2 ([dc19c82](https://github.com/kmnhan/erlabpy/commit/dc19c827c4082989e47b0f8e2d7adda45ad62aaa))

- **io.dataloader:** retain selected dimension in interactive summary ([9d54f8b](https://github.com/kmnhan/erlabpy/commit/9d54f8b3402767cf15e6cf5ab00ee5a1b766d172))

- **accessors.general:** keep associated coords in `qsel` when averaging ([03a7b4a](https://github.com/kmnhan/erlabpy/commit/03a7b4a30b4c6a635f904fcab377298b06b86f66))

- **io.dataloader:** ignore old summary files ([bda95fc](https://github.com/kmnhan/erlabpy/commit/bda95fc1f0aaec73c179fd47258f6fde8056aaf9))

- **io.plugins.kriss:** fix KRISS ibw file match pattern ([7ced571](https://github.com/kmnhan/erlabpy/commit/7ced57152edb802bd14f831c77494a6f805f5097))

- **analysis.gold:** retain attributes in `quick_resolution` ([504acdc](https://github.com/kmnhan/erlabpy/commit/504acdc1d7d9b8dcd4613ca97551d78c366f0337))

- do not require qt libs on initial import ([118ead6](https://github.com/kmnhan/erlabpy/commit/118ead603b89867e56b29932f59bd02b476ab43b))

### ⚡️ Performance

- **io.plugins.da30:** faster summary generation for DA30 zip files ([22b77bf](https://github.com/kmnhan/erlabpy/commit/22b77bf0ee787fe1236fb85262702b79265e3b8d))

- **io.igor:** suppress `igor2` logging ([5cd3a8c](https://github.com/kmnhan/erlabpy/commit/5cd3a8c273b143d1a83f3286678638fede1ddd01))

- **analysis.interpolate:** extend acceleration ([84daa88](https://github.com/kmnhan/erlabpy/commit/84daa8866ec4223555568f441b6010bb4936a413))

  The fast linear interpolator now allows more general interpolation points like interpolating 3D data on a 2D grid. This means that passing `method='linearfast'` to `DataArray.interp` is faster in many cases.

### ♻️ Code Refactor

- **io.igor:** change wave dimension name handling ([3e0586a](https://github.com/kmnhan/erlabpy/commit/3e0586ae34893698317136bfccc5fd839b91332e))

  Waves with both dim and unit labels  provided were given a dim label formatted like `dim(unit)`. This update changes this so that the dim label is just `dim`, and the unit is inserted to coordinate attrs.

- **io:** remove deprecated module ([e189722](https://github.com/kmnhan/erlabpy/commit/e189722f129d55cab0d2ec279e5303929cb09979))

- **interactive:** remove deprecated module ([af2c81c](https://github.com/kmnhan/erlabpy/commit/af2c81c676455ddfa19ae9bbbbdbdd68d257f26c))

- remove deprecated module `erlab.characterization` ([8d770bf](https://github.com/kmnhan/erlabpy/commit/8d770bfe298253c020aeda6d61a9eab625facf6c))

- **analysis:** remove deprecated module ([0b2ca44](https://github.com/kmnhan/erlabpy/commit/0b2ca44844cc5802d32d9ed949e831b534525183))

- **analysis:** remove deprecated alias ([305832b](https://github.com/kmnhan/erlabpy/commit/305832b7bb18aa3d1fda21f4cd0c0992b174d639))

- **analysis:** remove deprecated aliases ([075eaf8](https://github.com/kmnhan/erlabpy/commit/075eaf8cd222044aa5cc0c3459698ab33568958c))

- **interactive.imagetool.manager:** add prefix to temporary directories for better identification ([e56163b](https://github.com/kmnhan/erlabpy/commit/e56163ba7fe7d92f3a01ec78098c2d0194ea0302))

- **io.plugins:** implement DA30 file identification patterns in superclass ([f6dfc44](https://github.com/kmnhan/erlabpy/commit/f6dfc4412b56fc1d83efceb4a65070eb9ef1c2b1))

- **io:** remove deprecated aliases ([7f07ad2](https://github.com/kmnhan/erlabpy/commit/7f07ad2c46f80d48c255d408f3f200ae01930060))

- change temperature attribute name ([32e1cd5](https://github.com/kmnhan/erlabpy/commit/32e1cd5fb45bce12cfa83c520e8c61af96a8cb39))

  Changes `temp_sample` to `sample_temp` for all data loaders and analysis code.

- **utils.formatting:** change formatting for numpy arrays ([95d9f0b](https://github.com/kmnhan/erlabpy/commit/95d9f0b602551141232eb5a2fa10c421d11d2233))

  For arrays with 2 or more dimensions upon squeezing, only the minimum and maximum values are shown. Also, arrays with only two entries are displayed as a list.

- **io.dataloader:** disable parallel loading by default ([fed2428](https://github.com/kmnhan/erlabpy/commit/fed2428229e3ef70fc95a35670fc75ace44024bd))

  Parallel loading is now disabled by default since the overhead is larger than the performance gain in most cases.

- change some warnings to emit from user level ([e81f2b1](https://github.com/kmnhan/erlabpy/commit/e81f2b121d2931b327d30b146db1e77e7a3b3ec2))

- **io.dataloader:** cache summary only if directory is writable ([85bcb80](https://github.com/kmnhan/erlabpy/commit/85bcb80bdf27ea12edb9314247a978f71c8be6dc))

- **io.plugins:** improve warning message when a plugin fails to load ([9ee0b90](https://github.com/kmnhan/erlabpy/commit/9ee0b901b1b904dabb38d29f4c166dca07c9a7e9))

- **io:** update datatree to use public api ([6c27e07](https://github.com/kmnhan/erlabpy/commit/6c27e074c5aceb16eb9808cca38b8ba73748f07e))

  Also bumps the minimum supported xarray version to 2024.10.0.

- **io.dataloader:** make `RegistryBase` private ([df7079e](https://github.com/kmnhan/erlabpy/commit/df7079e4fc96b195d34436bcc93684e10ddecdad))

- **io.dataloader:** rename loader registry attribute `default_data_dir` to `current_data_dir` ([d87eba7](https://github.com/kmnhan/erlabpy/commit/d87eba7db6cea051f76b61ea7b0834e439460810))

  The attribute `default_data_dir` has been renamed to `current_data_dir` so that it is consistent with `current_loader`. Accessing the old name is now deprecated.

  Also, the `current_loader` and `current_data_dir` can now be assigned directly with a syntax like `erlab.io.loaders.current_loader = "merlin"`.

## v2.12.0 (2024-10-22)

### ✨ Features

- **interactive.imagetool:** add normalization option to View menu ([53e2cf2](https://github.com/kmnhan/erlabpy/commit/53e2cf2b6e49de70a6857b782acc8ec0815a93b5))

- **io.dataloader:** allow passing additional arguments to `load_single` ([1652c20](https://github.com/kmnhan/erlabpy/commit/1652c20de102f7bb5fa4a26360652341f3249c2e))

- **io.plugins:** add support for two new beamlines, closes [#61](https://github.com/kmnhan/erlabpy/issues/61) ([368263e](https://github.com/kmnhan/erlabpy/commit/368263ef282ef3ec39cc6c8bbe23f26ddcf18b8f))

  Added plugins with preliminary support for Diamond I05 and ALBA BL20 LOREA.

- **io:** add `nexusutils` module for working with NeXus files ([2532941](https://github.com/kmnhan/erlabpy/commit/25329416d837cd318bab51fe7ff747e5f83cbc19))

  This commit adds a new submodule `io.nexusutils` that contains utilities for converting NeXus data to xarray data structures.

### 🐞 Bug Fixes

- **erlab.io.plugins.merlin:** resolve typo in file dialog methods ([39caa99](https://github.com/kmnhan/erlabpy/commit/39caa998cc6857cd197dc1a0a7efc961ad3afe46))

- **erlab.accessors.general:** make `qsel` accessor work along dimensions with no coordinates ([7f0d259](https://github.com/kmnhan/erlabpy/commit/7f0d259f75626316d28497a3e25e1009d7c05851))

- **interactive.imagetool:** avoid errors on termination ([9fd044b](https://github.com/kmnhan/erlabpy/commit/9fd044bae170e025f5e27eb392fc600c19ec30b8))

### ♻️ Code Refactor

- **io:** return path-like objects instead of strings in `get_files` ([2eb9166](https://github.com/kmnhan/erlabpy/commit/2eb9166e4183222e9cb282fc0bf4984d76bf3124))

## v2.11.2 (2024-10-14)

### 🐞 Bug Fixes

- **io.dataloader:** fix `coordinate_attrs` not being propagated ([278675b](https://github.com/kmnhan/erlabpy/commit/278675b54d2e12471ce8629fbd6d249aa7184c0e))

## v2.11.1 (2024-10-14)

### ♻️ Code Refactor

- add app icon for imagetool manager ([e1cbcd2](https://github.com/kmnhan/erlabpy/commit/e1cbcd29b045cb2d586baa3c6272fd60cfd05979))

## v2.11.0 (2024-10-13)

### ✨ Features

- **io.dataloader:** add new argument that can control combining ([bdec5ff](https://github.com/kmnhan/erlabpy/commit/bdec5ff24e02e82597cef10d225997599efaa257))

  Adds a new parameter `combine` to `io.load`. If `False`, returns a list of post-processed files without attempting to concatenate or merge the data into a single object. If `True`, retains the current default behavior.

### 🐞 Bug Fixes

- **imagetool:** allow coords of any dtype coercible to float64 ([4342ebc](https://github.com/kmnhan/erlabpy/commit/4342ebc1bc4be01fcc9c7883ecfbaef0f5857e5d))

- **io.dataloader:** properly handle combining multi-axis scans ([2cd22c7](https://github.com/kmnhan/erlabpy/commit/2cd22c7998cd22d399e59a86131e4c5712127b23))

### ♻️ Code Refactor

- **io.plugins:** update type hints ([54d0c5d](https://github.com/kmnhan/erlabpy/commit/54d0c5d7e55cc7e6af6b4d83feeb9d6c863e52f6))

- remove unused imports ([f1e35de](https://github.com/kmnhan/erlabpy/commit/f1e35ded993f1fb2be04c549aa241809c7d68a4d))

- **interactive:** add informative error message for missing pyqt ([1347a02](https://github.com/kmnhan/erlabpy/commit/1347a0231698f8104be71116823f797caeccc9a6))

- **io.plugins:** add warning when plugin load fails ([ed5b184](https://github.com/kmnhan/erlabpy/commit/ed5b184538cde60c1fa2ba2421ff30c27acb1eed))

## v2.10.0 (2024-10-08)

### ✨ Features

- **io.plugins:** add loader for beamline ID21 ESM at NSLS-II ([c07e490](https://github.com/kmnhan/erlabpy/commit/c07e490c37b52706aa9407d6adb5aa7787e2c1b0))

  This commit adds a new data loader for beamline ID21 ESM at NSLS-II, Brookhaven National Laboratory.

- **io.dataloader:** add formatters ([2ee9a4a](https://github.com/kmnhan/erlabpy/commit/2ee9a4a2361b91727c4e964adc00a26398863f2f))

  A new attribute named `formatters` and a new method `get_formatted_attr_or_coord` has been added to loaders. This allows custom per-attribute pretty-printing behavior.

- **io:** add parallel argument to `load` ([88cd924](https://github.com/kmnhan/erlabpy/commit/88cd924efd9375ebe89417b504c80e55f7071404))

- **io:** add xarray backend for igor files ([1fe5ca5](https://github.com/kmnhan/erlabpy/commit/1fe5ca514777f4356f1b67251dc1a6f21b320d48))

  `.pxt`, `.pxp`, and `.ibw` files can now be opened with xarray methods such as `xr.open_dataset` and `xr.open_dataarray`. See the updated user guide for more information.

### 🐞 Bug Fixes

- **io.dataloader:** properly reorder coordinates ([3ebfb0f](https://github.com/kmnhan/erlabpy/commit/3ebfb0fdbc21e690e51c185da92ed9c88921d3b1))

  Coordinate order was broken for loaders which assign coordinates in inherited `post_process`. This is now fixed, and returned data will be consistently ordered with respect to the mapping, with the dimension coordinates coming first.

- **erlab.io.plugins.maestro:** temporary fix for xarray issue ([c2d04a3](https://github.com/kmnhan/erlabpy/commit/c2d04a31ee98cbbcc403dafce6cf8dd6e37a09e5))

- **io.plugins.da30:** properly handle output types ([6297aba](https://github.com/kmnhan/erlabpy/commit/6297aba2474ce4a28e865f48320d37e47c4ba1f7))

  The DA30 loader now tries to return a dataset from `.zip` files only when there are no coordinate conflicts. In the case of conflicts, the loader will return a `DataTree`.

  Also, single region DA30 `.pxt` files will now return a `DataArray` consistent with the equivalent `.ibw` file.

- **interactive.fermiedge:** allow transposed input to fermi edge fitting tool ([dcae75e](https://github.com/kmnhan/erlabpy/commit/dcae75e718dd6b0e2cc773e43407e3a6a2cd97f0))

- **interactive.imagetool:** retain attrs when exporting slice ([1bed572](https://github.com/kmnhan/erlabpy/commit/1bed572dc7309d723152237902b021d27d0dbb40))

  When accessing the data of a single slice from the right-click menu of `ImageTool`, the attributes of the original data are now kept. This allows saved slices or data opened in other tools to retain their attributes.

- resolve gui script not working on windows with conda ([62253d0](https://github.com/kmnhan/erlabpy/commit/62253d0d64d9cf458ee3e58e20fc890914c13c18))

- **io.dataloader:** clear plot before loading in interactive summaries ([21d6dea](https://github.com/kmnhan/erlabpy/commit/21d6dea9876066c64b9a9d2dc62dd9d41ba3ec9b))

- **plotting.general:** fix `plot_slices` compatibility with slice object as argument ([5948a7b](https://github.com/kmnhan/erlabpy/commit/5948a7b64fb415cfe86668bb17f3c656df1466a6))

- **io:** disable memmapping when loading data ([c39da1b](https://github.com/kmnhan/erlabpy/commit/c39da1b64ad28447260b9131f38206131bd6c0cb))

  Memmapping seemed to interfere loading multiple files when called through ipywidgets.

### ⚡️ Performance

- **interactive.imagetool:** improve manager speed ([891c4ee](https://github.com/kmnhan/erlabpy/commit/891c4eed0921fdb5b4ebd2cb17e6c932afa79ccc))

### ♻️ Code Refactor

- **io.utils:** use pathlib in `get_files` ([b7a0f5b](https://github.com/kmnhan/erlabpy/commit/b7a0f5b33e9a1f7a6840413f431fd60a10bb754e))

- **io.plugins.merlin:** combine ImageTool file menu into single entry ([6e28ac2](https://github.com/kmnhan/erlabpy/commit/6e28ac21d7b534f5243f25a40710910eefb3a2b8))

- **io:** add postprocessing and validation for `DataTree` objects ([3fb3ff5](https://github.com/kmnhan/erlabpy/commit/3fb3ff5ec3755a40d6f2a66e9f242e6be9529816))

- **io:** add warning when file is ambiguous ([8daabb8](https://github.com/kmnhan/erlabpy/commit/8daabb85eb4b4313fc05199fa0eb8ed4de6c80f6))

- **io:** remove renaming steps from `load_single` in multi-file loaders ([542f4f2](https://github.com/kmnhan/erlabpy/commit/542f4f2874f5255e71a53ecc58c0b87c68c84aaa))

  Combining before renaming coords should be more straightforward

- **io:** allow missing alpha coord ([c9deed4](https://github.com/kmnhan/erlabpy/commit/c9deed43a0ecce20a70145d9fe6a21b2a1ea1693))

  Validation checks will not warn about missing detector angle, allowing XPS measurements.

- **io.dataloader:** only allow real file or folder names as input ([b9a59cc](https://github.com/kmnhan/erlabpy/commit/b9a59cc4c4cd16c44c93237b24b519ab270aff79))

  The previous behavior allowed passing `f_001.pxt` to load `f_001_S001.pxt`, `f_001_S002.pxt`... but this was confusing since there is no file named `f_001.pxt`. This commit disallows such input.

- cleanup erplot namespace ([007eedb](https://github.com/kmnhan/erlabpy/commit/007eedb8862fcdcd8a54bb170c5ec0272db3f194))

- **io:** implement metaclass ([e787b1c](https://github.com/kmnhan/erlabpy/commit/e787b1c63b1cf786797ddcd2c360438619574f80))

  Whenever the `identify()` method failed to find any files, subclasses had to explicitly raise `FileNotFoundError`. This resulted in a lot of boilerplate code and ambiguous error messages. Now, all subclasses can just return `None` in `identify()` when no files are found. The appropriate error is automatically raised.

- **io.igor:** raise OSError on load fail ([6c7a4c4](https://github.com/kmnhan/erlabpy/commit/6c7a4c471874c8fb92c267f6c551e332e35d0bc6))

- move dataloader cell formatting implementation to utils module ([0f2cb1c](https://github.com/kmnhan/erlabpy/commit/0f2cb1c70b2c7dbadd5ab936770290486b50200a))

- **io:** deprecate calling igor functions from top level namespace ([bb8af7c](https://github.com/kmnhan/erlabpy/commit/bb8af7c76b1bf31f481de2a43f104f8c8a638225))

  Calling `erlab.io.load_wave` and `erlab.io.load_experiment` is deprecated. When writing new code, use `xarray.load_dataarray` and `xarray.load_dataset` instead.

## v2.9.1 (2024-09-03)

### 🐞 Bug Fixes

- ui file compatibility with Qt5 ([66c776d](https://github.com/kmnhan/erlabpy/commit/66c776d912e5cf3ba1be819bd46b972f22cbb560))

## v2.9.0 (2024-08-30)

### ✨ Features

- **interactive.imagetool:** add rotation ([fdeb8a9](https://github.com/kmnhan/erlabpy/commit/fdeb8a96be515b75d0536c48f2e3b042e9eccea5))

  A rotation dialog has been added to the Edit menu. Rotation guidelines can be overlaid on the main image.

- **interactive.utils:** add rotatable lines that can be rotated by dragging ([31b55e5](https://github.com/kmnhan/erlabpy/commit/31b55e5a937d3018f1b6e5ac85a3dacb46cb4839))

- **analysis.transform:** add `rotate` function ([83a2ad8](https://github.com/kmnhan/erlabpy/commit/83a2ad8ea52ab27635e1acff6d9317fe13110c97))

  Added a new function that can rotate DataArray values using spline interpolation. Previous simple implementations are marked as deprecated.

- **utils.array:** add new function`trim_na` ([c628b5b](https://github.com/kmnhan/erlabpy/commit/c628b5b092ecc3a78bda2d66f5611e41e4d80402))

  This function trims the edges of DataArrays where all values are NaN.

- **accessors.kspace:** add method argument ([204073e](https://github.com/kmnhan/erlabpy/commit/204073e9b748bf8c86fd0cd5b6aa98acfa86d3aa))

  Momentum conversion through the `convert()` method of the kspace accessor now supports an additional keyword argument `method` that can be used to choose different interpolation methods supported by `scipy.interpolate.RegularGridInterpolator`. Note that methods other than `'linear'` will take much longer to execute.

- **analysis.interpolate:** add solver args ([24be3b0](https://github.com/kmnhan/erlabpy/commit/24be3b0d86e4418010a5a69abf354a86987c0712))

  `FastInterpolator` now supports `solver` and `solver_args` keyword arguments introduced in scipy 1.13.0.

- **interactive.colors:** implement `BetterColorBarItem` limit editor ([7dd1477](https://github.com/kmnhan/erlabpy/commit/7dd1477d694b883326a0dfc8f8e552f2b905da06))

  A new context menu in `BetterColorBarItem`'s viewbox enables manually editing color limits.

- **analysis.interpolate:** implement slicing along a vector ([cba8567](https://github.com/kmnhan/erlabpy/commit/cba85675ea68925c39ed184f062f81aaded4d37b))

  A new function `slice_along_vector` has been added which enables interpolating through a line defined by a vector and a point.

- **interactive.imagetool:** add goldtool and dtool to menu ([33d5e35](https://github.com/kmnhan/erlabpy/commit/33d5e35dc7deb5c730da21cade55fd814a24268d))

  The interactive tools goldtool and dtool are now directly accessible from the right-click menu of 2D images in ImageTool.

- **accessors.general:** add option to `qsel.around` to disable averaging ([5aaed85](https://github.com/kmnhan/erlabpy/commit/5aaed856a1d3d71771a2bbf95d8c912c5b119e99))

- **plotting.general:** add `NonUniformImage` functionality to `plot_array` ([86d8c1a](https://github.com/kmnhan/erlabpy/commit/86d8c1a45510a41d7d7c07a1cf417a0c45efbdb9))

  `plot_array` can now plot data with unevenly spaced coordinates. It uses `matplotlib.image.NonUniformImage` with the default interpolation option set to 'nearest'. The resulting plot may be different from `xarray.DataArray.plot` which uses `pcolormesh` to generate image plots.

- **interactive.imagetool:** add copy limits to colorbar menu ([29c37c4](https://github.com/kmnhan/erlabpy/commit/29c37c45f9de516b3764d4b4ed80282955ea1f3a))

  Right-clicking on the colorbar will now show a menu which contains a button that copies the current color limits to the clipboard. This is useful when manually adjusting color limits.

### 🐞 Bug Fixes

- **interactive.imagetool:** properly disconnect signals ([dce236f](https://github.com/kmnhan/erlabpy/commit/dce236f1da1aae44bc3210aac1ff2eb710d71f41))

- **interactive.imagetool:** fix autoscale when loading data ([2c12f59](https://github.com/kmnhan/erlabpy/commit/2c12f592e3d1d57de649aabae742eee230545387))

- **interactive.imagetool:** scale spinbox decimals relative to coordinate step size ([9a801a5](https://github.com/kmnhan/erlabpy/commit/9a801a5391cd35e1fdeaf9377fd8b220420d4829))

- **interactive.utils:** update `BetterSpinBox` width on changing decimals ([0a70884](https://github.com/kmnhan/erlabpy/commit/0a70884eb7742cea53962beb80ba42cad723fe4e))

- **interactive:** fix compatibility issue with PySide6 ([da5f4af](https://github.com/kmnhan/erlabpy/commit/da5f4af139988e38f1c9b0534a5957644e01b9aa))

- **interactive.imagetool:** do not copy code when unnecessary ([9131029](https://github.com/kmnhan/erlabpy/commit/91310295fb9ffab994b0b681c84a4646680583b0))

- **accessors.general:** qshow now triggers hvplot properly for 1D data ([8a84813](https://github.com/kmnhan/erlabpy/commit/8a84813e561a52eaf5ef5fc7118b992e7537b1f6))

- **interactive.imagetool:** make manager socket use default backlog ([0ac7f0b](https://github.com/kmnhan/erlabpy/commit/0ac7f0b35b3288a62708c1c5e2c54a483e563bd7))

- **interactive.imagetool:** ensure proper socket termination in manager ([2cceb27](https://github.com/kmnhan/erlabpy/commit/2cceb27a7d0e9db80fc39aa65340df6612587206))

### ♻️ Code Refactor

- **interactive.utils:** improve code generation ([78c403f](https://github.com/kmnhan/erlabpy/commit/78c403fed2220a8033acc71ba8280f1446509bc1))

- **analysis:** move `shift` to `transform` ([08baf05](https://github.com/kmnhan/erlabpy/commit/08baf0556650167bd495628e65e5f2e415380712))

  The `shift` function has been moved from `utils` to `transform`. Calling from the `utils` module is now deprecated.

- **analysis:** cleanup namespace ([e3e641d](https://github.com/kmnhan/erlabpy/commit/e3e641d4e176e042430b51f74d8ca79d34270e24))

  Three functions that were directly accesible from the `erlab.analysis` namespace are now deprecated. Import them from their respective modules.

- remove deprecated module `analysis.utilities` ([8b79ab5](https://github.com/kmnhan/erlabpy/commit/8b79ab5d978f14bb12123d283c74235d4e829094))

- **analysis.image:** add check for NaN in input ([095554f](https://github.com/kmnhan/erlabpy/commit/095554fcde5b1e2a8540e3a2626b7b7da3e8f181))

  Derivative functions now check for NaNs in input data and raise a warning.

  The interactive derivative tool automatically fills NaNs in the input data with zeros and shows a warning message.

- remove unpacking inside `np.r_` ([6c27864](https://github.com/kmnhan/erlabpy/commit/6c278648eb46378227e49fc8ed01dd822ed52217))

- improve initial import time ([f720973](https://github.com/kmnhan/erlabpy/commit/f7209735840355c9fa6ab799b578aecf65008d31))

## v2.8.5 (2024-07-31)

### 🐞 Bug Fixes

- **plotting.annotations:** properly pass keyword arguments in `mark_points_outside` ([2136939](https://github.com/kmnhan/erlabpy/commit/2136939e09656f921aed7204ca11cc6615605b7f))

- **plotting.annotations:** expose property label generation to public api ([545781d](https://github.com/kmnhan/erlabpy/commit/545781d1aa5d04b5dd3bf6d0498821d104f837ac))

  A new `property_labels` function can be used to generate strings that are used by `label_subplot_properties` so that the labels can be used as titles easily through `eplt.set_titles`. Also, label generation now recognizes time, given as 't' with default unit seconds.

## v2.8.4 (2024-07-26)

### 🐞 Bug Fixes

- **erlab.plotting.general:** improve `plot_array` keyword versatility ([1dc41cd](https://github.com/kmnhan/erlabpy/commit/1dc41cd52f8d7f879cfe54f2adf3a512b78ac007))

  Enables additional kwargs with valid data dimensions as the key to be passed onto `qsel`.

- **erlab.analysis.gold:** fix `quick_fit` attribute detection ([3797f93](https://github.com/kmnhan/erlabpy/commit/3797f93e1a578e356ce21e7b7c933341099ab156))

- **interactive.imagetool:** retain window title upon archiving ([b5d8aa4](https://github.com/kmnhan/erlabpy/commit/b5d8aa4884562ba4b53351baf58d598e27a1e757))

### ♻️ Code Refactor

- **plotting.general:** remove `LabeledCursor` ([912b4fb](https://github.com/kmnhan/erlabpy/commit/912b4fb73f88e3a529d1e3880a2253e0cb26e7ae))

  We skip the deprecation step since nobody is likely to be using it anyway.

- **accessors:** split submodule ([6ed5c03](https://github.com/kmnhan/erlabpy/commit/6ed5c039889624d3589d9ce71a75ed6047f4406f))

  Accessors in `utils.py` has been moved to `general.py`, so that `utils.py` only contains utilities for creating accessors.

- improve type annotations ([b242f44](https://github.com/kmnhan/erlabpy/commit/b242f44d49239e51b4bd9e4b1ae7fd952c59e2c2))

## v2.8.3 (2024-07-08)

### 🐞 Bug Fixes

- **interactive.imagetool:** various fixes related to manager ([3d3f55e](https://github.com/kmnhan/erlabpy/commit/3d3f55e84c2837dc86592bc2f5aa68282ca44fa5))

  This fix incorporates many changes to the ImageTool and ImageTool Manager.

  First, the archiving function of the manager now works properly, and tries to clear memory eagerly.

  When opening data from a file using the GUI, the name of the file will now be displayed in the title bar of the ImageTool. This file name is also propagated to the name displayed in the manager.

  Furthermore, the archiving and show/hide functionality of the manager has been updated to restore the window geometry automatically. When the user shows or unarchives a hidden or archived window, the previous position of the window  is restored.

  Some icons and the layout of the manager has been modified, and tooltips has been added to the buttons.

  Also, some unexpected behavior regarding linking has been resolved.

- **plotting.plot3d:** temporarily disable broken monkey patch ([220f23f](https://github.com/kmnhan/erlabpy/commit/220f23fd078a4563f0eb33371af66d5b486d34cd))

- replace broken signature for dynamic functions ([39a3954](https://github.com/kmnhan/erlabpy/commit/39a39549b074055bafb93238492dc2dd3ba3c834))

- **interactive.imagetool:** fix broken binning controls on loading fron GUI ([0ca5437](https://github.com/kmnhan/erlabpy/commit/0ca5437481e4b7c269acde8bb1badec1070752e7))

### ♻️ Code Refactor

- satisfy type checker ([042a7b1](https://github.com/kmnhan/erlabpy/commit/042a7b1f72a9a29b93736fe1eea61f18cc8ea49d))

- **interactive.imagetool:** add batch close button to manager ([efc6089](https://github.com/kmnhan/erlabpy/commit/efc6089669d73ec5ba39acbbeb08720f0543fe3e))

## v2.8.2 (2024-07-01)

### 🐞 Bug Fixes

- **interactive.imagetool:** fix crash while linking more than 3 tools ([d5f8a30](https://github.com/kmnhan/erlabpy/commit/d5f8a30224f72d7159216fa5638056569521f75f))

- update resistance loader ([6fcf2ab](https://github.com/kmnhan/erlabpy/commit/6fcf2abe797313ee3c21fd3cd2f4daebf412225f))

### ♻️ Code Refactor

- **interactive.imagetool:** show error message in GUI when opening file ([287a7e8](https://github.com/kmnhan/erlabpy/commit/287a7e84e5110ac08e17d9a852b0d2b0da830e42))

## v2.8.1 (2024-06-21)

### 🐞 Bug Fixes

- **interactive.imagetool:** properly implement caching and linking from GUI ([ffacdce](https://github.com/kmnhan/erlabpy/commit/ffacdce93d1ff89e1be823317a6d59a400a6dee2))

- **plotting.general:** pass DataArray to `func` argument to `plot_array` ([ed76e64](https://github.com/kmnhan/erlabpy/commit/ed76e64e45eb3ea93fba61380bc0d63864446fd3))

### ⚡️ Performance

- **interactive.imagetool:** speedup file loading and saving ([a6c869b](https://github.com/kmnhan/erlabpy/commit/a6c869b7d6ce0419d84a46086004d451845c23e3))

  Use pickle to save and load files instead of `erlab.io.load_hdf5` and `erlab.io.save_as_hdf5`.

## v2.8.0 (2024-06-17)

### ✨ Features

- **erlab.io.plugins.ssrl52:** changes to loader ([512a89b](https://github.com/kmnhan/erlabpy/commit/512a89b051911c88bafd59bdc9bd993ec727321a))

  The loader now promotes all attributes that varies during the scan to coordinates. Also, if the energy axis is given in kinetic energy and the work function is inferrable from the data attributes, the energy values are automatically converted to binding energy. This may require changes to existing code. This commit also includes a fix for hv-dependent swept cuts.

- **erlab.io.dataloader:** reorder output coordinates ([178edd2](https://github.com/kmnhan/erlabpy/commit/178edd27f3e58387b12b7a7928a26e87766fa9be))

  Coordinates on the loaded data will now respect the order given in `name_map` and `additional_coords`, improving readability.

- **interactive.imagetool:** add ImageTool window manager ([b52d249](https://github.com/kmnhan/erlabpy/commit/b52d2490ec61053b7b933e274a68a163761827ce))

  Start the manager with the cli command `itool-manager`. While running, all calls to `erlab.interactive.imagetool.itool` will make the ImageTool open in a separate process. The behavior can be controlled with a new keyword argument, `use_manager`.

- **interactive.imagetool:** add undo and redo ([e7e8213](https://github.com/kmnhan/erlabpy/commit/e7e8213964c9739468b65e6a56dcc1a0d9d648e4))

  Adjustments made in ImageTool can now be undone with Ctrl+Z. Virtually all actions except window size change and splitter position change should be undoable. Up to 1000 recent actions are stored in memory.

- **interactive.imagetool:** remember last used loader for each tool ([eb0cd2f](https://github.com/kmnhan/erlabpy/commit/eb0cd2f41992845988f5e500416ed98f5d078c14))

### 🐞 Bug Fixes

- **interactive.imagetool:** fix code generation behaviour for non-uniform coordinates ([3652a21](https://github.com/kmnhan/erlabpy/commit/3652a21cf126ebcde015d5b7373bf5d5a675b177))

### ♻️ Code Refactor

- **interactive.imagetool:** preparation for saving and loading state ([eca8262](https://github.com/kmnhan/erlabpy/commit/eca8262defe8d135168ca7da115d947bda3c1040))

## v2.7.2 (2024-06-14)

### 🐞 Bug Fixes

- **erlab.io:** regression in handling getattr of dataloader ([dd0a568](https://github.com/kmnhan/erlabpy/commit/dd0a5680c6aed6e3b7ab391a10fbeb5c3cdc9c14))

## v2.7.1 (2024-06-14)

### 🐞 Bug Fixes

- **interactive.imagetool:** Integrate data loaders to imagetool ([7e7ea25](https://github.com/kmnhan/erlabpy/commit/7e7ea25a8fbe3a43222fbc7baedaa04c6522e24d))

  A new property called `file_dialog_methods` can be set in each loader which determines the method and name that is used in the file chooser window in imagetool.

- **accessors.kspace:** `hv_to_kz` now accepts iterables ([36770d7](https://github.com/kmnhan/erlabpy/commit/36770d723b1e3592bf83750f7559603026059bb1))

## v2.7.0 (2024-06-09)

### ✨ Features

- **analysis.gold:** add function for quick resolution fitting ([2fae1c3](https://github.com/kmnhan/erlabpy/commit/2fae1c351f29b2fb1ceef39a69706b3f198e4659))

- **analysis.fit:** Add background option to `MultiPeakModel` and `MultiPeakFunction` ([2ccd8ad](https://github.com/kmnhan/erlabpy/commit/2ccd8ad835cbc8de9764d2f8bbadda425babddb1))

### 🐞 Bug Fixes

- **erlab.io.plugins:** fix for hv-dependent data ([d52152f](https://github.com/kmnhan/erlabpy/commit/d52152f24807b9334ad5ffcc22c45a4af7a8d9ec))

## v2.6.3 (2024-06-07)

### 🐞 Bug Fixes

- **erlab.io.plugins:** support SSRL hv dependent data ([1529b6a](https://github.com/kmnhan/erlabpy/commit/1529b6a0af43f09c51691ad8bebf9208d421940a))

### ♻️ Code Refactor

- cleanup namespace ([847fbbe](https://github.com/kmnhan/erlabpy/commit/847fbbe4975b507905dc85ca5ae75fe16f5f887e))

## v2.6.2 (2024-06-03)

### 🐞 Bug Fixes

- **interactive.imagetool:** fix regression with nonuniform data ([67df972](https://github.com/kmnhan/erlabpy/commit/67df9720193611816e2a562ce71d080fccbbec5e))

## v2.6.1 (2024-05-30)

### 🐞 Bug Fixes

- re-trigger due to CI failure ([b6d69b5](https://github.com/kmnhan/erlabpy/commit/b6d69b556e3d0dbe6d8d71596e32d9d7cfdc5267))

## v2.6.0 (2024-05-30)

### ✨ Features

- **interactive.imagetool:** add bin amount label to binning controls ([7a7a692](https://github.com/kmnhan/erlabpy/commit/7a7a692b881e4cc1bd49342f31f3fe50407d72b5))

- add accessor for selecting around a point ([aa24457](https://github.com/kmnhan/erlabpy/commit/aa244576fcfa17f71be0a765be8f270a6ae28080))

- **accessors.fit:** add support for background models ([550be2d](https://github.com/kmnhan/erlabpy/commit/550be2deebf54fab77bef591ccbe059b5b219937))

  If one coordinate is given but there are two independent variables are present in the model,  the second one will be treated as the data. This makes the accessor compatible with y-dependent background models, such as the Shirley background provided in `lmfitxps`.

- **io:** make the dataloader behavior more customizable ([4824127](https://github.com/kmnhan/erlabpy/commit/4824127181b4383788f6dbe5cbeae4b2060f1f4f))

  Now, a new `average_attrs` class attribute exists for attributes that would be averaged over multiple file scans. The current default just takes the attributes from the first file. This also works when you wish to demote a coordinate to an attribute while averaging over its values.

  For more fine-grained control of the resulting data attributes, a new method `combine_attrs` can be overridden to take care of attributes for scans over multiple files. The default behavior is to just use the attributes from the first file.

### 🐞 Bug Fixes

- **plotting:** make `gradient_fill` keep axis scaling ([51507dd](https://github.com/kmnhan/erlabpy/commit/51507dd966a0ce2db4aabff2aac8222bee184cf8))

### ♻️ Code Refactor

- **analysis.image:** add check for 2D and uniform inputs ([22bb02d](https://github.com/kmnhan/erlabpy/commit/22bb02dd8dfbd5eb6b5d577abe9138a769a079b3))

- try to fix synced itool garbage collection ([932cc5a](https://github.com/kmnhan/erlabpy/commit/932cc5a690dcebc92c65ea3f17081ac9f9c3ef8f))

  This only happens in GH actions, and it doesn't happen every time so it's hard to debug.

- create utils subpackage to host internal methods ([3fa2873](https://github.com/kmnhan/erlabpy/commit/3fa287386fc0e94e8a558e2f0e5520be869acb43))

  The parallel module is now part of utils, without a compatibiliity layer or deprecation warning since nobody is using the functions from parallel anyway.

- add deprecation warnings for utilities ([5d375b8](https://github.com/kmnhan/erlabpy/commit/5d375b8fe0766ea3f2c5fe2421937ce7309e3da5))

  All submodules named `utilities.py` have been renamed to `utils.py` for consistency. The old call to `utilities.py` will still work but will raise a warning. The modules will be removed on 3.0 release.

- rename `erlab.interactive.utilities` to `erlab.interactive.utils` ([d9f1fb0](https://github.com/kmnhan/erlabpy/commit/d9f1fb081be8d2e8710ec08421780f927341b71a))

- rename `erlab.analysis.utilities` to `erlab.analysis.utils` ([ed81b62](https://github.com/kmnhan/erlabpy/commit/ed81b6234bd2960da785875e0aaaf2e9e5e48f15))

- rename `erlab.io.utilities` to `erlab.io.utils` ([6e0813d](https://github.com/kmnhan/erlabpy/commit/6e0813d3873b09593ec9d539d72c7512fac77c70))

- **io.plugins.merlin:** regard temperature as coordinate ([2fda047](https://github.com/kmnhan/erlabpy/commit/2fda04781961f2384c711a3b1c3c00ddaecaa617))

## v2.5.4 (2024-05-23)

### 🐞 Bug Fixes

- **io.plugins.maestro:** load correct beta for non deflector scans ([5324c36](https://github.com/kmnhan/erlabpy/commit/5324c362d7bdd1dcf0c21303f370fd2e77f12448))

## v2.5.3 (2024-05-22)

### 🐞 Bug Fixes

- **io.utilities:** `get_files` now only list files, not directories ([60f9230](https://github.com/kmnhan/erlabpy/commit/60f92307f94484361e0ba11b10a52be4c4cc05a1))

- **accessors.fit:** add `make_params` call before determining param names, closes [#38](https://github.com/kmnhan/erlabpy/issues/38) ([f1d161d](https://github.com/kmnhan/erlabpy/commit/f1d161de089b93e16b2947b126ac075764d98f75))

- **analysis.fit:** make some models more robust to DataArray input ([afe5ddd](https://github.com/kmnhan/erlabpy/commit/afe5ddd9d1e6796ba0261a147c2733d607916d81))

### ♻️ Code Refactor

- add loader for ALS BL7 MAESTRO `.h5` files ([4f33402](https://github.com/kmnhan/erlabpy/commit/4f3340228ae2e1cbd8baf57d5d426043f5e28688))

- **interactive:** add informative error message for missing Qt bindings ([560615b](https://github.com/kmnhan/erlabpy/commit/560615bb89d2646965d1a2a967133f0df08e3f6e))

- **io:** rename some internal variables and reorder ([76fe284](https://github.com/kmnhan/erlabpy/commit/76fe284b4bc9f1e0c3cb94857a65599b07ee04df))

  Also added a check for astropy in FITS file related utility.

## v2.5.2 (2024-05-16)

### 🐞 Bug Fixes

- make mathtext copy default to svg ([2f6e0e5](https://github.com/kmnhan/erlabpy/commit/2f6e0e558f251c846bc3dec39cd150391802460d))

- resolve MemoryError in prominent color estimation ([3bdcd03](https://github.com/kmnhan/erlabpy/commit/3bdcd0341c41b424ebbcb565b7cda0db839e4cb8))

  Due to [numpy/numpy/#11879](https://github.com/numpy/numpy/issues/11879) changed the auto method to sqrt. This should also improve memory usage and speed, with little to no impact on the end result.

## v2.5.1 (2024-05-15)

### 🐞 Bug Fixes

- **plotting:** fixes [#35](https://github.com/kmnhan/erlabpy/issues/35) ([a67be68](https://github.com/kmnhan/erlabpy/commit/a67be6869c2d25780f8a56794aad0386379202dd))

  Gradient fill disappears upon adding labels

- **fit.models:** wrong StepEdgeModel guess with DataArray input ([6778c8d](https://github.com/kmnhan/erlabpy/commit/6778c8dd2c048b0cab67c6d3668b25b3f79a71da))

### ♻️ Code Refactor

- **plotting:** code cleanup ([aef10e4](https://github.com/kmnhan/erlabpy/commit/aef10e472a3ebc935711253e91124cfd87beb9cc))

## v2.5.0 (2024-05-13)

### ✨ Features

- extended interactive accessor ([f6f19ab](https://github.com/kmnhan/erlabpy/commit/f6f19abd8edfb33585b5e19040a2ebaff39b2b70))

  The `qshow` accessor has been updated so that it calls `hvplot` (if installed) for data not supported by ImageTool.

  Also, the `qshow` accessor has been introduced to Datasets. For valid fit result datasets produced by the `modelfit` accessor, calling `qshow` will now show an `hvplot`-based interactive visualization of the fit result.

- **itool:** make itool accept Datasets ([f77b699](https://github.com/kmnhan/erlabpy/commit/f77b699abdf312a23832611052d67e8c4c8d4930))

  When a Dataset is passed to `itool`, each data variable will be shown in a separate ImageTool window.

- **analysis.image:** add multidimensional Savitzky-Golay filter ([131b32d](https://github.com/kmnhan/erlabpy/commit/131b32d9e562693e98a2f9e45cf6db4635405b44))

### 🐞 Bug Fixes

- **itool:** add input data dimension check ([984f2db](https://github.com/kmnhan/erlabpy/commit/984f2db0f69db2b5b99211728840447d9617f8bf))

- **analysis.image:** correct argument order parsing in some filters ([6043413](https://github.com/kmnhan/erlabpy/commit/60434136224c0875ed8fba41d24e32fc6868127c))

- **interactive:** improve formatting for code copied to clipboard ([d8b6d91](https://github.com/kmnhan/erlabpy/commit/d8b6d91a4d2688486886f2464426935fdf8cabc2))

### ♻️ Code Refactor

- **plotting:** update `clean_labels` to use `Axes.label_outer` ([0c64756](https://github.com/kmnhan/erlabpy/commit/0c647564c6027f5b60f9ff288f13019e0e5933b6))

## v2.4.2 (2024-05-07)

### 🐞 Bug Fixes

- **ktool:** resolve ktool initialization problem, closes [#32](https://github.com/kmnhan/erlabpy/issues/32) ([e88a58e](https://github.com/kmnhan/erlabpy/commit/e88a58e6aaed326af1a68aa33322d6ea9f0e800d))

- **itool:** disable flag checking for non-numpy arrays ([da6eb1d](https://github.com/kmnhan/erlabpy/commit/da6eb1db9e81d51b52d4b361de938bcf7ba45e68))

## v2.4.1 (2024-05-03)

### 🐞 Bug Fixes

- **plotting:** fix wrong regex in `scale_units` ([d7826d0](https://github.com/kmnhan/erlabpy/commit/d7826d0269214dfd822a4d0293e42a9840015ce8))

- fix bug in `modelfit` parameter concatenation ([edaa556](https://github.com/kmnhan/erlabpy/commit/edaa5566c6e3817e1d9220f7a96e8e731cf7eede))

- **itool:** ensure DataArray is readable on load ([5a0ff00](https://github.com/kmnhan/erlabpy/commit/5a0ff002802cdf5bd3ceb34f9cddc53c9674e7bd))

## v2.4.0 (2024-05-02)

### ✨ Features

- **imagetool:** add method to update only the values ([ca40fe4](https://github.com/kmnhan/erlabpy/commit/ca40fe41a0320fd7843c86f95b68f8b6e19adca8))

- add interpolation along a path ([7366ec4](https://github.com/kmnhan/erlabpy/commit/7366ec4db600617e585c724d05aafea387456cf2))

  The `slice_along_path` function has been added to `analysis.interpolate`, which enables easy interpolation along a evenly spaced path that is specified by its vertices and step size. The path can have an arbitrary number of dimensions and points.

### 🐞 Bug Fixes

- **io:** remove direct display call in interactive summary ([d44b3a5](https://github.com/kmnhan/erlabpy/commit/d44b3a56aecfb054a38d944c5c8b7f45d362cf3b))

  This was causing duplicated plots.

- **plotting:** add some validation checks to `plot_array` ([2e0753c](https://github.com/kmnhan/erlabpy/commit/2e0753c90ffbe6fdd05af210ac6a4dbfa9aba899))

  The functions `plot_array` and `plot_array_2d` now checks if the input array coordinates are uniformly spaced. If they are not, a warning is issued and the user is informed that the plot may not be accurate.

- **plotting:** increase default colorbar size ([3208399](https://github.com/kmnhan/erlabpy/commit/32083990e9e77df6e94b2b0836bc1f9764cfaaf7))

  The default `width` argument to `nice_colorbar` is changed to 8 points. This ensures visibility in subplots, especially when constrained layout is used.

- delay interactive imports until called ([ad15910](https://github.com/kmnhan/erlabpy/commit/ad15910f921cb5ffffc388e7a5e02832935f8547))

### ♻️ Code Refactor

- various cleanup ([2b38397](https://github.com/kmnhan/erlabpy/commit/2b383970b602507b6efedbf396f14d470db60d8f))

  Improve docstring formatting and tweak linter settings

## v2.3.2 (2024-04-25)

### 🐞 Bug Fixes

- **io:** make summary caching togglable ([99b8e22](https://github.com/kmnhan/erlabpy/commit/99b8e221e75db73382bf599170c58d8a68ca049e))

  Also fixes a bug where interactive summary plots were duplicated

- **io:** data loader related fixes ([da08e90](https://github.com/kmnhan/erlabpy/commit/da08e9076e59895b35c393c8e2556c3592adf4a5))

  DA30 dataloader now preserves case for attribute names from zip files.

  Post processing for datasets now works properly

## v2.3.1 (2024-04-25)

### 🐞 Bug Fixes

- **interactive:** keep pointer for imagetool, fix typing issues ([c98c38e](https://github.com/kmnhan/erlabpy/commit/c98c38ea11bce50ed9bfd8d374064bb2b1659d0c))

### ♻️ Code Refactor

- move `characterization` to `io` ([9c30f1b](https://github.com/kmnhan/erlabpy/commit/9c30f1b7df51460f502dcbf999e3fac34be1cf99))

## v2.3.0 (2024-04-22)

### ✨ Features

- **kspace:** rewrite conversion with `xarray.apply_ufunc` ([156cef8](https://github.com/kmnhan/erlabpy/commit/156cef830582e01dc378a7437a0c85f4c7efc077))

  Momentum conversion now relies on xarray broadcasting for all computations, and objects with extra dimensions such as temperature can be automatically broadcasted.

  Dask arrays can also be converted.

- **exampledata:** enable specifying seed for noise rng ([aa542e8](https://github.com/kmnhan/erlabpy/commit/aa542e8c288ff1ca64820960f469b2c244ca5c95))

- **interpolate:** enable fast interpolation for 1D arrays ([ff333a0](https://github.com/kmnhan/erlabpy/commit/ff333a05803d7079034e36f2e1dc3d22d0b686f7))

- make both arguments optional for loader_context ([6780197](https://github.com/kmnhan/erlabpy/commit/6780197f68abfe7a9edbda951d804a9bc5ba56e9))

- **kspace:** automatically detect kinetic energy axis and convert to binding ([bbde447](https://github.com/kmnhan/erlabpy/commit/bbde44717155d1dd9ffefbc286da32b0bfac2180))

- add more output and parallelization to fit accessor ([59b35f5](https://github.com/kmnhan/erlabpy/commit/59b35f53f3ef7f518aec92e05854dba42ddba56f))

  Allows dictionary of `DataArray`s as parameter to fit accessor.

  Now, the return `Dataset` contains the data and the best fit array. Relevant tests have been added.

- add callable fit accessor using apply_ufunc ([11e3546](https://github.com/kmnhan/erlabpy/commit/11e35466fec158e40d0e8e738dd81ed10225d83c))

  Add a `Dataset.modelfit` and `DataArray.modelfit` accessor with similar syntax and output as `Dataset.curvefit`. Closes [#22](https://github.com/kmnhan/erlabpy/issues/22)

- add option to plot_array_2d so that users can pass non-normalized color array ([74cf961](https://github.com/kmnhan/erlabpy/commit/74cf961532a50d9c324189318460a9f840291a85))

- **analysis.gold:** add option to normalize energy axis in fitting ([3dffad6](https://github.com/kmnhan/erlabpy/commit/3dffad65993520c4b9a9a3afd6be85671bac9d3a))

  This improves performance and results when eV is large like ~100eV.

### 🐞 Bug Fixes

- **kspace:** allow explicit coordinate kwargs ([fe47efc](https://github.com/kmnhan/erlabpy/commit/fe47efcde941767c02b582ce8b29d4b3678fd843))

- **exampledata:** change noise generation parameters ([b213f11](https://github.com/kmnhan/erlabpy/commit/b213f1151ed2555fc80374e9ebe3fc0856a13948))

- **fit:** make FermiEdge2dModel compatible with flattened meshgrid-like input arrays ([c0dba26](https://github.com/kmnhan/erlabpy/commit/c0dba261670774862f2dfae62c770bbab81aac2f))

- fix progress bar for parallel objects that return generators ([23d41b3](https://github.com/kmnhan/erlabpy/commit/23d41b31a3f3ee6c7343d471f7cec34dc374bafa))

  Tqdm imports are also simplified. We no longer handle `is_notebook` ourselves, but just import from `tqdm.auto`

- **plotting:** fix 2d colormaps ([8299576](https://github.com/kmnhan/erlabpy/commit/8299576ce3cbcbaec106bef952c6df148bb7ca18))

  Allow images including nan to be plotted with gen_2d_colormap, also handle plot_array_2d colorbar aspect

### ♻️ Code Refactor

- make zip strict (ruff B905) ([78bf5f5](https://github.com/kmnhan/erlabpy/commit/78bf5f5a2db52c14ccf5bfd3c83659ca53c4a408))

- fix some type hints ([2dfa5e1](https://github.com/kmnhan/erlabpy/commit/2dfa5e1b4582e00d0631376ee32aa7d0b1b945b6))

- **example:** move exampledata from interactive to io ([1fc7e6c](https://github.com/kmnhan/erlabpy/commit/1fc7e6c22ce477fe7ebbd8b0c6844d1a85df3fcf))

  Also add sample data generation for fermi edge

- refactor accessors as submodule ([9fc37bd](https://github.com/kmnhan/erlabpy/commit/9fc37bd4825de519e4c4b6e30e9e32bf9392ed2d))

- rewrite either_dict_or_kwargs with public api ([34953d1](https://github.com/kmnhan/erlabpy/commit/34953d10b6fd67720b1c29dbed1ab7a24e4d3060))

- move correct_with_edge from era.utilities to era.gold ([08a906f](https://github.com/kmnhan/erlabpy/commit/08a906ff61a74febc0f47ed08ac24e7a4cd0977f))

  Calling from utilities will now raise a DeprecationWarning.

  The erlab.analysis namespace is unchanged, so the affect will be minimal.

- qsel now raises a warning upon scalar indexing outside coordinate bounds ([d6ed628](https://github.com/kmnhan/erlabpy/commit/d6ed628111be8ac594d3a1b83cc2785a31e3f06e))

## v2.2.2 (2024-04-15)

### 🐞 Bug Fixes

- **io:** unify call signature for summarize ([e2782c8](https://github.com/kmnhan/erlabpy/commit/e2782c898d5aaaa1443b2bc82bb61fb40a28d232))

- resolve failing tests due to changes in sample data generation ([80f0045](https://github.com/kmnhan/erlabpy/commit/80f004574950834e42dbfa7677031d0f9f113bda))

- **interactive.exampledata:** properly generate 2D data ([825260c](https://github.com/kmnhan/erlabpy/commit/825260c8ceb0a79b8c071750003529b91cda3573))

### ⚡️ Performance

- **io:** speedup merlin summary generation by excluding duplicates ([d6b4253](https://github.com/kmnhan/erlabpy/commit/d6b42537ce48232b5112daef8f31e5cf86ea921a))

### ♻️ Code Refactor

- **io:** allow for more complex setups ([f67b2e4](https://github.com/kmnhan/erlabpy/commit/f67b2e4c7b092b7ca2db00ce02a23647879c514b))

  LoaderBase.infer_index now returns a second argument, which is a dictionary containing optional keyword arguments to load.

- **io:** provide rich interactive summary ([b075a9e](https://github.com/kmnhan/erlabpy/commit/b075a9ee59b61892462fc475e78b036a54408099))

- **io:** include "Path" column in ssrl loader summary ([ae1d8ae](https://github.com/kmnhan/erlabpy/commit/ae1d8aee051aa71563f6a6009ce9672e56edfae7))

- **io:** improve array formatting in summary ([1718529](https://github.com/kmnhan/erlabpy/commit/171852957db7fe53ff6a5c5c5f843530078d4b46))

## v2.2.1 (2024-04-14)

### 🐞 Bug Fixes

- **fit:** add sigma and amplitude expressions to MultiPeakModel parameters ([3f6ba5e](https://github.com/kmnhan/erlabpy/commit/3f6ba5e84922129296183e02255506df73da0276))

- **fit.minuit:** properly handle parameters constrained with expressions ([d03f012](https://github.com/kmnhan/erlabpy/commit/d03f012b4fde92f445a24657dca1fb5b3600fa45))

### ♻️ Code Refactor

- set informative model name for MultiPeakModel ([d14ee9d](https://github.com/kmnhan/erlabpy/commit/d14ee9d6ac7962207700de50039a5b7a858fea6a))

- add gaussian and lorentzian for consistency ([07c0dfb](https://github.com/kmnhan/erlabpy/commit/07c0dfb9ecfb882e4f5f0ccfe942c1a835b613b2))

## v2.2.0 (2024-04-12)

### ✨ Features

- enable component evaluation for MultiPeakModel ([8875b74](https://github.com/kmnhan/erlabpy/commit/8875b7443d26313156fcdcc43586d40af4ff4f00))

- **analysis.fit:** add BCS gap equation and Dynes formula ([f862aa4](https://github.com/kmnhan/erlabpy/commit/f862aa4af4d2ba470f1ea074fc90442d9b18b336))

### 🐞 Bug Fixes

- curvefittingtool errors ([9abb99c](https://github.com/kmnhan/erlabpy/commit/9abb99c35633bc722469276d4837a2372c132042))

### ♻️ Code Refactor

- cleanup fit namespace ([906aa99](https://github.com/kmnhan/erlabpy/commit/906aa99193f78577e705218b2d6c22378611f84b))

- rename ExtendedAffineBroadenedFD to FermiEdgeModel ([a98aa82](https://github.com/kmnhan/erlabpy/commit/a98aa82bcbdf22ff8a156d800e336653f9afba07))

- **interactive:** exclude bad colormaps ([877c915](https://github.com/kmnhan/erlabpy/commit/877c915def6eb3dddb3862d6ac64c8c70f456ad3))

## v2.1.3 (2024-04-11)

### 🐞 Bug Fixes

- **interactive:** update data load functions used in imagetool ([c3abe35](https://github.com/kmnhan/erlabpy/commit/c3abe3517046ed603a9221de38b22257322d3a51))

## v2.1.2 (2024-04-11)

### 🐞 Bug Fixes

- **io:** prevent specifying invalid data_dir ([701b011](https://github.com/kmnhan/erlabpy/commit/701b011339ecba657a0f4a14e2fef19adeb4bf2b))

- **io:** fixes merlin summary data type resolving ([a91ad3d](https://github.com/kmnhan/erlabpy/commit/a91ad3d4387a23d25ac1b208cba8217e67efbec0))

- **io:** fix summary loading ([a5dd84a](https://github.com/kmnhan/erlabpy/commit/a5dd84af9eec0f835b3116bc7c470e57ef3f3e02))

## v2.1.1 (2024-04-10)

### 🐞 Bug Fixes

- **io:** enable specifying data_dir in loader context manager ([37913b8](https://github.com/kmnhan/erlabpy/commit/37913b80a1d7c6313a5b6cc4a3ab614565274c81))

- **io:** allow loader_class aliases to be None ([7eae2eb](https://github.com/kmnhan/erlabpy/commit/7eae2ebf13f972d368ddb9922a71fd3bbed014e5))

### ♻️ Code Refactor

- remove igor2 import checking ([b64d8f7](https://github.com/kmnhan/erlabpy/commit/b64d8f7fe22ebc1c4818e26f93f864fd402bbd05))

- **io:** default to always_single=True ([007bb3b](https://github.com/kmnhan/erlabpy/commit/007bb3b2703a647856c0a85e89075cf6572d263a))

## v2.1.0 (2024-04-09)

### ✨ Features

- **interactive:** overhaul dtool ([8e5ec38](https://github.com/kmnhan/erlabpy/commit/8e5ec3827dd2bd52475d454d5c5ef8aef7d665aa))

  Now supports interpolation, copying code, opening in imagetool, and 2D laplacian method.

- **interactive:** improve code generation ([7cbe857](https://github.com/kmnhan/erlabpy/commit/7cbe8572272f6c84a486599a990098ce8e3ff754))

  Automatically shortens code and allows literals in kwargs

- **interactive:** extend xImageItem, add right-click menu to open imagetool ([2b5bb2d](https://github.com/kmnhan/erlabpy/commit/2b5bb2dfc3d4173d950135306b3b30a018c6d389))

### 🐞 Bug Fixes

- sign error in minimum gradient ([c45be0c](https://github.com/kmnhan/erlabpy/commit/c45be0cf1a025c67e8af959ff83a9339cddbaaaa))

- **analysis.image:** normalize data for mingrad output for numerical stability ([0fc3711](https://github.com/kmnhan/erlabpy/commit/0fc3711a521ffb0cbb4f5206c06d923eced1200c))

### ♻️ Code Refactor

- **io:** validation now defaults to warning instead of raising an error ([8867a07](https://github.com/kmnhan/erlabpy/commit/8867a07304129beda749fa82d3909bf920fdb975))

## v2.0.0 (2024-04-08)

### 💥 Breaking Changes

- `PolyFunc` is now `PolynomialFunction`, and `FermiEdge2dFunc` is now `FermiEdge2dFunction`. The corresponding model names are unchanged. ([20d784c](https://github.com/kmnhan/erlabpy/commit/20d784c1d8fdcd786ab73b3ae03d3e331dc04df5))

- This change disables the use of guess_fit. All fitting must be performed in the syntax recommended by lmfit. Addition of a accessor or a convenience function for coordinate-aware fitting is planned in the next release. ([59163d5](https://github.com/kmnhan/erlabpy/commit/59163d5f0e000d65aa53690a51b6db82df1ce5f1))

### ✨ Features

- **itool:** add copy code to PlotItem vb menu ([7b4f30a](https://github.com/kmnhan/erlabpy/commit/7b4f30ada21c5accc1d3824ad3d0f8097f9a99c1))

  For each plot in imagetool, a new 'copy selection code' button has been added to the right-click menu that copies the code that can slice the data to recreate the data shown in the plot.

- add 2D curvature, finally closes [#14](https://github.com/kmnhan/erlabpy/issues/14) ([7fe95ff](https://github.com/kmnhan/erlabpy/commit/7fe95ffcdf0531e456cfc97ae605467e4ae433c0))

- **plotting:** add N argument to plot_array_2d ([2cd79f7](https://github.com/kmnhan/erlabpy/commit/2cd79f7ee007058da09aff244cd75748698444ee))

- add scaled laplace ([079e1d2](https://github.com/kmnhan/erlabpy/commit/079e1d21201c7523877b06a0f04f7640027b0614))

- add gaussian filter and laplacian ([8628d33](https://github.com/kmnhan/erlabpy/commit/8628d336ff5b4219e4fd382293736e4cbf026d56))

- add derivative module with minimum gradient implementation ([e0eabde](https://github.com/kmnhan/erlabpy/commit/e0eabde60e6860c3827959b45be6d4f491918363))

- **fit:** directly base models on lmfit.Model ([59163d5](https://github.com/kmnhan/erlabpy/commit/59163d5f0e000d65aa53690a51b6db82df1ce5f1))

### 🐞 Bug Fixes

- **dynamic:** properly broadcast xarray input ([2f6672f](https://github.com/kmnhan/erlabpy/commit/2f6672f3b003792ecd98b4fbc99fb11fcc0efb8b))

- **fit.functions:** polynomial function now works for xarray input ([3eb80de](https://github.com/kmnhan/erlabpy/commit/3eb80dea31b6414fa9a694049b92b7334a4e10f5))

- **analysis.image:** remove critical typo ([fb7de0f](https://github.com/kmnhan/erlabpy/commit/fb7de0fc3ba9049c488a90bef8ee3c4feb935341))

- **analysis.image:** dtype safety of cfunc ([b4f9b17](https://github.com/kmnhan/erlabpy/commit/b4f9b17656c64be4cff876843ed0f3491d8310d4))

- set autodownsample off for colorbar ([256bf2d](https://github.com/kmnhan/erlabpy/commit/256bf2dc8c368d093a3578d7f9279b1ee4653534))

- disable itool downsample ([e626bba](https://github.com/kmnhan/erlabpy/commit/e626bba9fcd4fd31387ca3a07a9a33b7690f3645))

### ⚡️ Performance

- **itool:** add explicit signatures to fastbinning ([62e1d51](https://github.com/kmnhan/erlabpy/commit/62e1d516f0260f661fe9cd8f1fae9cb81afbcabe))

  Speedup initial binning by providing explicit signatures.

### ♻️ Code Refactor

- **fit:** unify dynamic function names ([20d784c](https://github.com/kmnhan/erlabpy/commit/20d784c1d8fdcd786ab73b3ae03d3e331dc04df5))

- update dtool to use new functions ([a6e46bb](https://github.com/kmnhan/erlabpy/commit/a6e46bb8b19512e438291afbbd5e0e9a4eb4fe87))

- **analysis.image:** add documentation and reorder functions ([340665d](https://github.com/kmnhan/erlabpy/commit/340665dc507a99acc7d56c46a2a2326fbb56b1e3))

- rename module to image and add citation ([b74a654](https://github.com/kmnhan/erlabpy/commit/b74a654e07d9f4522cee2db0b897f1ffcdb86e94))

- **dtool:** cleanup unused code ([f4abd34](https://github.com/kmnhan/erlabpy/commit/f4abd34bbf3130c0ec0fd2f9c830c8da43849f13))

## v1.6.5 (2024-04-03)

### 🐞 Bug Fixes

- make imports work without optional pip dependencies ([b8ac11d](https://github.com/kmnhan/erlabpy/commit/b8ac11d8fb4379f70a39c817332382c352391a64))

## v1.6.4 (2024-04-03)

### 🐞 Bug Fixes

- load colormaps only when igor2 is  available ([7927c7d](https://github.com/kmnhan/erlabpy/commit/7927c7db264bedb1a27b980d820d352f779b64c9))

## v1.6.3 (2024-04-03)

### 🐞 Bug Fixes

- leave out type annotation for passing tests ([eb25008](https://github.com/kmnhan/erlabpy/commit/eb2500838820172529ee751b5d8a624c950f66d2))

## v1.6.2 (2024-04-03)

### 🐞 Bug Fixes

- igor2 does not have to be installed on import time ([186727a](https://github.com/kmnhan/erlabpy/commit/186727ac8d50b662efeba8bee567cf1013ca936a))

## v1.6.1 (2024-04-03)

### 🐞 Bug Fixes

- remove all pypi dependencies from pyproject.toml ([1b2fd55](https://github.com/kmnhan/erlabpy/commit/1b2fd5594f00bba8367419cd00919eba45cde5a7))

### ♻️ Code Refactor

- remove ktool_old ([18ea072](https://github.com/kmnhan/erlabpy/commit/18ea0723fdf538bdbf2789ca73b2b962839ca3e5))

## v1.6.0 (2024-04-02)

### ✨ Features

- add mdctool ([a4976f9](https://github.com/kmnhan/erlabpy/commit/a4976f93cde51a41d667321a93dc2a90f23bddc3))

### ♻️ Code Refactor

- remove deprecated function and dependencies ([4b9c7b1](https://github.com/kmnhan/erlabpy/commit/4b9c7b1629d99fbf0108ca33791d1bfd59632199))

## v1.5.2 (2024-04-01)

### 🐞 Bug Fixes

- set values after setting bounds ([ab6d682](https://github.com/kmnhan/erlabpy/commit/ab6d682d0afafefcaec4c1ab6d673a39a75f40a6))

- proper patch all interpolator selection functions ([b91834e](https://github.com/kmnhan/erlabpy/commit/b91834e1b0be200bafb86ed3581f08cf1a5d42ef))

- make bz voronoi robust ([8259760](https://github.com/kmnhan/erlabpy/commit/8259760249be45892cd32f143b1b83aefe166c49))

### ♻️ Code Refactor

- remove debug print statement in FastInterpolator class ([712bd2c](https://github.com/kmnhan/erlabpy/commit/712bd2ce90ad3534212d8a63c3fe10d780e243f5))

- add edge correction ([87adcef](https://github.com/kmnhan/erlabpy/commit/87adceffda2364f404de0860bfe8bf36b4cc1394))

- change variable name ([b68949e](https://github.com/kmnhan/erlabpy/commit/b68949ec59fd6bd7d7dad4ff9cc232b0e1ce4fba))

- make rotation transformations try fast interpolator first ([e0a7908](https://github.com/kmnhan/erlabpy/commit/e0a790833025f0c7e952ad17d120f46de3100555))

- update warning message ([af67c1a](https://github.com/kmnhan/erlabpy/commit/af67c1a507be35348b58862b6b51b92fac52781b))

- add several new accessors ([664e92a](https://github.com/kmnhan/erlabpy/commit/664e92a3e171512be26ea957df945e84134c880a))

- use new accessors and attrs ([8e1dee2](https://github.com/kmnhan/erlabpy/commit/8e1dee22d9d716f7e9bce29a1be3e68311494aa1))

- add qplot accessor ([cb9aa01](https://github.com/kmnhan/erlabpy/commit/cb9aa017bebd2ee6661f4eb87b988509d28a37a5))

- remove annotate_cuts ([004ee80](https://github.com/kmnhan/erlabpy/commit/004ee808dab13073cb3d2021d331767f6c28388a))

- dataloader cleanup ([fd97780](https://github.com/kmnhan/erlabpy/commit/fd977800a504256afd6018e9991b2d1e996277df))

## v1.5.1 (2024-03-28)

### 🐞 Bug Fixes

- restore argname detection that was broken with namespace changes ([863b702](https://github.com/kmnhan/erlabpy/commit/863b702b6373f9a219a1e770aa49c71145371681))

- namespace collision ([10edcdc](https://github.com/kmnhan/erlabpy/commit/10edcdc8b06425c380ca6caa2d3f5f2be5c13733))

- followup namespace change ([4c5222c](https://github.com/kmnhan/erlabpy/commit/4c5222cc93196f0b6a75a0101107a37e73748eeb))

### ♻️ Code Refactor

- allow offsetview upate chaining ([8d5ca4f](https://github.com/kmnhan/erlabpy/commit/8d5ca4f5b12c7d7060ea444773a9851f23db9850))

  This also means that _repr_html_ is automatically displayed when update or reset is called.

- improve consistency in accessors ([9596fd7](https://github.com/kmnhan/erlabpy/commit/9596fd723206f3e992fe00990f73364a61604cd6))

  Added setter method for configuration too.

- make prints consistent ([0021302](https://github.com/kmnhan/erlabpy/commit/002130224e3efc01615948a6443516e29d333cf5))

- change module names to prevent conflict with function names ([493a5aa](https://github.com/kmnhan/erlabpy/commit/493a5aab19c0d66851ca068e286a6aec92131e33))

  Cleanup erplot namespace and move tools to interactive.

- follow class naming conventions ([efb9610](https://github.com/kmnhan/erlabpy/commit/efb9610a864ef637f424c2f1b2871add7324b090))

## v1.5.0 (2024-03-27)

### ✨ Features

- add interactive tool to kspace accessor ([fb91cdb](https://github.com/kmnhan/erlabpy/commit/fb91cdb50229154c070df8dfaa80cddc8520ae6d))

### ♻️ Code Refactor

- accessors are now registered upon package import ([d79fee2](https://github.com/kmnhan/erlabpy/commit/d79fee2a28dd5ee59bfc6bd1ce224a44c5f40a24))

## v1.4.1 (2024-03-26)

### 🐞 Bug Fixes

- update package metadata ([ecfb88f](https://github.com/kmnhan/erlabpy/commit/ecfb88f2c23a7681e12d6f2dedcc316a28aa22c7))

  This should be classified as chore, but commiting as a fix to trigger CI

## v1.4.0 (2024-03-26)

### ✨ Features

- calculate kz in MomentumAccessor ([46979f9](https://github.com/kmnhan/erlabpy/commit/46979f907b120e5a4a88fdacd7d74a4b9dd41d6d))

  Add method that calculates kz array from given photon energy float

- make momentum conversion functions xarray compatible ([a7aa34b](https://github.com/kmnhan/erlabpy/commit/a7aa34ba983d3159c555ed66579d46eaf9e993aa))

## v1.3.1 (2024-03-25)

### 🐞 Bug Fixes

- fixes [#12](https://github.com/kmnhan/erlabpy/issues/12) ([02b49a1](https://github.com/kmnhan/erlabpy/commit/02b49a1da7550ae2b07819e6ccde3dcf750fc527))

## v1.3.0 (2024-03-25)

### ✨ Features

- **io:** add new data loader plugin for DA30 + SES ([7a27a2f](https://github.com/kmnhan/erlabpy/commit/7a27a2f27d9658f1091aaa48bcc78dea562898d8))

### 🐞 Bug Fixes

- **io:** properly handle registry getattr ([499526f](https://github.com/kmnhan/erlabpy/commit/499526fc1705bfbfbf8d3b80d50d65450dec7eae))

  This fixes an issue where _repr_html_ will fallback to __repr__.

  Additionally, `get` will now raise a KeyError instead of a ValueError.
