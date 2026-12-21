# Manager installation and updates

(how-to-gui-install-manager)=

(imagetool-manager-standalone)=

## Installing the standalone Manager

Download the archive for your computer from the
[releases page](https://github.com/kmnhan/erlabpy/releases).
The standalone application includes Python.

### Windows

Extract the ZIP file and run the `.exe` installer.

### macOS

Choose the Apple silicon or Intel build. Extract the ZIP file and move
`ImageTool Manager.app` to `/Applications`.

### Linux and source-built bundles

On Linux, {ref}`build the application <build-from-source>` or run
`itool-manager` from an ERLabPy environment.

(build-from-source)=

## Building from source

Install {ref}`uv <installing-uv>`. For a macOS build, install `libomp`
with Homebrew. Run the following commands from a terminal.

```sh
git clone https://github.com/kmnhan/erlabpy.git
cd erlabpy
uv sync --no-editable --all-extras --group pyqt6 --group pyinstaller
uv run --no-editable pyinstaller manager.spec
```

Open the application in `dist/ImageTool Manager` or the macOS app in
`dist`. To build a Windows installer, add the
[64-bit edition of Inno Setup 7](https://jrsoftware.org/isdl.php) to
`PATH` and run `iscc manager.iss`.

(update-manager)=

## Updating an existing installation

Choose {menuselection}`Help --> Check for Updates` on Windows or
{menuselection}`ImageTool Manager --> Check for Updates` on macOS.
The application restarts after the update. Check the version under
{guilabel}`About` in the same menu. If the update fails, install the
new release from the archive.
