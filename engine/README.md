# Image engine

This application uses the upstream `stable-diffusion.cpp` command-line executable.

1. Open the [official stable-diffusion.cpp releases](https://github.com/leejet/stable-diffusion.cpp/releases/latest).
2. Download and extract a Windows x64 build. For an NVIDIA GPU, choose a CUDA 12 x64 build when its requirements match the installed NVIDIA driver. A CPU build is a fallback but will be much slower.
3. In the app, open **Models & Engine** and select `sd-cli.exe` (or `sd.exe` in older builds).

The executable is not bundled because upstream binaries are large and change independently from this UI. The UI invokes the local executable directly and never uploads model files.
