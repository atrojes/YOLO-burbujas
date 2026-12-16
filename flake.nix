{
    description = "Detección de defectos en envases con YOLO";

    inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

    outputs = { self, nixpkgs }: let
        system = "x86_64-linux";
    pkgs = nixpkgs.legacyPackages.${system};
    python = pkgs.python312;
    runtimeLibs = with pkgs; [
        stdenv.cc.cc.lib
            zlib
            glib
            libGL
            libxcb
            libx11
            libxext
            libsm
            libice
            libxkbcommon
            fontconfig
            freetype
            dbus
    ];
    in {
        devShells.${system}.default = pkgs.mkShell {
            packages = [ python pkgs.uv ];

            env = {
                UV_PYTHON = "${python}/bin/python3";
                UV_PYTHON_DOWNLOADS = "never";
                UV_LINK_MODE = "copy";
            };

            shellHook = ''
                export LD_LIBRARY_PATH="${pkgs.lib.makeLibraryPath runtimeLibs}:/run/opengl-driver/lib:$LD_LIBRARY_PATH"
                if [ -f uv.lock ]; then
                    uv sync --frozen
                else
                    [ -d .venv ] || uv venv
                        fi
                            source .venv/bin/activate
                            '';
        };
    };
}
