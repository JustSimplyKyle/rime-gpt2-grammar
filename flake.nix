{
  description = "Rerank Rime sentence candidates with Project Key's character-level GPT-2 sentence model";

  inputs = {
    # The nixpkgs black-don-os is locked to, so librime and Lua 5.2 are the very builds fcitx5-rime loads.
    nixpkgs.url = "github:NixOS/nixpkgs/78cc855faf4382e44b781c23bf9f456b924ef0e2";
    project-key = {
      url = "github:KoukeNeko/Project-Key/d1848d25c1cf5b56e16b02c1500165c3494c3c75";
      flake = false;
    };
    # Project Key's MCBOPOMOFO_COMMIT, for Source/Engine/MemoryMappedFile.{h,cpp}.
    mcbopomofo = {
      url = "github:openvanilla/McBopomofo/d2ab27f4cb637307ec19cb0ac0ec04c8869f5439";
      flake = false;
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      project-key,
      mcbopomofo,
    }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
      ];
      forAll = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      packages = forAll (
        pkgs:
        let
          inherit (pkgs) lib;
          lua = pkgs.lua5_2_compat; # what nixpkgs' librime-lua builds with

          # Project Key's models-2026-12-10 release (CC-BY-SA-4.0, see MODELS-NOTICE.txt).
          modelRelease = "https://github.com/KoukeNeko/Project-Key/releases/download/models-2026-12-10";
          sentenceModel = pkgs.fetchurl {
            url = "${modelRelease}/sentence.bin";
            hash = "sha256-U4cklEVL9uxE9m4QgbnoXm3n5f6Ue9fiGHUvc9Sn61w=";
          };
          modelsNotice = pkgs.fetchurl {
            url = "${modelRelease}/MODELS-NOTICE.txt";
            hash = "sha256-8J/fA4eCZ/tsPnTqlys/MLI4HR0VVC2AnGAwyTG0IXY=";
          };

          # The octagram data chasew uses (same files and hashes as black-don-os/modules/home/fcitx5.nix).
          octagram = pkgs.runCommand "octagram-hant-data" { } ''
            mkdir -p $out/share/rime-data
            cp ${
              pkgs.fetchurl {
                url = "https://raw.githubusercontent.com/lotem/rime-octagram-data/master/grammar.yaml";
                hash = "sha256-pYzp7x3IEGY07TBVZagywG3eycAXllAbGkra63cmQSk=";
              }
            } $out/share/rime-data/grammar.yaml
            cp ${
              pkgs.fetchurl {
                url = "https://github.com/lotem/rime-octagram-data/releases/download/20260712/zh-hant-t-essay-bgw.gram";
                hash = "sha256-be23x6PSI6OXoQDd7Kzr4HO6i6ZVFFt0e2OhjR4hXMk=";
              }
            } $out/share/rime-data/zh-hant-t-essay-bgw.gram
          '';

          src = lib.fileset.toSource {
            root = ./.;
            fileset = lib.fileset.unions [
              ./CMakeLists.txt
              ./native
              ./tools/replay.cpp
              ./tools/pksm2gguf.py
              ./rime
            ];
          };

          # The model as a llama.cpp GGUF (gpt2 architecture), converted from sentence.bin at build time.
          sentenceGguf =
            pkgs.runCommand "sentence.gguf"
              {
                nativeBuildInputs = [
                  (pkgs.python3.withPackages (ps: [
                    ps.gguf
                    ps.numpy
                  ]))
                ];
              }
              ''
                python3 -I ${./tools/pksm2gguf.py} ${sentenceModel} $out
              '';

          # pksentence against one llama.cpp build: llama.cpp loads its ggml backends (libggml-*.so) at run
          # time, so the build decides which devices there are. Vulkan by default: AMD, Intel and NVIDIA GPUs.
          # For others: mkPksentence (pkgs.llama-cpp.override { syclSupport = true; }) — or cudaSupport,
          # rocmSupport, openclSupport; OpenVINO through cmakeFlags (GGML_OPENVINO). llama-cpp = null builds
          # the Project Key CPU backend only.
          mkPksentence =
            llama-cpp:
            pkgs.stdenv.mkDerivation {
              pname = "pksentence";
              version = "0.2.0";
              inherit src;
              nativeBuildInputs = [
                pkgs.cmake
                pkgs.pkg-config
              ];
              buildInputs = [
                lua
                pkgs.librime
              ]
              ++ lib.optional (llama-cpp != null) llama-cpp;
              cmakeFlags = [
                "-DPROJECT_KEY_SRC=${project-key}"
                "-DMCBOPOMOFO_SRC=${mcbopomofo}"
                (lib.cmakeBool "PK_WITH_LLAMA" (llama-cpp != null))
              ];
              meta = {
                description = "Project Key's sentence model as a C library (Project Key CPU or llama.cpp backend), a Lua module for librime-lua and tools";
                license = lib.licenses.mit;
                platforms = lib.platforms.linux;
              };
            };

          # What fcitx5-rime's (or ibus-rime's) rimeDataPkgs takes: the filter, the Lua module, the model (PKSM for
          # the Project Key backend, GGUF for llama.cpp), the patch any schema includes (pk_rerank.yaml) and
          # OpenCC's Simplified → Traditional configs under opencc/pk/ for schemas with Simplified dictionaries.
          # The per-schema examples stay out of share/rime-data, so they cannot collide with a schema's own
          # <schema>.custom.yaml.
          mkRimeData =
            pksentence:
            pkgs.runCommand "rime-pk-rerank-data" { } ''
              mkdir -p $out/share/rime-data/{lua,pk,opencc} $out/share/rime-pk-rerank
              ln -s ${pksentence}/share/rime-data/lua/pksentence.so $out/share/rime-data/lua/pksentence.so
              cp ${./rime/lua/pk_rerank.lua} $out/share/rime-data/lua/pk_rerank.lua
              cp ${./rime/pk_rerank.yaml} $out/share/rime-data/pk_rerank.yaml
              ln -s ${sentenceModel} $out/share/rime-data/pk/sentence.bin
              ln -s ${sentenceGguf} $out/share/rime-data/pk/sentence.gguf
              ln -s ${modelsNotice} $out/share/rime-data/pk/MODELS-NOTICE.txt
              ln -s ${pkgs.opencc}/share/opencc $out/share/rime-data/opencc/pk
              cp -r ${./rime/examples} $out/share/rime-pk-rerank/examples
            '';

          pksentence = mkPksentence pkgs.llama-cpp-vulkan;
          rime-data = mkRimeData pksentence;

          # Vulkan and OpenVINO in one llama.cpp: device OPENVINO0, whose target (CPU, GPU, NPU) pk_rerank/device
          # names after a colon, e.g. OPENVINO0:NPU (GGML_OPENVINO_DEVICE). An Intel NPU also needs its driver
          # on the system (intel-npu-driver, the level-zero NPU plugin).
          llama-cpp-openvino = pkgs.llama-cpp-vulkan.overrideAttrs (old: {
            pname = "llama-cpp-openvino";
            buildInputs = old.buildInputs ++ [
              pkgs.openvino
              pkgs.tbb_2022 # OpenVINOConfig.cmake looks for it
              pkgs.ocl-icd
              pkgs.opencl-headers
              pkgs.opencl-clhpp # CL/cl2.hpp, which OpenVINO's GPU headers include
            ];
            cmakeFlags = old.cmakeFlags ++ [ (lib.cmakeBool "GGML_OPENVINO" true) ];
            # llama.cpp 1.0.0's test-fp8-kv and test-llama-context fail on the OpenVINO backend (FP8 KV
            # caches; a permute of a KV view in an OPENVINO0 buffer): gaps of that backend, not of this build.
            doCheck = false;
          });
          pksentence-openvino = mkPksentence llama-cpp-openvino;
          rime-data-openvino = mkRimeData pksentence-openvino;

          # pk-replay-rime --schema ID --format FORMAT [--data DIR]… [--custom FILE] [--set dev|fair] [--keys] [--limit N]
          # Builds a shared data directory from nixpkgs' rime-data, octagram's zh-hant data, each --data DIR
          # (e.g. a schema of your own) and this flake's rime-data; puts --custom (default:
          # rime/examples/<schema>.custom.yaml, else a bare include of pk_rerank.yaml) in the user directory as
          # <schema>.custom.yaml, then replays one of Project Key's test sets through librime. JSONL on stdout,
          # for tools/tune.py. FORMAT is how the schema's speller takes bopomofo (tools/replay.cpp):
          # pinyin, terra, bopomofo or chasew.
          #   dev   tests/corpus/benchmark.tsv and corpus.tsv: for tuning
          #   fair  tests/fair, the blind set: only to report chosen settings. Its README forbids using it to
          #         tune or select any input method.
          mkReplay =
            pksentence: rime-data:
            pkgs.writeShellApplication {
            name = "pk-replay-rime";
            runtimeInputs = [
              pkgs.coreutils
              pksentence
            ];
            text = ''
              usage="usage: pk-replay-rime --schema ID --format pinyin|terra|bopomofo|chasew [--data DIR]... [--custom FILE] [--set dev|fair] [--keys] [--limit N]"
              schema="" custom="" set=dev
              data=() args=()
              while [ $# -gt 0 ]; do
                case $1 in
                  --schema) schema=$2; shift 2 ;;
                  --data) data+=("$2"); shift 2 ;;
                  --custom) custom=$2; shift 2 ;;
                  --set) set=$2; shift 2 ;;
                  -h|--help) echo "$usage"; exit 0 ;;
                  *) args+=("$1"); shift ;;
                esac
              done
              [ -n "$schema" ] || { echo "$usage" >&2; exit 2; }
              case $set in
                dev) files=(${project-key}/tests/corpus/benchmark.tsv ${project-key}/tests/corpus/corpus.tsv) ;;
                fair) files=(${project-key}/tests/fair/fresh-2026-12.tsv ${project-key}/tests/fair/fresh-2026-12-b.tsv) ;;
                *) echo "unknown set $set (dev or fair)" >&2; exit 2 ;;
              esac
              work=$(mktemp -d)
              trap 'rm -rf "$work"' EXIT
              mkdir -p "$work/shared" "$work/user"
              for dir in ${pkgs.rime-data}/share/rime-data ${octagram}/share/rime-data "''${data[@]}" ${rime-data}/share/rime-data; do
                cp -rsf "$dir"/. "$work/shared/"
                chmod -R u+w "$work/shared" # directories copied from the store are read-only
              done
              # As black-don-os's fcitx5.nix does: no stale build, and no learned user dictionary in the shared data.
              rm -rf "$work/shared/build" "$work/shared/"*_ext.txt
              if [ -z "$custom" ]; then
                custom=${./rime/examples}/$schema.custom.yaml
                [ -f "$custom" ] || { custom=$work/bare.yaml; printf 'patch:\n  __include: pk_rerank:/patch\n' > "$custom"; }
              fi
              rm -f "$work/shared/$schema.custom.yaml"
              cp -f "$custom" "$work/user/$schema.custom.yaml"
              # Rime deploys only the schemas default.yaml lists.
              printf 'patch:\n  schema_list:\n    - schema: %s\n' "$schema" > "$work/user/default.custom.yaml"
              case " ''${args[*]} " in
                *" --compare "*) files=() ;; # bopomofo from stdin instead of the test sets
              esac
              pk-replay --shared "$work/shared" --user "$work/user" --schema "$schema" "''${args[@]}" "''${files[@]}"
            '';
          };
          replay = mkReplay pksentence rime-data;
          replay-openvino = mkReplay pksentence-openvino rime-data-openvino;
        in
        {
          inherit
            pksentence
            rime-data
            replay
            llama-cpp-openvino
            pksentence-openvino
            rime-data-openvino
            replay-openvino
            ;
          sentence-gguf = sentenceGguf;
          default = rime-data;
          # Project Key's CPU code only, without llama.cpp.
          pksentence-cpu-only = mkPksentence null;
          rime-data-cpu-only = mkRimeData (mkPksentence null);
        }
      );

      apps = nixpkgs.lib.genAttrs systems (system: {
        replay = {
          type = "app";
          program = "${self.packages.${system}.replay}/bin/pk-replay-rime";
        };
        pkscore = {
          type = "app";
          program = "${self.packages.${system}.pksentence}/bin/pkscore";
        };
      });

      devShells = forAll (pkgs: {
        default = pkgs.mkShell {
          inputsFrom = [ self.packages.${pkgs.stdenv.hostPlatform.system}.pksentence ];
          packages = [
            pkgs.just
            pkgs.jujutsu
            pkgs.gdb
            pkgs.clang-tools
            pkgs.python3
            pkgs.lua-language-server
          ];
          PROJECT_KEY_SRC = "${project-key}";
          MCBOPOMOFO_SRC = "${mcbopomofo}";
          shellHook = ''
            echo "rime-pk-rerank: cmake -B build && cmake --build build"
          '';
        };
      });

      formatter = forAll (pkgs: pkgs.nixfmt);
    };
}
