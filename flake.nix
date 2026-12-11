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
              ./rime
            ];
          };

          pksentence = pkgs.stdenv.mkDerivation {
            pname = "pksentence";
            version = "0.1.0";
            inherit src;
            nativeBuildInputs = [
              pkgs.cmake
              pkgs.pkg-config
            ];
            buildInputs = [
              lua
              pkgs.librime
            ];
            cmakeFlags = [
              "-DPROJECT_KEY_SRC=${project-key}"
              "-DMCBOPOMOFO_SRC=${mcbopomofo}"
            ];
            meta = {
              description = "Project Key's sentence model as a C library, a Lua module for librime-lua and tools";
              license = lib.licenses.mit;
              platforms = lib.platforms.linux;
            };
          };

          # What fcitx5-rime's rimeDataPkgs takes: the filter, the Lua module and the model.
          # chasew.custom.yaml is not in share/rime-data, so it cannot collide with the schema's own copy.
          rime-data = pkgs.runCommand "rime-pk-rerank-data" { } ''
            mkdir -p $out/share/rime-data/lua $out/share/rime-data/pk $out/share/rime-pk-rerank
            ln -s ${pksentence}/share/rime-data/lua/pksentence.so $out/share/rime-data/lua/pksentence.so
            cp ${./rime/lua/pk_rerank.lua} $out/share/rime-data/lua/pk_rerank.lua
            ln -s ${sentenceModel} $out/share/rime-data/pk/sentence.bin
            ln -s ${modelsNotice} $out/share/rime-data/pk/MODELS-NOTICE.txt
            cp ${./rime/chasew.custom.yaml} $out/share/rime-pk-rerank/chasew.custom.yaml
          '';

          # pk-replay-chasew CHASEW_DIR [--set dev|fair] [--keys] [--limit N] [--custom FILE]
          # Builds a shared data directory from nixpkgs' rime-data, the chasew schema in CHASEW_DIR
          # (black-don-os/modules/core/chasew), octagram, this flake's rime-data and chasew.custom.yaml, then
          # replays one of Project Key's test sets through librime. Writes JSONL to stdout (tools/tune.py).
          #   dev   tests/corpus/benchmark.tsv and corpus.tsv: for tuning
          #   fair  tests/fair, the blind set: only to report the chosen settings. Its README forbids
          #         using it to tune or select any input method.
          replay = pkgs.writeShellApplication {
            name = "pk-replay-chasew";
            runtimeInputs = [
              pkgs.coreutils
              pksentence
            ];
            text = ''
              chasew=''${1:?usage: pk-replay-chasew CHASEW_DIR [--set dev|fair] [--keys] [--limit N] [--custom FILE]}
              shift
              custom=${./rime/chasew.custom.yaml}
              set=dev
              args=()
              while [ $# -gt 0 ]; do
                case $1 in
                  --custom) custom=$2; shift 2 ;;
                  --set) set=$2; shift 2 ;;
                  *) args+=("$1"); shift ;;
                esac
              done
              case $set in
                dev) files=(${project-key}/tests/corpus/benchmark.tsv ${project-key}/tests/corpus/corpus.tsv) ;;
                fair) files=(${project-key}/tests/fair/fresh-2026-12.tsv ${project-key}/tests/fair/fresh-2026-12-b.tsv) ;;
                *) echo "unknown set $set (dev or fair)" >&2; exit 2 ;;
              esac
              work=$(mktemp -d)
              trap 'rm -rf "$work"' EXIT
              mkdir -p "$work/shared" "$work/user"
              for dir in ${pkgs.rime-data}/share/rime-data ${octagram}/share/rime-data "$chasew" ${rime-data}/share/rime-data; do
                cp -rsf "$dir"/. "$work/shared/"
                chmod -R u+w "$work/shared" # directories copied from the store are read-only
              done
              # As fcitx5.nix does: no stale build, and no learned user dictionary in the shared data.
              rm -rf "$work/shared/build" "$work/shared/chasew_ext.txt"
              cp -f "$custom" "$work/user/chasew.custom.yaml"
              pk-replay --shared "$work/shared" --user "$work/user" "''${args[@]}" "''${files[@]}"
            '';
          };
        in
        {
          inherit pksentence rime-data replay;
          default = rime-data;
        }
      );

      apps = nixpkgs.lib.genAttrs systems (system: {
        replay = {
          type = "app";
          program = "${self.packages.${system}.replay}/bin/pk-replay-chasew";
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
