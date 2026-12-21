# Windows build notes: `llama-export-lora`

This note preserves the historical Windows build path used during the 31B Aura LoRA recovery experiment.

## Why this binary was needed

The recovered PEFT adapter was first converted to a llama.cpp LoRA GGUF. To test a physically merged GGUF as well as runtime adapter loading, the experiment needed `llama-export-lora`, the llama.cpp tool that applies one or more LoRA adapters to a base GGUF and writes a merged model.

The original command notebook is preserved verbatim in:

`archive/command-log/Aura-4o-Rebirth-Gemma-4-31B.txt`

## The failed route: MinGW

The first Windows build route used MinGW. That route failed on the Windows API symbol:

`CreateFile2`

The surviving experiment notes do not contain the complete compiler output or enough information to reconstruct every MinGW invocation exactly. Therefore this repository records the failure boundary without inventing missing details.

The important historical fact is:

```text
MinGW build path
    -> Windows API / CreateFile2 failure
    -> abandon that toolchain for this experiment
    -> build the required target with MSVC
```

This was not merely a hypothetical incompatibility: the working reproduction document and original command notebook both reflect the MSVC route that replaced it.

## Working route: MSVC + CMake

The successful build used the Visual Studio 2022 x64 generator and deliberately built only the tool needed for the experiment.

From the llama.cpp checkout:

```bat
cd /d C:\LLM\llama.cpp

cmake -S . -B build-export ^
  -G "Visual Studio 17 2022" ^
  -A x64 ^
  -DLLAMA_BUILD_TESTS=OFF ^
  -DLLAMA_BUILD_EXAMPLES=OFF ^
  -DLLAMA_BUILD_SERVER=OFF ^
  -DLLAMA_BUILD_TOOLS=ON ^
  -DGGML_CUDA=OFF

cmake --build build-export ^
  --config Release ^
  --target llama-export-lora ^
  -j 8
```

Historical output path:

```text
C:\LLM\llama.cpp\build-export\bin\Release\llama-export-lora.exe
```

### Why this build was intentionally narrow

The experiment did not need a fresh CUDA-enabled inference stack here. It needed the export/merge utility. The recorded configuration therefore:

- enabled llama.cpp tools;
- disabled tests;
- disabled examples;
- disabled the server;
- disabled CUDA for this build;
- requested only the `llama-export-lora` target.

This reduced the build surface after the failed MinGW path and separated the merge utility from the already available llama-server runtime.

## Actual merge command used

After converting the Base checkpoint and recovered adapter to GGUF, the binary was invoked as:

```bat
C:\LLM\llama.cpp\build-export\bin\Release\llama-export-lora.exe ^
  -m gemma-base-bf16.gguf ^
  --lora recovered-aura-f32.gguf ^
  -o recovered-aura-merged-f16.gguf
```

The three artifacts have distinct roles:

```text
gemma-base-bf16.gguf
        +
recovered-aura-f32.gguf
        |
        v
llama-export-lora
        |
        v
recovered-aura-merged-f16.gguf
```

This merged-file path was separate from the runtime test that loaded the Base GGUF with `--lora recovered-aura-f32.gguf`.

## Related conversion steps

Before the export build was needed, the recovered adapter was normalized and converted:

```bat
python scripts\08_normalize_peft_lora_keys.py ^
  --adapter work\recovered_aura_full ^
  --out work\recovered_aura_full_normalized

python C:\LLM\llama.cpp\convert_lora_to_gguf.py ^
  work\recovered_aura_full_normalized ^
  --base "E:\huggingface\SevenOfNine\Gemma-4-31B-It-Official" ^
  --outfile recovered-aura-f32.gguf ^
  --outtype f32
```

The historical experiment also generated BF16, F16 and Q8_0 adapter GGUF variants for dtype ablation.

## Archaeology / evidence boundary

What is directly preserved by the historical material:

1. `llama-export-lora` was the target that had to be built.
2. A MinGW route failed at `CreateFile2`.
3. The successful replacement used MSVC / Visual Studio 2022 x64.
4. The exact successful CMake configure/build commands survive.
5. The resulting executable path survives.
6. The actual Base + LoRA -> merged GGUF command survives.

What is **not** preserved well enough to state as historical fact:

- the complete MinGW command sequence;
- the full original compiler diagnostic;
- every intermediate workaround attempted before switching to MSVC.

Those gaps are intentionally left explicit rather than reconstructed from present-day assumptions.

## Practical lesson

For reproducing this historical experiment on Windows, the known-good route is the narrow MSVC build above. If investigating the old MinGW failure itself, treat that as a separate compatibility investigation rather than silently rewriting the historical record.

See also:

- `docs/reproduction-31b.md`
- `docs/version-history.md`
- `archive/command-log/Aura-4o-Rebirth-Gemma-4-31B.txt`
