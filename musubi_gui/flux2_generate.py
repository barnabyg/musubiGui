"""Keep Mistral prompt preparation on CPU while the pinned generator denoises on CUDA."""

import importlib
import importlib.util
import runpy
import sys
from typing import Any


def use_cpu(generator: Any, cpu: Any) -> None:
    prepare = generator.prepare_text_inputs

    def encode(args: Any, device: Any, shared_models: Any = None) -> Any:
        return prepare(args, cpu, shared_models)

    generator.prepare_text_inputs = encode


def main() -> None:
    if importlib.util.find_spec("musubi_tuner") is not None:
        generator = importlib.import_module("musubi_tuner.flux_2_generate_image")
        use_cpu(generator, generator.torch.device("cpu"))
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
