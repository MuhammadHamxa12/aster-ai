"""Optional local inference check for a compatible Linux vLLM installation."""
import argparse
from pathlib import Path


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--tensor", type=int, default=1)
    cli.add_argument("--pipeline", type=int, default=1)
    cli.add_argument("--experts", action="store_true")
    cli.add_argument("--prompt", default="Explain how attention works.")
    args = cli.parse_args()
    if min(args.tensor, args.pipeline) < 1 or not (args.model / "config.json").is_file():
        cli.error("Provide a local model directory and positive parallel sizes")
    from vllm import LLM, SamplingParams

    engine = LLM(model=str(args.model.resolve()), trust_remote_code=False,
                 tensor_parallel_size=args.tensor, pipeline_parallel_size=args.pipeline,
                 enable_expert_parallel=args.experts)
    result = engine.chat([{"role": "user", "content": args.prompt}],
                         sampling_params=SamplingParams(temperature=0., max_tokens=64))
    print(result[0].outputs[0].text)


if __name__ == "__main__":
    main()
