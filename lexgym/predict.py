"""Generate paired model outputs using only prompts and IDs. No training scorer."""
import argparse
import asyncio
import json
from pathlib import Path

from .experiment import MODEL, checkpoint
from .paired import ARMS, FILES, SEEDS, population
from .restore import digest
from .tasks import SYSTEM_PROMPT


async def predict(root, work, dest, split):
    import tinker
    from dotenv import load_dotenv
    from tinker_cookbook import renderers
    from tinker_cookbook.completers import TinkerTokenCompleter
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    from .tinker_env import _text, pick_renderer_name

    load_dotenv()
    prompts = [(r["id"], r["prompt"]) for r in population(root, split)]
    population_hash = digest(root / FILES[split])
    models = {"A": None}
    for seed in SEEDS:
        for arm in ARMS[1:]:
            models[f"{arm}-{seed}"] = checkpoint(work / str(seed) / arm, "sampler_path")
    if len(set(models.values())) != len(models):
        raise ValueError("Repeated checkpoint")
    dest.mkdir(parents=True, exist_ok=False)
    renderer_name = pick_renderer_name(MODEL)
    renderer = renderers.get_renderer(renderer_name, tokenizer=get_tokenizer(MODEL))
    settings = {"model": MODEL, "renderer": renderer_name, "temperature": 0.0, "max_tokens": 96}
    service = tinker.ServiceClient()

    async def one(policy, key, prompt):
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
        ob = renderer.build_generation_prompt(messages)
        output = await policy(ob[0] if isinstance(ob, tuple) else ob, stop=renderer.get_stop_sequences())
        message, _ = renderer.parse_response(list(output.tokens))
        return {"id": key, "text": _text(message), "tokens": len(output.tokens)}

    for name, path in models.items():
        client = (service.create_sampling_client(model_path=path) if path
                  else service.create_sampling_client(base_model=MODEL))
        policy = TinkerTokenCompleter(client, max_tokens=settings["max_tokens"], temperature=0.0)
        predictions = []
        for start in range(0, len(prompts), 32):
            batch = prompts[start:start + 32]
            predictions.extend(await asyncio.gather(*(one(policy, *item) for item in batch)))
        result = {"name": name, "sampler": path, "settings": settings,
                  "population": population_hash, "predictions": predictions}
        (dest / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/inflection_v1"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=FILES, default="dev")
    args = parser.parse_args()
    asyncio.run(predict(args.root, args.work, args.out, args.split))
